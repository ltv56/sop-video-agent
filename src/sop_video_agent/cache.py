import hashlib
import json
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from sop_video_agent.vlm import (
    ChatClient,
    ChatResponse,
    Images,
    Message,
    Tool,
    VLMClient,
    VLMResponse,
)


class ReplayMiss(KeyError):
    pass


@dataclass(frozen=True)
class MergeStats:
    added: int = 0
    same: int = 0
    conflicts: list[str] = field(default_factory=list)


class VLMCache:
    def __init__(self, path: Path | None) -> None:
        """Open the cache at path; None keeps it in memory."""
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path or ":memory:", check_same_thread=False)
        self._lock = threading.Lock()
        self._db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, response TEXT)")
        # Keys of the answers handed out, for save_cassette.
        self.read: set[str] = set()

    def get_raw(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT response FROM calls WHERE key = ?", (key,)).fetchone()
            if row:
                self.read.add(key)
        return dict(json.loads(row[0])) if row else None

    def put_raw(self, key: str, response: dict[str, Any]) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO calls (key, response) VALUES (?, ?)",
                (key, json.dumps(response)),
            )
            self._db.commit()

    def get(self, key: str) -> VLMResponse | None:
        raw = self.get_raw(key)
        return VLMResponse(**raw) if raw else None

    def put(self, key: str, response: VLMResponse) -> None:
        self.put_raw(key, asdict(response))

    def merge_from(self, other: Path) -> MergeStats:
        """Copy answers we lack from another cache; on a different answer, keep ours."""
        src = sqlite3.connect(f"{other.resolve().as_uri()}?mode=ro", uri=True)
        try:
            rows = src.execute("SELECT key, response FROM calls ORDER BY key").fetchall()
        finally:
            src.close()
        added, same, conflicts = 0, 0, []
        for key, raw in rows:
            theirs = json.loads(raw)
            mine = self.get_raw(key)
            if mine is None:
                self.put_raw(key, theirs)
                added += 1
            elif _answer(mine) == _answer(theirs):
                same += 1
            else:
                conflicts.append(key)
        return MergeStats(added, same, conflicts)


def save_cassette(cache: VLMCache, path: Path) -> int:
    """Write the answers the cache handed out to path, one JSON line each, sorted by key.

    A cassette holds one run's answers only, so two recordings of the same request (r1 and r2
    asked some probes twice) never have to share one file. Text and sorted, so saving again
    gives the same bytes and git diffs stay readable.
    """
    lines = []
    for key in sorted(cache.read):
        line = {"key": key, "response": cache.get_raw(key)}
        lines.append(json.dumps(line, sort_keys=True) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text("".join(lines), encoding="utf-8", newline="\n")
    part.replace(path)
    return len(lines)


def open_cache(path: Path) -> VLMCache:
    """Open a cache file, or load a cassette (.jsonl) into memory."""
    if path.suffix != ".jsonl":
        return VLMCache(path)
    cache = VLMCache(None)
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["key"] in seen:
            raise ValueError(f"{path} holds key {row['key']} twice")
        seen.add(row["key"])
        cache.put_raw(row["key"], row["response"])
    return cache


def _answer(response: dict[str, Any]) -> dict[str, Any]:
    # Latency differs between two recordings of the same answer.
    return {k: v for k, v in response.items() if k != "latency_s"}


def cache_key(model: str, params: dict[str, object], prompt: str, images: Images) -> str:
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(b"\0" + json.dumps(params, sort_keys=True).encode())
    h.update(b"\0" + prompt.encode())
    for img in images:
        h.update(b"\0" + str(img.shape).encode() + img.tobytes())
    return h.hexdigest()


class KeyLocks:
    """One lock per cache key, so identical requests in flight wait for the first answer.

    Without it, two clips sending the same request at once each got their own reply and the
    second overwrote the first; replies carry random tool-call ids, so the clip whose reply
    was lost could no longer be replayed.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def __call__(self, key: str) -> threading.Lock:
        with self._lock:
            return self._locks.setdefault(key, threading.Lock())


class CachedVLM:
    def __init__(
        self, inner: VLMClient, cache: VLMCache, mode: Literal["record", "replay"]
    ) -> None:
        self.model = inner.model
        self.params = inner.params
        self._inner = inner
        self._cache = cache
        self._mode = mode
        self._lock = threading.Lock()
        self._key_locks = KeyLocks()
        self.model_calls = 0
        self.cache_hits = 0

    def ask(self, images: Images, prompt: str) -> VLMResponse:
        key = cache_key(self.model, self.params, prompt, images)
        with self._key_locks(key):
            hit = self._cache.get(key)
            if hit is not None:
                with self._lock:
                    self.cache_hits += 1
                return hit
            if self._mode == "replay":
                raise ReplayMiss(key)
            response = self._inner.ask(images, prompt)
            self._cache.put(key, response)
        with self._lock:
            self.model_calls += 1
        return response


def chat_key(
    model: str, params: dict[str, object], messages: list[Message], tools: list[Tool]
) -> str:
    h = hashlib.sha256(b"chat\0")
    h.update(model.encode())
    h.update(b"\0" + json.dumps(params, sort_keys=True).encode())
    h.update(b"\0" + json.dumps(messages, sort_keys=True).encode())
    h.update(b"\0" + json.dumps(tools, sort_keys=True).encode())
    return h.hexdigest()


class CachedChat:
    def __init__(
        self, inner: ChatClient, cache: VLMCache, mode: Literal["record", "replay"]
    ) -> None:
        self.model = inner.model
        self.params = inner.params
        self._inner = inner
        self._cache = cache
        self._mode = mode
        self._lock = threading.Lock()
        self._key_locks = KeyLocks()
        self.model_calls = 0
        self.cache_hits = 0

    def chat(self, messages: list[Message], tools: list[Tool]) -> ChatResponse:
        key = chat_key(self.model, self.params, messages, tools)
        with self._key_locks(key):
            hit = self._cache.get_raw(key)
            if hit is not None:
                with self._lock:
                    self.cache_hits += 1
                return ChatResponse.from_dict(hit)
            if self._mode == "replay":
                raise ReplayMiss(key)
            response = self._inner.chat(messages, tools)
            self._cache.put_raw(key, asdict(response))
        with self._lock:
            self.model_calls += 1
        return response
