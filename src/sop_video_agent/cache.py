import hashlib
import json
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from sop_video_agent.vlm import Images, VLMClient, VLMResponse


class ReplayMiss(KeyError):
    pass


@dataclass(frozen=True)
class MergeStats:
    added: int = 0
    same: int = 0
    conflicts: list[str] = field(default_factory=list)


class VLMCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, response TEXT)")

    def get(self, key: str) -> VLMResponse | None:
        with self._lock:
            row = self._db.execute("SELECT response FROM calls WHERE key = ?", (key,)).fetchone()
        return VLMResponse(**json.loads(row[0])) if row else None

    def put(self, key: str, response: VLMResponse) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO calls (key, response) VALUES (?, ?)",
                (key, json.dumps(asdict(response))),
            )
            self._db.commit()

    def merge_from(self, other: Path) -> MergeStats:
        """Copy answers we lack from another cache; on a different answer, keep ours."""
        src = sqlite3.connect(f"{other.resolve().as_uri()}?mode=ro", uri=True)
        try:
            rows = src.execute("SELECT key, response FROM calls ORDER BY key").fetchall()
        finally:
            src.close()
        added, same, conflicts = 0, 0, []
        for key, raw in rows:
            mine = self.get(key)
            if mine is None:
                self.put(key, VLMResponse(**json.loads(raw)))
                added += 1
            elif mine.text == json.loads(raw)["text"]:
                same += 1
            else:
                conflicts.append(key)
        return MergeStats(added, same, conflicts)


def cache_key(model: str, params: dict[str, object], prompt: str, images: Images) -> str:
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(b"\0" + json.dumps(params, sort_keys=True).encode())
    h.update(b"\0" + prompt.encode())
    for img in images:
        h.update(b"\0" + str(img.shape).encode() + img.tobytes())
    return h.hexdigest()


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
        self.model_calls = 0
        self.cache_hits = 0

    def ask(self, images: Images, prompt: str) -> VLMResponse:
        key = cache_key(self.model, self.params, prompt, images)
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
