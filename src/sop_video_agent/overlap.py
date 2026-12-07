"""Find clips cut from the same footage, so test clips that share footage with train can be found.

Exact copies are caught by file hash (truth.py). This catches the rest: clips cut with overlap
from one recording, or the same stretch re-encoded. Fixed cameras make every clip of a camera
look alike, so a close match alone means little; what counts is that it is close at one time
offset and clearly worse a second away (sharp), which a still view never is.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import av
import numpy as np
import numpy.typing as npt

from sop_video_agent.zones import thumbnail

FPS = 2.0
MIN_OVERLAP = 4  # frames, so 2 s
MAX_DIFF = 1.5  # mean abs grey difference over the overlap, 0-255 scale
MIN_SHARP = 1.5  # best diff >= 1 s away from the match, over the match's diff
# Clip mean frames further apart than this are another camera: on the dataset, same footage
# stays under 6.2 and other cameras start at 32.
PREFILTER = 12.0

Signature = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Match:
    a: str
    b: str
    offset: int  # frames of a before b starts; negative when b starts first
    overlap: int
    diff: float
    sharp: float

    @property
    def same_footage(self) -> bool:
        return self.diff <= MAX_DIFF and self.sharp >= MIN_SHARP


def signature(path: Path, fps: float = FPS) -> Signature:
    """Grey 64x36 frames at fps; thumbnails are made while decoding, so memory stays small."""
    frames = []
    step, next_t = 1.0 / fps, 0.0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if frame.time is None or frame.time + 1e-6 < next_t:
                continue
            frames.append(thumbnail(np.asarray(frame.to_ndarray(format="rgb24"), np.uint8)))
            next_t += step
    return np.stack(frames)


def _diffs(a: Signature, b: Signature) -> dict[int, tuple[float, int]]:
    out = {}
    for off in range(-(len(b) - MIN_OVERLAP), len(a) - MIN_OVERLAP + 1):
        lo_a, lo_b = max(off, 0), max(-off, 0)
        n = min(len(a) - lo_a, len(b) - lo_b)
        out[off] = (float(np.abs(a[lo_a : lo_a + n] - b[lo_b : lo_b + n]).mean()), n)
    return out


def match(a_id: str, a: Signature, b_id: str, b: Signature) -> Match | None:
    """Best time offset of b against a, or None when they cannot overlap MIN_OVERLAP frames."""
    diffs = _diffs(a, b)
    if not diffs:
        return None
    best = min(diffs, key=lambda off: diffs[off][0])
    diff, n = diffs[best]
    away = [d for off, (d, _) in diffs.items() if abs(off - best) >= FPS]
    sharp = min(away) / max(diff, 0.01) if away else 0.0
    return Match(a_id, b_id, best, n, round(diff, 3), round(sharp, 2))


def find_overlaps(sigs: dict[str, Signature]) -> list[Match]:
    means = {cid: sig.mean(axis=0) for cid, sig in sigs.items()}
    found = []
    for a, b in combinations(sorted(sigs), 2):
        if float(np.abs(means[a] - means[b]).mean()) > PREFILTER:
            continue
        m = match(a, sigs[a], b, sigs[b])
        if m is not None and m.same_footage:
            found.append(m)
    return found


def load_signatures(path: Path) -> dict[str, Signature]:
    """Saved signatures, or none when the file is missing or was made at another fps."""
    if not path.exists():
        return {}
    with np.load(path) as saved:
        if float(saved["_fps"]) != FPS:
            return {}
        return {k: saved[k] for k in saved.files if k != "_fps"}


def save_signatures(sigs: dict[str, Signature], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.stem + ".part.npz")
    # Any: numpy's stub would match the arrays against savez's allow_pickle keyword.
    arrays: dict[str, Any] = {"_fps": np.array(FPS), **sigs}
    np.savez(part, **arrays)
    part.replace(path)


def write_overlaps(matches: list[Match], path: Path) -> None:
    rows = [
        {
            "a": m.a,
            "b": m.b,
            "offset_s": m.offset / FPS,
            "overlap_s": m.overlap / FPS,
            "diff": m.diff,
            "sharp": m.sharp,
        }
        for m in sorted(matches, key=lambda m: (m.a, m.b))
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def load_pairs(path: Path) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8") as f:
        return [(row["a"], row["b"]) for row in map(json.loads, f) if row]


def recordings(pairs: Iterable[tuple[str, str]]) -> list[list[str]]:
    """Clips joined by shared footage, directly or through other clips; groups of 2 or more."""
    parent: dict[str, str] = {}

    def root(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[root(a)] = root(b)
    groups: dict[str, list[str]] = {}
    for clip in parent:
        groups.setdefault(root(clip), []).append(clip)
    return sorted(sorted(g) for g in groups.values())
