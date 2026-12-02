from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sop_video_agent.embed import normalize


@dataclass(frozen=True)
class Hit:
    clip_id: str
    score: float


class ClipIndex:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._vectors: list[npt.NDArray[np.float32]] = []

    def add(self, clip_id: str, vector: npt.NDArray[np.floating]) -> None:
        self._ids.append(clip_id)
        self._vectors.append(normalize(vector))

    def search(self, query: npt.NDArray[np.floating], k: int) -> list[Hit]:
        if not self._ids:
            return []
        scores = np.stack(self._vectors) @ normalize(query)
        order = np.argsort(-scores)[:k]
        return [Hit(self._ids[i], float(scores[i])) for i in order]

    def save(self, path: Path) -> None:
        np.savez(path, ids=np.array(self._ids), vectors=np.stack(self._vectors))

    @classmethod
    def load(cls, path: Path) -> "ClipIndex":
        index = cls()
        with np.load(path) as data:
            for clip_id, vec in zip(data["ids"], data["vectors"], strict=True):
                index.add(str(clip_id), vec)
        return index
