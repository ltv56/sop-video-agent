from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.index import ClipIndex


@dataclass(frozen=True)
class Query:
    text: str
    label: str


class TextEmbedder(Protocol):
    def embed_text(self, text: str) -> npt.NDArray[np.float32]: ...


def recall_at_k(
    index: ClipIndex,
    embedder: TextEmbedder,
    labels: list[ClipLabel],
    queries: list[Query],
    k: int,
) -> float:
    label_by_id = {lab.clip_id: lab.label for lab in labels}
    found = 0
    for query in queries:
        hits = index.search(embedder.embed_text(query.text), k)
        found += any(label_by_id[h.clip_id] == query.label for h in hits)
    return found / len(queries)
