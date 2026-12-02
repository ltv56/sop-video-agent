import numpy as np

from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.index import ClipIndex
from sop_video_agent.recall import Query, recall_at_k


def test_recall_at_k_counts_queries_with_a_relevant_hit() -> None:
    labels = [
        ClipLabel("a", "a.mp4", "test", "Safe Walkway", "R1", False),
        ClipLabel("b", "b.mp4", "test", "Opened Panel Cover", "R3", True),
    ]
    index = ClipIndex()
    index.add("a", np.array([1.0, 0.0]))
    index.add("b", np.array([0.0, 1.0]))
    queries = [Query("q1", "Safe Walkway"), Query("q2", "Opened Panel Cover")]

    class Emb:
        def embed_text(self, text: str) -> np.ndarray:
            return np.array([1.0, 0.0]) if text == "q1" else np.array([1.0, 0.0])

    assert recall_at_k(index, Emb(), labels, queries, k=1) == 0.5
    assert recall_at_k(index, Emb(), labels, queries, k=2) == 1.0
