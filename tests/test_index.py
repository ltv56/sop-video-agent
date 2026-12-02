from pathlib import Path

import numpy as np

from sop_video_agent.embed import embed_clip
from sop_video_agent.index import ClipIndex
from sop_video_agent.ingest import Frame


class FakeEmbedder:
    def embed_images(self, images: list[np.ndarray]) -> np.ndarray:
        return np.array([[float(img.mean()), 1.0] for img in images], dtype=np.float32)

    def embed_text(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


def test_embed_clip_is_unit_norm_mean() -> None:
    frames = [
        Frame(0.0, np.zeros((2, 2, 3), np.uint8)),
        Frame(1.0, np.full((2, 2, 3), 2, np.uint8)),
    ]
    vec = embed_clip(FakeEmbedder(), frames)
    assert np.isclose(np.linalg.norm(vec), 1.0)
    assert np.allclose(vec, np.array([1.0, 1.0]) / np.sqrt(2))


def test_search_ranks_by_cosine() -> None:
    index = ClipIndex()
    index.add("a", np.array([1.0, 0.0]))
    index.add("b", np.array([0.0, 1.0]))
    index.add("c", np.array([1.0, 1.0]))
    hits = index.search(np.array([1.0, 0.1]), k=2)
    assert [h.clip_id for h in hits] == ["a", "c"]
    assert hits[0].score > hits[1].score


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "index.npz"
    index = ClipIndex()
    index.add("a", np.array([1.0, 0.0]))
    index.add("b", np.array([0.0, 1.0]))
    index.save(path)
    loaded = ClipIndex.load(path)
    assert [h.clip_id for h in loaded.search(np.array([0.0, 1.0]), k=1)] == ["b"]


def test_search_empty_index() -> None:
    assert ClipIndex().search(np.array([1.0, 0.0]), k=3) == []
