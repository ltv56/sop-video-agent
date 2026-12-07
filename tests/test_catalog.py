from pathlib import Path

import numpy as np

from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.catalog import build_index


class MeanEmbedder:
    def embed_images(self, images: list[np.ndarray]) -> np.ndarray:
        return np.array([[float(img.mean()) + 1.0, 1.0] for img in images], dtype=np.float32)

    def embed_text(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


def test_build_index_covers_every_clip(sample_video: Path) -> None:
    root = sample_video.parent
    labels = [
        ClipLabel("sample", sample_video.name, "test", "Safe Walkway", "R1", False),
        ClipLabel("other", sample_video.name, "test", "Safe Walkway", "R1", False),
    ]
    index = build_index(root, labels, MeanEmbedder(), fps=1.0)
    hits = index.search(np.array([1.0, 0.0]), k=5)
    assert {h.clip_id for h in hits} == {"sample", "other"}
