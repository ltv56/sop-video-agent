from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sop_video_agent import api


class FakeEmbedder:
    def embed_images(self, images: list[np.ndarray]) -> np.ndarray:
        return np.array([[float(img.mean()) + 1.0, 1.0] for img in images], dtype=np.float32)

    def embed_text(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    api.state.configure(tmp_path, FakeEmbedder())
    yield TestClient(api.app)


def test_health(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_upload_then_search(client: TestClient, sample_video: Path) -> None:
    with sample_video.open("rb") as f:
        res = client.post("/videos", files={"file": ("sample.mp4", f, "video/mp4")})
    assert res.status_code == 201
    clip_id = res.json()["clip_id"]

    hits = client.get("/search", params={"q": "anything", "k": 3}).json()
    assert [h["clip_id"] for h in hits] == [clip_id]


def test_upload_rejects_non_video(client: TestClient) -> None:
    res = client.post("/videos", files={"file": ("x.mp4", b"not a video", "video/mp4")})
    assert res.status_code == 422


def test_search_empty_index(client: TestClient) -> None:
    assert client.get("/search", params={"q": "x"}).json() == []
