from pathlib import Path

import av
import numpy as np
import pytest


def write_video(path: Path, width: int, height: int) -> Path:
    """5 s at 10 fps; frame i is a flat grey of level i * 5."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for i in range(50):
            img = np.full((height, width, 3), i * 5, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return path


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    return write_video(tmp_path / "sample.mp4", 64, 48)


@pytest.fixture
def wide_video(tmp_path: Path) -> Path:
    return write_video(tmp_path / "wide.mp4", 320, 180)
