from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import av
import numpy as np
import numpy.typing as npt

T = TypeVar("T")


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    duration_s: float


@dataclass(frozen=True)
class Frame:
    t: float
    image: npt.NDArray[np.uint8]


def probe(path: Path) -> VideoInfo:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or 0)
        duration = float(container.duration or 0) / av.time_base
        return VideoInfo(stream.codec_context.width, stream.codec_context.height, fps, duration)


def pick_evenly(items: list[T], n: int) -> list[T]:
    if len(items) <= n:
        return items
    return [items[i * len(items) // n] for i in range(n)]


def sample_frames(
    path: Path, fps: float, start_s: float = 0.0, end_s: float | None = None
) -> list[Frame]:
    step = 1.0 / fps
    frames: list[Frame] = []
    next_t = start_s
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            t = float(frame.pts * stream.time_base) if frame.pts is not None else 0.0
            if end_s is not None and t >= end_s:
                break
            if t + 1e-6 >= next_t:
                image = np.asarray(frame.to_ndarray(format="rgb24"), dtype=np.uint8)
                frames.append(Frame(round(next_t, 3), image))
                next_t += step
    return frames
