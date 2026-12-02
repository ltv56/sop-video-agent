from pathlib import Path

from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.embed import Embedder, embed_clip
from sop_video_agent.index import ClipIndex
from sop_video_agent.ingest import sample_frames


def build_index(root: Path, labels: list[ClipLabel], embedder: Embedder, fps: float) -> ClipIndex:
    index = ClipIndex()
    for label in labels:
        frames = sample_frames(root / label.path, fps=fps)
        index.add(label.clip_id, embed_clip(embedder, frames))
    return index
