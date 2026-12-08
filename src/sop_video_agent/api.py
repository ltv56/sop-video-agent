import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from sop_video_agent.board import board, router
from sop_video_agent.embed import Embedder, OpenClipEmbedder, embed_clip
from sop_video_agent.index import ClipIndex
from sop_video_agent.ingest import sample_frames


class State:
    def __init__(self) -> None:
        self.root = Path("data/uploads")
        self.index = ClipIndex()
        self._embedder: Embedder | None = None

    def configure(self, root: Path, embedder: Embedder) -> None:
        self.root = root
        self.index = ClipIndex()
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = OpenClipEmbedder()
        return self._embedder


state = State()
app = FastAPI(title="sop-video-agent")
app.include_router(router)
__all__ = ["app", "board", "serve_dashboard", "state"]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/videos", status_code=201)
async def upload_video(file: UploadFile) -> dict[str, str]:
    clip_id = uuid.uuid4().hex[:12]
    state.root.mkdir(parents=True, exist_ok=True)
    path = state.root / f"{clip_id}.mp4"
    path.write_bytes(await file.read())
    try:
        frames = sample_frames(path, fps=1.0)
        if not frames:
            raise ValueError("no frames")
        state.index.add(clip_id, embed_clip(state.embedder, frames))
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(422, "could not decode video") from exc
    return {"clip_id": clip_id}


@app.get("/search")
def search(q: str, k: int = 5) -> list[dict[str, float | str]]:
    hits = state.index.search(state.embedder.embed_text(q), k)
    return [{"clip_id": h.clip_id, "score": h.score} for h in hits]


def serve_dashboard(app: FastAPI, dist: Path) -> None:
    """Serve the built dashboard at /. Added last, so the API routes keep their paths."""
    if (dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")


serve_dashboard(app, Path("dashboard/dist"))
