from fastapi import FastAPI

app = FastAPI(title="sop-video-agent")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
