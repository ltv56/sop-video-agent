"""Write the OpenAPI schema of the /api routes; the dashboard builds its types from it."""

import json
import sys
from pathlib import Path

from fastapi import FastAPI

from sop_video_agent.board import router

# only /api: the dashboard uses nothing else, and other schemas shift between fastapi versions
app = FastAPI(title="sop-video-agent dashboard API")
app.include_router(router)
Path(sys.argv[1]).write_text(
    json.dumps(app.openapi(), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
)
