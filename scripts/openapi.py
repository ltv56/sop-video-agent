"""Write the API's OpenAPI schema; the dashboard generates its types from it."""

import json
import sys
from pathlib import Path

from sop_video_agent.api import app

Path(sys.argv[1]).write_text(
    json.dumps(app.openapi(), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
)
