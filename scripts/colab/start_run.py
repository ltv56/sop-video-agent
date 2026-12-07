"""Starts `sva run` in the background on the Colab runtime; poll.py follows it.

Runs inside the Colab kernel. The run keeps going if the local machine disconnects.
"""

import os
import subprocess

MODEL = os.environ.get("SVA_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct-AWQ")
PER_LABEL = os.environ.get("SVA_PER_LABEL", "20")
ARGS = os.environ["SVA_ARGS"]

cmd = (
    "cd /content/repo && sva --root /content/data/behaviours run"
    f" --model {MODEL} --base-url http://localhost:8000/v1 --split train"
    f" --per-label {PER_LABEL} {ARGS}"
    " --cache /content/vlm_cache.sqlite --out /content/runs"
)
log = "/content/run.log"
subprocess.Popen(
    f"{{ {cmd}; }} > {log} 2>&1; echo EXIT $? >> {log}", shell=True, start_new_session=True
)
print("started:", cmd, flush=True)
