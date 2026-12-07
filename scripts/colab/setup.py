"""Prepares a Colab runtime for sva: code, dev clips and a vLLM server on :8000.

Runs inside the Colab kernel (`colab exec -f`). Safe to rerun: a running server is kept.
"""

import os
import subprocess
import time
import urllib.request

MODEL = os.environ.get("SVA_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct-AWQ")
BRANCH = os.environ.get("SVA_BRANCH", "dev")
PER_LABEL = os.environ.get("SVA_PER_LABEL", "20")
REPO = "/content/repo"
URL = "https://github.com/ltv56/sop-video-agent.git"


def sh(cmd: str) -> None:
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def server_up() -> bool:
    try:
        urllib.request.urlopen("http://localhost:8000/v1/models", timeout=2)
    except OSError:
        return False
    return True


if os.path.isdir(REPO):
    sh(f"git -C {REPO} fetch -q origin {BRANCH} && git -C {REPO} reset -q --hard origin/{BRANCH}")
else:
    sh(f"git clone -q -b {BRANCH} {URL} {REPO}")
sh(f"pip install -q -e '{REPO}[data]'")
sh(f"sva --root /content/data/behaviours fetch --split train --per-label {PER_LABEL}")

if not server_up():
    sh("pip install -q vllm")
    # Qwen2.5-VL's own template has no tool calling; this adds it for agent requests only.
    sh(f"sva chat-template --model {MODEL} --out /content/tools_template.jinja")
    subprocess.Popen(
        [
            "vllm",
            "serve",
            MODEL,
            "--port",
            "8000",
            "--max-model-len",
            "12288",
            "--limit-mm-per-prompt",
            '{"image": 8}',
            "--dtype",
            "half",
            "--gpu-memory-utilization",
            "0.9",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
            "--chat-template",
            "/content/tools_template.jinja",
        ],
        stdout=open("/content/vllm.log", "w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    for _ in range(180):
        if server_up():
            break
        time.sleep(5)
    else:
        raise RuntimeError(open("/content/vllm.log").read()[-3000:])

rev = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True)
print("ready at", rev.stdout.decode().strip(), flush=True)
