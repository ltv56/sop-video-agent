# sop-video-agent

sop-video-agent is a Python agent that watches factory and warehouse video, calls tools to find safety-SOP violations, and reports when and why they happen. It ships with a reproducible benchmark that measures accuracy, latency and cost.

> **Status:** early development. Video ingest and text-to-clip search work; rule checking and the agent are not implemented yet.

## Scope

- Offline analysis of 10–15 second clips against 7 safety rules (walkway, unauthorized equipment access, open electrical cabinet, forklift overload, person–forklift proximity, fire/smoke, forklift–rack collision).
- A VLM-backed agent with tool calling, compared against a fixed pipeline baseline.
- An evaluation harness: per-rule precision/recall/F1, false-alarm rate, timing error, p50/p95 latency, cost per video-hour, with bootstrap confidence intervals.
- A FastAPI service and a React/TypeScript dashboard for comparing runs.

Out of scope: live RTSP streams, identifying people, production deployment.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data,embed]"

sva fetch --split test      # downloads ~2 GB into data/behaviours
sva index                   # embeds clips at 1 fps
sva search "forklift carrying too many blocks"
sva eval-search             # Recall@5 on eval/queries.json
make run                    # API: POST /videos, GET /search, GET /health
```

## Data

sop-video-agent uses the public [NVIDIA PhysicalAI SDG-Warehouse](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes) and [Safe and Unsafe Behaviours](https://data.mendeley.com/datasets/xjmtb22pff/1) datasets. Videos are not stored in this repository; download scripts will be provided.

## Disclaimer

sop-video-agent is a research project. It is not a safety system and does not replace human supervision.

## License

[MIT](LICENSE)
