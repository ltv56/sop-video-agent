# Manual checks

Checks that CI does not run, with the commands to repeat them.

## API in Docker

Builds the image (downloads `python:3.12-slim` and the CPU-only torch wheels, ~250 MB) and checks the API without downloading model weights.

```bash
docker compose up --build -d
curl -s http://127.0.0.1:8000/health                       # {"status":"ok"}
printf 'hello' > /tmp/not_video.mp4
curl -s -w ' HTTP %{http_code}\n' -F "file=@/tmp/not_video.mp4" http://127.0.0.1:8000/videos
                                                           # {"detail":"could not decode video"} HTTP 422
curl -s -o /dev/null -w 'HTTP %{http_code}\n' http://127.0.0.1:8000/search   # HTTP 422 (q missing)
docker compose down
```

Check that the build log names no `nvidia-*` or `cu12` packages: torch and torchvision must both come from the CPU index.

Not covered: uploading a real clip and `GET /search?q=...` load the CLIP model, which downloads its weights from Hugging Face on first use.

Last run: 2026-12-08, image 1.85 GB, all three answers as above.

## Dashboard in Docker

`docker compose up --build -d` also builds the dashboard (a `node:24-slim` stage) and serves it from the API.

```bash
curl -s -o /dev/null -w 'HTTP %{http_code}
' http://127.0.0.1:8000/          # HTTP 200, the page
curl -s http://127.0.0.1:8000/api/runs | python -c "import json,sys; print(len(json.load(sys.stdin)))"   # 8
curl -s "http://127.0.0.1:8000/api/verdicts?a=ac4903320342&b=eaa24f550cb5" | python -c "import json,sys; print(len(json.load(sys.stdin)))"   # 115
docker compose down
```

Then open http://127.0.0.1:8000/?a=ac4903320342&b=eaa24f550cb5 : the forest chart and 115 changed verdicts load. The image has no `data/`, so thumbnails are empty and a clip says frames need the local dataset. With the dataset, run the API locally (`make run`) to see frames and the 2D zone tab (clip 0_tr55).

Last run: 2026-12-09, runs 8, verdicts 115, mean F1 of eaa24f550cb5 0.4179 as in the README.

## Replay a published run

Needs the dataset (`sva fetch --split all`), not a GPU:

```bash
sva verify results/<run_id>.json --cache results/cassettes/<run_id>.jsonl
# reproduced all 636 answers of run <run_id> from results/cassettes/<run_id>.jsonl
```
