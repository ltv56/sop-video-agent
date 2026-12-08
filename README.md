# sop-video-agent

sop-video-agent is a Python agent that watches factory and warehouse video, calls tools to find safety-SOP violations, and reports when and why they happen. It ships with a reproducible benchmark that measures accuracy, latency and cost.

> **Status:** early development. Text-to-clip search, the fixed rule-check pipeline (with an optional second look and floor zones) and a tool-calling agent work, benchmarked on the dev split with rules R1–R4. The test split is held back for one final run.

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
docker compose up --build   # the same API in a container (CPU-only torch, ~1.9 GB image)
```

## Dashboard

`docker compose up --build` also serves the dashboard at http://localhost:8000: pick two published runs (A and B), see B − A per metric with 95% CIs, the clips where they disagree, and one clip's frames, answers and (for runs with zones) the detected feet. It reads `results/`; frames and thumbnails need the dataset in `data/behaviours` and are left out of the image, so there it shows a note. For development: `make run` and, in `dashboard/`, `npm ci && npm run dev` (http://localhost:5173). `make web-check` runs lint, typecheck, tests and the build; `make api-types` regenerates the TypeScript types from the API.

## Checking rules

Rules live in [config/rules.yaml](config/rules.yaml). `sva run` sends sampled frames and one question per rule to any OpenAI-compatible vision model, for example one served by vLLM. Without a local GPU, [notebooks/colab_run.ipynb](notebooks/colab_run.ipynb) runs the same commands on a free Colab T4. From a terminal (Linux, macOS or WSL, with the Colab CLI logged in), `scripts/colab-run.sh --recheck r1 ...` does it without the browser: it starts a T4 runtime, uploads `data/vlm_cache.sqlite` so cached answers are not asked again, runs `sva run` in the background with the given arguments, then downloads the run file and the cache (as `data/vlm_cache_remote.sqlite`, to merge with `sva cache-merge`). It leaves the runtime running for the next run; stop it with `colab stop -s sva`.

```bash
sva fetch --split train --per-label 20       # dev subset: at most 20 clips per class
sva run --model Qwen/Qwen2.5-VL-7B-Instruct-AWQ --base-url http://localhost:8000/v1 \
    --split train --per-label 20 --max-side 1024 --workers 4
sva overlaps                                 # eval/overlaps.jsonl; needs sva fetch --split all
sva labels                                   # eval/labels.jsonl; needs the overlaps
sva report runs/<run_id>.json --labels eval/labels.jsonl          # writes runs/<run_id>.md
sva compare runs/<a>.json runs/<b>.json --labels eval/labels.jsonl  # paired bootstrap, B − A
sva verify runs/<run_id>.json --cache data/vlm_cache.sqlite   # replay, check every answer
sva verify runs/<run_id>.json --cassette <run_id>.jsonl  # also save the run's own answers
sva cache-merge colab_a.sqlite colab_b.sqlite --into data/vlm_cache.sqlite
make eval                                    # re-renders results/ and the table below
```

A run's id is a hash of its settings, rule set and clip set. The run file stores every model answer, how many answers came from the model and how many from the cache, the git version and timing, so reports can be rebuilt without the model or the videos. Every call goes through a SQLite cache keyed by model, parameters, prompt and frames; `--mode replay` reruns from that cache and stops on the first miss instead of calling the model, and `sva verify` replays a saved run on its own clips and lists every answer that differs.

One cache key holds one answer, so a shared cache cannot always replay two runs that recorded the same request at different times. `sva verify --cassette` fixes that per run, the way VCR.py keeps one cassette per test: after every answer matches, it writes just the answers the run read to a JSON Lines file, sorted by key, so saving it again gives the same bytes. `--cache` takes that `.jsonl` file as well, and the run then replays from it alone. Every published run ships its cassette in [results/cassettes](results/cassettes), and `make eval` refuses a run without one, so anyone with the dataset can check a number in the table below without a GPU: `sva verify results/<run_id>.json --cache results/cassettes/<run_id>.jsonl`.

### Second look and agent

The first look flags most clean clips, so two ways of checking a flag again are being compared:

- `--recheck r1` ([recheck.py](src/sop_video_agent/recheck.py)): every rule the first look flags gets one fixed yes/no question about frames at full resolution, cropped to the object the rule is about (the model first locates it). The flag stays when the answer confirms it or is unclear.
- `--agent a3` ([agent.py](src/sop_video_agent/agent.py), no framework): the same model plans in text with two tools, `check_rule` (the pipeline's question for one rule) and `look` (a closer look with its own question, time span and crop target). It is reminded once if it stops before looking at its flags, then answers with a JSON verdict per rule. Each clip has a step limit and a limit on looks.

Both keep every step in the run file; `sva trace` prints them. Agent `a2` reported its verdicts through a `report_violation` tool; on Colab it wrote "reported a violation" as text instead of calling the tool, which is why `a3` asks for the verdict directly.

```bash
sva run ... --recheck r1                     # pipeline, then a second look at each flag
sva run ... --agent a3 --max-steps 16        # agent instead of the fixed pipeline
sva run ... --clip 2_tr1 --clip 6_tr10       # only these clips
sva trace runs/<run_id>.json 2_tr1           # what the agent did on one clip
sva chat-template --model Qwen/Qwen2.5-VL-7B-Instruct-AWQ --out tools.jinja
vllm serve Qwen/Qwen2.5-VL-7B-Instruct-AWQ --chat-template tools.jinja \
    --enable-auto-tool-choice --tool-call-parser hermes
```

Qwen2.5-VL's own chat template has no tool calling. `sva chat-template` adds the Hermes tool format of the Qwen2.5 text models for requests that carry tools; requests without tools render exactly as before, so pipeline runs are not affected.

### Floor zones

R1 is about where someone's feet are: in the grey aisle, or on the green walkway next to it. The VLM is poor at that, and it misses people far down the aisle, who are only a few dozen pixels tall. The dataset comes from three fixed cameras, so [config/cameras.yaml](config/cameras.yaml) draws the aisle once per camera, as a polygon on dev clips, the way zones are set up when a camera is installed. With `--zones z1` ([zones.py](src/sop_video_agent/zones.py)):

- a clip is matched to a camera by comparing its first frame with a small reference snapshot of each camera; a clip from an unknown camera falls back to the VLM,
- a person detector (torchvision Faster R-CNN trained on COCO, on CPU) searches the zone's area of every sampled frame at full resolution,
- the rule is flagged when the bottom middle of a person's box (their feet) is inside the polygon.

The VLM is not asked about a rule that has a zone, and the second look skips it. Detections go through the same cache as model answers, so runs replay without the detector's weights.

```bash
pip install -e ".[detect]"
sva run ... --zones z1 --recheck r1          # R1 by zone, the other rules by VLM + second look
```

## Results

Runs on the dev split (the dataset's train split). The test split is held back until the configuration is final. Tables below are generated by `make eval` from the run files in [results/](results/); do not edit them by hand. Run ac4903320342 was rebuilt from the cache of an earlier live run whose file recorded the wrong image size; `sva verify` checks the others against their caches. vLLM does not always give the identical answer to a repeated request, so each run is verified against the cache it was recorded with.

The second look (`recheck r1`) removes about a third of the false alarms and keeps every true R2 flag, but it also drops many true R3 flags: its R3 recall falls sharply, which the F1 column hides (see its comparison report). `recheck r2` changes only the R3 question (is a door swung open so the dark inside shows?) and does not win R3 back: R3 F1 is worse than the pipeline's.

`recheck r3` keeps the second look for R1, R2 and R4 and leaves R3 to the first look. R3 recall stays at 1.00 and false alarms still fall against the pipeline, but less than with `r1`, because the R3 false alarms that `r1` removed come back. So `r1` and `r3` trade missed open cabinets against false alarms; neither is better on both. Every recheck also misses some walking violations the first look caught (R1 recall 1.00 → 0.76). `r3` needed no new model answers: it was built from the cache, so its latency is the sum of the recorded answer times.

The agent (`a3`) has the lowest false-alarm rate, but it gets there by dropping true flags as well: against `recheck r1` it is worse on R1 and R2 and not clearly better on false alarms. With a 7B planner, the fixed second look works better than letting the model decide where to look.

Floor zones (`zones z1`, R1 only, on top of `recheck r1`) catch more walking violations than the second look (R1 recall 0.76 → 0.92, 23 of 25 videos; the CI just touches 0), but false alarms do not fall. The flagged clean clips show why. The detector finds people in the aisle in most clips filed under the other classes, and the ones checked by eye really do show someone walking down the grey aisle: in 6_tr2, filed as a closed cabinet, a man walks down the middle of it. By the rule these are violations. By the labels, which only name the class a clip was filed under, they count as false alarms. So the labels cannot score R1 fairly until every clip has an R1 label. This run's latency mixes the T4's recorded answer times with the detector's time on a laptop CPU.

<!-- results:begin -->
Model: `Qwen/Qwen2.5-VL-7B-Instruct-AWQ`. Each cell has a 95% bootstrap CI over recordings: clips cut from the same footage are drawn together. False alarms is the share of clean videos with at least one flag.

Labels: per video from [eval/labels.jsonl](eval/labels.jsonl) `30bddc9a2283`: 691 clips are 658 distinct videos. 32 videos were filed more than once; each is scored once with the labels of all copies joined. 3 have one rule labelled both safe and unsafe; that rule is not scored for them. Test clips that share footage with train, as copies or as cuts of the same recording, are left out of test scores.

| Run | Method | Prompt | Image | Videos | R1 F1 | R2 F1 | R3 F1 | R4 F1 | False alarms | Latency p50 | Tokens / video-hour |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [17b0004b34d4](results/17b0004b34d4.md) | pipeline | `v1` | 640 px | 158 dev videos | 0.28 [0.19, 0.38] | 0.23 [0.10, 0.36] | 0.35 [0.22, 0.48] | 0.58 [0.39, 0.74] | 0.94 [0.90, 0.98] | 11.2 s | 4.0 M |
| [ac4903320342](results/ac4903320342.md) | pipeline | `v1` | 1024 px | 158 dev videos | 0.35 [0.25, 0.46] | 0.19 [0.04, 0.34] | 0.49 [0.36, 0.62] | 0.60 [0.44, 0.75] | 0.92 [0.88, 0.98] | 30.4 s | 9.9 M |
| [aa5fa8451224](results/aa5fa8451224.md) | pipeline | `v3` | 1024 px | 158 dev videos | 0.31 [0.22, 0.41] | 0.22 [0.11, 0.32] | 0.23 [0.15, 0.31] | 0.68 [0.53, 0.81] | 1.00 [1.00, 1.00] | 84.8 s (4 parallel) | 10.1 M |
| [eaa24f550cb5](results/eaa24f550cb5.md) | pipeline + recheck `r1` | `v1` | 1024 px | 158 dev videos | 0.39 [0.26, 0.51] | 0.26 [0.06, 0.43] | 0.40 [0.15, 0.61] | 0.62 [0.42, 0.77] | 0.66 [0.57, 0.76] | 81.9 s (4 parallel) | 12.6 M |
| [4d17022309d3](results/4d17022309d3.md) | pipeline + recheck `r2` | `v1` | 1024 px | 158 dev videos | 0.40 [0.27, 0.52] | 0.26 [0.06, 0.42] | 0.22 [0.06, 0.37] | 0.62 [0.42, 0.77] | 0.66 [0.57, 0.76] | 78.6 s (4 parallel) | 12.6 M |
| [eed366b45e7d](results/eed366b45e7d.md) | agent `a3` | `v1` | 1024 px | 158 dev videos | 0.19 [0.08, 0.33] | 0.11 [0.00, 0.26] | 0.42 [0.26, 0.56] | 0.58 [0.42, 0.71] | 0.56 [0.46, 0.65] | 63.2 s (4 parallel) | 14.3 M |
| [97cb86abb1c7](results/97cb86abb1c7.md) | pipeline + recheck `r3` | `v1` | 1024 px | 158 dev videos | 0.39 [0.26, 0.51] | 0.26 [0.06, 0.43] | 0.49 [0.36, 0.62] | 0.62 [0.42, 0.77] | 0.81 [0.73, 0.89] | 70.9 s (4 parallel) | 12.2 M |
| [5885b7789291](results/5885b7789291.md) | pipeline + zones `z1` + recheck `r1` | `v1` | 1024 px | 158 dev videos | 0.40 [0.29, 0.52] | 0.26 [0.06, 0.43] | 0.40 [0.15, 0.61] | 0.62 [0.42, 0.77] | 0.70 [0.61, 0.80] | 52.0 s (4 parallel) | 9.4 M |

Paired comparisons. A change counts as better or worse only when the 95% CI of the difference excludes 0.

- [17b0004b34d4 → ac4903320342](results/compare-17b0004b34d4-ac4903320342.md), changed max_side 640 → 1024. Better: R1 F1 (+0.07 [+0.03, +0.12]), R3 F1 (+0.14 [+0.05, +0.25]). Worse: none. No clear difference: R2 F1, R4 F1, false-alarm rate.
- [ac4903320342 → aa5fa8451224](results/compare-ac4903320342-aa5fa8451224.md), changed prompt_version v1 → v3; workers 1 → 4. Better: none. Worse: R1 F1 (-0.04 [-0.06, -0.02]), R3 F1 (-0.26 [-0.34, -0.19]), false-alarm rate (+0.08 [+0.02, +0.12]). No clear difference: R2 F1, R4 F1.
- [ac4903320342 → eaa24f550cb5](results/compare-ac4903320342-eaa24f550cb5.md), changed recheck none → r1; workers 1 → 4. Better: R2 F1 (+0.07 [+0.01, +0.12]), false-alarm rate (-0.27 [-0.35, -0.18]). Worse: none. No clear difference: R1 F1, R3 F1, R4 F1.
- [ac4903320342 → 4d17022309d3](results/compare-ac4903320342-4d17022309d3.md), changed recheck none → r2; workers 1 → 4. Better: R2 F1 (+0.06 [+0.01, +0.12]), false-alarm rate (-0.27 [-0.35, -0.18]). Worse: R3 F1 (-0.27 [-0.49, -0.08]). No clear difference: R1 F1, R4 F1.
- [eaa24f550cb5 → 4d17022309d3](results/compare-eaa24f550cb5-4d17022309d3.md), changed recheck r1 → r2. Better: none. Worse: none. No clear difference: R1 F1, R2 F1, R3 F1, R4 F1, false-alarm rate.
- [ac4903320342 → eed366b45e7d](results/compare-ac4903320342-eed366b45e7d.md), changed agent none → a3; max_steps 0 → 16; workers 1 → 4. Better: false-alarm rate (-0.37 [-0.46, -0.27]). Worse: R1 F1 (-0.16 [-0.28, -0.03]). No clear difference: R2 F1, R3 F1, R4 F1.
- [eaa24f550cb5 → eed366b45e7d](results/compare-eaa24f550cb5-eed366b45e7d.md), changed agent none → a3; max_steps 0 → 16; recheck r1 → none. Better: none. Worse: R1 F1 (-0.20 [-0.34, -0.07]), R2 F1 (-0.15 [-0.28, -0.03]). No clear difference: R3 F1, R4 F1, false-alarm rate.
- [ac4903320342 → 97cb86abb1c7](results/compare-ac4903320342-97cb86abb1c7.md), changed recheck none → r3; workers 1 → 4. Better: R2 F1 (+0.07 [+0.01, +0.12]), false-alarm rate (-0.11 [-0.17, -0.05]). Worse: none. No clear difference: R1 F1, R3 F1, R4 F1.
- [eaa24f550cb5 → 97cb86abb1c7](results/compare-eaa24f550cb5-97cb86abb1c7.md), changed recheck r1 → r3. Better: none. Worse: false-alarm rate (+0.15 [+0.07, +0.22]). No clear difference: R1 F1, R2 F1, R3 F1, R4 F1.
- [ac4903320342 → 5885b7789291](results/compare-ac4903320342-5885b7789291.md), changed recheck none → r1; workers 1 → 4; zones none → z1. Better: R2 F1 (+0.07 [+0.01, +0.12]), false-alarm rate (-0.23 [-0.33, -0.12]). Worse: none. No clear difference: R1 F1, R3 F1, R4 F1.
- [eaa24f550cb5 → 5885b7789291](results/compare-eaa24f550cb5-5885b7789291.md), changed zones none → z1. Better: none. Worse: none. No clear difference: R1 F1, R2 F1, R3 F1, R4 F1, false-alarm rate.
<!-- results:end -->

### Known limitations

- Only the dev split has been run. Settings are being chosen on it, so its numbers are optimistic.
- A video is labelled only for the classes it was filed under. A video filed only under the walkway rule can also show an open cabinet; flagging it still counts as a false alarm.
- Some videos appear in the dataset more than once under different clip ids, usually one video filed under two violation classes. `sva labels` finds them by file hash and builds the per-video label table the results use; a rule no copy is labelled for still counts as no violation.
- Latency comes from one free Colab T4 running vLLM. When clips run in parallel, latency per clip includes time spent waiting for the GPU.
- Floor zones are drawn by hand for each camera, and a camera is recognised by its first frame. A camera that moves, or a new one, needs its zone drawn again; until then its clips fall back to the VLM. The detector's time per frame is on a laptop CPU, which is far slower than a GPU.

## Data

- [Safe and Unsafe Behaviours](https://data.mendeley.com/datasets/xjmtb22pff/1), CC BY 4.0: 691 labelled clips from factory cameras, eight classes mapped to rules R1–R4. `sva fetch` downloads it from the [Hugging Face copy](https://huggingface.co/datasets/yangyayaa/Safe_and_Unsafe_Behaviours) and keeps its train/test split.
- [NVIDIA PhysicalAI SDG-Warehouse](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes): planned for the forklift and fire rules.

Many clips are cut, with overlap, from the same recordings. `sva overlaps` compares grey 64×36 frames at 2 fps of every pair of clips at every time offset. A pair counts as shared footage when it matches closely at one offset and clearly worse a second away; two still views of the same fixed camera never do that. The thresholds were checked by eye on pairs near the cut. [eval/overlaps.jsonl](eval/overlaps.jsonl) lists 260 such pairs, 34 of them exact copies, in 87 recordings:

- 52 of the 125 test clips share footage with a train clip: 43 more than the exact copies found by file hash. 20 share footage with the dev sample used to tune prompts. Counting chains through other test clips of the same recording, `sva labels` moves 56 test clips to train, so test scores use the other 69 (68 videos).
- The label table ([eval/labels.jsonl](eval/labels.jsonl)) gives each video its recording, and the bootstrap resamples whole recordings: clips from one recording tend to be right or wrong together, so resampling them one by one makes the intervals too narrow. Most intervals got a little wider (R2 F1 of the 1024 px pipeline: [0.07, 0.31] → [0.04, 0.34]); no comparison changed its verdict.
- In 169 of the 226 pairs that are not copies, the two clips are filed under different classes. One stretch of footage often shows more than the single class each clip is labelled with, which is also why R1 cannot be scored fairly (see Results).

Videos are not stored in this repository. [DATA_LICENSES.md](DATA_LICENSES.md) gives the credits, the files derived from the dataset that are published here, and the licenses of the model weights.

## Disclaimer

sop-video-agent is a research project. It is not a safety system and does not replace human supervision.

## License

[MIT](LICENSE)
