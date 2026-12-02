# sop-video-agent

Python agent that checks factory and warehouse video for safety-SOP violations, plus a reproducible benchmark.

## Commands
- `make install` — editable install with dev deps
- `make check` — ruff, mypy (strict), pytest; must pass before commit
- `make run` — API on :8000

## Rules
- Tests first; CI stays green.
- All model calls go through the cache layer. Tests and CI run in replay mode, no network.
- API keys come from env vars only; `.env` is git-ignored.
- Tune prompts and thresholds on the dev split only.
- Every number in README or reports comes from a saved eval run.
- No face recognition or identification of people.
