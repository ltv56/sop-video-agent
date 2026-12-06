#!/usr/bin/env bash
# Runs `sva run` on a Colab GPU with the Colab CLI (Linux, macOS or WSL), then brings the
# run file and the cache back. Arguments go to `sva run`, for example:
#   scripts/colab-run.sh --prompt v1 --max-side 1024 --workers 4 --recheck r2
# The local cache is uploaded first, so answers it already has are not asked again.
# The cache comes back as data/vlm_cache_remote.sqlite; merge it with `sva cache-merge`.
set -euo pipefail

session=${COLAB_SESSION:-sva}
cd "$(dirname "$0")/.."

if ! colab sessions | grep -q "^\[$session\]"; then
    colab new -s "$session" --gpu "${COLAB_GPU:-T4}"
fi
colab exec -s "$session" --timeout 0 -f scripts/colab/setup.py
colab upload -s "$session" data/vlm_cache.sqlite /content/vlm_cache.sqlite
colab exec -s "$session" --env "SVA_ARGS=$*" -f scripts/colab/start_run.py

last=""
while [[ $last != EXIT* ]]; do
    sleep 60
    # A failed poll (network, log not written yet) just means: ask again later.
    log=$(colab exec -s "$session" -f scripts/colab/poll.py 2>/dev/null) || continue
    last=$(echo "$log" | tail -n 1)
    echo "$last"
done

colab download -s "$session" /content/vlm_cache.sqlite data/vlm_cache_remote.sqlite
if [[ $last != "EXIT 0" ]]; then
    echo "sva run failed; see /content/run.log on the runtime" >&2
    exit 1
fi
saved=$(echo "$log" | grep -o '/content/runs/[0-9a-f]*\.json' | tail -n 1)
colab download -s "$session" "$saved" "runs/$(basename "$saved")"
echo "run: runs/$(basename "$saved")"
