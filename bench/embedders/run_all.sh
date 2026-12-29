#!/bin/bash
# Sequential queue (2 CPUs: models must not run concurrently or latency numbers are meaningless).
cd "$(dirname "$0")"
export FASTEMBED_CACHE_PATH="$(cd ../.. && pwd)/.cache/fe" HF_HOME="$(cd ../.. && pwd)/.cache/hf"
ALL=${ALL:-restgpt-tmdb,restgpt-spotify,taskbench-daily,demo,demo+ex,ultratool,toolbench-1k}
for m in "$@"; do python eval.py $m $ALL >> logs/$m.log 2>&1; echo "EXIT $?" >> logs/$m.log; done
