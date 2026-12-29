#!/bin/bash
# Repeat the full evaluation on a CUDA GPU (written for a GTX 1660 Super, 6 GB, Turing: fp16 yes, bf16 no).
# Every model runs through sentence-transformers in fp16. Set EVAL_FP32=1 to run fp32 instead
# (all 0.6B models still fit in 6 GB at fp32, ~2.4 GB weights).
#
#   cd "$(dirname "$0")" && ./run_gpu.sh            # all models
#   ./run_gpu.sh qwen3-0.6b opentoolsearch-0.6b              # a subset
#
# Needs: CUDA torch, sentence-transformers>=5, transformers, einops (nomic), pyarrow, numpy, huggingface_hub.
# Runs from inside the Quiver repo (bench/embedders); the ToolRet test data is downloaded into
# .cache/toolret on first run (pinned versions, same files the training script uses).
set -e
cd "$(dirname "$0")"
export EVAL_DEVICE=cuda EVAL_RESULTS=results_cuda EVAL_VEC=vec_cuda
export HF_HOME=${HF_HOME:-$PWD/hf}
ROOT="$(cd ../.. && pwd)"
if [ ! -f "$ROOT/.cache/toolret/q_restgpt-tmdb.parquet" ]; then
  (cd "$ROOT" && python -c "import sys; sys.path.insert(0,'scripts'); from pathlib import Path; from train_retriever import fetch_eval; fetch_eval(Path('.cache/toolret'))")
fi
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.cuda.get_device_name(0))"
MODELS=${@:-arctic-m bge-small nomic-v1.5-Q qwen3-0.6b opentoolsearch-0.6b tool-embed-0.6b tool-embed-0.6b-toolinst}
# toolbench-1k matches the CPU run; full toolbench (~13.9k tools, 200 queries) is cheap on a GPU, so run it too.
TASKS=restgpt-tmdb,restgpt-spotify,taskbench-daily,demo,demo+ex,ultratool,toolbench-1k,toolbench-14k
mkdir -p logs_cuda
for m in $MODELS; do
  python eval.py "$m" "$TASKS" 2>&1 | tee -a "logs_cuda/$m.log"
done
python latency.py $MODELS 2>&1 | tee -a logs_cuda/latency.log   # batch-1 query latency, CUDA-synchronised
python summarize.py | tee results_cuda/tables.md
