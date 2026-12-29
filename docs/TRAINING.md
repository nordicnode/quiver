# Training Quiver's own tool retriever

`scripts/train_retriever.py` fine-tunes a small embedding model so that **every** tool a request
needs scores above the rest (whole-set recall), exports it to ONNX, and evaluates it against the
default model on ToolRet and on Quiver's own blind set. One command does all of it:

```
python scripts/train_retriever.py all
```

It uses CUDA when PyTorch can see a GPU and the CPU otherwise. The steps below are for a
GTX 1660 Super (6 GB, Turing) with 16 GB of RAM, on Windows or Linux.

## 1. Setup

You need Python 3.12 or newer, git, and a recent NVIDIA driver (any 2024 or later Game Ready or
Studio driver supports the CUDA 12.6 build of PyTorch used below). About 3 GB of free disk is
used for the training data, the eval suite and models.

**Windows (PowerShell)**

```powershell
git clone https://github.com/nordicnode/quiver
cd quiver
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[train]"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

**Linux (bash)**

```bash
git clone https://github.com/nordicnode/quiver
cd quiver
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[train]"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True NVIDIA GeForce GTX 1660 SUPER`. If it prints `False`, PyTorch
was installed without CUDA (usually because `pip install -e ".[train]"` ran first and pulled the
CPU build): run `pip uninstall -y torch` and the CUDA install line again.

Optional: `huggingface-cli login` (free account) avoids Hugging Face's anonymous download limits.

## 2. Run

Run every command from the repository root.

**First run: the default sample (24,000 requests, about 10 minutes of training)**

```
python scripts/train_retriever.py all
```

**Full data: every usable request (about 120,000)**

```
python scripts/train_retriever.py all --n 0 --data-dir .cache/train_data_full --model-dir .cache/models/quiver-tool-arctic-s-full
```

Give each data size its own `--data-dir` and `--model-dir`, so one run never overwrites the
other's prepared data or checkpoint.

**Stages one at a time** (same flags as `all`):

```
python scripts/train_retriever.py prepare   # downloads data, leakage filter, BM25 hard negatives
python scripts/train_retriever.py train     # GPU if available; resumes from the last checkpoint
python scripts/train_retriever.py export    # ONNX + quiver_model.json
python scripts/train_retriever.py eval      # ToolRet dev + held-out ToolBench + blind set
```

**Stopping and resuming.** Training saves `<model-dir>/checkpoint.pt` every 200 steps
(`--save-every`). Press Ctrl+C at any time and run the same `train` (or `all`) command again: it
picks up at the last checkpoint with the same batches and the same random state. A checkpoint
only resumes the run it came from; if you change the data, batch size, learning rate or model,
the script stops and asks for `--fresh`.

### Expected time on a GTX 1660 Super

These are estimates worked out from the card's speed (about 5 TFLOPS fp32) and the size of a
batch, not measurements. The script prints its own seconds per step and remaining time every
20 steps, so you will know within the first minute.

| Run | Steps | Training |
|---|---|---|
| arctic-embed-s, default 24k sample, 1 epoch | ~730 | ~6 to 15 min |
| arctic-embed-s, full data (`--n 0`), 1 epoch | ~3,750 | ~30 to 75 min |
| arctic-embed-m (`--base Snowflake/snowflake-arctic-embed-m`), full data | ~3,750 | ~2 to 4 h |

`prepare` takes 2 to 4 minutes (about 1 GB download the first time). `eval` runs on the CPU,
the way Quiver runs in production, and takes roughly 10 to 25 minutes on an i5-9400; most of it
is embedding ToolBench's 13,862 tools once per model. `--toolbench-corpus 3000` cuts that to a
3,000-tool subset (every needed tool plus random distractors) for quicker checks.

### If something goes wrong

| Symptom | Fix |
|---|---|
| `out of GPU memory` | Lower `--bs` (32 to 16) and add `--fresh`, or lower `--chunk` (48 to 24), which saves memory without changing the result |
| GPU memory use well under 3 GB in `nvidia-smi` | Stop, then resume with `--grad-checkpointing off` for about 30% more speed (resuming is fine; this flag does not change the run) |
| Loss prints `nan` with `--fp16` | GTX 16xx cards are known to produce NaNs in half precision; drop `--fp16` (it is off by default) and resume |
| `checkpoint.pt belongs to a different run` | You changed a setting; add `--fresh` or use a new `--model-dir` |
| Downloads fail with 429 | Hugging Face rate limit; `huggingface-cli login`, then run again (finished downloads are kept) |

## 3. Use the trained model

```powershell
$env:QUIVER_DENSE_MODEL = ".cache\models\quiver-tool-arctic-s"   # Windows
```
```bash
export QUIVER_DENSE_MODEL=.cache/models/quiver-tool-arctic-s       # Linux
```

or in `quiver.yaml`: `dense: { backend: fastembed, model: .cache/models/quiver-tool-arctic-s }`.
The folder holds `onnx/model.onnx`, the tokenizer and `quiver_model.json` (pooling and query
instruction); Quiver loads it through fastembed on the CPU like any built-in model. Vector
caches are keyed by the model's hash, so a retrained model never reuses old vectors. Without the
variable, nothing changes: the default stays `snowflake/snowflake-arctic-embed-m`.

## 4. Results

`eval` writes `<model-dir>/results.json` and prints a table. For each ToolRet task it records,
for the trained model and the baseline (`--baseline`, default arctic-embed-m):

* `quiver_complete@5`, `quiver_complete@10`: every needed tool in Quiver's loadout (the hybrid
  planner, what users get), and `dense_complete@k` for the embedding model alone;
* matching `recall@k`;
* `*_ms_p50` / `*_ms_p95`: per-request latency with the request embedded cold.

Dev sets (used while developing Quiver): `restgpt-tmdb`, `restgpt-spotify`, `taskbench-daily`,
`ultratool`, `apigen`. Held out, never tuned on: `toolbench`. Plus Quiver's own `blind` set
(the number to report) and `heldout_dev`, at k=8. ToolRet tasks use 200 sampled requests each
(`--eval-limit`, seed 7), drawn with the same shuffle as `scripts/toolret_eval.py`.

Only ship the trained model if it beats the baseline on the outside sets **and** does not lose on
`blind`.

## What it trains on, and why the numbers are honest

**Data.** [ToolRet-Training](https://huggingface.co/datasets/mangopy/ToolRet-Training-20w)
(208,826 requests, each with its full set of needed tools), pinned to a fixed revision. The
ToolRet authors built it from ToolBench (Apache-2.0) and APIGen/xLAM (CC-BY-4.0); their code
release is Apache-2.0. The dataset card itself states no licence, so check it before
redistributing the trained weights.

**Leakage filter** (`prepare`, reported in `<data-dir>/prepare_report.json`). The whole ToolRet
evaluation suite (all 35 tasks, 7,961 requests) is downloaded at a pinned revision, and a
training request is dropped when:

* any of its tools is a needed tool of any eval request, in any task (matched by normalised name
  and description, so renumbered copies still match): 85,312 rows;
* its text matches an eval request exactly or nearly (word-trigram overlap of 50%, or 80% of an
  eval request's trigrams contained in it): 221 rows;
* it repeats an earlier training request: 2,446 rows.

120,777 requests remain (93,049 ToolBench-style, 27,728 APIGen-style). One overlap cannot be
removed: ToolRet's tool corpus is the union of these same sources, so the remaining training
tools still appear in the ToolBench and APIGen eval corpora as distractors (never as answers).
ToolBench is therefore held out at the level of requests and answers, not of the API catalogue.
The TMDB, Spotify, TaskBench, UltraTool and blind sets share no tools with the training data.

**Objective.** Multi-positive InfoNCE: each needed tool of a request is scored against every
other document in the batch (other requests' tools and BM25 hard negatives) but **not** against
the request's other needed tools, so the whole set rises together. Hard negatives are mined
with Quiver's own BM25 (same tokenizer and field weights) from the same source's tool pool,
skipping exact and same-description copies of the answers. Documents are rendered exactly as
Quiver renders them at search time.

**Defaults.** Base `Snowflake/snowflake-arctic-embed-s` (33M parameters, Apache-2.0), batch 32
requests, 3 hard negatives each, learning rate 3e-5 with 6% warm-up and linear decay,
temperature 0.05, 1 epoch, queries up to 128 tokens and tools up to 160, fp32, gradient
checkpointing on, attention dropout off, seed 13. `--base` also accepts
`snowflake-arctic-embed-xs`, `-m`, `-m-v1.5` and `BAAI/bge-small-en-v1.5` (revisions pinned);
`python scripts/train_retriever.py -h` lists every flag.
