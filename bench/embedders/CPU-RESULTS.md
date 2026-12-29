# Dense embedding models for Quiver tool retrieval: CPU evaluation (partial, stopped by owner)

Status: **stopped at the owner's request (2026-12-29 12:17 PT) before the tool-tuned models were measured.** All CPU work is killed. Four models finished every quality set. The two tool-tuned models (`ai3inc/opentoolsearch-embed-0.6b`, `Lux1997/Tool-Embed-0.6B`) and the clean latency pass are left for the GPU script (`run_gpu.sh`).

Setup: dense-only cosine ranking with no BM25, planner or reranker. Tool text is Quiver's `doc_text()`. ToolRet uses the loader in `scripts/toolret_eval.py` with seed 7, and each task's corpus is its own tool set. Quiver was not modified.
Machine: 2 vCPU ARM Neoverse-V2 with 8 GB RAM, **shared with other agents' evals** (load avg about 4.5 for most of the run). Every timing here is pessimistic and noisy.

## Results

### ToolRet, dense only, complete@5 / complete@10 (%)

| model | restgpt-tmdb | restgpt-spotify | taskbench-daily | ultratool | toolbench-1k | macro avg |
|---|---|---|---|---|---|---|
| arctic-m | 13.0 / 20.4 | 32.5 / 45.0 | 55.0 / 77.5 | 17.3 / 36.0 | 45.0 / 54.0 | 32.6 / 46.6 |
| bge-small | 18.5 / 35.2 | 35.0 / 47.5 | 57.5 / 75.0 | 18.7 / 38.0 | 44.5 / 52.5 | 34.8 / 49.6 |
| nomic-v1.5-Q | 13.0 / 20.4 | 30.0 / 47.5 | 50.0 / 65.0 | 18.0 / 35.3 | 42.0 / 49.5 | 30.6 / 43.5 |
| qwen3-0.6b-Q | 25.9 / 48.1 | 25.0 / 40.0 | 65.0 / 85.0 | 34.7 / 51.3 | 61.0 / 76.0 | 42.3 / 60.1 |

### Quiver demo sets (BLIND+BLIND2+HELDOUT, 75 requests, 66 tools), complete@5 / complete@8 (%)

| model | tool text only | tool text + example requests |
|---|---|---|
| arctic-m | 56.0 / 68.0 | 73.3 / 85.3 |
| bge-small | 58.7 / 70.7 | 74.7 / 86.7 |
| nomic-v1.5-Q | 42.7 / 61.3 | 65.3 / 74.7 |
| qwen3-0.6b-Q | 69.3 / 82.7 | 78.7 / 90.7 |

### By number of tools the request needs, complete@10 on ToolRet (all 5 tasks pooled) and complete@8 on demo (text+examples)

| model | ToolRet 1 | ToolRet 2 | ToolRet 3+ | demo 1 | demo 2 | demo 3+ |
|---|---|---|---|---|---|---|
| arctic-m | 59.3 | 48.8 | 25.9 | 89.7 | 83.3 | 80.0 |
| bge-small | 69.9 | 48.5 | 25.9 | 96.6 | 80.6 | 80.0 |
| nomic-v1.5-Q | 64.6 | 44.4 | 22.3 | 96.6 | 69.4 | 30.0 |
| qwen3-0.6b-Q | 77.9 | 67.6 | 38.1 | 96.6 | 86.1 | 90.0 |


Request counts: ToolRet pooled 1 tool = 113, 2 = 324, 3+ = 197. Demo 1 = 29, 2 = 36, 3+ = 10. The demo 3+ bucket is only 10 requests.

### Cost (CPU, 2 shared vCPUs)

| model | weights on disk | index time per 1k tools | single-query latency (batch 1) |
|---|---|---|---|
| arctic-m (current default, fastembed fp32) | 417 MB | 67 s (toolbench-1k, light load); 150 s (toolbench-3k, load ~4.5) | p50 213 ms / p95 336 ms at load ~4.5; spot check 365 / 432 ms |
| bge-small-en-v1.5 (fastembed int8) | 65 MB | 14 s (light load) | not measured |
| nomic-embed-text-v1.5-Q (fastembed int8) | 132 MB | 26 s (light load) | not measured |
| Qwen3-Embedding-0.6B-Q (fastembed/ONNX int8 weights) | 1.1 GB | 288 s (load ~4.5); ultratool 389 s for 1,171 tools | not measured batch-1; batched queries ran about 0.7 s each under load |
| opentoolsearch-embed-0.6b (torch bf16) | 1.2 GB | about 0.9 s per tool (40 docs in 36 s) | about 3.7 s per query (10 queries, load ~2) |
| Tool-Embed-0.6B | 1.5 GB | not run | not run |

## Coverage: what finished and what did not

- **Finished, all sets:** arctic-m, bge-small, nomic-v1.5-Q and qwen3-0.6b-Q on tmdb, spotify, taskbench-daily, ultratool (300 queries), toolbench-1k, demo and demo+ex. arctic-m, bge-small and nomic-v1.5-Q also have toolbench-3k (complete@5/@10: 33.5/45.0, 35.0/42.5, 28.0/37.5).
- **ToolBench is a reduced corpus.** The 200 sampled queries are kept, with every labelled tool plus seeded random distractors up to 1,000 tools (`toolbench-1k`) or 3,000. The full ~13.9k corpus would have taken hours for a 0.6B model on this box. Scores are higher than the full benchmark would give.
- **Not run:** opentoolsearch-0.6b and Tool-Embed-0.6B. Loading them in fp32 hit a bus error / OOM on this 8 GB box. bf16 loads but runs at about 1 s per tool and 3.7 s per query, which is unusable. The fp32 Qwen3 ONNX build and a clean latency pass were also not run.
- **Contamination note for the GPU run.** Both tool-tuned models were trained on ToolRet-Training (ToolBench, APIGen, ToolACE). The opentoolsearch card says near-copies of ToolRet test questions were removed. Their toolbench numbers will still be optimistic, so weight restgpt, taskbench, ultratool and the Quiver demo sets more.

## Findings so far

1. **Qwen3-Embedding-0.6B is clearly the best retriever measured.** Its ToolRet macro complete@10 is 60.1, against 46.6 for arctic-m (+13.5 pts). It wins on tmdb, taskbench, ultratool and toolbench. Spotify is the one loss, but that set has only 40 requests.
2. **On Quiver's own demo sets, Qwen3 gains the most where there are no example requests.** complete@8 is 82.7 against 68.0 (+14.7). With the cached example requests it is 90.7 against 85.3 (+5.4). Doc expansion already closes most of the gap for the small models.
3. **Multi-tool requests are where the gap is.** On pooled ToolRet complete@10, Qwen3 vs arctic-m is +18.6 for 1 tool, +18.8 for 2 tools and +12.2 for 3+ tools. 3+ tool requests stay poor for every model (≤38%), so dense alone cannot carry them and the planner's step decomposition is still needed.
4. **bge-small-en-v1.5 at 65 MB matches or beats arctic-m (417 MB) on nearly everything** and indexes about 5x faster. It is a better small default than arctic-m. nomic-v1.5 is the worst of the four and can be dropped.
5. **Latency:** p95 under 150 ms was **not met by any model on this shared 2-vCPU box**, arctic-m included (p95 336 ms). These numbers say more about the machine than the models. A 0.6B model will cost roughly 5x arctic-m per query on CPU, so on a typical laptop CPU it will most likely sit above 150 ms p95 for batch-1 queries. That last point is inferred from the 5–6x compute ratio, not measured.

## Recommendation (provisional, pending the GPU run)

- **Best accuracy: Qwen3-Embedding-0.6B (int8 ONNX via fastembed, `Qwen/Qwen3-Embedding-0.6B-Q`) as the opt-in "quality" dense model.** fastembed supports it natively and Quiver's `dense.py` already has its query instruction. Make it the **default only where a GPU is present or the measured p95 is under 150 ms on the target CPU.** On CPU-only installs its index time (about 5 min per 1k tools here) and its query latency are too high for a default.
- **CPU default: switch from arctic-m to bge-small-en-v1.5 (int8).** It is as good or better, 6x smaller and 5x faster to index. This one change is safe today.
- **Tool-tuned models: undecided.** Their published ToolRet first-stage nDCG@10 (opentoolsearch 66.0 vs Qwen3-0.6B 63.6) suggests a gain of about 2 points over the base. They share the base's architecture, so CPU cost would equal Qwen3-0.6B once exported to int8 ONNX. Run `run_gpu.sh` to see whether that gain holds on Quiver's own doc format and demo sets.

## GPU run (GTX 1660 Super, 6 GB)

```
cd /workspace/work/embed-eval && ./run_gpu.sh            # or: ./run_gpu.sh qwen3-0.6b opentoolsearch-0.6b tool-embed-0.6b
```
Every model runs through sentence-transformers in **fp16** (Turing has fp16 but no bf16). Results go to `results_cuda/`, logs to `logs_cuda/`, and tables to `results_cuda/tables.md`. The script also runs full ToolBench (`toolbench-14k`) and CUDA-synchronised batch-1 latency.
VRAM in fp16: arctic-m ~0.2 GB, bge-small ~0.07 GB, nomic ~0.3 GB, Qwen3-Embedding-0.6B / opentoolsearch-0.6b / Tool-Embed-0.6B **~1.2 GB weights each, so all fit** with room for batch 16 at 512 tokens. Even fp32 (`EVAL_FP32=1`, ~2.4 GB) fits. **Tool-Embed-4B does not fit** (~8 GB in fp16). Run Qwen3 in fp32 if fp16 gives NaNs.

## Files

- `common.py`: data loaders (ToolRet via Quiver's `load()`, toolbench-Nk subsampling, demo sets ± example requests)
- `eval.py`: per-model dense eval. CPU uses fastembed / sentence-transformers; `EVAL_DEVICE=cuda` uses fp16 sentence-transformers
- `latency.py`: batch-1 query latency with an in-process arctic-m reference
- `summarize.py`: builds the tables from `results/` (or `results_cuda/` via `EVAL_RESULTS`)
- `run_all.sh`: CPU queue. `run_gpu.sh`: GPU repeat
- `results/<model>/<task>.json`: per-query outcomes (need count, complete/recall @5/8/10). `vec/`: cached doc vectors. `logs/`: run logs
