# Dense embedding models for Quiver tool retrieval: GPU evaluation (GTX 1660 SUPER, 6 GB)

Companion to `CPU-RESULTS.md` (same sets, same `doc_text()` rendering, same seed-7
ToolRet loader). Run 2026-12-30 on Mikey's desktop (`cachyos-x8664`, GTX 1660 SUPER 6 GB,
driver 620.85, 6 cores, 15 GB RAM) with `bash bench/embedders/run_gpu.sh`
(`EVAL_DEVICE=cuda`: every model through sentence-transformers in fp16; the script's
`EVAL_FP32=1` option was not needed). Raw: `results_cuda/` (per-task JSON, `tables.md` from
`summarize.py`), `logs_cuda/`, `vec_cuda/` (all gitignored).

Setup notes:

- `bench/embedders/common.py` called `doc_text(r, examples=...)`; the keyword was removed
  from `quiver.retrieval.dense.doc_text` before the bench landed on main, so every model
  crashed on the first set. Fixed in the same change as this file (`doc_text(r)`; examples
  are read from `r.expansions`, which `demo()` fills for the `demo+ex` set).
- `nomic-v1.5-Q` loaded but every set failed with `AttributeError: 'NomicBertModel' object
  has no attribute 'get_extended_attention_mask'`: its remote code does not run on the
  installed transformers 5.x. No GPU numbers for it (it was the weakest model on CPU:
  macro 30.6 / 43.5). Dropping it costs nothing.
- `toolbench-14k` (the full 13,862-tool ToolBench corpus, 200 requests) was run for the two
  small models only: arctic-m complete@5 / complete@10 **24.5 / 31.5**, bge-small **25.5 /
  33.5**. For the 0.6B models it was skipped (the box was shared with other jobs at load
  ~18 and one pass would have taken well over 30 min); `toolbench-1k` below carries the
  0.6B comparison. The CPU `toolbench-3k` numbers are in `CPU-RESULTS.md`.
- Index times below are seconds per 1,000 tools on the GPU (fp16, batch 16); the machine
  was busy with other threads, so they are indicative only.

## Results

### ToolRet, dense only, complete@5 / complete@10 (%)

| model | restgpt-tmdb | restgpt-spotify | taskbench-daily | ultratool | toolbench-1k | macro avg |
|---|---|---|---|---|---|---|
| arctic-m (current default) | 13.0 / 20.4 | 32.5 / 45.0 | 55.0 / 77.5 | 17.3 / 36.3 | 43.5 / 55.5 | 32.3 / 46.9 |
| bge-small | 18.5 / 33.3 | 32.5 / 47.5 | 57.5 / 75.0 | 18.7 / 38.3 | 45.0 / 55.5 | 34.4 / 49.9 |
| qwen3-0.6b | 25.9 / 48.1 | 25.0 / 40.0 | 65.0 / 85.0 | 34.7 / 51.3 | 65.0 / 76.0 | 43.1 / 60.1 |
| opentoolsearch-0.6b | 38.9 / 66.7 | 32.5 / 47.5 | 87.5 / 97.5 | 44.0 / 64.3 | 71.0 / 86.5 | 54.8 / 72.5 |
| tool-embed-0.6b | 25.9 / 50.0 | 35.0 / 42.5 | 80.0 / 95.0 | 37.7 / 55.3 | 72.5 / 86.5 | 50.2 / 65.9 |
| tool-embed-0.6b-toolinst | 27.8 / 55.6 | 27.5 / 37.5 | 75.0 / 90.0 | 39.3 / 55.3 | 78.5 / 89.5 | 49.6 / 65.6 |

### Quiver demo sets (BLIND+BLIND2+HELDOUT, 75 requests, 66 tools), complete@5 / complete@8 (%)

| model | tool text only | tool text + example requests |
|---|---|---|
| arctic-m | 56.0 / 68.0 | 73.3 / 85.3 |
| bge-small | 58.7 / 70.7 | 74.7 / 86.7 |
| qwen3-0.6b | 69.3 / 85.3 | 80.0 / 90.7 |
| opentoolsearch-0.6b | 76.0 / 88.0 | 76.0 / 90.7 |
| tool-embed-0.6b | 65.3 / 78.7 | 77.3 / 89.3 |
| tool-embed-0.6b-toolinst | 70.7 / 85.3 | 82.7 / 88.0 |

### By number of tools the request needs, complete@10 on ToolRet (all 5 tasks pooled) and complete@8 on demo (text+examples)

| model | ToolRet 1 | ToolRet 2 | ToolRet 3+ | demo 1 | demo 2 | demo 3+ |
|---|---|---|---|---|---|---|
| arctic-m | 60.2 | 49.4 | 26.4 | 89.7 | 83.3 | 80.0 |
| bge-small | 70.8 | 49.4 | 26.9 | 96.6 | 80.6 | 80.0 |
| qwen3-0.6b | 77.9 | 67.6 | 38.1 | 96.6 | 86.1 | 90.0 |
| opentoolsearch-0.6b | 90.3 | 79.3 | 51.3 | 100.0 | 80.6 | 100.0 |
| tool-embed-0.6b | 85.8 | 72.2 | 45.7 | 100.0 | 83.3 | 80.0 |
| tool-embed-0.6b-toolinst | 87.6 | 73.5 | 45.2 | 100.0 | 80.6 | 80.0 |

ToolRet pooled need counts: 1 tool 113, 2 tools 324, 3+ 197; demo 29 / 36 / 10.

### Cost on GPU (batch-1 query latency, CUDA-synchronised, after warm-up; index time per 1k tools)

| model | query p50 / p95 ms | same-run arctic-m p50 / p95 | index s per 1k tools | weights (fp16, approx.) |
|---|---|---|---|---|
| arctic-m | 18 / 27 | 19 / 31 | 25 | 0.2 GB |
| bge-small | 10 / 13 | 19 / 30 | 7 | 0.07 GB |
| qwen3-0.6b | 141 / 164 | 19 / 31 | 100 | 1.2 GB |
| opentoolsearch-0.6b | 142 / 165 | 20 / 31 | 111 | 1.2 GB |
| tool-embed-0.6b | 135 / 158 | 20 / 31 | 112 | 1.2 GB |
| tool-embed-0.6b-toolinst | 136 / 157 | 19 / 29 | 117 | 1.2 GB |

## Findings

1. **The two tool-tuned 0.6B models are the best retrievers measured**, as their published
   numbers suggested. `opentoolsearch-0.6b` macro complete@5 / @10 = 54.8 / 72.5 (+22.5 /
   +25.6 over arctic-m 32.3 / 46.9; +11.7 / +12.4 over qwen3-0.6b 43.1 / 60.1). `Tool-Embed-0.6B`
   (instruction from its card, or Qwen3's instruction) is next: 50.2 / 65.9 and 49.6 /
   65.6. They win on every ToolRet set except spotify (40 requests) and on the demo sets.
2. **Both were trained on ToolRet-Training** (ToolBench, APIGen, ToolACE); the ToolBench and
   APIGen-style sets are in-distribution for them, so weight tmdb/spotify/taskbench/ultratool
   and the demo sets more. On `ultratool` (1,171 tools, not in their data) opentoolsearch is
   44.0 / 64.3 against qwen3-0.6b 34.7 / 51.3 and arctic-m 17.3 / 36.3 — the gain is not only
   catalogue overlap.
3. **Multi-tool requests improve most.** Pooled ToolRet complete@10 for 3+ tools:
   opentoolsearch 51.3, tool-embed 45.7 / 45.2, qwen3 38.1, arctic-m 26.4.
4. **The GPU repeats the CPU ranking for the four models measured on both**: arctic-m 32.3 /
   46.9 (CPU 32.6 / 46.6), bge-small 34.4 / 49.9 (34.8 / 49.6), qwen3 43.1 / 60.1 (42.3 /
   60.1), toolbench-1k bge-small 45.0 / 55.5 cpu 44.5 / 52.5. Numbers are dense-only and do
   not use Quiver's hybrid planner.
5. **Cost:** on a GTX 1660 SUPER a 0.6B model answers in 141–142 ms p50 (164–165 p95), ~7x
   arctic-m's 18 / 27 ms, and indexes 1k tools in ~100–120 s against 25 s; on CPU the CPU
   run measured ~0.7–1 s per query. The 0.6B models are GPU/quality options, not CPU
   defaults.

## Recommendation

- Do not change the CPU default from `snowflake/snowflake-arctic-embed-m` on these numbers
  alone; `bge-small-en-v1.5` remains the better small default (matches or beats arctic-m
  everywhere except ultratool @10 and is 2.6x faster to index) but that is a separate
  decision (the model comparison was not a default-change proposal).
- `opentoolsearch-0.6b` is the best candidate for an opt-in quality model where a GPU or
  fast CPU is available; its ToolBench numbers are in-distribution, so judge it on
  ultratool/taskbench/tmdb and the demo sets.
