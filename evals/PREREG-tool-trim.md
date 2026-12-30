# Pre-registration: tool-result trimming default (written 2026-12-30, before any answer-accuracy measurement)

Origin: PR nordicnode/quiver#8 (HANDOFF item 8a, query-aware trimming of tool results in the
proxy). Trimming is opt-in (`proxy.trim_tool_results`, default false; `--trim-tool-results`),
budget `proxy.tool_result_budget_chars` (default 8000). The character savings on realistic
payloads are large (93.1% at the default budget: 400,804 → 27,499 chars over four fixtures),
but size is not the decision metric: a trim can remove the one line a model needs. Whether
trimming becomes the default is decided by answer accuracy, on a separate PR with Mikey's
approval.

## Question

Does trimming tool results at the default 8000-character budget change the correctness of
answers to questions whose evidence sits inside a large tool result?

## Task set (realistic payloads, fixed before the run)

Four generated payloads in `tests/realistic_payloads.py` (deterministic, no data files):

1. **JSON API response** (140 orders, 129,453 chars): a failed order in the middle
   (`ORD-0073`: "payment gateway timeout after 30s contacting acquirer").
2. **Log dump** (1,400 lines, 143,061 chars): error lines in the middle
   (`db-checkout-2 port=5432`, "database connection refused").
3. **HTML help center** (86,059 chars): a policy section between 160 unrelated articles
   ("ship to 34 countries", "7-12 business days").
4. **CSV table** (520 rows, 42,231 chars): a slow request row in the middle
   (`alice@example.com,eu-west-1,/v1/checkout`, latency 2841, `upstream_timeout`).

Question families (all pre-registered, no tuning after seeing results):

- **Needle in the middle**: the answer sits far from head and tail (fixtures 1, 3, 4).
- **Paraphrased wording**: the query uses everyday words ("slow", "policy", "why did it
  fail") rather than the payload's exact terms (fixtures 1, 2, 4).
- **Aggregate/count**: "how many orders / rows are there?" — answerable only from the
  truncation marker's total count (`K of N items omitted`), not from any single line.
- **Unanswerable**: a question whose answer is not in the result (must still be answered
  "not found", not hallucinated).

## Metric

- **Fixture-level (available now, no model endpoint):** whether the required fact is present
  in the text a model receives, for the trimmed vs untrimmed result at the same budget:
  `tests/test_proxy_trim.py::test_realistic_payloads_answer_survives_trimming` (stub model
  reads the tool result and answers; also a follow-up turn).
- **Model-level (needs an LLM endpoint via `QUIVER_LLM_BASE_URL` / `QUIVER_LLM_MODEL` /
  `QUIVER_LLM_API_KEY`, or any OpenAI-compatible upstream):** exact-match answer accuracy
  over the four payloads × question families × 3 samples, temperature 0, same model, trimmed
  vs untrimmed. Report per-family and total accuracy, wins, ties and losses, and mean input
  tokens per request (`usage` from the provider).

## Keep/drop rule

Trimming may become the default only if, on the model-level run:

- total exact-match accuracy with trimming is not worse than untrimmed by more than 1 task in
  10 in absolute terms, and
- no single question family loses more than 2 tasks (of 12 per family), and no
  needle-in-the-middle or aggregate question is lost because the marker is misleading.

Wins and losses are reported in both directions (including cases where the trimmed prompt
answered better because the shorter context reduced distraction). Until the model-level
measurement passes, trimming stays opt-in and the default behaviour is byte-identical to
main.

## Status

- Fixture-level preservation test: 4/4 payloads answer correctly trimmed and untrimmed at
  the default 8000-character budget (trimmed requests 8,000 chars or less; untrimmed
  42,231–143,061 chars). Aggregate counts remain available in every marker path
  (`K of N items/lines/chunks omitted`). Recorded in `STATUS.md`.
- Model-level accuracy run: not run (no LLM endpoint configured on this machine). It is the
  gate for a separate default-flip PR.
