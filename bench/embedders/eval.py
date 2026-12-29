"""Dense-only retrieval eval for one embedding model.

python eval.py MODEL_KEY task1,task2,...   (tasks: ToolRet task names, demo, demo+ex, latency)
Writes results/<key>/<task>.json (per-query outcomes) and caches doc vectors in vec/.
"""
import json, sys, time, os
from pathlib import Path
import numpy as np
from common import toolret, demo, TASKS

OUT = Path(__file__).parent
RES = os.environ.get("EVAL_RESULTS", "results")  # results_cuda for the GPU run
VEC = os.environ.get("EVAL_VEC", "vec")

ARCTIC_Q = "Represent this sentence for searching relevant passages: "
QWEN_Q = "Instruct: Given a user request, retrieve the tools needed to carry it out\nQuery: "
MODELS = {
    # key: (backend, model id, query prefix, doc prefix)
    "arctic-m": ("fe", "snowflake/snowflake-arctic-embed-m", ARCTIC_Q, ""),
    "bge-small": ("fe", "BAAI/bge-small-en-v1.5", ARCTIC_Q, ""),
    "nomic-v1.5-Q": ("fe", "nomic-ai/nomic-embed-text-v1.5-Q", "search_query: ", "search_document: "),
    "qwen3-0.6b-Q": ("fe", "Qwen/Qwen3-Embedding-0.6B-Q", QWEN_Q, ""),
    "qwen3-0.6b": ("fe", "Qwen/Qwen3-Embedding-0.6B", QWEN_Q, ""),
    # Tool-tuned (Qwen3-0.6B fine-tunes), sentence-transformers on CPU; query prompt = the model's own config prompt.
    "opentoolsearch-0.6b": ("st", "ai3inc/opentoolsearch-embed-0.6b",
                            "Instruct: Given an agent's request for a tool, retrieve the MCP tool that fulfills it.\nQuery: ", ""),
    "tool-embed-0.6b": ("st", "Lux1997/Tool-Embed-0.6B",
                        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:", ""),
    "tool-embed-0.6b-toolinst": ("st", "Lux1997/Tool-Embed-0.6B", QWEN_Q, ""),
}


# GPU run (EVAL_DEVICE=cuda): every model goes through sentence-transformers in fp16, by its HF id.
HF_IDS = {
    "snowflake/snowflake-arctic-embed-m": "Snowflake/snowflake-arctic-embed-m",
    "BAAI/bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
    "nomic-ai/nomic-embed-text-v1.5-Q": "nomic-ai/nomic-embed-text-v1.5",
    "Qwen/Qwen3-Embedding-0.6B-Q": "Qwen/Qwen3-Embedding-0.6B",
    "Qwen/Qwen3-Embedding-0.6B": "Qwen/Qwen3-Embedding-0.6B",
}
DEVICE = os.environ.get("EVAL_DEVICE", "cpu")


class Emb:
    def __init__(self, key):
        self.backend, self.mid, self.qp, self.dp = MODELS[key]
        if DEVICE == "cuda":
            import torch
            from sentence_transformers import SentenceTransformer
            self.backend = "st"
            dtype = torch.float32 if os.environ.get("EVAL_FP32") else torch.float16
            self.m = SentenceTransformer(HF_IDS.get(self.mid, self.mid), device="cuda", trust_remote_code=True,
                                         model_kwargs={"dtype": dtype})
            self.m.max_seq_length = 512
        elif self.backend == "fe":
            from fastembed import TextEmbedding
            self.m = TextEmbedding(model_name=self.mid, cache_dir=os.environ["FASTEMBED_CACHE_PATH"], threads=2)
        else:
            import torch
            torch.set_num_threads(2)
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer(self.mid, device="cpu", cache_folder=os.environ["HF_HOME"] + "/st",
                                         model_kwargs={"dtype": torch.bfloat16})  # fp32 copy OOMs this 8 GB box; weights ship in bf16
            self.m.max_seq_length = 512

    def _enc(self, texts, bs):
        if self.backend == "fe":
            v = np.asarray(list(self.m.embed(texts, batch_size=bs)), dtype="float32")
        else:
            v = self.m.encode(texts, batch_size=bs, normalize_embeddings=True, convert_to_numpy=True)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def docs(self, texts, bs=16):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # length-sorted batches: less padding
        v = self._enc([self.dp + texts[i] for i in order], bs)
        out = np.empty_like(v); out[order] = v
        return out

    def queries(self, texts, bs=16):
        return self._enc([self.qp + t for t in texts], bs)


def run_task(key, emb, task):
    if task.startswith("demo"):
        ids, docs, qs = demo(with_examples=task == "demo+ex")
        ks = (5, 8, 10)
    else:
        ids, docs, qs = toolret(task)
        ks = (5, 8, 10)
    vp = OUT / VEC / key / f"{task}.npy"
    t0 = time.time()
    if vp.exists() and len(np.load(vp)) == len(docs):
        D = np.load(vp); idx_s = None
    else:
        D = emb.docs(docs); idx_s = time.time() - t0
        vp.parent.mkdir(parents=True, exist_ok=True); np.save(vp, D)
    Q = emb.queries([q for q, _ in qs])
    S = Q @ D.T
    rows = []
    for i, (q, need) in enumerate(qs):
        top = [ids[j] for j in np.argsort(-S[i])[:max(ks)]]
        row = {"n": len(need)}
        for k in ks:
            got = set(top[:k]); hit = sum(x in got for x in need)
            row[f"c{k}"] = hit == len(need); row[f"r{k}"] = hit / len(need)
        rows.append(row)
    res = {"model": key, "task": task, "tools": len(ids), "queries": len(qs), "index_s": idx_s, "rows": rows}
    p = OUT / RES / key / f"{task}.json"; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res))
    agg = {f"c{k}": round(np.mean([r[f"c{k}"] for r in rows]) * 100, 1) for k in ks}
    print(f"{key} {task}: {len(ids)} tools {len(qs)} q index={idx_s and round(idx_s,1)}s {agg}", flush=True)


def latency(key, emb):
    from common import demo
    _, _, qs = demo(False)
    texts = [q for q, _ in qs][:60]
    for t in texts[:5]:
        emb.queries([t], bs=1)
    ts = []
    for t in texts:
        t0 = time.perf_counter(); emb.queries([t], bs=1); ts.append((time.perf_counter() - t0) * 1000)
    res = {"p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95)),
           "loadavg_1m": float(open("/proc/loadavg").read().split()[0])}
    p = OUT / RES / key / "latency.json"; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res)); print(key, "latency", res, flush=True)


if __name__ == "__main__":
    key, tasks = sys.argv[1], sys.argv[2].split(",")
    t0 = time.time(); emb = Emb(key); print(f"{key} loaded in {time.time()-t0:.0f}s", flush=True)
    for t in tasks:
        latency(key, emb) if t == "latency" else run_task(key, emb, t)
