"""Train Quiver's own small tool retriever for whole-set recall, end to end, on CPU.

    python scripts/train_retriever.py all        # prepare -> train -> export -> eval (see docs/TRAINING.md)
    python scripts/train_retriever.py prepare    # download, leakage filter, BM25 hard negatives
    python scripts/train_retriever.py train      # CUDA if available, else CPU; resumes from its checkpoint
    python scripts/train_retriever.py export     # ONNX + quiver_model.json, loadable by Quiver's DenseIndex
    python scripts/train_retriever.py eval       # ToolRet dev + held-out ToolBench + blind set -> results.json

Then point Quiver at the exported model:  QUIVER_DENSE_MODEL=.cache/models/quiver-tool-arctic-s

Data: ToolRet-Training (mangopy/ToolRet-Training-20w, pinned revision below; built by the ToolRet
authors from ToolBench (Apache-2.0) and APIGen/xLAM (CC-BY-4.0) traces; code release Apache-2.0).
Each row is a request and the full set of tools it needs.

Leakage control, against every task of the ToolRet evaluation suite (all 35, fetched pinned into
--eval-data, not just the ones we report):
  * tool level: a training row is dropped if ANY of its gold tools is a gold tool of ANY eval
    request (matched on normalised name + description, so re-numbered copies still match);
  * query level: dropped on an exact normalised match or a near duplicate (word-trigram Jaccard
    >= 0.5, or 80% of an eval request's trigrams contained in it) of any eval request;
  * duplicate training requests are kept once.
ToolRet's tool corpus is the union of these sources, so every training tool also exists somewhere
in the eval corpora as a distractor; that cannot be avoided with this data and is reported.

Model: a small sentence-transformers embedder (default Snowflake/snowflake-arctic-embed-s, 33M params,
Apache-2.0; --base picks xs/m/bge-small), fine-tuned with a
multi-positive InfoNCE: each gold tool of a request is scored against every other document in the
batch EXCEPT the request's other gold tools, so the loss pushes the whole set above the
negatives instead of making the gold tools compete with each other (plain
MultipleNegativesRankingLoss would treat a request's second tool as a negative for its first).
Negatives = in-batch documents + BM25 hard negatives mined with Quiver's own tokenizer and field
weights from the same source's tool pool. Documents are rendered exactly as Quiver renders them
at search time (scripts/toolret_eval.to_record + quiver.retrieval.dense.doc_text).

Everything is seeded; the data revision and known base-model revisions are pinned. Training
checkpoints every --save-every steps and resumes automatically from <model-dir>/checkpoint.pt.
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

DATA_REPO = "mangopy/ToolRet-Training-20w"
DATA_REV = "fdf5a317455b1e60785de7ba587496aa6cc878e4"
EVAL_QUERIES = ("mangopy/ToolRet-Queries", "b8c76ad3349ff17497b6bdb28bb5b8f61a0f6445")
EVAL_TOOLS = ("mangopy/ToolRet-Tools", "e06c38c75612b6536bd959e08cdd345894aba6a7")
DATA_FILES = [f"ToolRet-Training-20w/train-0000{i}-of-00006.parquet" for i in range(6)]
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# ----------------------------------------------------------------------------- text helpers

def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def parse_doc(doc: str) -> dict:
    for f in (json.loads, ast.literal_eval):  # most rows are JSON; a few are Python reprs
        try:
            d = f(doc)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            continue
        if isinstance(d, dict):
            return d
    return {"description": doc}


def tool_key(doc: str) -> str:
    """Identity of a tool across datasets: normalised name + start of its description."""
    d = parse_doc(doc)
    name = str(d.get("name") or d.get("api_name") or d.get("tool_name") or "")
    return norm(name) + "|" + norm(str(d.get("description") or ""))[:200]


def shingles(q: str) -> set[str]:
    w = norm(q).split()
    if len(w) < 3:
        return set(w)
    return {" ".join(w[i:i + 3]) for i in range(len(w) - 2)}


def source_of(doc: str) -> str:
    # ToolBench (RapidAPI) docs carry category_name / required_parameters; the rest are APIGen.
    return "toolbench" if '"category_name"' in doc[:60] or "required_parameters" in doc else "apigen"


def render(doc: str, server: str) -> str:
    """The text Quiver embeds for this tool, identical to evaluation-time rendering."""
    from toolret_eval import to_record

    from quiver.retrieval.dense import doc_text

    rec = to_record(server, "t", json.dumps(parse_doc(doc)))
    return doc_text(rec)


# ----------------------------------------------------------------------------- prepare

def download(dest: Path) -> list[Path]:
    from huggingface_hub import hf_hub_download

    out = []
    for f in DATA_FILES:
        p = dest / Path(f).name
        if not p.exists():
            tmp = hf_hub_download(DATA_REPO, f, repo_type="dataset", revision=DATA_REV)
            shutil.copy(tmp, p)
        out.append(p)
    return out


def fetch_eval(eval_dir: Path) -> None:
    """The whole ToolRet evaluation suite (all 35 tasks, all three tool files), pinned.

    Stored as q_<task>.parquet / tools_<kind>.parquet, the layout scripts/toolret_eval.py reads.
    Every task is fetched, not only the ones we report, so the leakage filter sees all of them.
    """
    from huggingface_hub import HfApi, hf_hub_download

    eval_dir.mkdir(parents=True, exist_ok=True)
    for (repo, rev), stem in ((EVAL_QUERIES, "q_"), (EVAL_TOOLS, "tools_")):
        for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=rev):
            if not f.endswith(".parquet"):
                continue
            p = eval_dir / f"{stem}{f.split('/')[0]}.parquet"
            if not p.exists():
                shutil.copy(hf_hub_download(repo, f, repo_type="dataset", revision=rev), p)


def load_eval(eval_dir: Path):
    import pyarrow.parquet as pq

    tools = {}
    for f in glob.glob(str(eval_dir / "tools_*.parquet")):
        for r in pq.read_table(f).to_pylist():
            tools[r["id"]] = r["documentation"]
    queries, gold = [], {}
    for f in sorted(glob.glob(str(eval_dir / "q_*.parquet"))):
        task = Path(f).stem[2:]
        for r in pq.read_table(f, columns=["query", "labels"]).to_pylist():
            queries.append((task, r["query"]))
            for lab in json.loads(r["labels"]):
                gold.setdefault(tool_key(tools[lab["id"]]), set()).add(task)
    return queries, gold, tools


class NearDup:
    """Word-trigram index over the eval requests: exact, Jaccard and containment checks."""

    def __init__(self, queries: list[tuple[str, str]], jaccard: float = 0.5, contain: float = 0.8):
        self.exact = {norm(q): t for t, q in queries}
        self.sh = [shingles(q) for _, q in queries]
        self.task = [t for t, _ in queries]
        self.post = defaultdict(list)
        for i, s in enumerate(self.sh):
            for g in s:
                self.post[g].append(i)
        self.jac, self.con = jaccard, contain

    def match(self, q: str) -> str | None:
        n = norm(q)
        if n in self.exact:
            return "exact:" + self.exact[n]
        a = shingles(q)
        hits = Counter(i for g in a for i in self.post.get(g, ()))
        for i, inter in hits.most_common(5):
            b = self.sh[i]
            if inter / (len(a) + len(b) - inter) >= self.jac or (len(b) >= 4 and inter / len(b) >= self.con):
                return "near:" + self.task[i]
        return None


class BM25Pool:
    """Vectorised BM25 over one tool pool, with Quiver's tokenizer and field weights."""

    def __init__(self, docs: list[str], server: str, k1: float = 1.2, b: float = 0.75):
        import numpy as np
        from scipy import sparse
        from toolret_eval import to_record

        from quiver.retrieval.bm25 import tool_tokens
        from quiver.text import tokenize

        self.tokenize = tokenize
        self.vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lens = []
        for j, d in enumerate(docs):
            tf = Counter(tool_tokens(to_record(server, "t", json.dumps(parse_doc(d)))))
            lens.append(sum(tf.values()))
            for w, c in tf.items():
                rows.append(j)
                cols.append(self.vocab.setdefault(w, len(self.vocab)))
                vals.append(c)
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(self.vocab)), dtype="float32")
        lens = np.asarray(lens, dtype="float32")
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5)).astype("float32")
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * lens[tf.row] / lens.mean())
        w = tf.data * (k1 + 1) / denom * idf[tf.col]
        self.mat = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).T.tocsr()  # vocab x docs

    def topk(self, queries: list[str], k: int):
        import numpy as np
        from scipy import sparse

        rows, cols = [], []
        for i, q in enumerate(queries):
            for w in set(self.tokenize(q)):
                if w in self.vocab:
                    rows.append(i)
                    cols.append(self.vocab[w])
        qm = sparse.csr_matrix((np.ones(len(rows), "float32"), (rows, cols)), shape=(len(queries), len(self.vocab)))
        s = (qm @ self.mat).toarray()
        idx = np.argpartition(-s, k, axis=1)[:, :k]
        order = np.take_along_axis(s, idx, 1).argsort(1)[:, ::-1]
        return np.take_along_axis(idx, order, 1)


def prepare(args) -> None:
    import pyarrow.parquet as pq

    rng = random.Random(args.seed)
    dest = Path(args.data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    files = download(dest)
    fetch_eval(Path(args.eval_data))
    evq, gold, _ = load_eval(Path(args.eval_data))
    nd = NearDup(evq)
    report = {"data": f"{DATA_REPO}@{DATA_REV}", "eval_suite": [f"{r}@{v}" for r, v in (EVAL_QUERIES, EVAL_TOOLS)],
              "eval_tasks": len({t for t, _ in evq}), "eval_requests": len(evq), "eval_gold_tools": len(gold),
              "rows": 0, "dropped": Counter(), "kept_by_source": Counter()}
    kept: list[dict] = []  # rows hold tool keys; raw docs live once in pools
    # Tool pools per source, from every kept row (negatives are drawn from the full pool).
    pools: dict[str, dict[str, str]] = defaultdict(dict)  # src -> key -> raw doc
    seen_q = set()
    t0 = time.time()
    for f in files:
        for r in pq.read_table(f, columns=["query", "id", "positive"]).to_pylist():
            report["rows"] += 1
            pos = list(dict.fromkeys(r["positive"]))
            src = source_of(pos[0])
            hit = set().union(*(gold.get(tool_key(p), set()) for p in pos))
            if hit:
                report["dropped"]["gold-tool:" + "+".join(sorted(hit))] += 1
                continue
            m = nd.match(r["query"])
            if m:
                report["dropped"]["query-" + m] += 1
                continue
            nq = norm(r["query"])
            if nq in seen_q:
                report["dropped"]["train-duplicate"] += 1
                continue
            seen_q.add(nq)
            if len(pos) > args.max_pos:
                report["dropped"][f"more-than-{args.max_pos}-tools"] += 1
                continue
            pk = [tool_key(p) for p in pos]
            for k, p in zip(pk, pos, strict=True):
                pools[src].setdefault(k, p)
            kept.append({"id": r["id"], "query": r["query"], "src": src, "pos": list(dict.fromkeys(pk))})
            report["kept_by_source"][src] += 1
    print(f"filtered {report['rows']} rows in {time.time() - t0:.0f}s: kept {len(kept)}", flush=True)

    report["tool_pool"] = {s: len(v) for s, v in pools.items()}

    # Sample: --n 0 keeps every row. Otherwise equal parts of each source (a judgment call:
    # ToolBench rows outnumber APIGen ~3:1 after filtering and the two differ in request style),
    # with any shortfall of one source filled from the other.
    by_src = defaultdict(list)
    for e in kept:
        by_src[e["src"]].append(e)
    for s in sorted(by_src):
        rng.shuffle(by_src[s])
    if args.n <= 0:
        sample = [e for s in sorted(by_src) for e in by_src[s]]
    else:
        sample, left = [], args.n
        for i, s in enumerate(sorted(by_src, key=lambda s: len(by_src[s]))):
            take = min(len(by_src[s]), left // (len(by_src) - i))
            sample += by_src[s][:take]
            left -= take
    rng.shuffle(sample)
    hold = sample[: args.n_val]
    hold_ids = {e["id"] for e in hold}
    train = sample[args.n_val:]

    out = []
    for s in sorted(pools):
        keys = list(pools[s])
        raw = [pools[s][k] for k in keys]
        t0 = time.time()
        bm = BM25Pool(raw, s)
        kidx = {k: j for j, k in enumerate(keys)}
        rendered: dict[int, str] = {}

        def rend(j, s=s, raw=raw, rendered=rendered):
            if j not in rendered:
                rendered[j] = render(raw[j], s)
            return rendered[j]

        rows = [e for e in train + hold if e["src"] == s]
        for i in range(0, len(rows), 512):
            chunk = rows[i:i + 512]
            top = bm.topk([e["query"] for e in chunk], args.bm25_depth)
            for e, cand in zip(chunk, top, strict=True):
                pk = set(e["pos"])
                pdesc = {norm(str(parse_doc(raw[kidx[k]]).get("description") or "")) for k in e["pos"]}
                cands = [j for j in cand if keys[j] not in pk
                         and norm(str(parse_doc(raw[j]).get("description") or "")) not in pdesc]
                negs = rng.sample(cands, min(args.negs, len(cands)))
                out.append({"id": e["id"], "split": "val" if e["id"] in hold_ids else "train", "src": s,
                            "query": e["query"],
                            "pos": [rend(kidx[k]) for k in e["pos"]],
                            "pos_keys": e["pos"],
                            "neg": [rend(j) for j in negs],
                            "neg_keys": [keys[j] for j in negs]})
        print(f"  {s}: pool {len(keys)} tools, mined negatives in {time.time() - t0:.0f}s", flush=True)
    rng.shuffle(out)
    with open(dest / "prepared.jsonl", "w") as fh:
        for e in out:
            fh.write(json.dumps(e) + "\n")
    report["sample"] = Counter(f"{e['src']}/{e['split']}" for e in out)
    report["sample_positives"] = Counter(min(len(e["pos"]), 6) for e in out)
    (dest / "prepare_report.json").write_text(json.dumps(report, indent=1, default=dict))
    print(json.dumps(report, indent=1, default=dict))


# ----------------------------------------------------------------------------- train

ARCTIC_PREFIX = QUERY_PREFIX
# Base models we know: pinned revision and the query instruction each was trained with.
KNOWN_MODELS = {
    "Snowflake/snowflake-arctic-embed-xs": ("d8c86521100d3556476a063fc2342036d45c106f", ARCTIC_PREFIX),
    "Snowflake/snowflake-arctic-embed-s": ("e596f507467533e48a2e17c007f0e1dacc837b33", ARCTIC_PREFIX),
    "Snowflake/snowflake-arctic-embed-m": ("fc74610d18462d218e312aa986ec5c8a75a98152", ARCTIC_PREFIX),
    "Snowflake/snowflake-arctic-embed-m-v1.5": ("e58a8f756156a1293d763f17e3aae643474e9b8a", ARCTIC_PREFIX),
    "BAAI/bge-small-en-v1.5": ("5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", ARCTIC_PREFIX),
}


def query_prefix(args) -> str:
    if args.query_prefix is not None:
        return args.query_prefix
    return KNOWN_MODELS.get(args.base, (None, ""))[1]


def pick_device(name: str):
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def batches(rows: list[dict], bs: int, seed: int):
    """The epoch's batch order, a pure function of (seed, epoch), so a resumed run sees the same batches."""
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    return [rows[i:i + bs] for i in range(0, len(rows) - bs + 1, bs)]


def train(args) -> None:
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(args.seed)
    dev = pick_device(args.device)
    if dev.type == "cpu":
        torch.set_num_threads(min(args.threads, os.cpu_count() or 1))
    with open(Path(args.data_dir) / "prepared.jsonl") as fh:
        rows = [json.loads(x) for x in fh]
    tr = [r for r in rows if r["split"] == "train"][: args.n_train]
    if len(tr) < args.bs:
        sys.exit(f"only {len(tr)} training rows for batch size {args.bs}")
    rev = KNOWN_MODELS.get(args.base, (None,))[0]
    model = SentenceTransformer(args.base, revision=rev, device=str(dev))
    enc = model[0].auto_model
    qpre = query_prefix(args)

    fp16 = args.fp16 and dev.type == "cuda"
    if fp16 and "GTX 16" in torch.cuda.get_device_name(dev):
        print("note: GTX 16xx cards are known to produce NaNs in fp16; if the loss goes nan, rerun without --fp16")
    # Attention-probability dropout off: with it on, PyTorch's SDPA falls back to a kernel that
    # materialises every attention matrix for backward (measured 4.5 GB vs 2.7 GB on CPU for 80
    # docs x 160 tokens with arctic-xs). Hidden-state dropout stays as the base model had it.
    enc.config.attention_probs_dropout_prob = args.attn_dropout
    for mod in enc.modules():
        if "SelfAttention" in type(mod).__name__ and isinstance(getattr(mod, "dropout", None), torch.nn.Dropout):
            mod.dropout.p = args.attn_dropout
    gc = args.grad_checkpointing != "off"  # ~30% slower, ~2x less activation memory (1.4 GB in the case above)
    if gc:
        enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def embed(texts, max_len):
        # Length-sorted chunks: each chunk pads only to its own longest text. Tool docs are mostly
        # short (median ~27 tokens) with a long tail, so one padded batch wastes most of its compute.
        model.max_seq_length = max_len
        prep = getattr(model, "preprocess", None) or model.tokenize  # renamed in sentence-transformers 6
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        parts = []
        for c in range(0, len(order), args.chunk):
            feats = {k: v.to(dev) if isinstance(v, torch.Tensor) else v
                     for k, v in prep([texts[i] for i in order[c:c + args.chunk]]).items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16):
                parts.append(model(feats)["sentence_embedding"].float())
        out = torch.empty(len(texts), parts[0].shape[1], device=dev)
        out[torch.tensor(order, device=dev)] = torch.cat(parts)
        return F.normalize(out, dim=-1)  # pooling follows the model's own config

    per_epoch = len(tr) // args.bs
    steps = per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, int(0.06 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)

    out = Path(args.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoint.pt"
    # A checkpoint only resumes the run it came from.
    run_id = hashlib.sha256(json.dumps([args.base, args.bs, args.lr, args.tau, args.epochs, args.q_len, args.d_len,
                                        args.seed, qpre, [r["id"] for r in tr]]).encode()).hexdigest()[:16]
    step, log, spent = 0, [], 0.0
    if args.fresh:
        ckpt.unlink(missing_ok=True)
    if ckpt.exists():
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        if st["run_id"] != run_id:
            sys.exit(f"{ckpt} belongs to a different run (other data or settings); pass --fresh to start over")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        step, log, spent = st["step"], st["log"], st["seconds"]
        torch.set_rng_state(st["rng"])  # dropout masks continue exactly where the run stopped
        if dev.type == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"], dev)
        print(f"resumed from {ckpt} at step {step}/{steps}")

    def save_ckpt():
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"run_id": run_id, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "step": step, "log": log,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                    "seconds": spent + time.time() - t0}, tmp)
        os.replace(tmp, ckpt)

    print(f"training {args.base} on {dev} ({torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}), "
          f"{len(tr)} rows, batch {args.bs}, {steps} steps, fp16={fp16}, grad checkpointing={gc}", flush=True)
    model.train()
    t0 = time.time()
    start = step
    for ep in range(step // per_epoch, args.epochs):
        for batch in batches(tr, args.bs, args.seed * 1000 + ep)[step - ep * per_epoch:]:
            # Unique documents in the batch, keyed by tool identity, so a tool that is gold for two
            # requests is one column and is never a negative for either.
            docs, dkey = [], {}
            for r in batch:
                for t, k in zip(r["pos"] + r["neg"], r["pos_keys"] + r["neg_keys"], strict=True):
                    if k not in dkey:
                        dkey[k] = len(docs)
                        docs.append(t)
            try:
                q = embed([qpre + r["query"] for r in batch], args.q_len)
                d = embed(docs, args.d_len)
            except torch.OutOfMemoryError:
                sys.exit(f"out of GPU memory at step {step} with batch {args.bs}: rerun with a smaller --bs or "
                         "--d-len (and --fresh, since the batch size defines the run)")
            s = q @ d.T / args.tau  # B x D, float32
            gold = torch.zeros_like(s, dtype=torch.bool)
            for i, r in enumerate(batch):
                for k in r["pos_keys"]:
                    gold[i, dkey[k]] = True
            # Multi-positive InfoNCE: for each (request, gold tool) the softmax runs over that tool
            # plus every non-gold document; the request's other gold tools are masked out, so the
            # whole gold set is pushed above the negatives rather than competing with itself.
            neg_lse = torch.logsumexp(s.masked_fill(gold, float("-inf")), dim=1, keepdim=True)
            per_pair = torch.logaddexp(s, neg_lse) - s  # -log p(gold | gold + negatives)
            loss = ((per_pair * gold).sum(1) / gold.sum(1)).mean()
            if not torch.isfinite(loss):
                sys.exit(f"loss is {loss.item()} at step {step}; last checkpoint is intact (try without --fp16)")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == steps:
                el = time.time() - t0
                rate = el / (step - start)
                log.append({"step": step, "loss": round(loss.item(), 4), "elapsed_s": round(spent + el)})
                print(f"step {step}/{steps} loss {loss.item():.4f} {rate:.2f}s/step eta {rate * (steps - step) / 60:.0f} min",
                      flush=True)
            if step % args.save_every == 0:
                save_ckpt()
    save_ckpt()
    model.eval()
    model.max_seq_length = 512
    model.save(str(out / "st"))
    meta = {"base": f"{args.base}@{rev}", "data": f"{DATA_REPO}@{DATA_REV}", "train_rows": len(tr), "steps": step,
            "train_seconds": round(spent + time.time() - t0), "device": str(dev), "fp16": fp16,
            "grad_checkpointing": gc, "query_prefix": qpre,
            **{k: getattr(args, k) for k in ("bs", "lr", "tau", "epochs", "q_len", "d_len", "seed")}, "log": log}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"trained {step} steps in {meta['train_seconds'] / 60:.1f} min -> {out / 'st'}")


# ----------------------------------------------------------------------------- export

def export(args) -> None:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    out = Path(args.model_dir)
    st = SentenceTransformer(str(out / "st"), device="cpu")
    enc = st[0].auto_model.eval()
    tok = st.tokenizer
    pm = st[1] if len(st) > 1 else None
    # sentence-transformers >= 6 exposes .pooling_mode; older versions get_pooling_mode_str().
    pool = getattr(pm, "pooling_mode", None) or (pm.get_pooling_mode_str() if pm is not None else "cls")
    pooling = {"cls": "cls", "mean": "mean", "mean_tokens": "mean", "cls_token": "cls"}.get(str(pool))
    if pooling is None:
        sys.exit(f"pooling {pool!r} is not supported by the fastembed loader")
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in tok.model_input_names]

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *xs):
            return self.m(**dict(zip(names, xs, strict=True))).last_hidden_state

    ex = tok(["a tool request", "another, longer tool request text"], padding=True, return_tensors="pt")
    dyn = {n: {0: "batch", 1: "seq"} for n in names + ["last_hidden_state"]}
    torch.onnx.export(Wrap(enc), tuple(ex[n] for n in names), str(out / "onnx" / "model.onnx"),
                      input_names=names, output_names=["last_hidden_state"], dynamic_axes=dyn,
                      opset_version=17, dynamo=False)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "config.json"):
        if (out / "st" / f).exists():
            shutil.copy(out / "st" / f, out / f)
    sha = hashlib.sha256((out / "onnx" / "model.onnx").read_bytes()).hexdigest()[:12]
    tm = out / "train_meta.json"
    qpre = json.loads(tm.read_text())["query_prefix"] if tm.exists() else query_prefix(args)
    meta = {"format": "quiver-dense-v1", "model_file": "onnx/model.onnx", "pooling": pooling, "normalize": True,
            "dim": int(enc.config.hidden_size), "query_prefix": qpre, "doc_prefix": "", "sha": sha}
    (out / "quiver_model.json").write_text(json.dumps(meta, indent=1))
    # Parity: the exported graph through Quiver's own loader against the torch model.
    from quiver.retrieval.dense import FastEmbedder

    texts = ["find movies directed by Nolan", "spotify add track to playlist\nAdd one or more items"]
    o = np.asarray(FastEmbedder(str(out)).embed_documents(texts))
    t = st.encode(texts, normalize_embeddings=True)
    print(f"exported {out}  (onnx sha {sha}, max |quiver loader - torch| = {np.abs(o - t).max():.2e})")


# ----------------------------------------------------------------------------- evaluate

DEV_TASKS = ["restgpt-tmdb", "restgpt-spotify", "taskbench-daily", "ultratool", "apigen"]
HELDOUT_TASKS = ["toolbench"]


def _toolret_task(args, task):
    from toolret_eval import load

    recs, queries = load(Path(args.eval_data), task, args.eval_limit, 7)
    if task == "toolbench" and args.toolbench_corpus and len(recs) > args.toolbench_corpus:
        # Every tool the sampled requests need, plus seeded random distractors up to the size.
        gold = {i for _, n in queries for i in n}
        keep = [r for r in recs if r.source_id in gold]
        rest = [r for r in recs if r.source_id not in gold]
        random.Random(7).shuffle(rest)
        recs = keep + rest[: args.toolbench_corpus - len(keep)]
    return recs, queries


def _eval_model(args, model: str, tasks: list[str]) -> dict:
    import numpy as np
    from toolret_eval import score

    from quiver.catalog import Catalog
    from quiver.evals import HELDOUT, run
    from quiver.evals_blind import BLIND
    from quiver.planner import Planner
    from quiver.retrieval.dense import DenseIndex, FastEmbedder
    from quiver.retrieval.hybrid import HybridRetriever

    emb = FastEmbedder(model, cache_dir=str(Path(args.eval_data) / "fe"))
    res: dict = {"model": model, "tasks": {}}
    for task in tasks:
        recs, queries = _toolret_task(args, task)
        cat = Catalog()
        for r in recs:
            cat.add(r)
        by_q = {r.qualified: r.source_id for r in recs}
        dense = DenseIndex(emb)
        hy = HybridRetriever(dense)
        t0 = time.time()
        hy.build(recs)
        index_s = time.time() - t0
        planner = Planner(cat, hy)
        row = {"requests": len(queries), "tools": len(recs), "index_seconds": round(index_s, 1)}
        def dense_top(q, k, dense=dense):
            return [x for x, _ in dense.search(q, k)]

        def quiver_top(q, k, planner=planner):
            return [p.tool for p in planner.plan(q, max_tools=k)]

        for label, fn in (("dense", dense_top), ("quiver", quiver_top)):
            lat = []
            for k in (10, 5):  # k=10 first: every request is embedded cold there, so that pass is timed
                comp = rec = 0.0
                for q, need in queries:
                    if k == 10:
                        dense._qcache.pop(q, None)
                    t1 = time.perf_counter()
                    got = [by_q[x] for x in fn(q, k)]
                    if k == 10:
                        lat.append((time.perf_counter() - t1) * 1000)
                    c, r = score(got, need)
                    comp += c
                    rec += r
                row[f"{label}_complete@{k}"] = round(comp / len(queries), 4)
                row[f"{label}_recall@{k}"] = round(rec / len(queries), 4)
            row[f"{label}_ms_p50"] = round(float(np.percentile(lat, 50)), 1)
            row[f"{label}_ms_p95"] = round(float(np.percentile(lat, 95)), 1)
        res["tasks"][task] = row
        print(f"  {model[-40:]:40} {task:16} " + " ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    # Quiver's own blind set and dev set (multi-step tasks over the demo fleet, k=8), as `quiver eval --dense`.
    for name, tasks_ in (("blind", BLIND), ("heldout_dev", HELDOUT)):
        sc = run(8, HybridRetriever(DenseIndex(emb)), tasks_, True, True)[-1]
        res[name] = {"complete@8": round(sc.complete, 4), "recall@8": round(sc.recall, 4), "tasks": len(tasks_)}
        print(f"  {model[-40:]:40} {name:16} complete@8={sc.complete:.1%} recall@8={sc.recall:.1%}", flush=True)
    return res


def evaluate(args) -> None:
    tasks = [t for t in (args.eval_tasks.split(",") if args.eval_tasks else DEV_TASKS + HELDOUT_TASKS) if t]
    models = [str(Path(args.model_dir))] + ([] if args.no_baseline else [args.baseline])
    results = {"settings": {"limit_per_task": args.eval_limit, "toolbench_corpus": args.toolbench_corpus or "full",
                            "dev_tasks": DEV_TASKS, "heldout_tasks": HELDOUT_TASKS, "sample_seed": 7},
               "models": [_eval_model(args, m, tasks) for m in models]}
    tm = Path(args.model_dir) / "train_meta.json"
    if tm.exists():
        results["training"] = {k: v for k, v in json.loads(tm.read_text()).items() if k != "log"}
    out = Path(args.results or Path(args.model_dir) / "results.json")
    out.write_text(json.dumps(results, indent=1))
    # Markdown summary: quiver planner complete@5 / @10 per task, per model.
    print("\n| task | " + " | ".join(f"{Path(m['model']).name} c@5 / c@10" for m in results["models"]) + " |")
    print("|---|" + "---|" * len(results["models"]))
    for t in tasks:
        cells = [f"{m['tasks'][t]['quiver_complete@5']:.1%} / {m['tasks'][t]['quiver_complete@10']:.1%}"
                 for m in results["models"]]
        print(f"| {t} | " + " | ".join(cells) + " |")
    for b in ("blind", "heldout_dev"):
        print(f"| {b} (c@8) | " + " | ".join(f"{m[b]['complete@8']:.1%}" for m in results["models"]) + " |")
    print(f"\nwrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "train", "export", "eval", "all"],
                    help="all = prepare, train, export, eval")
    g = ap.add_argument_group("paths")
    g.add_argument("--data-dir", default=".cache/train_data")
    g.add_argument("--eval-data", default=".cache/toolret", help="ToolRet eval parquet files (q_*.parquet, tools_*.parquet)")
    g.add_argument("--model-dir", default=None, help="output dir (default .cache/models/quiver-tool-<base>)")
    g.add_argument("--results", default=None, help="results JSON path (default <model-dir>/results.json)")
    g = ap.add_argument_group("data")
    g.add_argument("--n", type=int, default=24000, help="rows sampled, split evenly across ToolBench/APIGen; 0 = all")
    g.add_argument("--n-val", type=int, default=500)
    g.add_argument("--n-train", type=int, default=10**9, help="cap on training rows used by the train stage")
    g.add_argument("--max-pos", type=int, default=6)
    g.add_argument("--negs", type=int, default=3, help="BM25 hard negatives per request")
    g.add_argument("--bm25-depth", type=int, default=20)
    g = ap.add_argument_group("model and training")
    g.add_argument("--base", default="Snowflake/snowflake-arctic-embed-s",
                   help="sentence-transformers base model (xs/s/m arctic, bge-small known and pinned)")
    g.add_argument("--query-prefix", default=None, help="query instruction (default: the base model's own)")
    g.add_argument("--device", default="auto", help="auto | cuda | cpu")
    g.add_argument("--bs", type=int, default=32, help="requests per batch (in-batch negatives grow with it)")
    g.add_argument("--lr", type=float, default=3e-5)
    g.add_argument("--tau", type=float, default=0.05)
    g.add_argument("--epochs", type=int, default=1)
    g.add_argument("--q-len", type=int, default=128)
    g.add_argument("--d-len", type=int, default=160)
    g.add_argument("--fp16", action="store_true", help="mixed precision on CUDA (off by default: GTX 16xx NaNs)")
    g.add_argument("--grad-checkpointing", default="on", choices=["on", "off"],
                   help="off is ~30%% faster if your batch fits without it")
    g.add_argument("--attn-dropout", type=float, default=0.0, help="attention-probability dropout (0 = fused SDPA)")
    g.add_argument("--threads", type=int, default=4, help="CPU threads when training on CPU")
    g.add_argument("--save-every", type=int, default=200, help="checkpoint every N steps (resume is automatic)")
    g.add_argument("--fresh", action="store_true", help="delete an existing checkpoint and start over")
    g.add_argument("--chunk", type=int, default=48, help="texts per forward pass (length-sorted); same loss")
    g.add_argument("--log-every", type=int, default=20)
    g.add_argument("--seed", type=int, default=13)
    g = ap.add_argument_group("evaluation")
    g.add_argument("--eval-tasks", default=None, help="comma list (default: dev sets + held-out toolbench)")
    g.add_argument("--eval-limit", type=int, default=200, help="requests per ToolRet task")
    g.add_argument("--toolbench-corpus", type=int, default=0,
                   help="0 = ToolBench's full 13.9k-tool corpus; N = gold tools + seeded distractors up to N")
    g.add_argument("--baseline", default="snowflake/snowflake-arctic-embed-m", help="model to compare against")
    g.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()
    if args.model_dir is None:
        args.model_dir = f".cache/models/quiver-tool-{args.base.split('/')[-1].replace('snowflake-arctic-embed-', 'arctic-')}"
    if args.stage in ("prepare", "all"):
        prepare(args)
    if args.stage in ("train", "all"):
        train(args)
    if args.stage in ("export", "all"):
        export(args)
    if args.stage in ("eval", "all"):
        evaluate(args)


if __name__ == "__main__":
    main()
