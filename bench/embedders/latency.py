"""Single-query CPU latency (batch of 1, after warm-up) for each model, run one model at a time.

python latency.py arctic-m qwen3-0.6b-Q opentoolsearch-0.6b ...
A key ending in "+dq" loads the sentence-transformers model and applies torch dynamic int8
quantisation to its Linear layers (a stand-in for an int8 ONNX export of the same network).
Also times arctic-m in the same process before each model, so the ratio survives a busy machine.
"""
import json, os, sys, time
import numpy as np
from common import demo
from eval import Emb, OUT, RES


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def bench(emb, texts):
    for t in texts[:5]:
        emb.queries([t], bs=1)
    ts = []
    for t in texts:
        _sync(); t0 = time.perf_counter(); emb.queries([t], bs=1); _sync()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.percentile(ts, 50)), float(np.percentile(ts, 95))


def main():
    _, _, qs = demo(False)
    texts = [q for q, _ in qs][:60]
    ref = Emb("arctic-m")
    for key in sys.argv[1:]:
        quant = key.endswith("+dq")
        emb = Emb(key.removesuffix("+dq"))
        if quant:
            import torch
            emb.m = torch.ao.quantization.quantize_dynamic(emb.m, {torch.nn.Linear}, dtype=torch.qint8)
        r50, r95 = bench(ref, texts)
        p50, p95 = bench(emb, texts)
        load = float(open("/proc/loadavg").read().split()[0])
        res = {"p50_ms": p50, "p95_ms": p95, "ref_arctic_p50_ms": r50, "ref_arctic_p95_ms": r95, "loadavg_1m": load}
        p = OUT / RES / key / ("latency_cuda.json" if os.environ.get("EVAL_DEVICE") == "cuda" else "latency.json"); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res)); print(key, res, flush=True)
        del emb


if __name__ == "__main__":
    main()
