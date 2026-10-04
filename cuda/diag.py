"""Why does pipelining not help? Profile decode steps of the compressed runtime and
measure, from the GPU kernel timeline: decompression time, compute time, and how
much of them overlap.

    python diag.py --source DIR --idx8 DIR
"""
import argparse, json, time

import torch
from torch.profiler import ProfilerActivity, profile

from e2e import TEXT, free
from runtime import CompressedModel
from transformers import AutoConfig, AutoTokenizer


def step_ms(model, ids, stream, n=16):
    """Median wall time of one generation step (batch 1, KV cache of the prompt)."""
    with torch.no_grad(), torch.cuda.stream(stream):
        out = model(ids, use_cache=True)
        past, tok = out.past_key_values, out.logits[:, -1:].argmax(-1)
        times = []
        for _ in range(n):
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = model(tok, past_key_values=past, use_cache=True)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
            past, tok = out.past_key_values, out.logits[:, -1:].argmax(-1)
    return sorted(times)[n // 2] * 1e3, past, tok


def timeline(model, past, tok, stream):
    with torch.no_grad(), torch.cuda.stream(stream), profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.cuda.synchronize()
        model(tok, past_key_values=past, use_cache=True)
        torch.cuda.synchronize()
    ks = [e for e in prof.events() if e.device_type.name == "CUDA" and e.time_range.end > e.time_range.start]
    dec = [(e.time_range.start, e.time_range.end) for e in ks if "decode" in e.name]
    comp = [(e.time_range.start, e.time_range.end) for e in ks if "decode" not in e.name and "Memcpy" not in e.name]

    def union(iv):
        iv, tot, cur = sorted(iv), 0, None
        for s, e in iv:
            if cur is None or s > cur[1]:
                if cur: tot += cur[1] - cur[0]
                cur = [s, e]
            else:
                cur[1] = max(cur[1], e)
        return tot + (cur[1] - cur[0] if cur else 0)
    span = max(e for _, e in dec + comp) - min(s for s, _ in dec + comp)
    d, c, both = union(dec), union(comp), union(dec + comp)
    return {"span_ms": span / 1e3, "decode_busy_ms": d / 1e3, "compute_busy_ms": c / 1e3,
            "overlap_ms": (d + c - both) / 1e3, "gpu_idle_ms": (span - both) / 1e3,
            "decode_kernels": len(dec), "compute_kernels": len(comp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.source)
    ids = tok(TEXT.read_text()[:40000], return_tensors="pt").input_ids[:, :512].cuda()
    rows = {}
    configs = [("sync", False, 0.0), ("pipelined", True, 0.0)]
    # The runtime caches no unit of a mixture-of-experts model (its cache is for
    # experts, and only in the "loop" mode), so there the compute-only row would
    # still decode everything: run it for dense models only.
    if not getattr(AutoConfig.from_pretrained(a.source), "num_experts", 0):
        configs.insert(0, ("all cached (compute only)", True, 100.0))
    for name, pipe, cache in configs:
        cm = CompressedModel(a.source, a.idx8, "idx8", pipeline=pipe, cache_gb=cache)
        stream = cm.compute_stream if pipe else torch.cuda.current_stream()
        ms, past, t = step_ms(cm.model, ids, stream)
        rows[name] = {"step_ms": ms, **timeline(cm.model, past, t, stream)}
        print(name, json.dumps(rows[name]), flush=True)
        del cm, past
        free()
    if a.out:
        open(a.out, "w").write(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
