"""End-to-end generation speed: the BF16 model against the compressed runtime in
several configurations, measured, not estimated. Every configuration must produce
exactly the reference tokens (greedy), since its weights are bit-identical.

    python e2e.py --source DIR --df11 DIR --idx8 DIR --out results/X.json

For a mixture-of-experts model the control runs transformers' "eager" experts,
which the runtime reproduces exactly; --also-default adds a speed-only row for
the default experts implementation.
"""
import argparse, gc, json, time
from pathlib import Path

import cupy as cp
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from runtime import CompressedModel

TEXT = Path(__file__).resolve().parent.parent / "mantissa_compression/data/wikitext2_test.txt"


def measure(model, ids, new, repeat, stream=None):
    def run(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.cuda.stream(stream or torch.cuda.current_stream()):
            out = model.generate(ids, max_new_tokens=n, min_new_tokens=n, do_sample=False, use_cache=True)
        torch.cuda.synchronize()
        return time.perf_counter() - t, out
    with torch.no_grad():
        run(4)                                              # warm-up
        prefill = sorted(run(1)[0] for _ in range(repeat))[repeat // 2]
        gens = [run(new) for _ in range(repeat)]
    gen = sorted(g[0] for g in gens)[repeat // 2]
    return {"prefill_ms": prefill * 1e3, "ms_per_token": (gen - prefill) / (new - 1) * 1e3,
            "tokens": gens[0][1][0, ids.shape[1]:].tolist()}


def free():
    gc.collect()
    torch.cuda.empty_cache()
    cp.get_default_memory_pool().free_all_blocks()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--df11")
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--prompt", type=int, default=512)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--cache-gb", type=float, nargs="*", default=[0.25, 0.5],
                    help="default configs' cache budgets, as fractions of the BF16 weight size")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--configs", nargs="*", help='e.g. idx8 idx8+pipelined idx8+pipelined+cache0.25 '
                    'idx8+fullembed (decode the whole embedding) idx8+loop (MoE: eager expert loop) '
                    'idx8+v2 (kernel v2 instead of v3)')
    ap.add_argument("--only", nargs="*", help="run only configs whose name contains one of these")
    ap.add_argument("--control", type=Path,
                    help="reuse a control saved by an earlier run (its row and tokens), if it exists")
    ap.add_argument("--experts-impl", help="transformers experts implementation for the control (MoE)")
    ap.add_argument("--also-default", action="store_true",
                    help="MoE: also time BF16 with the default experts implementation")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.source)
    ids = tok(TEXT.read_text()[:40000], return_tensors="pt").input_ids[:, : a.prompt].cuda()
    rows = {}

    if a.control and a.control.exists():
        saved = json.loads(a.control.read_text())
        assert saved["prompt_tokens"] == int(ids.shape[1]) and saved["new"] == a.new
        rows["bf16 (control)"], reference, bf16_bytes = saved["row"], saved["tokens"], saved["bf16_bytes"]
        print("bf16 (reused)", json.dumps(rows["bf16 (control)"]), flush=True)
    else:
        torch.cuda.reset_peak_memory_stats()
        kw = {"experts_implementation": a.experts_impl} if a.experts_impl else {}
        ref = AutoModelForCausalLM.from_pretrained(a.source, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
        bf16_bytes = sum(p.numel() * p.element_size() for p in ref.parameters())
        r = measure(ref, ids, a.new, a.repeat)
        reference = r.pop("tokens")
        rows["bf16 (control)"] = {**r, "gpu_peak_GB": torch.cuda.max_memory_allocated() / 1e9,
                                  "weights_GB": bf16_bytes / 1e9, "same_tokens": True}
        print("bf16", json.dumps(rows["bf16 (control)"]), flush=True)
        if a.control:
            a.control.write_text(json.dumps({"row": rows["bf16 (control)"], "tokens": reference,
                                             "bf16_bytes": bf16_bytes, "prompt_tokens": int(ids.shape[1]),
                                             "new": a.new}))
        for t in list(ref.parameters()) + list(ref.buffers()):
            t.data = torch.empty(0, dtype=t.dtype)   # device_map hooks may keep the model alive
        del ref
        free()
    if a.also_default:
        torch.cuda.reset_peak_memory_stats()
        ref = AutoModelForCausalLM.from_pretrained(a.source, dtype=torch.bfloat16).cuda().eval()
        r = measure(ref, ids, a.new, a.repeat)
        toks = r.pop("tokens")
        rows["bf16, default experts (speed only)"] = {**r, "gpu_peak_GB": torch.cuda.max_memory_allocated() / 1e9,
                                                      "same_tokens": toks == reference,
                                                      "experts_impl": ref.config._experts_implementation}
        print("bf16 default", json.dumps(rows["bf16, default experts (speed only)"]), flush=True)
        del ref
        free()

    configs = a.configs or (["df11", "idx8", "df11+pipelined", "idx8+pipelined"]
                            + [f"idx8+pipelined+cache{f}" for f in a.cache_gb])
    for name in configs:
        fmt, *opts = name.split("+")
        pipe = "pipelined" in opts
        cache = next((float(o[5:]) * bf16_bytes / 1e9 for o in opts if o.startswith("cache")), 0.0)
        kw = {"experts": "loop" if "loop" in opts else "grouped", "embed_rows": "fullembed" not in opts,
              "kernel": 2 if "v2" in opts else 3}
        if a.only and not any(o in name for o in a.only) or (fmt == "df11" and not a.df11):
            continue
        torch.cuda.reset_peak_memory_stats()
        cm = CompressedModel(a.source, a.df11 if fmt == "df11" else a.idx8, fmt, pipeline=pipe, cache_gb=cache, **kw)
        r = measure(cm.model, ids, a.new, a.repeat, cm.compute_stream if pipe else None)
        toks = r.pop("tokens")
        rows[name] = {**r, "gpu_peak_GB": torch.cuda.max_memory_allocated() / 1e9,
                      "compressed_GB": cm.compressed_bytes() / 1e9, "cached_units": len(cm.cached),
                      "total_GB": torch.cuda.max_memory_allocated() / 1e9 + cm.compressed_bytes() / 1e9,
                      "same_tokens": toks == reference, "cache_GB": cache,
                      "experts_impl": cm.model.config._experts_implementation if cm.moe else None,
                      **({"experts": dict(cm.expert_stats)} if cm.moe else {}),
                      "first_divergence": next((i for i, (x, y) in enumerate(zip(toks, reference)) if x != y), None)}
        print(name, json.dumps(rows[name]), flush=True)
        del cm
        free()

    base = rows["bf16 (control)"]["ms_per_token"]
    for v in rows.values():
        v["tokens_per_s"] = 1e3 / v["ms_per_token"]
        v["slowdown_vs_bf16"] = v["ms_per_token"] / base
    res = {"gpu": torch.cuda.get_device_name(), "source": a.source, "prompt_tokens": int(ids.shape[1]),
           "experts_impl_control": a.experts_impl,
           "new_tokens": a.new, "configs": rows}
    print(json.dumps({k: {"ms_per_token": round(v["ms_per_token"], 2), "x": round(v["slowdown_vs_bf16"], 2),
                          "same": v["same_tokens"]} for k, v in rows.items()}, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
