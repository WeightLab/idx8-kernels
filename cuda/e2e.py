"""End-to-end generation speed: the BF16 model against the compressed runtime in
several configurations, measured, not estimated. Each row records whether it produced
exactly the reference tokens (greedy); with bit-identical weights it should, except
the fused configurations, whose sums are rounded differently from cuBLAS'.

    python e2e.py --source DIR --df11 DIR --idx8 DIR --out results/X.json

For a mixture-of-experts model the control runs transformers' "eager" experts,
which the runtime reproduces exactly; --also-default adds a speed-only row for
the default experts implementation.

Configurations with "graph" (e.g. bf16+graph, idx8+pipelined+graph) run the
generation loop of measure_graph instead of generate(): a static KV cache and one
decode step captured as a CUDA graph and replayed per token. Their tokens are
checked against bf16+graph when it ran first and succeeded, else against the
eager control; each row names its reference ("compared_with").
"""
import argparse, gc, json, time
from pathlib import Path

import cupy as cp
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from runtime import CompressedModel

# the sibling repos: two levels up, or one in the pre-2026-10-04 layout that pod/ uses
TEXT = next((p / "mantissa_compression/data/wikitext2_test.txt" for p in Path(__file__).resolve().parents[1:3] if (p / "mantissa_compression").is_dir()),
            Path(__file__).resolve().parents[2] / "mantissa_compression/data/wikitext2_test.txt")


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


def measure_graph(model, ids, new, repeat, graph=True):
    """Greedy generation of `new` tokens with a static cache: the prompt as one
    eager forward, then each token by replaying one captured decode step (argmax,
    position and token bookkeeping included, so a token costs one graph launch).
    graph=False runs the same steps eagerly (for testing without a GPU)."""
    dev, L = ids.device, ids.shape[1]
    cache = StaticCache(config=model.config, max_cache_len=L + new)
    tok = torch.zeros(1, 1, dtype=torch.long, device=dev)
    pos = torch.zeros(1, dtype=torch.long, device=dev)
    toks = torch.zeros(new, dtype=torch.long, device=dev)
    prompt_pos = torch.arange(L, device=dev)

    def prefill():
        cache.reset()
        logits = model(input_ids=ids, past_key_values=cache, cache_position=prompt_pos, use_cache=True).logits
        tok.copy_(logits[:, -1].argmax(-1, keepdim=True))
        pos.fill_(L)
        toks.zero_()
        toks[0] = tok[0, 0]

    def step():
        logits = model(input_ids=tok, past_key_values=cache, cache_position=pos, use_cache=True).logits
        tok.copy_(logits[:, -1].argmax(-1, keepdim=True))
        pos.add_(1)
        toks.index_copy_(0, pos - L, tok.view(1))

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    with torch.no_grad():
        run_step = step
        if graph:
            prefill()
            # Warm-up (lazy initialisation, cuBLAS workspaces) on a side stream, as
            # capture requires; it advances the state, which prefill() resets.
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    step()
            torch.cuda.current_stream().wait_stream(side)
            prefill()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                step()
            run_step = g.replay
        prefills, gens = [], []
        for _ in range(repeat + 1):              # the first is a warm-up
            sync()
            t0 = time.perf_counter()
            prefill()
            sync()
            t1 = time.perf_counter()
            for _ in range(new - 1):
                run_step()
            sync()
            t2 = time.perf_counter()
            prefills.append(t1 - t0)
            gens.append(t2 - t1)
        out = toks.tolist()
    prefills, gens = sorted(prefills[1:]), sorted(gens[1:])
    return {"prefill_ms": prefills[repeat // 2] * 1e3, "ms_per_token": gens[repeat // 2] / (new - 1) * 1e3,
            "tokens": out, "graph": graph}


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
                    'idx8+v2 (kernel v2 instead of v3) idx8+v4+fused+graph (fused decode + matvec, variant 4; '
                    '+fused2: variant 2, the default before 2026-09-29; +fused5: variant 5, persistent with prefetch, opt-in; its knobs: '
                    '+h5np +h5m2/+h5m3/+h5m4 +h5pair +h5cdef (the driver\'s carveout) +h5tiles; '
                    'decode kernel v4 for small shared memory: +x_g +x_d +x_gd, and +t<threads> (default 512))')
    ap.add_argument("--only", nargs="*", help="run only configs whose name contains one of these")
    ap.add_argument("--control", type=Path,
                    help="reuse a control saved by an earlier run (its row and tokens), if it exists")
    ap.add_argument("--control-only", action="store_true",
                    help="run and save the control (--control), then stop: lets a large control run in its "
                         "own process, so its memory is surely released before the idx8 configs")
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
        if a.control_only:
            assert a.control, "--control-only needs --control FILE"
            return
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

    def save(rows):
        """Every row as soon as it exists (norm 1.2); the final write adds ratios."""
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "source": a.source,
                                         "prompt_tokens": int(ids.shape[1]), "new_tokens": a.new,
                                         "partial": True, "configs": rows}, indent=1))

    graph_ref = None
    configs = a.configs or (["df11", "idx8", "df11+pipelined", "idx8+pipelined"]
                            + [f"idx8+pipelined+cache{f}" for f in a.cache_gb])
    all_tokens = {}                             # config -> its generated tokens
    for name in configs:
        fmt, *opts = name.split("+")
        pipe = "pipelined" in opts
        graph = "graph" in opts
        cache = next((float(o[5:]) * bf16_bytes / 1e9 for o in opts if o.startswith("cache")), 0.0)
        kernel = next((int(o[1]) for o in opts if o in ("v2", "v3", "v4", "v4s4")), 3)
        kw = {"experts": "loop" if "loop" in opts else "grouped", "embed_rows": "fullembed" not in opts,
              "kernel": kernel, "syms": 4 if "v4s4" in opts else 3, "graph": graph,
              "fused": 5 if "fused5" in opts else 3 if "fused3" in opts else 2 if "fused2" in opts else 4 if "fused" in opts else 0}
        for o in opts:                          # v4 for small shared memory (kernels.py v4x) and its threads
            if o in ("x_g", "x_d", "x_gd", "x_h", "x_gh"): kw["v4x"] = o[2:]
            elif o.startswith("t") and o[1:].isdigit(): kw["threads"] = int(o[1:])
        h5 = {}                                 # variant 5 knobs: h5np (no prefetch), h5m2/h5m3/h5m4, h5pair, h5cdef, h5tiles
        for o5 in opts:
            if o5 == "h5np": h5["prefetch"] = 0
            elif o5 in ("h5m2", "h5m3", "h5m4"): h5["minb"] = int(o5[3])
            elif o5 == "h5pair": h5["pair"] = 1
            elif o5 == "h5cdef": h5["carveout"] = None
            elif o5 == "h5tiles": h5["persistent"] = False
            elif o5.startswith("h5"): raise SystemExit(f"unknown variant 5 knob {o5}")
        if h5:
            kw["h5"] = h5
        if a.only and not any(o in name for o in a.only) or (fmt == "df11" and not a.df11):
            continue
        torch.cuda.reset_peak_memory_stats()
        if fmt == "bf16":                       # the control again, through measure_graph
            assert graph, "bf16 configs are for the graph loop; the eager control always runs"
            kwc = {"experts_implementation": a.experts_impl} if a.experts_impl else {}
            m = AutoModelForCausalLM.from_pretrained(a.source, dtype=torch.bfloat16, device_map="cuda", **kwc).eval()
            r, err = None, None
            try:
                r = measure_graph(m, ids, a.new, a.repeat)
            except Exception as e:              # recorded, not fatal: later configs still run
                err = repr(e)[:2000]
            # Freed only here, after the except block: a live traceback keeps the
            # failed call's frames, and with them the model, in memory.
            for t in list(m.parameters()) + list(m.buffers()):
                t.data = torch.empty(0, dtype=t.dtype)
            del m
            free()
            if err:
                rows[name] = {"error": err}
                print(name, "FAILED", err, flush=True)
                save(rows)
                continue
            graph_ref = r.pop("tokens")
            all_tokens[name] = graph_ref
            rows[name] = {**r, "gpu_peak_GB": torch.cuda.max_memory_allocated() / 1e9,
                          "same_tokens": graph_ref == reference,
                          "first_divergence": next((i for i, (x, y) in enumerate(zip(graph_ref, reference))
                                                    if x != y), None)}
            print(name, json.dumps(rows[name]), flush=True)
            save(rows)
            continue
        r, err, cm = None, None, None
        try:
            cm = CompressedModel(a.source, a.df11 if fmt == "df11" else a.idx8, fmt, pipeline=pipe,
                                 cache_gb=cache, **kw)
            if graph:
                r = measure_graph(cm.model, ids, a.new, a.repeat)
            else:
                r = measure(cm.model, ids, a.new, a.repeat, cm.compute_stream if pipe else None)
        except Exception as e:
            err = repr(e)[:2000]
        if err:                                 # freed outside the except block, as above
            rows[name] = {"error": err}
            print(name, "FAILED", err, flush=True)
            cm = None
            free()
            save(rows)
            continue
        toks = r.pop("tokens")
        all_tokens[name] = toks
        # Graph rows are checked against the BF16 graph run; where BF16 cannot be
        # captured (MoE with grouped_mm), against the eager control, and the row says so.
        want = graph_ref if graph and graph_ref is not None else reference
        compared_with = "bf16+graph" if graph and graph_ref is not None else "bf16 (control)"
        rows[name] = {**r, "gpu_peak_GB": torch.cuda.max_memory_allocated() / 1e9,
                      "compressed_GB": cm.compressed_bytes() / 1e9, "cached_units": len(cm.cached),
                      "total_GB": torch.cuda.max_memory_allocated() / 1e9 + cm.compressed_bytes() / 1e9,
                      "same_tokens": toks == want, "compared_with": compared_with, "cache_GB": cache, "kernel": kernel if fmt == "idx8" else None, "fused": kw["fused"], "h5": kw.get("h5"),
                      "experts_impl": cm.model.config._experts_implementation if cm.moe else None,
                      **({"experts": dict(cm.expert_stats)} if cm.moe else {}),
                      "first_divergence": next((i for i, (x, y) in enumerate(zip(toks, want)) if x != y), None)}
        print(name, json.dumps(rows[name]), flush=True)
        del cm
        free()
        save(rows)

    base = rows["bf16 (control)"]["ms_per_token"]
    gbase = rows.get("bf16+graph", {}).get("ms_per_token")
    for k, v in rows.items():
        if "error" in v:
            continue
        v["tokens_per_s"] = 1e3 / v["ms_per_token"]
        v["slowdown_vs_bf16"] = v["ms_per_token"] / base
        if gbase and "graph" in k.split("+"):
            v["slowdown_vs_bf16_graph"] = v["ms_per_token"] / gbase
    import platform, transformers
    commit = Path(__file__).with_name("COMMIT")
    res = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"),
           "commit": commit.read_text().strip() if commit.exists() else None,
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "cupy": cp.__version__, "python": platform.python_version()},
           "source": a.source, "prompt_tokens": int(ids.shape[1]),
           "experts_impl_control": a.experts_impl,
           "new_tokens": a.new, "configs": rows,
           "tokens": {"bf16 (control)": reference, **all_tokens}}   # every row's generated tokens
    print(json.dumps({k: {"ms_per_token": round(v["ms_per_token"], 2), "x": round(v["slowdown_vs_bf16"], 2),
                          "same": v["same_tokens"]} if "error" not in v else v for k, v in rows.items()}, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
