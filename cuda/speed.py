"""Inference-speed control: the untouched BF16 model, and what each compressed
format adds on top.

Measures, for the BF16 model on the GPU: prefill time for a 512-token prompt, and
the time per generated token (batch 1, greedy, KV cache). DF11-style formats
decompress every weight before using it on each forward pass, so their time per
token is estimated as the BF16 step time plus the decompression time of the whole
model, as measured by bench.py on the same GPU. That estimate is labelled as such.

INT8 and FP8 speeds are not measured: the perplexity test simulates them
(dequantized to BF16), and their real speed depends on dedicated kernels.

    python speed.py --model DIR --bench results/X.json --sizes results/Y.json --out results/Z.json
"""
import argparse, json, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", required=True, help="bench.py results with --m4")
    ap.add_argument("--sizes", required=True, help="sizes.py results")
    # the sibling repos: two levels up, or one in the pre-2026-10-04 layout that pod/ uses
    text = next((p / "mantissa_compression/data/wikitext2_test.txt" for p in Path(__file__).resolve().parents[1:3] if (p / "mantissa_compression").is_dir()),
           Path(__file__).resolve().parents[2] / "mantissa_compression/data/wikitext2_test.txt")
    ap.add_argument("--text", default=str(text))
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    weights_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
    ids = tok(Path(a.text).read_text()[:20000], return_tensors="pt").input_ids[:, :512].to("cuda")

    with torch.no_grad():
        model(ids)                                             # warm-up
        prefill = sorted(timed(lambda: model(ids))[0] for _ in range(a.repeat))[a.repeat // 2]
        gen_times = []
        for _ in range(a.repeat):
            t, out = timed(lambda: model.generate(ids, max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens,
                                                  do_sample=False, use_cache=True))
            gen_times.append(t)
        gen = sorted(gen_times)[a.repeat // 2]
    # generate(n) is the prefill plus n - 1 decode steps (the prefill yields the first token).
    step_ms = (gen - prefill) / (a.new_tokens - 1) * 1e3

    bench = json.loads(Path(a.bench).read_text())["summary"]
    sizes = json.loads(Path(a.sizes).read_text())
    decode = {"df11": bench["total_ms"]["df11"], "idx8": bench["total_ms"]["idx8"],
              "m4+idx8": bench.get("m4_total_ms")}
    rows = {"bf16 (control)": {"ms_per_token": step_ms, "decompress_ms": 0.0,
                               "weights_GB": weights_gb, "measured": True}}
    size_key = {"df11": "df11", "idx8": "idx8", "m4+idx8": "m4+idx8"}
    for k, d in decode.items():
        if d is None:
            continue
        s = sizes[size_key[k]]
        rows[k] = {"ms_per_token": step_ms + d, "decompress_ms": d,
                   "weights_GB": s["unit_bytes"] / 1e9 + s["uncompressed_other_bytes"] / 1e9,
                   "measured": False, "note": "BF16 step + whole-model decompression (estimate)"}
    for r in rows.values():
        r["tokens_per_s"] = 1e3 / r["ms_per_token"]
    res = {"gpu": torch.cuda.get_device_name(), "model": a.model, "prompt_tokens": int(ids.shape[1]),
           "new_tokens": a.new_tokens, "prefill_ms_bf16": prefill * 1e3, "variants": rows,
           "not_measured": "INT8/FP8 speed: simulated in the accuracy test; real speed needs dedicated kernels"}
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
