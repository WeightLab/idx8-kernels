"""m3 against idx8 v4 on the GPU, unit by unit (layers of a dense Qwen3):

- sizes: m3 (m3.size_bytes) against the df11pack idx8 unit;
- full decode: m3 and v4 (768 threads), both checked bit for bit against the source;
- fused matvec: FusedM3 against FusedMatvec2 (their outputs must be the same bits:
  same sums, same order), against a float64 reference, and against cuBLAS; a
  sign-flip mutant must fail the reference check.

    python bench_m3.py --idx8 DIR --source DIR [--layers 0 1 2 ...] [--out results/X.json]
"""
import argparse, json, platform, time
from pathlib import Path

import cupy as cp
import numpy as np
import torch
import torch.nn.functional as F

import m3
from kernels import FusedMatvec2, Idx8Unit, time_kernel
from kernels_m3 import FusedM3, M3Unit
from units import IDX8_FIELDS, Dir, idx8_index, load_unit, words_be

ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
TOL = 2 ** -8


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--layers", type=int, nargs="*", default=list(range(8)))
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    i8, src = Dir(a.idx8), Dir(a.source)
    torch.manual_seed(0)
    xs, rows, mutant = {}, [], None
    for li in a.layers:
        u = f"model.layers.{li}"
        t0 = time.time()
        names = [f"{u}.{x}.weight" for x in ATTRS]
        w_np = np.concatenate([src.read(n).view("<u2") for n in names])
        enc = m3.encode(w_np)
        t_enc = time.time() - t0
        g3 = M3Unit(enc)
        t = load_unit(i8, u, IDX8_FIELDS)
        g4 = Idx8Unit(t, idx8_index(t), words_be(t["encoded_exponent"]), version=4, threads=768, syms=3)
        want = cp.asarray(w_np)
        ok3 = bool(cp.array_equal(g3.decode(), want))
        ok4 = bool(cp.array_equal(g4.decode(), want))
        ws = [torch.from_numpy(src.read(n).view(np.int16).copy()).view(torch.bfloat16)
              .reshape(src.index[n][3]["shape"]).cuda() for n in names]
        for w in ws:
            xs.setdefault(w.shape[1], torch.randn(w.shape[1], dtype=torch.bfloat16, device="cuda"))
        f3, f2, first = [], [], 0
        for w in ws:
            f3.append(FusedM3(g3, first, w.shape[0], w.shape[1]))
            f2.append(FusedMatvec2(g4, first, w.shape[0], w.shape[1]))
            first += w.numel() // 64
        offs = np.cumsum([0] + [w.shape[0] for w in ws])
        y3 = torch.empty(int(offs[-1]), dtype=torch.bfloat16, device="cuda")
        y2 = torch.empty_like(y3)

        def run(fs, y, flip=False):
            for f, w, o in zip(fs, ws, offs):
                f(xs[w.shape[1]].data_ptr(), y[int(o):].data_ptr(), flip_sign=flip)
        run(f3, y3)
        run(f2, y2)
        ref = torch.cat([w.double() @ xs[w.shape[1]].double() for w in ws])
        scale = ref.abs().max().item()
        err3 = (y3.double() - ref).abs().max().item() / scale
        same_bits = bool(torch.equal(y3.view(torch.int16), y2.view(torch.int16)))
        if mutant is None:
            run(f3, y3, flip=True)
            mutant = bool((y3.double() - ref).abs().max().item() / scale > TOL)
            run(f3, y3)

        def cublas():
            for w in ws:
                F.linear(xs[w.shape[1]].view(1, -1), w)
        ms = {"m3_decode": time_kernel(g3.decode, a.repeat)[0], "v4_decode": time_kernel(g4.decode, a.repeat)[0],
              "m3_fused": time_kernel(lambda: run(f3, y3), a.repeat)[0],
              "v2_fused": time_kernel(lambda: run(f2, y2), a.repeat)[0],
              "cublas": time_kernel(cublas, a.repeat)[0]}
        sz = m3.size_bytes(enc)
        row = {"unit": u, "weights": int(w_np.size), "m3_bytes": sum(sz.values()),
               "idx8_bytes": int(sum(t[k].size for k in IDX8_FIELDS)), "max_code_len": int(enc["code_len"].max()),
               "escapes": int(enc["esc_blocks"].size), "decode_bit_identical": {"m3": ok3, "v4": ok4},
               "fused_same_bits_as_v2": same_bits, "fused_rel_err": err3, "ms": ms,
               "encode_seconds": round(t_enc, 1)}
        rows.append(row)
        print(f"{u:18s} m3/idx8 size {row['m3_bytes'] / row['idx8_bytes'] - 1:+.3%}  decode m3 {ms['m3_decode']:.3f} "
              f"v4 {ms['v4_decode']:.3f}  fused m3 {ms['m3_fused']:.3f} v2 {ms['v2_fused']:.3f} cuBLAS {ms['cublas']:.3f} ms  "
              f"ok={ok3 and ok4} same={same_bits} err={err3:.1e}", flush=True)
        ws.clear()
        del g3, g4, want
        cp.get_default_memory_pool().free_all_blocks()
        torch.cuda.empty_cache()
    tot = {k: sum(r["ms"][k] for r in rows) for k in rows[0]["ms"]}
    summary = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"), "torch": torch.__version__,
               "cupy": cp.__version__, "python": platform.python_version(), "layers": a.layers,
               "weights": sum(r["weights"] for r in rows),
               "m3_vs_idx8_size_pct": (sum(r["m3_bytes"] for r in rows) / sum(r["idx8_bytes"] for r in rows) - 1) * 100,
               "all_decode_bit_identical": all(all(r["decode_bit_identical"].values()) for r in rows),
               "all_fused_same_bits_as_v2": all(r["fused_same_bits_as_v2"] for r in rows),
               "max_fused_rel_err": max(r["fused_rel_err"] for r in rows), "mutant_caught": mutant,
               "total_ms": tot,
               "m3_decode_over_v4": tot["m3_decode"] / tot["v4_decode"],
               "m3_fused_over_v2_fused": tot["m3_fused"] / tot["v2_fused"],
               "m3_fused_over_cublas": tot["m3_fused"] / tot["cublas"]}
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
