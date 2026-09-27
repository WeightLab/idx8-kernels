"""Prototype fused decode + matvec (kernels.py fused_matvec_idx8_v4) against the
cuBLAS batch-1 BF16 matvec, per unit of a dense model (README Result 7).

Correctness: y = W x in float64 from the source weights is the reference; the
fused kernel's largest error, relative to the largest |y|, must stay below 1e-4
(it accumulates in fp32), and cuBLAS' own error (BF16 output) is shown beside it.
A deliberately wrong decode (every sign flipped) must fail the same check.

    python bench_fused.py --idx8 DIR --source DIR [--out results/X.json]
"""
import argparse, json, platform, time
from pathlib import Path

import cupy as cp
import torch
import torch.nn.functional as F

from kernels import FusedMatvec, Idx8Unit, time_kernel
from units import IDX8_FIELDS, Dir, idx8_index, load_unit, words_be

ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
TOL = 1e-4


def names(unit):
    return [f"{unit}.{a}.weight" for a in ATTRS] if unit.startswith("model.layers.") else [f"{unit}.weight"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--units", type=int, default=0)
    ap.add_argument("--threads", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    i8, src = Dir(a.idx8), Dir(a.source)
    units = [u for u in i8.units() if u != "model.embed_tokens"][: a.units or None]
    torch.manual_seed(0)
    xs = {}
    rows = []
    mutant_caught = None
    for u in units:
        t = load_unit(i8, u, IDX8_FIELDS)
        g = Idx8Unit(t, idx8_index(t), words_be(t["encoded_exponent"]), version=4, threads=768, syms=3)
        ws = [torch.frombuffer(bytearray(src.read(n).tobytes()), dtype=torch.bfloat16)
              .reshape(src.index[n][3]["shape"]).cuda() for n in names(u)]
        for w in ws:
            xs.setdefault(w.shape[1], torch.randn(w.shape[1], dtype=torch.bfloat16, device="cuda"))
        fm = FusedMatvec(g, [tuple(w.shape) for w in ws], threads=a.threads)
        fm.bind([xs[w.shape[1]].data_ptr() for w in ws])
        ref = torch.cat([(w.double() @ xs[w.shape[1]].double()) for w in ws])
        scale = ref.abs().max().item()
        y = cp.zeros(fm.rows, cp.float32)
        fm(y)
        err = (torch.from_dlpack(y).double() - ref).abs().max().item() / scale
        cub = torch.cat([F.linear(xs[w.shape[1]].view(1, -1), w).view(-1) for w in ws])
        err_cub = (cub.double() - ref).abs().max().item() / scale
        if mutant_caught is None:
            y.fill(0)
            fm(y, flip_sign=True)
            e_mut = (torch.from_dlpack(y).double() - ref).abs().max().item() / scale
            mutant_caught = bool(e_mut > TOL)
            print(f"mutant (signs flipped): error {e_mut:.3g}, caught={mutant_caught}", flush=True)

        def fused():
            y.fill(0)
            fm(y)

        def cublas():
            for w in ws:
                F.linear(xs[w.shape[1]].view(1, -1), w)
        ms_f, _ = time_kernel(fused, a.repeat)
        ms_c, _ = time_kernel(cublas, a.repeat)
        ms_d, _ = time_kernel(g.decode, a.repeat)
        row = {"unit": u, "weights": g.n, "shapes": [list(w.shape) for w in ws], "fused_ms": ms_f,
               "cublas_matvec_ms": ms_c, "v4_decode_ms": ms_d, "rel_err_fused": err,
               "rel_err_cublas_bf16_out": err_cub, "ok": err < TOL}
        rows.append(row)
        print(f"{u:24s} fused {ms_f:.3f} ms  cuBLAS {ms_c:.3f} ms  v4 decode {ms_d:.3f} ms  "
              f"err {err:.2e} (cuBLAS {err_cub:.2e}) ok={row['ok']}", flush=True)
        ws.clear()
        torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()
    tot = lambda k: sum(r[k] for r in rows)
    summary = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"),
               "torch": torch.__version__, "cupy": cp.__version__, "python": platform.python_version(),
               "threads": a.threads, "units": len(rows), "weights": tot("weights"),
               "all_ok": all(r["ok"] for r in rows), "mutant_caught": mutant_caught,
               "fused_ms": tot("fused_ms"), "cublas_matvec_ms": tot("cublas_matvec_ms"),
               "v4_decode_ms": tot("v4_decode_ms")}
    summary["fused_over_cublas"] = summary["fused_ms"] / summary["cublas_matvec_ms"]
    summary["decode_plus_matvec_over_fused"] = (summary["v4_decode_ms"] + summary["cublas_matvec_ms"]) / summary["fused_ms"]
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
