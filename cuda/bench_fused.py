"""Prototype fused decode + matvec (kernels.py fused_matvec_idx8_v4) against the
cuBLAS batch-1 BF16 matvec, per unit of a dense model (README Result 7).

Correctness: y = W x in float64 from the source weights is the reference; the
fused kernel's largest error, relative to the largest |y|, must stay below 1e-4
(it accumulates in fp32), and cuBLAS' own error (BF16 output) is shown beside it.
A deliberately wrong decode (every sign flipped) must fail the same check.

--kernel 2 (or 3, the chunked variant) times fused_matvec2_idx8_v4 instead: one launch per matrix, rows summed
in a fixed order, BF16 out. Its outputs are also compared, value by value, with the
float64 result rounded to BF16 and with cuBLAS' BF16 output.

    python bench_fused.py --idx8 DIR --source DIR [--out results/X.json]
"""
import argparse, json, platform, time
from pathlib import Path

import cupy as cp
import torch
import torch.nn.functional as F

from kernels import FusedMatvec, FusedMatvec2, FusedMatvecAny, Idx8Unit, time_kernel
from units import IDX8_FIELDS, Dir, idx8_index, load_unit, unit_weight_names, words_be

TOL = 1e-4


def names(directory, unit):
    """The source weight names of a unit, from the idx8 directory's config.json."""
    return unit_weight_names(directory, unit)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--units", type=int, default=0)
    ap.add_argument("--threads", type=int, default=256, help="kernel 1 only")
    ap.add_argument("--kernel", type=int, default=1, choices=(1, 2, 3, 4, 5),
                    help="2, 3: FusedMatvec2 variants; 4: FusedMatvecAny (any in_features a multiple of 64); "
                         "5: FusedMatvec2 variant 4 (sign/mantissa loaded before the decode)")
    ap.add_argument("--decode-threads", type=int, default=768,
                    help="threads of the v4 decode timed beside the fused kernel (768 needs ~69 KB of "
                         "shared memory: over AMD Instinct's 64 KiB, use 512 there)")
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--save-y", type=Path, help="kernels 2-5: every unit's BF16 outputs, in order, as .npy (int16 bits)")
    a = ap.parse_args()
    i8, src = Dir(a.idx8), Dir(a.source)
    units = [u for u in i8.units() if u != "model.embed_tokens"][: a.units or None]
    torch.manual_seed(0)
    xs = {}
    rows = []
    mutant_caught = None
    saved_y = []
    for u in units:
        t = load_unit(i8, u, IDX8_FIELDS)
        g = Idx8Unit(t, idx8_index(t), words_be(t["encoded_exponent"]), version=4, threads=a.decode_threads, syms=3)
        ws = [torch.frombuffer(bytearray(src.read(n).tobytes()), dtype=torch.bfloat16)
              .reshape(src.index[n][3]["shape"]).cuda() for n in names(a.idx8, u)]
        for w in ws:
            if w.shape[1] not in xs:           # 8 spare elements: the kernel 4 mutant reads x shifted by 8
                xs[w.shape[1]] = torch.randn(w.shape[1] + 8, dtype=torch.bfloat16, device="cuda")[: w.shape[1]]
        ref = torch.cat([(w.double() @ xs[w.shape[1]].double()) for w in ws])
        scale = ref.abs().max().item()
        cub = torch.cat([F.linear(xs[w.shape[1]].view(1, -1), w).view(-1) for w in ws])
        err_cub = (cub.double() - ref).abs().max().item() / scale
        extra = {}
        if a.kernel == 1:
            fm = FusedMatvec(g, [tuple(w.shape) for w in ws], threads=a.threads)
            fm.bind([xs[w.shape[1]].data_ptr() for w in ws])
            y = cp.zeros(fm.rows, cp.float32)

            def run(flip=False):
                y.fill(0)
                fm(y, flip_sign=flip)
                return torch.from_dlpack(y).double()

            def fused():                        # timed: zeroing and the launch only
                y.fill(0)
                fm(y)
        else:
            mats, first = [], 0
            for w in ws:
                mats.append(FusedMatvecAny(g, first, w.shape[0], w.shape[1]) if a.kernel == 4
                            else FusedMatvec2(g, first, w.shape[0], w.shape[1],
                                              variant=4 if a.kernel == 5 else a.kernel))
                first += w.numel() // 64
            yb = torch.empty(ref.numel(), dtype=torch.bfloat16, device="cuda")
            offs = [0]
            for w in ws:
                offs.append(offs[-1] + w.shape[0])

            def run(flip=False):
                for m, w, o in zip(mats, ws, offs):
                    m(xs[w.shape[1]].data_ptr(), yb[o:].data_ptr(), flip_sign=flip)
                return yb.double()

            def fused():
                for m, w, o in zip(mats, ws, offs):
                    m(xs[w.shape[1]].data_ptr(), yb[o:].data_ptr())
        err = (run() - ref).abs().max().item() / scale
        if a.save_y is not None and a.kernel >= 2:
            saved_y.append(yb.view(torch.int16).cpu().numpy().copy())
        if a.kernel >= 2:
            again = yb.clone()
            run()
            rounded = ref.to(torch.bfloat16)          # float64 -> BF16, round to nearest even
            extra = {"same_on_rerun": bool(torch.equal(again.view(torch.int16), yb.view(torch.int16))),
                     "frac_equal_to_rounded_ref": (yb.view(torch.int16) == rounded.view(torch.int16)).float().mean().item(),
                     "frac_equal_to_cublas": (yb.view(torch.int16) == cub.view(torch.int16)).float().mean().item(),
                     "frac_cublas_equal_to_rounded_ref": (cub.view(torch.int16) == rounded.view(torch.int16)).float().mean().item()}
        tol = TOL if a.kernel == 1 else 2 ** -8       # BF16 output: about one ulp of the largest value
        if mutant_caught is None:
            e_mut = (run(flip=True) - ref).abs().max().item() / scale
            mutant_caught = bool(e_mut > tol)
            print(f"mutant (signs flipped): error {e_mut:.3g}, caught={mutant_caught}", flush=True)

        def cublas():
            for w in ws:
                F.linear(xs[w.shape[1]].view(1, -1), w)
        ms_f, _ = time_kernel(fused, a.repeat)
        ms_c, _ = time_kernel(cublas, a.repeat)
        ms_d, _ = time_kernel(g.decode, a.repeat)
        row = {"unit": u, "weights": g.n, "shapes": [list(w.shape) for w in ws], "fused_ms": ms_f,
               "cublas_matvec_ms": ms_c, "v4_decode_ms": ms_d, "rel_err_fused": err,
               "rel_err_cublas_bf16_out": err_cub, "ok": err < tol, **extra}
        rows.append(row)
        print(f"{u:24s} fused {ms_f:.3f} ms  cuBLAS {ms_c:.3f} ms  v4 decode {ms_d:.3f} ms  "
              f"err {err:.2e} (cuBLAS {err_cub:.2e}) ok={row['ok']} {extra}", flush=True)
        ws.clear()
        torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()
    tot = lambda k: sum(r[k] for r in rows)
    summary = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"),
               "torch": torch.__version__, "cupy": cp.__version__, "python": platform.python_version(),
               # the "cublas" fields are torch's F.linear: cuBLAS on NVIDIA, rocBLAS/hipBLASLt on AMD
               "is_hip": torch.version.hip is not None, "decode_threads": a.decode_threads,
               "kernel": a.kernel, "threads": a.threads if a.kernel == 1 else "per matrix", "units": len(rows), "weights": tot("weights"),
               "all_ok": all(r["ok"] for r in rows), "mutant_caught": mutant_caught,
               "fused_ms": tot("fused_ms"), "cublas_matvec_ms": tot("cublas_matvec_ms"),
               "v4_decode_ms": tot("v4_decode_ms")}
    if a.kernel >= 2:
        summary["all_same_on_rerun"] = all(r["same_on_rerun"] for r in rows)
        for k in ("frac_equal_to_rounded_ref", "frac_equal_to_cublas", "frac_cublas_equal_to_rounded_ref"):
            summary["min_" + k] = min(r[k] for r in rows)
    summary["fused_over_cublas"] = summary["fused_ms"] / summary["cublas_matvec_ms"]
    summary["decode_plus_matvec_over_fused"] = (summary["v4_decode_ms"] + summary["cublas_matvec_ms"]) / summary["fused_ms"]
    print(json.dumps(summary, indent=1))
    if saved_y:
        import numpy as np
        a.save_y.parent.mkdir(parents=True, exist_ok=True)
        np.save(a.save_y, np.concatenate(saved_y))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
