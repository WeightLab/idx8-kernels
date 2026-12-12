"""Prototype fused decode + matvec (kernels.py fused_matvec_idx8_v4) against the
cuBLAS batch-1 BF16 matvec, per unit of a dense model (RESULTS.md Result 7).

Correctness: y = W x in float64 from the source weights is the reference; the
fused kernel's largest error, relative to the largest |y|, must stay below 1e-4
(it accumulates in fp32), and cuBLAS' own error (BF16 output) is shown beside it.
A deliberately wrong decode (every sign flipped) must fail the same check.

Without torch, or with --no-torch (for GPUs no torch build runs on, such as gfx90c), the
reference is computed on the CPU (numpy, float64) from the source weights, x is drawn by
numpy, and the cuBLAS fields are null: correctness only.

--kernel 2 (or 3, the chunked variant) times fused_matvec2_idx8_v4 instead: one launch per matrix, rows summed
in a fixed order, BF16 out. Its outputs are also compared, value by value, with the
float64 result rounded to BF16 and with cuBLAS' BF16 output.

    python bench_fused.py --idx8 DIR --source DIR [--no-torch] [--out results/X.json]
"""
import argparse, json, platform, time
from pathlib import Path

import cupy as cp
import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

from hostref import bf16_to_f64, f64_to_bf16, random_bf16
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
    ap.add_argument("--kernel", type=int, default=1, choices=(1, 2, 3, 4, 5, 6),
                    help="2, 3: FusedMatvec2 variants; 4: FusedMatvecAny (any in_features a multiple of 64); "
                         "5: FusedMatvec2 variant 4 (sign/mantissa loaded before the decode); "
                         "6: FusedMatvec2 variant 5 (persistent, prefetch), also checked bit for bit against variant 4")
    ap.add_argument("--h5-prefetch", type=int, default=1, choices=(0, 1), help="kernel 6: H5_PREFETCH (L1 prefetch of the next tile; no effect on AMD, kernels.py)")
    ap.add_argument("--h5-minb", type=int, default=3, choices=(2, 3, 4), help="kernel 6: H5_MINB (resident blocks per SM)")
    ap.add_argument("--h5-pair", type=int, default=0, choices=(0, 1), help="kernel 6: H5_PAIR (one refill check per two lookups)")
    ap.add_argument("--h5-carveout", default="100", choices=("100", "default"),
                    help="kernel 6: preferred shared-memory split (100 as in the hopper_v5 run, or the driver's default)")
    ap.add_argument("--h5-grid", choices=("persistent", "tiles"), default="persistent",
                    help="kernel 6: a grid of SMs x minb blocks looping over tiles, or one block per tile")
    ap.add_argument("--decode-threads", type=int, default=768,
                    help="threads of the v4 decode timed beside the fused kernel (768 needs ~69 KB of "
                         "shared memory: over AMD Instinct's 64 KiB, use 512 there)")
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-torch", action="store_true", help="reference on the CPU, no cuBLAS baseline (see above)")
    ap.add_argument("--save-y", type=Path, help="kernels 2-5: every unit's BF16 outputs, in order, as .npy (int16 bits)")
    a = ap.parse_args()
    i8, src = Dir(a.idx8), Dir(a.source)
    units = [u for u in i8.units() if u != "model.embed_tokens"][: a.units or None]
    use_torch = torch is not None and not a.no_torch
    if use_torch:
        torch.manual_seed(0)
    else:
        rng = np.random.default_rng(0)
        print("no torch: float64 reference on the CPU, no cuBLAS baseline", flush=True)
    ptr = (lambda t: t.data_ptr()) if use_torch else (lambda t: t.data.ptr)
    bits = ((lambda t: t.view(torch.int16).cpu().numpy().view(np.uint16)) if use_torch
            else (lambda t: cp.asnumpy(t)))
    xs = {}
    rows = []
    mutant_caught = None
    ident_mutant_caught = None
    saved_y = []
    for u in units:
        t = load_unit(i8, u, IDX8_FIELDS)
        g = Idx8Unit(t, idx8_index(t), words_be(t["encoded_exponent"]), version=4, threads=a.decode_threads, syms=3)
        hs = [src.read(n).view(np.uint16).reshape(src.index[n][3]["shape"]) for n in names(a.idx8, u)]
        if use_torch:
            ws = [torch.frombuffer(bytearray(h.tobytes()), dtype=torch.bfloat16).reshape(h.shape).cuda() for h in hs]
        else:
            ws = [cp.asarray(h) for h in hs]
        for w in ws:
            if w.shape[1] not in xs:           # 8 spare elements: the kernel 4 mutant reads x shifted by 8
                xs[w.shape[1]] = (torch.randn(w.shape[1] + 8, dtype=torch.bfloat16, device="cuda") if use_torch
                                  else cp.asarray(random_bf16(rng, w.shape[1] + 8)))[: w.shape[1]]
        if use_torch:
            ref_d = torch.cat([(w.double() @ xs[w.shape[1]].double()) for w in ws])
            ref, rounded = ref_d.cpu().numpy(), bits(ref_d.to(torch.bfloat16))   # float64 -> BF16, nearest even
            cub = bits(torch.cat([F.linear(xs[w.shape[1]].view(1, -1), w).view(-1) for w in ws]))
        else:
            ref = np.concatenate([bf16_to_f64(h) @ bf16_to_f64(bits(xs[h.shape[1]])) for h in hs])
            rounded, cub = f64_to_bf16(ref), None
        del hs
        scale = np.abs(ref).max()
        err_cub = None if cub is None else np.abs(bf16_to_f64(cub) - ref).max() / scale
        extra = {}
        if a.kernel == 1:
            fm = FusedMatvec(g, [tuple(w.shape) for w in ws], threads=a.threads)
            fm.bind([ptr(xs[w.shape[1]]) for w in ws])
            y = cp.zeros(fm.rows, cp.float32)

            def run(flip=False):
                y.fill(0)
                fm(y, flip_sign=flip)
                return cp.asnumpy(y).astype(np.float64)

            def fused():                        # timed: zeroing and the launch only
                y.fill(0)
                fm(y)
        else:
            mats, first = [], 0
            for w in ws:
                mats.append(FusedMatvecAny(g, first, w.shape[0], w.shape[1]) if a.kernel == 4
                            else FusedMatvec2(g, first, w.shape[0], w.shape[1],
                                              variant=4 if a.kernel == 5 else 5 if a.kernel == 6 else a.kernel,
                                              **({"persistent": a.h5_grid == "persistent", "prefetch": a.h5_prefetch,
                                                  "minb": a.h5_minb, "pair": a.h5_pair,
                                                  "carveout": None if a.h5_carveout == "default" else int(a.h5_carveout)}
                                               if a.kernel == 6 else {})))
                first += w.shape[0] * w.shape[1] // 64
            yb = torch.empty(ref.size, dtype=torch.bfloat16, device="cuda") if use_torch else cp.empty(ref.size, cp.uint16)
            offs = [0]
            for w in ws:
                offs.append(offs[-1] + w.shape[0])

            def run(flip=False):
                for m, w, o in zip(mats, ws, offs):
                    m(ptr(xs[w.shape[1]]), ptr(yb[o:]), flip_sign=flip)
                return bf16_to_f64(bits(yb))

            def fused():
                for m, w, o in zip(mats, ws, offs):
                    m(ptr(xs[w.shape[1]]), ptr(yb[o:]))
        err = np.abs(run() - ref).max() / scale
        if a.save_y is not None and a.kernel >= 2:
            saved_y.append(bits(yb).view(np.int16).copy())
        if a.kernel >= 2:                             # fractions: exact counts / n, in float64
            again = bits(yb).copy()
            run()
            yh = bits(yb)
            if a.kernel == 6:                         # variant 5 must give variant 4's bits, whatever the knobs
                first, mats4 = 0, []
                for w in ws:
                    mats4.append(FusedMatvec2(g, first, w.shape[0], w.shape[1], variant=4))
                    first += w.shape[0] * w.shape[1] // 64
                y4 = torch.empty_like(yb) if use_torch else cp.empty_like(yb)
                for m, w, o in zip(mats4, ws, offs):
                    m(ptr(xs[w.shape[1]]), ptr(y4[o:]))
                identical_v4 = bool(np.array_equal(bits(y4), yh))
                print(f"{u}: variant 5 identical to variant 4: {identical_v4}", flush=True)
                if ident_mutant_caught is None:       # a deliberately wrong decode (signs flipped) must not compare equal
                    run(flip=True)
                    ident_mutant_caught = not np.array_equal(bits(y4), bits(yb))
                    run()
                    print(f"identity check on a wrong decode: caught={ident_mutant_caught}", flush=True)
            extra = {**({"identical_to_variant4": identical_v4} if a.kernel == 6 else {}),
                     "same_on_rerun": bool(np.array_equal(again, yh)),
                     "frac_equal_to_rounded_ref": float(np.mean(yh == rounded)),
                     "frac_equal_to_cublas": None if cub is None else float(np.mean(yh == cub)),
                     "frac_cublas_equal_to_rounded_ref": None if cub is None else float(np.mean(cub == rounded))}
        tol = TOL if a.kernel == 1 else 2 ** -8       # BF16 output: about one ulp of the largest value
        if mutant_caught is None:
            e_mut = np.abs(run(flip=True) - ref).max() / scale
            mutant_caught = bool(e_mut > tol)
            print(f"mutant (signs flipped): error {e_mut:.3g}, caught={mutant_caught}", flush=True)

        def cublas():
            for w in ws:
                F.linear(xs[w.shape[1]].view(1, -1), w)
        ms_f, _ = time_kernel(fused, a.repeat)
        ms_c = time_kernel(cublas, a.repeat)[0] if use_torch else None
        ms_d, _ = time_kernel(g.decode, a.repeat)
        row = {"unit": u, "weights": g.n, "shapes": [list(w.shape) for w in ws], "fused_ms": ms_f,
               "cublas_matvec_ms": ms_c, "v4_decode_ms": ms_d, "rel_err_fused": err,
               "rel_err_cublas_bf16_out": err_cub, "ok": bool(err < tol), **extra}
        rows.append(row)
        print(f"{u:24s} fused {ms_f:.3f} ms  cuBLAS {ms_c} ms  v4 decode {ms_d:.3f} ms  "
              f"err {err:.2e} (cuBLAS {err_cub}) ok={row['ok']} {extra}", flush=True)
        ws.clear()
        if use_torch:
            torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()
    tot = lambda k: sum(r[k] for r in rows)
    gpu = (torch.cuda.get_device_name() if use_torch
           else cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode())
    summary = {"gpu": gpu, "date": time.strftime("%Y-%m-%d"),
               "torch": torch.__version__ if use_torch else None, "cupy": cp.__version__, "python": platform.python_version(),
               "reference": "torch float64 on the GPU" if use_torch else "numpy float64 on the CPU",
               # the "cublas" fields are torch's F.linear: cuBLAS on NVIDIA, rocBLAS/hipBLASLt on AMD
               "is_hip": torch.version.hip is not None if use_torch else bool(cp.cuda.runtime.is_hip),
               "decode_threads": a.decode_threads,
               "kernel": a.kernel, "threads": a.threads if a.kernel == 1 else "per matrix", "units": len(rows), "weights": tot("weights"),
               "all_ok": all(r["ok"] and r.get("identical_to_variant4", True) for r in rows), "mutant_caught": mutant_caught,
               "fused_ms": tot("fused_ms"), "cublas_matvec_ms": tot("cublas_matvec_ms") if use_torch else None,
               "v4_decode_ms": tot("v4_decode_ms")}
    if a.kernel == 6:
        summary["all_identical_to_variant4"] = all(r["identical_to_variant4"] for r in rows)
        summary["identity_mutant_caught"] = ident_mutant_caught     # the comparison with variant 4 does fail on a wrong decode
        summary["h5"] = {"prefetch": a.h5_prefetch, "minb": a.h5_minb, "grid": a.h5_grid, "pair": a.h5_pair, "carveout": a.h5_carveout}
    if a.kernel >= 2:
        summary["all_same_on_rerun"] = all(r["same_on_rerun"] for r in rows)
        for k in ("frac_equal_to_rounded_ref", "frac_equal_to_cublas", "frac_cublas_equal_to_rounded_ref"):
            summary["min_" + k] = min(r[k] for r in rows) if rows[0][k] is not None else None
    c = summary["cublas_matvec_ms"]
    summary["fused_over_cublas"] = None if c is None else summary["fused_ms"] / c
    summary["decode_plus_matvec_over_fused"] = None if c is None else (summary["v4_decode_ms"] + c) / summary["fused_ms"]
    print(json.dumps(summary, indent=1))
    if saved_y:
        a.save_y.parent.mkdir(parents=True, exist_ok=True)
        np.save(a.save_y, np.concatenate(saved_y))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
