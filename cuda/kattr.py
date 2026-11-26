"""Registers, shared memory and resident blocks per compute unit of the decode and fused kernels, on this GPU.

    python kattr.py --idx8 DIR --out FILE.json [--unit model.layers.0]

For each kernel and thread count: the compiler's numbers (cupy RawKernel attributes: registers per thread, static
shared and local memory), the dynamic shared memory our launch asks for (computed by the same classes that launch it),
and the runtime's answer to "how many thread blocks of this size fit on one CU/SM at once"
(occupancyMaxActiveBlocksPerMultiprocessor). Added 2026-11-26 for the MI300X, where 64 KiB of LDS per CU was the
suspected limit (results/mi300x2/PREDICTIONS.md). A query the runtime refuses is recorded as its error, not skipped.
"""
import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np

from kernels import FusedMatvec2, Idx8Unit, idx8_kernel
from units import IDX8_FIELDS, Dir, idx8_index, load_unit, words_be


def occupancy(fn, threads, shared):
    try:
        return int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(fn.kernel.ptr, threads, shared))
    except Exception as e:  # noqa: BLE001  (any refusal is recorded, not hidden)
        return f"error: {e!r}"


def attrs(fn):
    out = {}
    for k in ("num_regs", "shared_size_bytes", "local_size_bytes", "max_threads_per_block"):
        try:
            out[k] = int(getattr(fn, k))
        except Exception as e:  # noqa: BLE001
            out[k] = f"error: {e!r}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--unit", default="model.layers.0")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t = load_unit(Dir(a.idx8), a.unit, IDX8_FIELDS)
    ix, words = idx8_index(t), words_be(t["encoded_exponent"])
    p = cp.cuda.runtime.getDeviceProperties(0)
    rows = []
    for v4x in ("", "g", "d", "gd", "h", "gh"):
        for syms in (3, 4):
            for threads in (64, 128, 256, 384, 512, 640, 768, 1024):
                u = Idx8Unit(t, ix, words, version=4, threads=threads, syms=syms, v4x=v4x)
                fn = idx8_kernel(u.name)
                fits = u.shared <= p["sharedMemPerBlock"]
                rows.append({"kernel": u.name, "threads": threads, "dynamic_shared": u.shared, "fits": fits,
                             **attrs(fn), "blocks_per_cu": occupancy(fn, threads, u.shared) if fits else 0})
    for threads in (256, 512):
        u = Idx8Unit(t, ix, words, version=3, threads=threads)
        fn = idx8_kernel(u.name)
        rows.append({"kernel": u.name, "threads": threads, "dynamic_shared": u.shared, "fits": True,
                     **attrs(fn), "blocks_per_cu": occupancy(fn, threads, u.shared)})
    # Fused kernels, variants 2, 3, 4, for a 4096 x 4096 matrix (Qwen3-8B's q_proj; the launch shape depends only on
    # the row length, so any unit with at least that many weights will do).
    u = Idx8Unit(t, ix, words, version=4, threads=512, syms=3)
    o, k = 4096, 4096
    for variant in (2, 3, 4):
        try:
            fm = FusedMatvec2(u, 0, o, k, variant=variant)
            fn = idx8_kernel(fm.name)
            rows.append({"kernel": fm.name, "threads": fm.T, "dynamic_shared": fm.shared, "fits": True,
                         **attrs(fn), "blocks_per_cu": occupancy(fn, fm.T, fm.shared), "shape": [o, k]})
        except Exception as e:  # noqa: BLE001
            rows.append({"kernel": f"fused_matvec{variant}_idx8_v4", "error": repr(e)})
    res = {"gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(), "unit": a.unit, "n_luts": int(u.n_luts),
           "sharedMemPerBlock": int(p["sharedMemPerBlock"]), "multiProcessorCount": int(p["multiProcessorCount"]),
           "maxThreadsPerMultiProcessor": int(p["maxThreadsPerMultiProcessor"]), "regsPerBlock": int(p["regsPerBlock"]),
           "warpSize": int(p["warpSize"]), "rows": rows}
    a.out.write_text(json.dumps(res, indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))
    for r in rows:
        print({k: r.get(k) for k in ("kernel", "threads", "dynamic_shared", "num_regs", "blocks_per_cu")})


if __name__ == "__main__":
    main()
