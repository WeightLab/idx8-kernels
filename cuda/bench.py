"""DF11 (official kernel) vs idx8 (this repo's kernel): decode speed on the same
weights, with both outputs checked bit for bit against the source model.

    python bench.py --df11 DIR --idx8 DIR --source DIR [--units N] [--out results/X.json]

DIRs are df11pack outputs of the same model (default index and --index idx8)
and the source model. Needs a CUDA GPU, cupy, and the dfloat11 package (for
the official decode.ptx). Without --df11 (AMD: decode.ptx is NVIDIA only) the
official kernel is skipped, and the idx8 decode is timed against a BF16 copy of the
same size (a device-to-device copy, 2 bytes read and 2 written per weight).
"""
import argparse, json, platform, time
from pathlib import Path

import cupy as cp
import numpy as np

from kernels import Df11Unit, Idx8M4Unit, Idx8Unit, time_kernel
from units import DF11_FIELDS, IDX8_FIELDS, Dir, idx8_index, load_unit, unit_weight_names, words_be

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", help="omit to skip the official DF11 kernel")
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--units", type=int, default=0, help="first N units only (0 = all)")
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--version", type=int, default=1, help="idx8 kernel version")
    ap.add_argument("--threads", type=int, default=256, help="idx8 threads per CUDA block")
    ap.add_argument("--tiles", type=int, default=1, help="kernel v2-v4: tiles per CUDA block")
    ap.add_argument("--syms", type=int, default=3, help="kernel v4: symbols per lookup (3 or 4)")
    ap.add_argument("--v4x", default="", choices=["", "g", "d", "gd", "h", "gh"],
                    help="kernel v4 for small shared memory: g = table in global memory, d = direct write, gd = both, h = half stage, gh = g + h")
    ap.add_argument("--m4-idx8", help="idx8 output of the mantissa-rounded model (m4.py round)")
    ap.add_argument("--m4-raw", help="its repacked 5-bit raw part (m4.py repack)")
    ap.add_argument("--m4-source", help="the mantissa-rounded source model")
    a = ap.parse_args()

    i8, src = Dir(a.idx8), Dir(a.source)
    d11 = Dir(a.df11) if a.df11 else None
    if d11 is None:
        print("SKIP official DF11 kernel: no --df11; idx8 timed against a BF16 copy", flush=True)
    m4 = (Dir(a.m4_idx8), Dir(a.m4_raw), Dir(a.m4_source)) if a.m4_idx8 else None
    B = "df11" if d11 is not None else "bf16_copy"    # the baseline's key in the results
    units = i8.units()
    assert d11 is None or units == d11.units(), "the two outputs must hold the same units"
    if a.units:
        units = units[: a.units]

    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    rows = []
    for u in units:
        want = np.concatenate([src.read(n).view("<u2") for n in unit_weight_names(a.idx8, u)])
        t8 = load_unit(i8, u, IDX8_FIELDS)
        ix = idx8_index(t8)
        g8 = Idx8Unit(t8, ix, words_be(t8["encoded_exponent"]), a.version, a.threads, a.tiles, a.syms, a.v4x)
        ok8 = bool(np.array_equal(cp.asnumpy(g8.decode()), want))
        ms8, min8 = time_kernel(g8.decode, a.repeat)
        if d11 is not None:
            t11 = load_unit(d11, u, DF11_FIELDS)
            g11 = Df11Unit(t11)
            ok11 = bool(np.array_equal(cp.asnumpy(g11.decode()), want))
            ms11, min11 = time_kernel(g11.decode, a.repeat)
        else:                                   # stand-in row: a BF16 copy
            t11, g11 = None, None
            c_src, c_dst = cp.asarray(want), cp.empty(want.size, cp.uint16)
            ok11 = None                         # nothing checked
            ms11, min11 = time_kernel(lambda o=c_dst, w=c_src: cp.copyto(o, w), a.repeat)
            del c_src, c_dst
        m4row = None
        if m4:
            mi, mr, ms = m4
            tm = load_unit(mi, u, IDX8_FIELDS)
            ixm = idx8_index(tm)
            gm = Idx8M4Unit(tm, ixm, words_be(tm["encoded_exponent"]),
                            mr.read(f"{u}.m4_signs"), mr.read(f"{u}.m4_nibbles"), a.threads)
            want_m4 = np.concatenate([ms.read(nm).view("<u2") for nm in unit_weight_names(a.idx8, u)])
            okm = bool(np.array_equal(cp.asnumpy(gm.decode()), want_m4))
            msm, _ = time_kernel(gm.decode, a.repeat)
            m4row = {"bit_identical_to_rounded": okm, "ms": msm,
                     "bytes": int(tm["encoded_exponent"].size + gm.signs.size + gm.nibbles.size
                                  + sum(tm[k].size for k in IDX8_FIELDS if k.startswith("idx8")))}
            del gm
        n = want.size
        idx_bytes = {"df11": int(t11["gaps"].size + t11["output_positions"].size) if t11 is not None else None,
                     "idx8": int(sum(t8[k].size for k in IDX8_FIELDS if k.startswith("idx8")))}
        row = {"unit": u, "weights": int(n), "bit_identical": {B: ok11, "idx8": ok8},
               "ms": {B: ms11, "idx8": ms8}, "ms_min": {B: min11, "idx8": min8},
               "GBps_out": {B: n * 2 / ms11 / 1e6, "idx8": n * 2 / ms8 / 1e6},
               "index_bytes": idx_bytes, "idx8_escapes": int(ix["esc_blocks"].size),
               "m4": m4row}
        rows.append(row)
        extra = f"  m4 {m4row['ms']:7.3f} ms ok={m4row['bit_identical_to_rounded']}" if m4row else ""
        print(f"{u:28s} n={n:>11,}  {B} {ms11:7.3f} ms  idx8 {ms8:7.3f} ms  "
              f"x{ms11 / ms8:5.2f}  ok={ok8 if ok11 is None else ok11 and ok8}{extra}", flush=True)
        del g11, g8
        cp.get_default_memory_pool().free_all_blocks()

    tot = {k: sum(r["ms"][k] for r in rows) for k in (B, "idx8")}
    n_all = sum(r["weights"] for r in rows)
    summary = {
        "gpu": props["name"].decode() if isinstance(props["name"], bytes) else props["name"],
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),      # HIP's version on AMD
        "is_hip": bool(cp.cuda.runtime.is_hip),
        "cupy": cp.__version__, "python": platform.python_version(),
        "date": time.strftime("%Y-%m-%d"),
        "idx8_kernel_version": a.version, "idx8_threads": a.threads, "idx8_tiles": a.tiles,
        "idx8_syms": a.syms if a.version == 4 else None, "idx8_v4x": a.v4x,
        "baseline": B,
        "units": len(rows), "weights": n_all,
        "all_bit_identical": all(r["bit_identical"][B] is not False and r["bit_identical"]["idx8"] for r in rows),
        "total_ms": tot, f"speedup_idx8_over_{B}": tot[B] / tot["idx8"],
        "GBps_out": {k: n_all * 2 / v / 1e6 for k, v in tot.items()},
    }
    if m4:
        summary["m4_total_ms"] = sum(r["m4"]["ms"] for r in rows)
        summary["m4_all_bit_identical_to_rounded"] = all(r["m4"]["bit_identical_to_rounded"] for r in rows)
        summary[f"m4_speedup_over_{B}"] = tot[B] / summary["m4_total_ms"]
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
