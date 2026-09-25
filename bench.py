"""DF11 (official kernel) vs idx8 (this repo's kernel): decode speed on the same
weights, with both outputs checked bit for bit against the source model.

    python bench.py --df11 DIR --idx8 DIR --source DIR [--units N] [--out results/X.json]

DIRs are df11pack outputs of the same model (default index and --index idx8)
and the source model. Needs a CUDA GPU, cupy, and the dfloat11 package (for
the official decode.ptx).
"""
import argparse, json, platform, time
from pathlib import Path

import cupy as cp
import numpy as np

from kernels import Df11Unit, Idx8Unit, time_kernel
from units import DF11_FIELDS, IDX8_FIELDS, Dir, idx8_index, load_unit, words_be

ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def source_names(unit):
    if unit.startswith("model.layers."):
        return [f"{unit}.{a}.weight" for a in ATTRS]
    return [f"{unit}.weight"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--units", type=int, default=0, help="first N units only (0 = all)")
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--version", type=int, default=1, help="idx8 kernel version")
    ap.add_argument("--threads", type=int, default=256, help="idx8 threads per CUDA block")
    a = ap.parse_args()

    d11, i8, src = Dir(a.df11), Dir(a.idx8), Dir(a.source)
    units = d11.units()
    assert units == i8.units(), "the two outputs must hold the same units"
    if a.units:
        units = units[: a.units]

    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    rows = []
    for u in units:
        want = np.concatenate([src.read(n).view("<u2") for n in source_names(u)])
        t11 = load_unit(d11, u, DF11_FIELDS)
        t8 = load_unit(i8, u, IDX8_FIELDS)
        ix = idx8_index(t8)
        g11 = Df11Unit(t11)
        g8 = Idx8Unit(t8, ix, words_be(t8["encoded_exponent"]), a.version, a.threads)

        ok11 = bool(np.array_equal(cp.asnumpy(g11.decode()), want))
        ok8 = bool(np.array_equal(cp.asnumpy(g8.decode()), want))
        ms11, min11 = time_kernel(g11.decode, a.repeat)
        ms8, min8 = time_kernel(g8.decode, a.repeat)
        n = want.size
        idx_bytes = {"df11": int(t11["gaps"].size + t11["output_positions"].size),
                     "idx8": int(sum(t8[k].size for k in IDX8_FIELDS if k.startswith("idx8")))}
        row = {"unit": u, "weights": int(n), "bit_identical": {"df11": ok11, "idx8": ok8},
               "ms": {"df11": ms11, "idx8": ms8}, "ms_min": {"df11": min11, "idx8": min8},
               "GBps_out": {"df11": n * 2 / ms11 / 1e6, "idx8": n * 2 / ms8 / 1e6},
               "index_bytes": idx_bytes, "idx8_escapes": int(ix["esc_blocks"].size)}
        rows.append(row)
        print(f"{u:28s} n={n:>11,}  df11 {ms11:7.3f} ms  idx8 {ms8:7.3f} ms  "
              f"x{ms11 / ms8:5.2f}  ok={ok11 and ok8}", flush=True)
        del g11, g8
        cp.get_default_memory_pool().free_all_blocks()

    tot = {k: sum(r["ms"][k] for r in rows) for k in ("df11", "idx8")}
    n_all = sum(r["weights"] for r in rows)
    summary = {
        "gpu": props["name"].decode() if isinstance(props["name"], bytes) else props["name"],
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "cupy": cp.__version__, "python": platform.python_version(),
        "date": time.strftime("%Y-%m-%d"),
        "idx8_kernel_version": a.version, "idx8_threads": a.threads,
        "units": len(rows), "weights": n_all,
        "all_bit_identical": all(r["bit_identical"]["df11"] and r["bit_identical"]["idx8"] for r in rows),
        "total_ms": tot, "speedup_idx8_over_df11": tot["df11"] / tot["idx8"],
        "GBps_out": {k: n_all * 2 / v / 1e6 for k, v in tot.items()},
    }
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
