"""Decode every unit of a standard DF11 model on an OpenCL device and compare it bit for bit
with the source BF16 weights. Exit 1 on any difference.

    python check_df11.py DF11_DIR SOURCE_DIR --platform Intel --variant df11m11 --out results/X.json
"""

import argparse
import json
import platform
import time

import numpy as np
import pyopencl as cl

import df11_cl
import df11_format as fmt
import idx8_cl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("df11_dir")
    ap.add_argument("source_dir")
    ap.add_argument("--platform")
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument("--variant", default="df11m11", choices=list(df11_cl.VARIANTS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = idx8_cl.device(a.platform)
    dec = df11_cl.Df11Decoder(dev, a.threads, a.variant)
    d, src = fmt.Dir(a.df11_dir), fmt.Dir(a.source_dir)
    rows, bad, t0 = [], 0, time.time()
    for unit in d.units():
        t = fmt.load_unit(d, unit, fmt.DF11_FIELDS)
        ref = df11_cl.source_weights(src, a.df11_dir, unit)
        out = dec.decode(t)
        equal = bool(np.array_equal(out, ref))
        bad += not equal
        rows.append(
            {
                "unit": unit,
                "weights": int(ref.size),
                "equal_to_source": equal,
                "first_difference": None if equal else int(np.flatnonzero(out != ref)[0]),
            }
        )
        print(f"{unit:24s} {ref.size:>10,d} weights  equal to source: {equal}", flush=True)
    r = {
        "device": dev.name,
        "platform": dev.platform.name,
        "driver": dev.driver_version,
        "pyopencl": cl.VERSION_TEXT,
        "host": platform.node(),
        "threads": a.threads,
        "variant": a.variant,
        "units": len(rows),
        "units_equal": len(rows) - bad,
        "weights": sum(x["weights"] for x in rows),
        "seconds": round(time.time() - t0, 1),
        "rows": rows,
    }
    with open(a.out, "w") as f:
        json.dump(r, f, indent=1)
    print(f"{r['units_equal']} of {r['units']} units bit-exact ({r['weights']:,} weights) on {dev.name}, {a.variant}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
