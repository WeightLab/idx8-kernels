"""Decode every idx8 unit of a model on an OpenCL device and compare it bit for bit with
the source BF16 weights; also compare a sample of blocks with the CPU reference decoder.
Exit 1 on any difference.

    python check.py IDX8_DIR SOURCE_DIR --platform Intel --out results/check_X.json
"""

import argparse
import json
import platform
import time

import numpy as np
import pyopencl as cl

import idx8_cl
import idx8_format as fmt


def source_weights(src, names):
    return np.concatenate([src.read(n).view("<u2") for n in names])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("idx8_dir")
    ap.add_argument("source_dir")
    ap.add_argument("--platform")
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--variant", default="v1", choices=list(idx8_cl.VARIANTS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = idx8_cl.device(a.platform)
    dec = idx8_cl.Decoder(dev, a.threads, a.variant)
    d, src = fmt.Dir(a.idx8_dir), fmt.Dir(a.source_dir)
    rng = np.random.default_rng(0)
    rows, bad = [], 0
    t0 = time.time()
    for unit in d.units():
        t = fmt.load_unit(d, unit, fmt.IDX8_FIELDS)
        names = fmt.unit_weight_names(a.idx8_dir, unit)
        ref = source_weights(src, names)
        out = dec.decode(t, ref.size)
        equal = bool(np.array_equal(out, ref))
        ix = fmt.idx8_index(t)
        words = fmt.words_be(t["encoded_exponent"])
        nb = (ref.size + ix["block"] - 1) // ix["block"]
        sample = sorted({0, nb - 1, *rng.integers(0, nb, 6).tolist()})
        cpu_equal = all(
            np.array_equal(fmt.decode_block(t, ix, words, b, ref.size), out[b * ix["block"] : (b + 1) * ix["block"]])
            for b in sample
        )
        first = None if equal else int(np.flatnonzero(out != ref)[0])
        rows.append(
            {
                "unit": unit,
                "weights": int(ref.size),
                "equal_to_source": equal,
                "first_difference": first,
                "cpu_reference_blocks_equal": cpu_equal,
                "escapes": int(ix["esc_blocks"].size),
            }
        )
        bad += not (equal and cpu_equal)
        print(
            f"{unit:24s} {ref.size:>10,d} weights  equal to source: {equal}  cpu reference ({len(sample)} blocks): {cpu_equal}"
            f"  escapes {ix['esc_blocks'].size}",
            flush=True,
        )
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
