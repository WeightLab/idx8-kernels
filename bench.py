"""Time the OpenCL idx8 decoder on every unit of a model, against copying the same number
of BF16 weights on the same device (the cost of moving uncompressed weights). OpenCL
profiling times of the kernel alone (no host transfers), median of `--reps` launches after
one warm-up launch. The decoded output is checked against the source first.

    python bench.py IDX8_DIR SOURCE_DIR --platform Intel --out results/bench_X.json
"""

import argparse
import json
import platform
import time

import numpy as np
import pyopencl as cl

import idx8_cl
import idx8_format as fmt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("idx8_dir")
    ap.add_argument("source_dir")
    ap.add_argument("--platform")
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = idx8_cl.device(a.platform)
    dec = idx8_cl.Decoder(dev, a.threads)
    d, src = fmt.Dir(a.idx8_dir), fmt.Dir(a.source_dir)
    rows = []
    t0 = time.time()
    for unit in d.units():
        t = fmt.load_unit(d, unit, fmt.IDX8_FIELDS)
        ref = np.concatenate([src.read(n).view("<u2") for n in fmt.unit_weight_names(a.idx8_dir, unit)])
        n = ref.size
        u = dec.upload(t, n)
        dec.run(u).wait()
        out = np.empty(n, np.uint16)
        cl.enqueue_copy(dec.q, out, u["out"]).wait()
        if not np.array_equal(out, ref):
            raise SystemExit(f"{unit}: decoded output differs from the source; not timing a wrong decoder")
        td = dec.time_decode(u, a.reps)
        tc = dec.time_copy(n, a.reps)
        comp = sum(int(t[k].size) for k in fmt.IDX8_FIELDS)
        r = {
            "unit": unit,
            "weights": n,
            "compressed_bytes": comp,
            "decode_s": float(np.median(td)),
            "decode_s_min": float(min(td)),
            "decode_s_max": float(max(td)),
            "copy_s": float(np.median(tc)),
            "copy_s_min": float(min(tc)),
            "copy_s_max": float(max(tc)),
            "decode_all_s": td,
            "copy_all_s": tc,
        }
        rows.append(r)
        print(
            f"{unit:24s} {n:>10,d} w  decode {r['decode_s'] * 1e3:8.3f} ms ({n / r['decode_s'] / 1e9:.3f} Gw/s)"
            f"  copy {r['copy_s'] * 1e3:7.3f} ms  ratio {r['decode_s'] / r['copy_s']:.2f}",
            flush=True,
        )
        del u
    W = sum(r["weights"] for r in rows)
    D = sum(r["decode_s"] for r in rows)
    C = sum(r["copy_s"] for r in rows)
    s = {
        "device": dev.name,
        "platform": dev.platform.name,
        "driver": dev.driver_version,
        "pyopencl": cl.VERSION_TEXT,
        "host": platform.node(),
        "threads": a.threads,
        "reps": a.reps,
        "units": len(rows),
        "weights": W,
        "decode_s_total": D,
        "copy_s_total": C,
        "decode_weights_per_s": W / D,
        "copy_weights_per_s": W / C,
        "decode_over_copy": D / C,
        "decode_output_GBps": 2 * W / D / 1e9,
        "copy_GBps_read_plus_write": 4 * W / C / 1e9,
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(s, indent=1))
    with open(a.out, "w") as f:
        json.dump({"summary": s, "units": rows}, f, indent=1)


if __name__ == "__main__":
    main()
