"""Time the OpenCL DF11 decoder on every unit of a standard DF11 model, for each
configuration (variant : work-group size), against copying the same number of BF16 weights.
OpenCL profiling times of the kernel alone, median of `--reps` launches after one warm-up;
each configuration's output is checked against the source before it is timed.

    python bench_df11.py DF11_DIR SOURCE_DIR --platform Intel --configs df11m11:128 --out results/X.json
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
    ap.add_argument("--configs", default="df11m11:128")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = idx8_cl.device(a.platform)
    decs = {c: df11_cl.Df11Decoder(dev, int(c.split(":")[1]), c.split(":")[0]) for c in a.configs.split(",")}
    d, src = fmt.Dir(a.df11_dir), fmt.Dir(a.source_dir)
    rows, t0 = [], time.time()
    for unit in d.units():
        t = fmt.load_unit(d, unit, fmt.DF11_FIELDS)
        ref = df11_cl.source_weights(src, a.df11_dir, unit)
        n = ref.size
        r = {"unit": unit, "weights": n, "compressed_bytes": sum(int(t[k].size) for k in fmt.DF11_FIELDS)}
        tc = next(iter(decs.values())).time_copy(n, a.reps)
        r["copy"] = {"median_s": float(np.median(tc)), "all_s": tc}
        line = f"{unit:24s} copy {r['copy']['median_s'] * 1e3:6.2f} ms"
        for name, dec in decs.items():
            u = dec.upload(t)
            dec.run(u).wait()
            out = np.empty(n, np.uint16)
            cl.enqueue_copy(dec.q, out, u["out"]).wait()
            if not np.array_equal(out, ref):
                raise SystemExit(f"{unit} {name}: decoded output differs from the source; not timing a wrong decoder")
            td = dec.time_decode(u, a.reps)
            r[name] = {"median_s": float(np.median(td)), "all_s": td}
            line += f" | {name} {r[name]['median_s'] * 1e3:7.2f}"
            del u
        rows.append(r)
        print(line, flush=True)
    W = sum(r["weights"] for r in rows)
    C = sum(r["copy"]["median_s"] for r in rows)
    s = {
        "device": dev.name,
        "platform": dev.platform.name,
        "driver": dev.driver_version,
        "pyopencl": cl.VERSION_TEXT,
        "host": platform.node(),
        "reps": a.reps,
        "units": len(rows),
        "weights": W,
        "copy_s_total": C,
        "copy_GBps_read_plus_write": 4 * W / C / 1e9,
        "configs": {},
    }
    for name in decs:
        D = sum(r[name]["median_s"] for r in rows)
        s["configs"][name] = {"decode_s_total": D, "weights_per_s": W / D, "over_copy": D / C}
    s["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(s, indent=1))
    with open(a.out, "w") as f:
        json.dump({"summary": s, "units": rows}, f, indent=1)


if __name__ == "__main__":
    main()
