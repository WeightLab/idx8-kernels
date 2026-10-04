"""Time the OpenCL idx8 decoder on every unit of a model, for each configuration (kernel
variant : work-group size [: tiles per work-group, v3/v4 only; default --tiles]), against copying the same number of BF16 weights on the same
device (the cost of moving uncompressed weights). OpenCL profiling times of the kernel
alone (no host transfers), median of `--reps` launches after one warm-up launch. Each
configuration's output is checked against the source before it is timed (for the
decode-only `_nw` variants: their per-block exponent sums against the source's).

    python bench.py IDX8_DIR SOURCE_DIR --platform Intel --configs v1:64,v3:128,v3:256:16 --out results/bench_X.json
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
    ap.add_argument("--configs", default="v1:64")
    ap.add_argument("--tiles", type=int, default=8)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = idx8_cl.device(a.platform)
    decs = {}
    for c in a.configs.split(","):
        v, T, *rest = c.split(":")
        tiles = int(rest[0]) if rest else a.tiles
        decs[f"{v}:{T}:{tiles}" if v != "v1" else f"{v}:{T}"] = idx8_cl.Decoder(dev, int(T), v, tiles=tiles)
    d, src = fmt.Dir(a.idx8_dir), fmt.Dir(a.source_dir)
    rows = []
    t0 = time.time()
    for unit in d.units():
        t = fmt.load_unit(d, unit, fmt.IDX8_FIELDS)
        ref = np.concatenate([src.read(n).view("<u2") for n in fmt.unit_weight_names(a.idx8_dir, unit)])
        n = ref.size
        r = {"unit": unit, "weights": n, "compressed_bytes": sum(int(t[k].size) for k in fmt.IDX8_FIELDS)}
        tc = next(iter(decs.values())).time_copy(n, a.reps)
        r["copy"] = {"median_s": float(np.median(tc)), "all_s": tc}
        line = f"{unit:24s} copy {r['copy']['median_s'] * 1e3:6.2f} ms"
        for name, dec in decs.items():
            u = dec.upload(t, n)
            dec.run(u).wait()
            out = np.empty(u["n_blocks"] if dec.nowrite else n, np.uint16)
            cl.enqueue_copy(dec.q, out, u["out"]).wait()
            want = idx8_cl.exponent_sums(ref) if dec.nowrite else ref  # decode-only: per-block exponent sums
            if not np.array_equal(out, want):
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
        "tiles": a.tiles,
        "reps": a.reps,
        "units": len(rows),
        "weights": W,
        "copy_s_total": C,
        "copy_weights_per_s": W / C,
        "copy_GBps_read_plus_write": 4 * W / C / 1e9,
        "configs": {},
        "seconds": None,
    }
    for name, dec in decs.items():
        D = sum(r[name]["median_s"] for r in rows)
        groups = sorted({dec.work_groups(-(-r["weights"] // 64)) for r in rows})  # idx8 blocks of 64
        s["configs"][name] = {"decode_s_total": D, "weights_per_s": W / D, "over_copy": D / C, "work_groups": groups}
    s["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(s, indent=1))
    with open(a.out, "w") as f:
        json.dump({"summary": s, "units": rows}, f, indent=1)


if __name__ == "__main__":
    main()
