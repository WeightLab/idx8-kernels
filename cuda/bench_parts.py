"""Where a decode's time goes, and what a fused decode-in-matmul would compete with,
per unit of a dense model (RESULTS.md Result 7):

- idx8 full decode (v3; v4 with 3 symbols) against the same kernel with the BF16
  write-out removed (kernels.py NOWRITE: it writes one checksum per block, which is
  checked against the full decode's output);
- the cuBLAS batch-1 BF16 matvec (torch F.linear, one token) on the unit's matrix
  shapes, the kernel a fused decoder would replace;
- device-to-device copy bandwidth, measured.

    python bench_parts.py --idx8 DIR --source DIR [--out results/X.json]
"""
import argparse, json, platform, time
from pathlib import Path

import cupy as cp
import torch
import torch.nn.functional as F

from kernels import Idx8Unit, time_kernel
from units import IDX8_FIELDS, Dir, idx8_index, load_unit, words_be

ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def shapes(src, unit):
    names = [f"{unit}.{a}.weight" for a in ATTRS] if unit.startswith("model.layers.") else [f"{unit}.weight"]
    return [tuple(src.index[n][3]["shape"]) for n in names]


def block_sums(out_u16, n_blocks):
    """Per-block sums of exponent symbols mod 2^16, from a full BF16 decode."""
    e = ((out_u16 >> 7) & 0xFF).astype(cp.uint32)
    pad = n_blocks * 64 - e.size
    if pad:
        e = cp.concatenate([e, cp.zeros(pad, cp.uint32)])
    return (e.reshape(n_blocks, 64).sum(axis=1) & 0xFFFF).astype(cp.uint16)


def copy_bandwidth(nbytes=2 << 30, repeat=20):
    a, b = cp.empty(nbytes, cp.uint8), cp.empty(nbytes, cp.uint8)
    ms, _ = time_kernel(lambda: cp.copyto(b, a), repeat)
    return 2 * nbytes / ms / 1e6              # GB/s, read + write


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--units", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    i8, src = Dir(a.idx8), Dir(a.source)
    units = i8.units()[: a.units or None]
    bw = copy_bandwidth()
    print(f"copy bandwidth {bw:.1f} GB/s (read + write)", flush=True)
    rows = []
    for u in units:
        t = load_unit(i8, u, IDX8_FIELDS)
        ix, words = idx8_index(t), words_be(t["encoded_exponent"])
        comp = int(sum(t[k].size for k in IDX8_FIELDS))
        row = {"unit": u, "weights": int(t["sign_mantissa"].size), "compressed_bytes": comp}
        for name, ver, thr in (("v3", 3, 512), ("v4", 4, 768)):
            g = Idx8Unit(t, ix, words, version=ver, threads=thr, syms=3)
            full = g.decode()
            want = block_sums(full, g.n_blocks)
            sums = cp.zeros(g.n, cp.uint16)
            g.decode_only(sums)
            ok = bool(cp.array_equal(sums[: g.n_blocks], want))
            ms_full, _ = time_kernel(g.decode, a.repeat)
            ms_dec, _ = time_kernel(lambda: g.decode_only(sums), a.repeat)
            row[name] = {"full_ms": ms_full, "decode_only_ms": ms_dec, "checksum_ok": ok}
        ws = [torch.randn(o, i, dtype=torch.bfloat16, device="cuda") for o, i in shapes(src, u)]
        xs = {i: torch.randn(1, i, dtype=torch.bfloat16, device="cuda") for _, i in shapes(src, u)}

        def gemv():
            for w in ws:
                F.linear(xs[w.shape[1]], w)
        row["bf16_matvec_ms"], _ = time_kernel(gemv, a.repeat)
        ws.clear()
        xs.clear()
        torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()
        rows.append(row)
        print(f"{u:24s} v3 {row['v3']['full_ms']:.3f}/{row['v3']['decode_only_ms']:.3f}  "
              f"v4 {row['v4']['full_ms']:.3f}/{row['v4']['decode_only_ms']:.3f} ms (full/decode only)  "
              f"matvec {row['bf16_matvec_ms']:.3f} ms  ok={row['v3']['checksum_ok'] and row['v4']['checksum_ok']}",
              flush=True)
    tot = lambda f: sum(f(r) for r in rows)
    n, comp = tot(lambda r: r["weights"]), tot(lambda r: r["compressed_bytes"])
    summary = {
        "gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"),
        "torch": torch.__version__, "cupy": cp.__version__, "python": platform.python_version(),
        "units": len(rows), "weights": n, "compressed_bytes": comp,
        "copy_GBps_read_plus_write": bw,
        "all_checksums_ok": all(r[k]["checksum_ok"] for r in rows for k in ("v3", "v4")),
        "total_ms": {k: tot(lambda r, k=k: r[k.split("_", 1)[0]][k.split("_", 1)[1]])
                     for k in ("v3_full_ms", "v3_decode_only_ms", "v4_full_ms", "v4_decode_only_ms")},
        "bf16_matvec_total_ms": tot(lambda r: r["bf16_matvec_ms"]),
    }
    summary["v4_decode_only_GBps_compressed_in"] = comp / summary["total_ms"]["v4_decode_only_ms"] / 1e6
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
