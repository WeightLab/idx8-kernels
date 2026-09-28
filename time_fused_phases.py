"""Where the fused idx8 kernel's time goes, without GPU performance counters (Nsight
Compute is not allowed on RunPod): the probe copy of fused_matvec2_idx8_v4
(fused_matvec2_probe_idx8_v4) run over every matrix of a model, with phases switched
off one at a time, next to the runtime kernel in the same session.

Reported:
- total time (CUDA events, median of --repeat) of the runtime kernel, the probe with
  every phase, and the probe in each reduced mode: 1 tables only, 2 no decode, 3 no
  multiply;
- from the probe's clock64() stamps (every phase on): per phase, the median over CUDA
  blocks of the cycles thread 0 spent between the two barriers, and its share of the
  block's time. These are per-block latencies, not throughput: blocks overlap on an SM.

    python time_fused_phases.py --idx8 DIR --source DIR [--out results/X.json]
"""
import argparse, json, time
from pathlib import Path

import cupy as cp
import numpy as np
import torch

from bench_fused import names
from kernels import FusedMatvec2, Idx8Unit, _launch, idx8_kernel, time_kernel
from units import IDX8_FIELDS, Dir, idx8_index, load_unit, words_be

PHASES = ["tables", "index + prefix", "decode", "multiply + reduce", "write rows"]


def probe(m, x_ptr, out_ptr, mode, stamps):
    """Launch fused_matvec2_probe_idx8_v4 exactly as FusedMatvec2 launches its kernel."""
    u = m.u
    _launch(idx8_kernel("fused_matvec2_probe_idx8_v4"), m.grid, (m.T,),
            (u.luts, np.int32(u.n_luts), u.words, u.sm, u.lengths, u.superblocks, u.esc_blocks,
             u.esc_lens, np.int32(u.n_esc), np.int32(u.minlen), u.mlut,
             np.int64(m.b0), np.int64(m.n_blocks), np.uint64(x_ptr), np.int32(m.in_f),
             np.uint64(out_ptr), np.int32(mode), stamps), m.shared, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    i8, src = Dir(a.idx8), Dir(a.source)
    units = [u for u in i8.units() if u != "model.embed_tokens"]
    torch.manual_seed(0)
    xs = {}
    totals = {k: 0.0 for k in ("runtime", "probe_all", "probe_tables_only", "probe_no_decode", "probe_no_multiply")}
    cycles = []                                       # per matrix: stamps of every CUDA block
    for u in units:
        t = load_unit(i8, u, IDX8_FIELDS)
        g = Idx8Unit(t, idx8_index(t), words_be(t["encoded_exponent"]), version=4, threads=768, syms=3)
        shapes = [src.index[n][3]["shape"] for n in names(a.idx8, u)]
        mats, first = [], 0
        for o, i in shapes:
            mats.append(FusedMatvec2(g, first, o, i))
            first += o * i // 64
            xs.setdefault(i, torch.randn(i, dtype=torch.bfloat16, device="cuda"))
        y = torch.empty(max(o for o, _ in shapes), dtype=torch.bfloat16, device="cuda")
        st = [cp.zeros(6 * m.grid[0], cp.int64) for m in mats]

        def run(mode=None):
            for m, s in zip(mats, st):
                x = xs[m.in_f].data_ptr()
                if mode is None:
                    m(x, y.data_ptr())
                else:
                    probe(m, x, y.data_ptr(), mode, s)
        totals["runtime"] += time_kernel(lambda: run(None), a.repeat)[0]
        totals["probe_all"] += time_kernel(lambda: run(0), a.repeat)[0]
        totals["probe_tables_only"] += time_kernel(lambda: run(1), a.repeat)[0]
        totals["probe_no_decode"] += time_kernel(lambda: run(2), a.repeat)[0]
        totals["probe_no_multiply"] += time_kernel(lambda: run(3), a.repeat)[0]
        run(0)
        cp.cuda.Device().synchronize()
        cycles += [cp.asnumpy(s).reshape(-1, 6) for s in st]
        print(u, {k: round(v, 3) for k, v in totals.items()}, flush=True)
        torch.cuda.empty_cache()
        cp.get_default_memory_pool().free_all_blocks()
    allc = np.concatenate(cycles)
    d = np.diff(allc, axis=1).astype(np.float64)       # cycles per phase, per CUDA block
    whole = allc[:, 5] - allc[:, 0]
    phases = {p: {"median_cycles": float(np.median(d[:, k])),
                  "median_share_of_block": float(np.median(d[:, k] / whole))} for k, p in enumerate(PHASES)}
    s = {"gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d"), "units": len(units),
         "cuda_blocks": int(allc.shape[0]), "total_ms": totals,
         "probe_over_runtime": totals["probe_all"] / totals["runtime"],
         "median_block_cycles": float(np.median(whole)), "phases": phases}
    print(json.dumps(s, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
