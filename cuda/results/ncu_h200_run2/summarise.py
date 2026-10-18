"""Summarise the raw ncu CSVs of this session (one row per profiled launch). Usage: python3 -I summarise.py > summary.txt"""
import csv, re
M = {
 "dur_us": "gpu__time_duration.sum",
 "dram_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
 "dram_GBs": "dram__bytes.sum.per_second",
 "dram_read_MB": "dram__bytes_read.sum",
 "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
 "issue_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
 "warps_active_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
 "regs": "launch__registers_per_thread",
 "smem_blk_KB": "launch__shared_mem_per_block_allocated",
 "lim_regs": "launch__occupancy_limit_registers",
 "lim_smem": "launch__occupancy_limit_shared_mem",
 "lim_warps": "launch__occupancy_limit_warps",
 "bank_conf": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
 "smem_wavefronts": "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
}
STALL = re.compile(r"^smsp__average_warps_issue_stalled_(.+)_per_issue_active\.ratio$")
SCALE = {"dur_us": {"ns": 1e-3, "us": 1, "ms": 1e3, "s": 1e6},
         "dram_read_MB": {"byte": 1e-6, "Kbyte": 1e-3, "Mbyte": 1, "Gbyte": 1e3, "Tbyte": 1e6},
         "dram_GBs": {"Mbyte/s": 1e-3, "Gbyte/s": 1, "Tbyte/s": 1e3},
         "smem_blk_KB": {"byte/block": 1e-3, "Kbyte/block": 1}}   # units differ between the files (ncu picks them per value)
def load(name):
    rows = list(csv.reader(open(name + ".raw.csv"))); h = rows[0]; units = rows[1]; body = rows[2:]
    idx = {c: i for i, c in enumerate(h)}
    out = []
    for r in body:
        d = {k: (float(r[idx[v]]) if v in idx and r[idx[v]] not in ("", "n/a") else None) for k, v in M.items()}
        for k, tab in SCALE.items():
            if d[k] is not None:
                d[k] *= tab[units[idx[M[k]]]]   # KeyError on an unknown unit, on purpose
        st = {STALL.match(c).group(1): float(r[i]) for c, i in idx.items() if STALL.match(c) and r[i] not in ("", "n/a")}
        d["kernel"] = r[idx["Kernel Name"]][:40]; d["grid"] = r[idx["launch__grid_dim_x"]]; d["stalls"] = st
        out.append(d)
    return out
f = lambda x, p=1: "n/a" if x is None else f"{x:.{p}f}"
import sys
NAMES = sys.argv[1:] or ["ncu_fused4", "ncu_cublas_bf16", "ncu_fused4_clocknone", "ncu_cublas_bf16_clocknone"]
for name in NAMES:
    print("==", name)
    for n, d in enumerate(load(name)):
        bc = d["bank_conf"]; wf = d["smem_wavefronts"]
        print(f"[{n}] {d['kernel']:<48} grid={d['grid']:>7} dur={f(d['dur_us'])}us dram={f(d['dram_pct'])}% ({f(d['dram_GBs'],0)} GB/s, read {f(d['dram_read_MB'],0)} MB) "
              f"sm={f(d['sm_pct'])}% issue={f(d['issue_pct'])}% warps_active={f(d['warps_active_pct'])}% regs={f(d['regs'],0)} smem/blk={f(d['smem_blk_KB'])}KB "
              f"limits(regs/smem/warps)={f(d['lim_regs'],0)}/{f(d['lim_smem'],0)}/{f(d['lim_warps'],0)} bank_conf/wavefronts={f(100*bc/wf) if bc is not None and wf else 'n/a'}%")
        s = d["stalls"]; tot = sum(v for k, v in s.items() if k != "selected") or 1
        top = sorted(((v / tot, k) for k, v in s.items() if k != "selected"), reverse=True)[:4]
        print("      stalls (share of non-'selected' stall ratio): " + ", ".join(f"{k} {100*v:.0f}%" for v, k in top))
