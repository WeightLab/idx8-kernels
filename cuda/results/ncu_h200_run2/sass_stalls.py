"""Warp-stall samples per SASS instruction of fused_matvec4_idx8_v4 on the H200 (first captured launch, lm_head).
Input: fused4_sass.csv, exported with
    ncu --import ncu_fused4.ncu-rep --page source --kernel-name regex:fused --launch-skip 0 --launch-count 1 --print-source sass --csv
(ncu 2025.3.1; the .ncu-rep itself is kept out of git). The export lists each instruction twice; duplicates are dropped.
    python3 -I sass_stalls.py > sass_stalls.txt
"""
import collections, csv
rows = list(csv.reader(open("fused4_sass.csv"))); hdr = rows[1]; idx = {h: i for i, h in enumerate(hdr)}
num = lambda x: (lambda v: v)(float(x)) if x.replace(".", "", 1).isdigit() else None
seen, u = set(), []
for r in rows[2:]:
    if len(r) < 40 or num(r[idx["Warp Stall Sampling (All Samples)"]]) is None or r[0] in seen:
        continue
    seen.add(r[0]); u.append(r)
f = lambda r, c: num(r[idx[c]]) or 0.0
S = "Warp Stall Sampling (All Samples)"; tot = sum(f(r, S) for r in u); W = 256512      # warps of the launch
ex = sum(f(r, "Instructions Executed") for r in u)
print(f"{len(u)} SASS instructions, {int(tot)} stall samples, {ex / W:.0f} warp instructions executed per warp")
share = lambda p: sum(f(r, S) for r in u if p(r)) / tot * 100
print(f"first use of the bitstream word (SHF.L.U32 R10, R8, R31): {share(lambda r: 'SHF.L.U32 R10, R8, R31' in r[1]):.1f}% of samples; the next shift (SHF.L.U64.HI R14, R26, R23): {share(lambda r: 'SHF.L.U64.HI R14, R26, R23, R14' in r[1]):.1f}%")
print(f"exit barrier (@P0 EXIT): {share(lambda r: r[1].strip().startswith('@P0   EXIT')):.1f}%; BSSY before it: {share(lambda r: 'BSSY B1, 0x7c38677bd6a0' in r[1]):.1f}%")
print("stall reasons, share of all samples: " + ", ".join(f"{c[6:]} {sum(f(r, c) for r in u) / tot * 100:.1f}%" for c in ("stall_long_sb", "stall_short_sb", "stall_barrier", "stall_wait", "stall_not_selected", "stall_mio", "stall_math")))
h = collections.defaultdict(lambda: [0, 0.0, 0.0])
for r in u:
    k = round(f(r, "Instructions Executed") / W, 1); h[k][0] += f(r, "Instructions Executed"); h[k][1] += f(r, S); h[k][2] += 1
print("by how often an instruction runs per warp (instructions, share of executed instructions, share of samples):")
for k, v in sorted(h.items(), key=lambda x: -x[1][0])[:6]:
    print(f"  {k:5.1f}x: {int(v[2]):4d} SASS instructions, {v[0] / ex * 100:5.1f}% of instructions, {v[1] / tot * 100:5.1f}% of samples")
