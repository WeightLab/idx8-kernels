# Results

## 1. The OpenCL idx8 decoder on an Intel HD Graphics 500 (2026-10-03)

Data: `results/hd500_20261003T191615Z/` (session at commit d1e3752; conditions in
`conditions_*.txt`). Model: Qwen3-0.6B, 28 idx8 units, 440,401,920 weights
(`results/compress_qwen3-0.6b.log`). Kernel: `idx8_cl.py` (v1 port), 64 work-items per
work-group. Predictions: `PREDICTIONS.md`.

**Correctness (measured).** All 28 units decode bit for bit against the source weights,
with Intel's driver (NEO 24.35.030872) and with Mesa's (rusticl, Mesa 26.0.8); 8 blocks
per unit also equal the CPU reference decoder (`check_intel.txt`, `check_rusticl.txt`).
The tests pass on the GPU, and each of the 9 kernel mutants is caught there
(`mutants_intel.txt`), as on the CPU (pocl, `results/mutants_pocl_cpu.txt`).

**Speed (measured; Intel's driver; OpenCL profiling, median of 20 per unit, summed).**

| | time for the 28 units | weights per second | memory traffic |
|---|---|---|---|
| decode (idx8 -> BF16) | 3.765 s | 117 M | 0.39 GB/s (10.83 bits per weight read, 16 written) |
| copy the same BF16 weights | 0.348 s | 1,267 M | 5.07 GB/s (2 bytes read, 2 written) |

Per unit (15.7 M weights): decode 124-157 ms (median 134), copy 10.5-14.1 ms (median
13.1). Decoding takes 10.8 times as long as copying. The spread between launches of the
same unit is large (median 28% between slowest and fastest of 20): the machine was
running other services (load average 2.07 before, 6.22 after).

Reading: the port is exact on the first try, on two independent drivers, but this kernel
is far from the memory limit. It moves 0.39 GB/s while the same GPU copies at 5.07 GB/s:
decoding is limited by the serial work of each work-item (64 symbols, each a table walk
in local memory), not by memory. The CPU of the development machine, running the same
OpenCL code through pocl, decoded a unit in about 168 ms (a smoke test, not a recorded
result): this GPU kernel is in the same range as a 2-core CPU. The faster CUDA variants of
idx8-decode (v3: 64-bit bit buffer, 12-bit one-lookup table; v4: several symbols per
lookup) are the next step.

Scope: one GPU (Gen9, 12 EUs), one model, one kernel version; a shared machine.
