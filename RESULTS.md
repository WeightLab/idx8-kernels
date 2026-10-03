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

## 2. Kernels v3 and v4 on the same GPU (2026-10-03)

Data: `results/hd500_20261003T230551Z/` (session at commit 381ff4d). Same model and
protocol as section 1; 8 configurations (kernel variant : work-group size), each checked
bit for bit against the source before it was timed; v3/v4 work-groups decode 8 tiles each.

**Correctness (measured).** All four variants decode all 28 units bit for bit with
Intel's driver and with Mesa's (8 checks, `check_*.txt`); all 18 kernel mutants (9 on v1,
9 on the v3/v4 code) are caught on the GPU (`mutants_intel.txt`) and on the CPU
(`results/mutants_pocl_cpu.txt`).

**Speed (measured; Intel's driver; sum over the 28 units of the per-unit medians of 20).**

| configuration | time for the 28 units | weights per second | vs v1 | vs BF16 copy (0.347 s) |
|---|---|---|---|---|
| v1, 64 | 3.822 s | 115 M | 1.00x | 11.0x |
| v3, 64 | 2.679 s | 164 M | 1.43x | 7.7x |
| v3, 128 | 2.648 s | 166 M | 1.44x | 7.6x |
| **v3, 256** | **1.477 s** | **298 M** | **2.59x** | **4.25x** |
| v4 (3 symbols), 64 | 3.385 s | 130 M | 1.13x | 9.7x |
| v4 (3 symbols), 128 | 1.781 s | 247 M | 2.15x | 5.1x |
| v4 (3 symbols), 256 | 1.828 s | 241 M | 2.09x | 5.3x |
| v4 (4 symbols), 128 | 3.198 s | 138 M | 1.20x | 9.2x |

v1 took 3.822 s here and 3.765 s in session 1 (1.5% apart); the copy 0.347 and 0.348 s.

Reading: the fastest kernel is v3 at 256 work-items, 2.6 times v1, at 298 M weights per
second; decoding still takes 4.25 times as long as copying the BF16 weights, so it is
still bound by computation, not memory. Unlike on the A100, v4's several symbols per
lookup do not pay here: with 3 symbols it is 20% slower than v3 at their best sizes, and
with 4 symbols (a 32 KB table in local memory) it is 2.2 times slower. The work-group size
matters more than the variant, and not monotonically (v3: 64 and 128 alike, 256 1.8 times
faster; v4 with 3 symbols: 128 best). With 8 tiles per work-group the number of
work-groups also changes with the size (480 at 64 work-items, 120 at 256); which of the
two drives it was not separated here (a sweep of tiles per work-group is the next run).

Scope: one GPU (Gen9, 12 EUs), one model; tiles per work-group fixed at 8.
