# Results

Commit hashes cited here from before 2026-10-07 were rewritten that day; the old-to-new map is in
`../REWRITTEN_HASHES.md`.

## 1. The OpenCL idx8 decoder on an Intel HD Graphics 500 (2026-10-03)

Data: `results/hd500_20261003T191615Z/` (session at commit d1e3752; conditions in
`conditions_*.txt`). Model: Qwen3-0.6B, 28 idx8 units, 440,401,920 weights
(`results/compress_qwen3-0.6b.log`). Kernel: `idx8_cl.py` (v1 port), 64 work-items per
work-group. Predictions: `PREDICTIONS.md`.

**Correctness (measured).** All 28 units decode bit for bit against the source weights,
with Intel's driver (NEO 24.35.030872) and with Mesa's (rusticl, Mesa 26.0.8); 8 blocks
per unit also equal the CPU reference decoder (`check_intel.txt`, `check_rusticl.txt`).
The tests pass on the GPU, and each of the 9 kernel mutants is caught there
(`mutants_intel.txt`), as on the CPU (pocl; that 9-mutant run is `results/mutants_pocl_cpu.txt` as of commit a1e7995,
since overwritten by the 18-mutant run of section 2).

**Speed (measured; Intel's driver; OpenCL profiling, median of 20 per unit, summed).**

| | time for the 28 units | weights per second | memory traffic |
|---|---|---|---|
| decode (idx8 -> BF16) | 3.765 s | 117 M | 0.39 GB/s (10.83 bits per weight read, 16 written) |
| copy the same BF16 weights | 0.348 s | 1,267 M | 5.07 GB/s (2 bytes read, 2 written) |

Per unit (15.7 M weights): decode 124-157 ms (median 134), copy 10.5-14.1 ms (median
13.1). Decoding takes 10.8 times as long as copying. The spread between launches of the
same unit is large (slowest minus fastest of 20, divided by their median: median 27.6% over the 28 units): the machine was
running other services (load average 2.07 before, 6.22 after).

Reading: the port is exact in its first GPU session, on two independent drivers, but this kernel
is far from the memory limit. It moves 0.39 GB/s while this repository's copy kernel (one 16-bit value per
work-item, not shown to reach the memory limit) moves 5.07 GB/s on the same GPU: decoding is limited, we infer, by the
serial work of each work-item (64 symbols, each a table walk in local memory), not by memory. The CPU of the
development machine, running the same OpenCL code through pocl, decoded a unit in about 168 ms (a smoke test,
transcribed in `results/transcribed_unrecorded.md`, weaker evidence than a data file): this GPU kernel is in the same range as a 2-core CPU. The faster CUDA variants of
idx8-kernels/cuda (v3: 64-bit bit buffer, 12-bit one-lookup table; v4: several symbols per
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

| configuration | time for the 28 units | weights per second | vs v1 (speed-up: time v1 / time) | vs BF16 copy (time / 0.347 s) |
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
still bound, we infer, by computation, not memory. Unlike on the A100, v4's several symbols per
lookup do not pay here: with 3 symbols it is 20% slower than v3 at their best sizes, and
with 4 symbols (a 32 KiB table in local memory) it is 2.2 times slower. The work-group size
matters more than the variant, and not monotonically (v3: 64 and 128 alike, 256 1.8 times
faster; v4 with 3 symbols: 128 best). With 8 tiles per work-group the number of
work-groups also changes with the size (480 at 64 work-items, 120 at 256); which of the
two drives it was not separated here (a sweep of tiles per work-group is the next run).

Scope: one GPU (Gen9, 12 EUs), one model; tiles per work-group fixed at 8.

## 3. What makes 256 work-items faster: tiles per work-group (2026-10-03)

Data: `results/hd500_20261003T233319Z/` (commit f311729; kernels as in section 2). Each
configuration is variant : work-group size : tiles per work-group; its output was checked
bit for bit before timing. Sum over the 28 units of the per-unit medians of 20; the BF16
copy took 0.340 s.

| configuration | work-groups per unit | time for the 28 units | weights per second |
|---|---|---|---|
| v3 : 256 : 1 | 960 | 1.515 s | 291 M |
| v3 : 256 : 2 | 480 | 1.526 s | 289 M |
| v3 : 256 : 4 | 240 | 1.487 s | 296 M |
| v3 : 256 : 8 | 120 | 1.475 s | 299 M |
| v3 : 256 : 16 | 60 | 1.469 s | 300 M |
| v3 : 256 : 32 | 30 | 1.470 s | 300 M |
| v3 : 128 : 16 | 120 | 2.599 s | 169 M |
| v3 : 64 : 32 | 120 | 2.587 s | 170 M |
| v3 : 128 : 32 | 60 | 2.586 s | 170 M |
| v3 : 64 : 64 | 60 | 2.548 s | 173 M |
| v4 (3 symbols) : 128 : 16 | 120 | 1.739 s | 253 M |
| v4 (3 symbols) : 256 : 8 | 120 | 1.847 s | 238 M |

Measured. v3 : 256 : 8 took 1.4746 s here and 1.4773 s in session 2, on a much busier
machine this time (load average 6.6-6.9 against 0.06-0.84): the medians reproduce within
0.2%.

Reading: the hypothesis of section 2 is wrong. Neither the number of tiles per
work-group (1 to 32) nor the number of work-groups (960 down to 30) changes v3's time by
more than 4%: loading the tables per work-group costs little. What matters is the
work-group size itself: at the same number of work-groups, 256 work-items decode 1.75
times as fast as 64 or 128. And the best variant depends on it: at 128 work-items v4 (3
symbols) beats v3 by 1.5x, at 256 v3 beats v4. Why the size matters so much on this GPU
is not measured here. A hypothesis to test next: how many work-groups fit at once on the
GPU is limited by local memory (each work-group holds its own copy of the tables, 9.5 KB
for v3, 18 KB for v4), and the compiler's choice of SIMD width differs with the size;
both can be queried from the driver (`CL_KERNEL_LOCAL_MEM_SIZE`,
`CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE`) and tested by keeping the tables in
global memory instead.

## 4. Local memory was the limit: tables in global memory (2026-10-04)

Data: `results/hd500_20261004T005801Z/` (commit 488eaf6) and, for the mutants,
`results/hd500_20261004T011259Z/` (commit ae53393). New variants read the decoding tables
from global memory (v3g, v4s3g) or constant memory (v3c) instead of copying them into each
work-group's local memory; the rest of the kernel is unchanged.

**What the driver compiled (measured, `kinfo_intel.json`).** Every kernel reports a preferred work-group size
multiple of 32 (`PREFERRED_WORK_GROUP_SIZE_MULTIPLE`, recorded as `simd_width`), whatever the work-group size; we read
it as SIMD 32, a proxy: the driver did not answer the sub-group size query. Local memory per work-group (64 KiB
available):

| kernel | 64 work-items | 128 | 256 |
|---|---|---|---|
| v3 (tables in local memory) | 14,336 B | 18,432 B | 27,648 B |
| v4, 3 symbols (local) | | 26,624 B | 35,840 B |
| v3g / v3c / v4s3g (tables in global or constant memory) | 5,120 B | 9,216 B | 18,432 B |

**Correctness (measured).** v3g, v3c and v4s3g decode all 28 units bit for bit with both
drivers (6 checks); 20 of 20 kernel mutants caught on the GPU.

**Speed (measured; Intel's driver; 8 tiles per work-group; BF16 copy 0.362 s).**

| configuration | time for the 28 units | weights per second | vs BF16 copy |
|---|---|---|---|
| v3, 64 / 128 / 256 (tables local) | 2.703 / 2.616 / 1.474 s | 163 / 168 / 299 M | 7.5x / 7.2x / 4.1x |
| v3g, 64 / 128 / 256 (global) | 1.504 / 1.517 / 1.557 s | 293 / 290 / 283 M | 4.2x / 4.2x / 4.3x |
| v3c, 64 / 128 / 256 (constant) | 1.500 / 1.537 / 1.545 s | 294 / 287 / 285 M | 4.1x / 4.2x / 4.3x |
| v4 (3 symbols), 128 (local) | 1.782 s | 247 M | 4.9x |
| **v4s3g, 128 (global)** | **0.932 s** | **473 M** | **2.6x** |
| v4s3g, 256 (global) | 0.994 s | 443 M | 2.7x |

Reading: with the tables out of local memory, v3 runs at the same speed at every
work-group size (1.50-1.56 s), the speed it reached before only at 256 work-items: copying
the tables into each work-group's local memory was what limited 64 and 128. It also held
back v4: its 3-symbol table (16 KiB) is the largest of the kernels in this table, and in global memory, where the
GPU's cache serves it, v4 becomes the fastest of them, at 473 M weights per second, 1.58 times v3's best in this
session (v1 was not timed here; against v1's 3.822 s of section 2, a cross-session ratio, about 4.1 times). Decoding now takes 2.6 times the time of copying the BF16
weights. Why 64 and 128 work-items ran equally slowly with local tables, when 128 uses less
local memory per work-item, is not measured; the driver does not answer Intel's queries
for the EU layout or register spills on this GPU.

Scope: one GPU, one model; a busy machine (load average 5.5 before, 9.3 after); the
medians of v3 at 256 match sessions 2 and 3 within 0.3%.

## 5. A bug in the fast table, inherited from idx8-kernels/cuda (found and fixed 2026-10-04)

A mutant survived on the GPU (session 2026-10-04T06:22Z): the decode-only sum could drop
the top bit of the symbols that v4 decodes several to a lookup, and no test noticed,
because in the real weights checked (Qwen3-0.6B, Qwen3-8B) those short codes are all exponents below 128. To kill it, a
synthetic unit with large exponents (`make_testdata.py`: two 256 x 256 matrices of N(0,
8^2) weights, 80% of exponents >= 128, compressed by df11pack `--index idx8 --safe`;
`testdata/`) was added to the tests. On it, v1 decodes every weight right, but every v3/v4
variant got 821 of 131,072 weights wrong, and so did idx8-kernels/cuda's own CPU references of
v3 and v4.

Cause (measured on the first wrong weight, 9,361): the 12-bit fast table was built by
decoding each 12-bit window followed by zeros, on the assumption that "a prefix code
decodes the same whatever follows it". There the real code was 14 bits long (exponent
117): the table should have sent it to the full walk. With zeros in its last two bits the
walk went down another code's branch (DF11 table 1, entry 176, a jump to table 2) and read
table 2's position 0, a byte the official encoder leaves over from a previous table (df11pack
`--luts compat`; df11pack measured these positions unreachable by a real stream, and they
are, but zero padding is not a real stream). It held 120, whose code is 10 bits long, so
the table accepted it.

Fix (`idx8_format.fast_lut`, commit 1abf961): an entry is kept only if all 16 values of
the 4 bits after the window decode, within the first two tables (16 real bits), to the
same symbol of at most 12 bits; one of those values is the real stream's, so the symbol is
the one the full walk finds. New tests: the fast table against a full walk at every code
position of the synthetic unit and at the first 200,000 positions (about 1.3%) of 2 of the 28 Qwen3-0.6B units (fails
on the old version: 35 wrong positions on the synthetic unit), and every variant on the synthetic unit. On real data
nothing changes: 0 of 4,096 entries differ in each of the 28 Qwen3-0.6B units and the 38 Qwen3-8B units (the files
idx8-kernels/cuda was measured on), so every result before this one stands.

Data (added 2026-10-28, review): the numbers above for the synthetic unit and the 28 Qwen3-0.6B units are reproduced
on the CPU by `results/fast_lut_bug_20261028/repro_fast_lut.py` against the fast_lut before the fix
(`idx8_format_before_fix.py`, from f0a16e9^), output in `output.txt`: 821 of 131,072 wrong, first at 9,361; 35 wrong
positions, 0 after the fix; 0 entries differ in all 28 units. The 38 Qwen3-8B units were not rerun (no local files);
that figure rests on the 2026-10-04 text only.

The same function is in `../cuda/units.py` (behind its CUDA v3/v4 kernels) and in
[df11-kernels `cuda/tables.py`](https://github.com/WeightLab/df11-kernels/blob/main/cuda/tables.py); ~~not changed here~~ *(2026-10-28: both now carry the fix, checked by diff)*.

## 6. v4 with tables out of local memory, and the cost of the write-out (2026-10-04)

Data: `results/hd500_20261004T062229Z/` (commit 8acc3f1). Load average 0.08 before, 9.61
after. All configurations checked against the source before timing.

| configuration | time for the 28 units | weights per second | vs BF16 copy (0.354 s) |
|---|---|---|---|
| v4s3g, 64 / 96 / 128 / 192 / 256 work-items | 0.842 / **0.630** / 0.956 / 0.710 / 1.006 s | 523 / **699** / 461 / 621 / 438 M | 2.4 / **1.8** / 2.7 / 2.0 / 2.8x |
| v4s4g (4 symbols, global), 64 / 128 / 256 | 0.874 / 0.910 / 0.944 s | 504 / 484 / 467 M | 2.5 / 2.6 / 2.7x |
| v4s3c (constant memory), 64 / 128 | 0.915 / 0.942 s | 481 / 467 M | 2.6 / 2.7x |
| v3g, 64 | 1.516 s | 291 M | 4.3x |

**The write-out** (timed as the full kernel minus the same kernel without the write-out, `_nw`):
v3g at 64 decodes in 1.031 s without it (32.0% of its time is the write-out); v4s3g in
0.525 s at 64 (37.6%) and 0.532 s at 128 (44.4%). On the A100 the write-out was 40% of
v3 and 48% of v4 (idx8-kernels/cuda Result 7).

Reading: v4 with 3 symbols and global tables at 96 work-items is the fastest so far, 699 M
weights per second, 1.8 times the time of a BF16 copy. The work-group size does not act
monotonically: 96 and 192 (multiples of 96) are fast, 64, 128 and 256 slower. 96 work-items
at SIMD 32 is three hardware threads per work-group; why that suits this GPU is not
measured, and this single run of the effect is to be repeated before it is relied on.
A 4-symbol table no longer loses once out of local memory, and constant memory gives
nothing over global.

## 7. The fix on the GPU, and the work-group sizes of v4s3g again (2026-10-04)

Data: `results/hd500_20261004T064606Z/` (commit 452a0f1, with the fixed fast_lut). The
9 tests pass on the GPU, the synthetic unit and the fast-table property test included; all
23 kernel mutants are caught there, the two that drop the top bit of multi-lookup symbols
by the synthetic unit; v3 and v4s3g decode all 28 units bit for bit with both drivers.

v4s3g (3 symbols per lookup, tables in global memory), BF16 copy 0.353 s:

| work-items | 64 | 96 | 128 | 160 | 192 | 224 | 256 |
|---|---|---|---|---|---|---|---|
| time for the 28 units | 0.911 s | **0.657 s** | 0.946 s | 0.793 s | 0.679 s | 0.664 s | 0.992 s |
| weights per second | 484 M | **670 M** | 466 M | 556 M | 649 M | 664 M | 444 M |
| vs BF16 copy | 2.6x | **1.9x** | 2.7x | 2.2x | 1.9x | 1.9x | 2.8x |

Measured. 96 work-items is again the fastest (0.630 s in session 5, 4.3% apart, on a
busier machine). The three slowest sizes are the powers of two (64, 128, 256); 96, 192
and 224 run 1.34-1.51 times faster than them (time of a power-of-two size / time of 96, 192 or 224). A memory access pattern that repeats with a
power-of-two period (each tile writes T x 128 bytes) would explain it; that is a hypothesis,
not measured.

## 8. A decoder for standard DFloat11 files (2026-10-04)

**Moved** to df11-kernels/intel (`RESULTS.md` there), with the DF11 kernel (decided 2026-10-04, committed 2026-10-06, c5dfda8). The
raw data of its sessions stays here: `results/hd500_20261004T071236Z/`.

## 9. The tests' reach on this GPU (2026-10-04)

**Moved** (decided 2026-10-04, committed 2026-10-06) to df11-kernels/intel (`RESULTS.md` there): this section was about the
DF11 kernel's mutants. Raw data stays here: `results/hd500_20261004T082139Z/`,
`results/hd500_20261004T084835Z/`. In the first of them all 23 idx8 mutants were caught
too (`mutants_intel.txt`); the second ran only the DF11 barrier mutant.

## 10. Tests and mutants on the CPU after the DF11 move (2026-10-06)

Data: `results/tests_pocl_cpu_20261006.txt`, `results/mutants_pocl_cpu_20261006.txt`,
`results/mutants_pocl_cpu_skip_check_20261006.txt` (pocl, i3-2365M; base c372b31 with the
move uncommitted). The 10 tests pass. 22 of the 23 mutants are caught: 20 by a failed test,
1 by a memory fault (exit -11), 1 because the process was killed (exit -9; the kernel log
shows an out-of-memory kill at that time, `results/mutants_oom_kills_20261006.txt`), which is weaker evidence than a
failed comparison.

**Not caught on the CPU:** `local LUT copy skipped (TSPACE 0)`. It is caught on the HD 500
in all 5 sessions that ran it up to 2026-10-06 (`results/hd500_2026100*/mutants_intel.txt`), and in the session of
2026-10-19 (6 of 6). Hypothesis, not
checked: pocl's local memory still holds the tables left by an earlier, unmutated kernel
run in the same process, so skipping the copy changes nothing there. It is now skipped on
CPU devices, with a SKIP line (`GPU_ONLY` in `mutants.py`), and still run on GPUs. ~~That the
skip does not trigger on a GPU follows from the device-type check; it was not run on a GPU.~~ *2026-10-28: the session
of 2026-10-19 ran it on the GPU: not skipped, and caught (`results/hd500_20261019T074742Z/mutants_intel.txt`).*

Note (2026-10-28): one of the 22 was counted caught only because its test process was killed (exit -9). `mutants.py`
now reports such a kill as INCONCLUSIVE and does not count it as caught.

## 11. One refill check per two lookups (PAIR), 2026-10-19

Data: `results/hd500_20261019T074742Z/` (terminal output `results/hd500_session_stdout.txt`; commit d7fe772; Intel driver 24.35.030872; host and user names replaced in the
files, as in earlier sessions). Predictions: `PREDICTIONS.md`, "Session with PAIR".

Correctness (measured): the 10 tests pass on the GPU; all 25 kernel mutants are caught, the two new pair mutants included
(`mutants_intel.txt`); v4s3p and v4s3gp decode all 28 units of Qwen3-0.6B bit for bit with Intel's driver and with rusticl
(`check_*_v4s3p.json`, `check_*_v4s3gp.json`).

Speed (measured, Intel's driver, 28 units, 440,401,920 weights, median of 20 per unit summed; BF16 copy 0.307 s in this
session, timed at 96 work-items, the first configuration's size; the copy ran at 64 in every earlier session except
2026-10-03T23:33Z (256): copy ratios compare only within a session):

| work-items | v4s3g | v4s3gp | v4s3gp / v4s3g |
|---|---|---|---|
| 64 | 0.724 s | 0.670 s | 0.926 |
| 96 | 0.546 s | **0.508 s** (867 M weights/s, 1.65x the copy) | 0.930 |
| 192 | 0.564 s | 0.531 s | 0.942 |
| 224 | 0.538 s | 0.512 s | 0.953 |
| 96, decode only (`_nw`) | 0.348 s | 0.309 s | 0.889 |

Check of the predictions: 1 (bit for bit, tests, 25 mutants) right; 2 (ratio 0.85-0.97 at 96, below 1.00 at 64, 192, 224)
right, 0.930; 3 (decode-only ratio 0.80-0.95) right, 0.889. v4s3gp at 96 work-items, 0.508 s, is the fastest of the 10
configurations timed in this session (v4s3p was not timed). Note:
v4s3g at 96 took 0.546 s here against 0.657 s in section 7 (same code path; the machine is shared and its load differed),
so compare only within a session.
