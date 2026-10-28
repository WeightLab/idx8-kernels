# Why variant 5 is slower than variant 4 on the H200, and a plan (2026-10-19)

Written after `SESSION.md`, from the reports of that session only (no new GPU run). Sources: `ncu_v4.ncu-rep` / `ncu_v5.ncu-rep`
(kept out of git; raw metrics exported from them), `fused4_sass_run3.csv`, `fused5_sass.csv`, `sass_compare.txt`
(`sass_compare.py`), `warp_loop_model.txt` (`../../warp_loop_model.py`, Qwen3-0.6B idx8 units as a proxy). Everything below is
lm_head of Llama-8B, one H200 unit, unless it says otherwise. Items are labelled measured / estimated / hypothesis.

## 1. What differs between v4 and v5 (measured, first launch, locked clocks)
| metric | v4 | v5 |
|---|---|---|
| duration | 980.8 us | 1073.1 us |
| warp instructions executed | 425.3 M | 419.4 M (-1.4%) (SASS export, `sass_compare.txt`; the first launch in `ncu_v*.raw.csv` gives 425,436,352 and 419,495,618, another launch) |
| issue slots active | 55.4% | 50.3% |
| L1 hit rate, global loads (sector) | 84.0% | 67.5% |
| L1 sector misses, global loads | 30.3 M | 58.7 M |
| shared-memory config size | 167.9 KB | 233.5 KB |
| barrier stall share of samples | 14.7% | 5.1% |
| short-scoreboard stall share | 19.0% | 25.7% |
| local-memory (spill) load sectors missed | 0 | 1.03 M |
| registers per thread / blocks per SM (limit) | 38 / 3 | 40 / 3 |

Reading:
- The instruction count did not change, so v5 could only win through stalls. The barrier stalls fell as designed.
- The L1 hit rate fell by 16.5 points and the L1 misses doubled. `kernels.py` sets `preferred_shared_memory_carveout = 100`
  for v5 (shared-memory config 233.5 KB instead of 167.9 KB). Registers already cap the kernel at 3 blocks per SM
  (`launch__occupancy_limit_registers` 3), so the larger shared-memory carveout bought no occupancy and took the L1 space
  that the per-lane bitstream reads (each lane re-reads its own 32-byte sector about 8 times) depend on. Estimated L1 left:
  256 KB minus 233.5 KB for v5 against minus 167.9 KB for v4. Hypothesis, not isolated: the carveout, plus the L1 prefetch of
  lines that compete for the same space, explain the slowdown. No run varied the carveout alone.
- v5 also spills 4 bytes per thread (1.03 M local load sectors): small.
- Conclusion for v5: the design assumptions (persistence, early loads) were not refuted by this run; they were confounded by a
  setting that made the L1 smaller. This is a miss in our prediction work (H2, H3, H5, H7 refuted as written).

## 2. Where the time goes in both kernels (measured)
- Time = warp instructions / (issue rate). 132 SMs x 4 schedulers = 528 warp instructions per cycle at 100% issue; 425 M
  instructions at 1.98 GHz is 407 us at 100% issue, 740 us at the measured 55%. cuBLAS BF16 on lm_head takes 240 us.
  So even a perfect issue rate leaves the current instruction count 1.7x above cuBLAS.
- Per warp: 1,658 instructions; the decode loop runs 23.7 iterations of about 41 instructions (about 970), the multiply and set-up
  the rest (about 690, of which the multiply about 560).
- The refill block (`if (nb < 32) buf |= words[wi++] << ...`, 14 SASS instructions with 64-bit address arithmetic and a
  global load) executes in 22.0 of 23.7 iterations (0.93). Reason: a warp runs the block if any of its 32 lanes needs it, and one
  lane almost always does. A branch that is rare per lane is nearly always taken per warp. The CPU model of the loop
  reproduces this (24.05 iterations, 22.29 refills, 0.927; mutant with the threshold at 12 bits gives 0.843): `warp_loop_model.txt`.
  Cost: about 310 instructions per warp (19% of all), plus the load latency on the critical path of nearly every iteration
  (first use of the loaded word: 14.3% of all stall samples in v4, 22.3% in v5).
- Shared memory: 49% of shared-memory wavefronts are bank conflicts (random lookups into `s_mlut`); the shared-memory pipe is not
  saturated (L1 data-bank reads 11.2%, writes 6.9%). ALU pipe 51%, FMA pipe 13%.
- DRAM: 15% of peak. The kernel is bound by issue and latency, not by memory. That is why compressed bytes do not turn into time here.

## 3. Candidate changes, in order, with what each should do
Numbers are estimates from the instruction counts above, not measurements.

| id | change | bit-identical to v4 | instruction effect (per warp, of 1,658) | other effect |
|---|---|---|---|---|
| C0 | v5 with the driver's default carveout, no L1 prefetch (knob `H5_CARVEOUT`, `H5_PREFETCH=0`); also drop the 4-byte spill | yes | about 0 | L1 hit rate back to about 84%; tests whether persistence alone helps |
| C1 | refill check once per two lookups (second lookup only after a fast first one; safe because 32 bits are available at the check and a fast lookup uses at most 12); 32-bit word index instead of 64-bit pointer | yes | -150 to -250 (refill blocks 22.3 -> 11.3 per warp in the model, plus the 64-bit increments) | half the load-use waits on the loop's critical path |
| C2 | bitstream of the warp staged into shared memory with `cp.async.bulk` (the 32 blocks of a warp are contiguous: from `superblocks[sb]` to the next one), decode reads from shared memory | yes | about -100 (no LDG address work) | removes the L1 sector re-use problem and the long-scoreboard stalls; costs shared memory (about 0.8 KB average per warp, 2 KB+ worst case) and may drop to 2 blocks per SM |
| C3 | multiply with tensor cores: `mma.m16n8k16` BF16 with FP32 accumulate; the 8 groups of 4 threads (4 consecutive blocks of one row each) are rows of A, and the diagonal of D holds each group's partial dot product (B is each group's own x, off-diagonals ignored) | no (tensor-core accumulation order and rounding differ from `fmaf`) | ~~-300 to -350~~ about -180 (corrected 2026-10-19, see below) | needs a new correctness bar: against the float64 reference (now 99.98% of values equal after rounding) and the BF16 token comparison; cuBLAS (nvjet) itself uses tensor cores |
| C4 | 4 symbols per table entry | yes | fewer iterations | tried on the A100 and slower (`results/v4/PREDICTIONS.md`, README Result 7); not repeated |

**Correction (2026-10-19, same day, before any run of C3):** the C3 estimate above counted the whole multiply as
removable. Counted per 8 weights from the kernel source: now 2 x (3 + 3 operations to build the bytes, 2 `__byte_perm`,
8 shifts/masks to unpack weights and x, 4 FMA) = 40; with `mma` 2 x (3 + 3 + 2 + 1 mma) = 18. That saves 22 per 8 weights,
176 per thread block of 64, so about -180 warp instructions of 1,658 (about 11%), not -300 to -350. Building the BF16 bytes
and loading x and the exponents stay. The `mma` also needs all 32 lanes converged (invalid lanes multiply zeros), and
16 chained `mma` per thread want two accumulators.

~~Expected, if C1 to C3 each deliver what the counts say and the issue rate stays at 55% (estimate): instructions
1,658 -> about 1,000 to 1,150, lm_head about 450 to 520 us (v4: 749 us unlocked), i.e. 1.9 to 2.2x cuBLAS. The end-to-end rate on Qwen3-8B
would move from 56.7 tokens/s to about 70 to 80 (BF16 with graph: 104.6) (hypothesis).~~ Corrected with the C3 count above
(2026-10-19): instructions 1,658 -> about 1,230 to 1,330, lm_head about 0.75 to 0.80 of variant 4 at the same issue
rate (about 560 to 600 us unlocked), 2.3 to 2.5x cuBLAS; Qwen3-8B about 65 to 72 tokens/s (hypothesis). **Matching BF16 on this H200 is not within
reach of these changes** (it would need about 2.3x fewer instructions at 75% issue); the aim is the smallest loss.

## 4. The smallest-loss option that needs no new kernel
`e2e.py` already has a decoded-BF16 cache (`cached_units`, `cache_GB`, zero in all runs here). An H200 has 141 GB: Qwen3-8B (16.4 GB in BF16)
fits entirely, so with the cache the speed is BF16's and the compressed copy only saves memory/storage. A cache size sweep
(0, 25, 50, 75, 100% of the units) on the H200 gives the speed-versus-memory curve directly, with no code change. Not measured here (hypothesis: 100% cache = BF16 speed).

## 5. Session plan (one H200 with open counters, about 25 minutes, predictions first)
Order chosen so each step decides the next; each commits its prediction before the code (NORMS 3.1):
1. C0 and C1 together as separate kernels (v6a = v5 with C0; v6b = v4 with C1; v6c = v5 with C0 and C1): `bench_fused --kernel`, identity vs v4, sweep. Decision rule: keep what is faster than v4 by at least 3% and bit-identical; otherwise stop.
2. ncu of the winner against v4 (same flags as `run_hopper.sh`) to check that L1 hit rate, instructions and issue slots moved as predicted.
3. Cache sweep (section 4) in the same session: no compile risk, answers the practical question.
4. C2 and C3 only if 1 and 2 hold; C3 is the largest gain but changes the numerics and needs its own acceptance test first.
Cost control: same `watch_pod.sh`; the pod is destroyed at ALL DONE.
Local checks before the pod: NVRTC compile for sm_80/86/89/90, PTX of the 16 existing kernels unchanged, a CPU model of the new schedule (`warp_loop_model.py` covers C1), mutant tests.
