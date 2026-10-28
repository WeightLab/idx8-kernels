# Predictions: Nsight Compute on the fused idx8 kernel (one RTX A6000, Lium)

Written 2026-10-18, before any run on this GPU, and committed on its own (NORMS 3.1). Not to be
edited after the run; the check goes in `SESSION.md`, dated, one line per prediction, misses kept.
Written after the H200 session (`../ncu_h200/`, same day), so these use its numbers; the L40S file
(`../ncu_l40s/PREDICTIONS.md`) was never run.

What exists before the session. H200 (`../ncu_h200/SESSION.md`), kernel `fused_matvec4_idx8_v4` on
lm_head (128256 rows, grid 16032 blocks of 512 threads, 706 MB read): 980 us, DRAM 15.05% of the
4.8 TB/s peak (724 GB/s), SM throughput 54.9%, issue slots 55.4%, ALU pipe 51%, achieved warps 73.3%
(3 blocks per SM, limited by registers and shared memory: 38 registers, 53.6 KB shared memory per
block), bank conflicts 46.1% of shared-memory wavefronts, largest stall long scoreboard (32%).
The BF16 cuBLAS matvec was never captured there. On an L40S, Result 10 had fused 17.91 ms against
cuBLAS 21.62 ms (0.83x) for the whole model. The A6000 (compute capability 8.6) has 84 SMs, 768 GB/s of
GDDR6 (specification) and at most 100 KB of shared memory per SM. All items below are hypotheses and
hold for one A6000 unit, one driver and one model at most.

## Predictions (thresholds fixed now)

- P1. Counters readable and the kernel runs on compute capability 8.6. If the counters are closed
  the session stops at once and the cost is recorded.
- P2. On lm_head, DRAM throughput of the fused kernel is 40% to 65% of peak. Basis (estimate): if the
  H200 limit is SM-side, scaling its ~724 GB/s by SM count times clock (84 x 1.8 GHz over 132 x 1.98 GHz
  = 0.58) gives ~420 GB/s, 55% of 768 GB/s. Refuted if above 80% (memory-bound) or below 30%.
- P3. The BF16 cuBLAS matvec (`F.linear`, captured by itself in `pod/cublas_bf16.py`) reaches 75% to
  95% of peak DRAM throughput on lm_head.
- P4. Long scoreboard is the largest stall reason of the fused kernel (as on the H200), between 25%
  and 45% of the stall ratio excluding "selected"; short scoreboard is second.
- P5. Theoretical occupancy is about 33% (one block of 16 warps out of 48 per SM) and the limiting
  resource is shared memory. Basis: 53.6 KB per block against ~100 KB per SM. Refuted if the limit is
  registers or if more than one block fits.
- P6. Bank conflicts are 40% to 52% of the shared-memory wavefronts (the same code gave 46.1% on the
  H200; the bank layout is the same).
- P7. Under the same `--clock-control none` and the same matrix (lm_head), fused duration over BF16 cuBLAS
  duration is between 0.6 and 0.95 (fused faster). Basis: L40S 0.83 for the whole model. The
  `bench_fused.py` total over 8 units is also expected in 0.7 to 0.95.
- P8. Decision rule. If fused DRAM throughput is at least 65% the kernel is memory-bound on this
  GPU and the next step is fewer bytes; if it is at most 55% it is limited by instruction issue,
  shared memory or latency and the next step is decode work. Between 55% and 65% is inconclusive.

## Protocol notes written now
- `ncu` locks clocks to base unless `--clock-control none`; durations are compared only within one
  clock mode. The cuBLAS BF16 pass uses `cudaProfilerStart/Stop` so only its kernels are captured.
- The fused kernel is captured on 40 launches so that layer matrices appear as well as lm_head
  (the H200 capture saw lm_head repeated plus one small launch).
- Budget: 0.42 USD/h; a limit of 2 h (0.84 USD) is written in `SESSION.md` before the pod is used.

*Status 2026-10-28 (added below the predictions, which are unchanged): never run. The pod rented
for it was an RTX 6000 Ada, and its predictions and results are in `../ncu_rtx6000ada/`.*
