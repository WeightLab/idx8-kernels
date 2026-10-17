# Predictions: Nsight Compute on the fused idx8 kernel (one L40S, counters open)

Written 2026-10-17, before any run, and committed on its own (NORMS 3.1). Not to be edited
after the run; the check goes below, dated, one line per prediction, misses kept.
Script: `pod/run_ncu.sh` (watcher: `pod/watch_pod.sh`). Open question: WRITEUP.md "Next" item 3,
README Result 10: what limits the fused kernel.

What exists before the session: on an L40S with DeepSeek-R1-Distill-Llama-8B the fused kernel 2
takes 17.91 ms against 21.62 ms for the cuBLAS BF16 matvec (0.83x), and a probe copy with
phases switched off one at a time gave: every phase 18.27 ms, tables only 2.96, no decode 12.85,
no multiply 8.61 (`results/families/phases_llama8b_L40S.json`). The sign/mantissa bytes alone are
7.5 GB, about 8.7 ms at 864 GB/s (specification, estimate). No hardware counter has been read
for this kernel on any GPU (Nsight Compute was denied on RunPod).

Kernel profiled: `fused_matvec4_idx8_v4` (variant 4, the runtime default since 2026-09-29), on
the Llama-8B matrices, with the BF16 cuBLAS matvec of the same shapes as the reference.

## Predictions (all hypotheses; thresholds fixed now)

- P1. Counters are readable: `ncu` runs on the pod without `ERR_NVGPUCTRPERM`. If not, the
  session stops at once and the cost is recorded.
- P2. On the large MLP matrices (the ones that dominate the time), DRAM throughput of the
  fused kernel is between 65% and 90% of peak (`dram__throughput.avg.pct_of_peak_sustained_elapsed`).
  Basis: Result 10 put the kernel near the memory limit of the bytes it must read. If it is
  below 60%, that reading is refuted and the limit is latency or occupancy, not bandwidth.
- P3. The cuBLAS BF16 matvec on the same matrices reaches 80% to 95% of peak DRAM throughput.
  Basis: 21.62 ms for the 16.3 GB of weights in Result 10 is about 87% of 864 GB/s (estimate).
- P4. The largest warp-stall reason of the fused kernel is long scoreboard (waiting on global
  memory), above 40% of stall cycles; the second is a barrier (the kernel has two per block).
  If a barrier or a short-scoreboard (shared-memory table lookup) stall is the largest, the
  table load and the decode are the limit, not the weight loads.
- P5. Theoretical occupancy is below 100% and is limited by shared memory or registers (not by
  the number of blocks per SM); achieved occupancy is below the theoretical.
- P6. Shared-memory bank conflicts on the table lookup exist but are small: under 20% of the
  shared-memory wavefronts of the kernel.
- P7. Decision rule. If P2 holds (65-90%), the fused kernel is near memory-bound and the next
  speed step is fewer bytes (a smaller format), not a faster decoder. If P2 fails low, the next
  step is occupancy or latency hiding in the kernel.

## Protocol notes written now

- `ncu` locks the clocks to base by default, so kernel durations under `ncu` are not comparable
  with `bench_fused.py` times; only counter ratios are used. A second pass with
  `--clock-control none` on one matrix gives durations that can be compared.
- Profile at most 3 launches per kernel name (`--launch-count`), `--set full`, report files
  saved as `.ncu-rep` and a CSV export of the metrics above.
- One session, one GPU model: the result says what limits this kernel on an L40S with Llama-8B,
  nothing more (NORMS 2.2).
- Budget: a profiling node is rented whole. The maximum spend is the author's decision and is
  written in `SESSION.md` before the pod is started.
