# Predictions: Nsight Compute on the fused idx8 kernel (one H200, Lium, counters open)

Written 2026-10-18, before any run on this GPU, and committed on its own (NORMS 3.1). Not to be
edited after the run; the check goes below, dated, one line per prediction, misses kept.
This is a second prediction file; `../ncu_l40s/PREDICTIONS.md` (L40S, 2026-10-17) is unchanged
and was never run. The listing offered an H200 (the only GPU with the Lium "GPU Profiling"
badge at the time), so these thresholds are set for it.
Script: `pod/run_ncu.sh` with `RUN=ncu_h200` (watcher: `pod/watch_pod.sh`, same `RUN`).

What exists before the session: on an L40S with DeepSeek-R1-Distill-Llama-8B the fused kernel 2
takes 17.91 ms against 21.62 ms for the cuBLAS BF16 matvec (0.83x), and a probe copy with
phases switched off one at a time gave: every phase 18.27 ms, tables only 2.96, no decode 12.85,
no multiply 8.61 (`results/families/phases_llama8b_L40S.json`). Decode and multiply cost more
than the table load. No hardware counter has been read for this kernel on any GPU. This kernel
has not run on Hopper (compute capability 9.0) or with CUDA 13 before; the H200 has about 4.8 TB/s
of HBM3e (specification, estimate) against 864 GB/s on the L40S, and 132 SMs. Everything below is
a hypothesis and holds for one H200 unit, one driver and one model at most.

Kernel profiled: `fused_matvec4_idx8_v4` (variant 4, the runtime default since 2026-09-29), on
the Llama-8B matrices, with the BF16 cuBLAS matvec of the same shapes as the reference.

## Predictions (thresholds fixed now)

- P1. The kernel builds with NVRTC for compute capability 9.0 under CUDA 13 and the counters are
  readable: `ncu` runs without `ERR_NVGPUCTRPERM`. If either fails, the session stops at once and
  the cost is recorded.
- P2. On the large MLP matrices, DRAM throughput of the fused kernel is between 25% and 60% of
  peak (`dram__throughput.avg.pct_of_peak_sustained_elapsed`). Basis: the phase probe above shows
  decode and multiply, not bytes, dominate on the L40S; with 5.5 times the bandwidth the same
  work should leave the memory system well below peak. Refuted if it is above 65% (near
  memory-bound) or below 15% (a different problem, such as too few blocks to fill 132 SMs).
- P3. The cuBLAS BF16 matvec on the same matrices reaches 70% to 95% of peak DRAM throughput.
  Basis: cuBLAS gemv is usually near the memory limit; the L40S figure (about 87%) was an
  estimate from time and bytes, not a counter.
- P4. The largest warp-stall reason of the fused kernel is not long scoreboard: it is a math- or
  issue-related reason (math pipe throttle, wait, short scoreboard or not selected), with long
  scoreboard below 35% of stall cycles. Basis: same phase probe. Refuted if long scoreboard is
  the largest.
- P5. Theoretical occupancy is below 100% and is limited by shared memory or registers; achieved
  occupancy is below the theoretical.
- P6. Shared-memory bank conflicts on the table lookup are under 20% of the shared-memory
  wavefronts of the kernel.
- P7. Under the same `ncu` clock lock, the summed kernel duration of the fused kernel is greater
  than or equal to that of the cuBLAS BF16 matvec on the same shapes (fused/cuBLAS >= 1.0), i.e.
  the 0.83x speed-up seen on the L40S does not carry over to the H200. Basis: P2 and P3 together.
  The comparison is ncu duration at locked clocks, not `bench_fused`, and is labelled so.
- P8. Decision rule. If P2 holds (25-60%) the kernel is not bandwidth-limited on this GPU and the
  next speed step is decode work and occupancy, not a smaller format. If DRAM throughput is
  above 65%, the next step is fewer bytes. This is one architecture; it does not settle the L40S
  or A100 cases.

## Protocol notes written now
- `ncu` locks clocks to base by default, so durations are not comparable with `bench_fused`;
  the `--clock-control none` pass is the cross-check.
- Counts per kernel are limited by `--launch-count` (8 fused, 6 non-idx8 launches, 1 unlocked).
- Budget and conditions are written in `SESSION.md` before the pod starts.
