# Predictions: Nsight Compute and tokens per second on one RTX 6000 Ada (Lium)

Written 2026-10-18, before any run on this GPU, and committed on its own (NORMS 3.1). Not to be
edited after the run; the check goes in `SESSION.md`, dated, one line per prediction, misses kept.
The pod was ordered as an A6000; `nvidia-smi` on it reports "NVIDIA RTX 6000 Ada Generation" (49140 MiB,
300 W limit, driver 595.84, CUDA 13.2). `../ncu_a6000/PREDICTIONS.md` was written for an Ampere A6000
(84 SMs) and is not used; this file replaces it. Nothing had run on either.

What exists before the session. The RTX 6000 Ada is the AD102 die (compute capability 8.9) with 142 SMs and
960 GB/s of GDDR6 (specification; 142 SMs and 100 KB of shared memory per SM are also the figures of the
L40S, which has 864 GB/s). H200 (`../ncu_h200/SESSION.md`), kernel `fused_matvec4_idx8_v4` on lm_head
(128256 rows, 706 MB read), clocks locked by ncu: 980 us, DRAM 15.05% of peak (724 GB/s), SM throughput
54.9%, issue slots 55.4%, achieved warps 73.3% (3 blocks per SM, limited by registers and shared memory:
38 registers, 53.6 KB shared memory per block), bank conflicts 46.1% of shared-memory wavefronts, largest
stall long scoreboard (32%); with `--clock-control none` 749 us. The BF16 cuBLAS matvec was not captured.
On an L40S, Result 10: fused 17.91 ms against cuBLAS 21.62 ms for the whole model (0.83x). On an A40
(`../fused/e2e_Qwen3-8B_NVIDIA_A40.json`, Qwen3-8B, 512 prompt and 128 new tokens): bf16 control 40.14 ms
per token, bf16+graph 34.29, idx8+v4+fused 48.39, idx8+v4+fused+graph 38.47 (ms/token, measured).
All items are hypotheses for one unit, one driver and one model.

## Predictions (thresholds fixed now)

- P1. Counters readable and the kernel runs on compute capability 8.9 with CUDA 13.
- P2. Fused kernel on lm_head, `ncu` default clock lock: DRAM throughput 35% to 70% of peak. Basis
  (estimate): the H200 figure of ~724 GB/s scaled by SM count and clock lies near or above the 960 GB/s
  peak, so the kernel should be much closer to the memory limit here than on the H200; the lock to base
  clock lowers the SM side by an amount I do not know, hence the wide range. With `--clock-control none`:
  55% to 90%. Refuted if the locked value is above 85% or below 20%.
- P3. BF16 cuBLAS matvec on lm_head (captured alone, `pod/cublas_bf16.py`): 75% to 95% of peak DRAM throughput.
- P4. Long scoreboard is the largest stall reason of the fused kernel, 25% to 45% of the stall ratio
  excluding "selected".
- P5. Theoretical occupancy about 33% (one block of 16 warps of 48 per SM), limited by shared memory.
  Refuted if the limiter is registers or more than one block fits.
- P6. Bank conflicts are 40% to 52% of the shared-memory wavefronts.
- P7. Same clock mode (`--clock-control none`), same matrix (lm_head): fused duration over BF16 cuBLAS
  duration between 0.6 and 0.95. Also `bench_fused.py` 8-unit total fused/cuBLAS between 0.7 and 0.95.
- P8. Decision rule. Fused DRAM throughput (unlocked) of at least 65%: memory-bound on this GPU, next step
  fewer bytes. At most 55%: limited by issue, shared memory or latency, next step decode work.
  Between 55% and 65%: inconclusive.
- P9. Tokens per second, Qwen3-8B, 512 prompt tokens, 128 new, 3 repeats (`e2e.py`): bf16+graph between 40
  and 58 tokens/s (about 17 to 25 ms per token; the weights are 16.4 GB, at 960 GB/s one read is 17 ms).
  idx8+v4+fused+graph over bf16+graph (tokens/s ratio) between 0.8 and 1.3; on the A40 it was 0.89. Plain `idx8`
  (decode then cuBLAS, no fusion) slower than the eager BF16 control.
- P10. Tokens: `idx8` (bit-identical weights, cuBLAS) produces exactly the control's greedy tokens; the fused
  configurations may differ in rounding, so exact equality is not predicted for them.

## Protocol notes written now
- `ncu` locks clocks to base unless `--clock-control none`; durations are compared within one clock mode.
- Budget: 0.42 USD/h was the A6000's price; this pod's price is written in `SESSION.md` before use.
- The tokens-per-second test runs after profiling, before the pod is destroyed (author's request).
