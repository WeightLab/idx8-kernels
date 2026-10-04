# Predictions before the fused-runtime run (RTX 4090)

Written 2026-09-27, before any run of `FusedMatvec2`, the runtime's fused path or
`pod/run_fused.sh`, and committed before the run (norm 3.1). Inputs: README Result 7
(A100: fused v1 29.2 ms, cuBLAS 11.9 ms on the 36 layers + LM head of Qwen3-8B) and
public specifications of the RTX 4090 (128 SMs at up to about 2.5 GHz, about 1 TB/s),
which are not measurements.

- Every fused output is the same on a second run (kernel 2). At least 99% of its
  BF16 outputs equal the float64 result rounded to BF16; cuBLAS at least 95%.
- The sign-flip mutant is caught by both kernels, on the tiny model and on the 8B.
- cuBLAS batch-1 matvec, 36 layers + LM head: 17 ms (bandwidth-bound, 15.1 GB).
- Fused kernel 2: 20 ms (range 15-28), within 10% of kernel 1. The decoder scales
  with SM count x clock (about 2.1x the A100), minus Ada's higher cost per step
  that NWC reports; so the fused kernel comes closer to cuBLAS than on the A100.
- End to end, CUDA graph: BF16 21 ms/token; idx8 v4 pipelined 40; idx8 v4 fused
  25 (1.2x BF16).
- Fused tokens: the same as the BF16 graph run's for at least the first 20 tokens,
  then possibly different (the sums round differently from cuBLAS); low confidence.
- Nsight Compute: denied (no access to performance counters in the container).

## Added 2026-09-27, before the run: the GPU is an A40, not an RTX 4090

No RTX 4090 was in stock; the run uses an NVIDIA A40 (Ampere, 84 SMs at up to
about 1.74 GHz, about 0.7 TB/s: specifications, not measurements). The correctness
predictions above stand. The speed ones, for the A40:

- cuBLAS matvec, 36 layers + LM head: 25 ms (bandwidth-bound).
- Fused kernel 2: 30 ms (range 24-38); the decoder's SM count x clock is close to
  the A100's, so about the A100's 29 ms; about 1.2x cuBLAS.
- End to end, CUDA graph: BF16 27 ms/token; idx8 v4 pipelined 55; idx8 v4 fused
  34 (1.25x BF16).

## Added 2026-09-27 08:58 UTC, before the first run of fused variant 3 (same A40 pod)

*Correction, 2026-09-27 (review): the time in this heading is wrong; the section was committed at 08:50 UTC (d6c9846), before the run it predicts (variant 3 started at 08:50:55, run.log).*

Written after the first run on this pod (variant 2: 33.6 ms against cuBLAS 29.5 ms;
end to end 38.5 against BF16 34.3 ms/token, graph) and before any run of variant 3.

- Variant 3 is correct by the same checks (all within 2^-8, same on rerun, mutant caught).
- Variant 3: 27 ms (range 22-33) on the 36 layers + LM head: three CUDA blocks per
  SM instead of one, if the staging rows were what limited occupancy.
- End to end, graph, variant 3: 33 ms/token, within 5% of BF16's graph run.

## Check against the results (added 2026-09-27, after the run)

Files in this directory. A40 predictions (the second section) are the ones that
apply to speed; the first section's speed figures were for an RTX 4090 that was not used.

| prediction | result | |
|---|---|---|
| kernel 2 same on every run | `all_same_on_rerun` true (tiny, 8B) | right |
| kernel 2 >= 99% equal to the rounded float64 result; cuBLAS >= 95% | fused >= 99.98%; cuBLAS 78.5% on the worst unit (97.3% on the tiny model) | right for fused, wrong for cuBLAS |
| mutant caught by both kernels | caught in every run (tiny, 8B, both kernels, and variant 3) | right |
| A40 cuBLAS matvec 25 ms | 29.49 | about right |
| A40 fused kernel 2: 30 ms (24-38), within 10% of kernel 1 | 33.61; kernel 1 32.23 (4% apart) | right |
| A40 graph: BF16 27 ms/token | 34.28 | wrong |
| A40 graph: idx8 v4 pipelined 55 | 88.40 | wrong |
| A40 graph: idx8 v4 fused 34, 1.25x BF16 | 38.47, 1.12x | wrong: 13% slow on the time, 0.13 off on the ratio (row corrected in review, 2026-09-27; it said "right on the ratio") |
| fused tokens = BF16 graph tokens for >= 20 tokens | identical for all 128 | right (better) |
| Nsight Compute denied | `ERR_NVGPUCTRPERM` | right |
| variant 3 correct | all checks pass | right |
| variant 3: 27 ms (22-33) | 55.99 | wrong: slower than variant 2 (it also changes the loop; what limits the kernel was not measured) |
| variant 3 graph within 5% of BF16 | not run (variant 3 lost in the kernel bench) | untested |
