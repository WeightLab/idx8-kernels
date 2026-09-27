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
