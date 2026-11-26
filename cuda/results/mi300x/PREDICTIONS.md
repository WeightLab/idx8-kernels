# Predictions: first AMD session (one MI300X)

Written 2026-10-16, before any run on AMD hardware, and committed on their own (NORMS 3.1).
Script: `pod/run_mi300x.sh` (parts A, B, C). The DF11 items (D) are measured with
`../../../df11-kernels/cuda/` in the same session. Not to be edited after the run; the check
goes below, dated.

What the code had before the session (all measured on this machine, without a GPU):
the kernel sources compile with hiprtc (ROCm 7.13 wheels) for gfx942 (MI300X) and gfx1100
(RDNA3) after the shuffle change; NVRTC gives the same PTX (compute_80) before and after it,
so the NVIDIA code is unchanged; cupy-rocm-7-0 14.2.0 imports with those libraries and stops
at "no ROCm-capable device". Nothing has run on an AMD GPU.

Specifications used below (AMD, not measured): MI300X, 304 compute units, wave64,
64 KiB of LDS per compute unit, 5.3 TB/s HBM3.

## A: correctness (Qwen3-0.6B)

- A1. The device reports warpSize 64 and sharedMemPerBlock 65,536.
- A2. Every idx8 kernel run (v1 256 threads; v2, v3, v4 3 symbols at 512; v4 3 symbols with 4
  tiles; v4 4 symbols at 256) decodes every unit bit for bit.
- A3. v4 at 768 threads stops before launching, with the shared-memory error of `_launch`
  (about 69 KB requested, 65,536 available).
- A4. idx8 fused (FusedMatvecAny): within tolerance on every unit, the same bits on a rerun,
  and the sign-flip mutant caught.
- A5. Both wave64 mutants (lane = tid & 63, shuffles 64 wide) give `all_bit_identical` false.
- A6. If something in A fails, the most likely place is the setup (cupy against the image's
  ROCm), not the kernels. Hypothesis.

## D: DF11 (`df11-kernels/cuda`)

- D1. Df11Fast v2 (10, 11, 12 bits) and v1 (12 bits) bit for bit on every Qwen3-0.6B unit.
- D2. DF11 fused variants 1-3: within tolerance, the same bits on a rerun, mutant caught.
- D3. Qwen3-8B: idx8 v4 (3 symbols, 512 threads) faster than Df11Fast v2 at 11 bits; time
  DF11 / time idx8 between 1.1 and 2.0. Estimated from NVIDIA, where the gap varied with the
  GPU (README "Tested on").
- D4. DF11 fused variant 3 slower than idx8 fused kernel 2 on Qwen3-8B.

## B: speed (Qwen3-8B; all estimates)

- B1. BF16 copy: output bytes per second (`GBps_out`) between 1,600 and 2,300 GB/s, that is
  3.2-4.6 TB/s of traffic, 60-87% of the specification.
- B2. idx8 v4 (3 symbols, 512 threads) takes 1.5 to 4 times the BF16 copy's time. Estimated
  from NVIDIA, where the decode is limited by computation, not memory (README Result 5).
- B3. v4 with 4 symbols is slower than with 3 (as on the A100, README Result 7).
- B4. 2 tiles against 1: within 5%.
- B5. Fused kernel 2 takes 2 to 5 times torch's BF16 matvec (rocBLAS/hipBLASLt). A100: 2.58x
  (README Result 9); the MI300X's bandwidth helps the matvec more than the fused kernel.
- B6. Fused kernel 5 (variant 4) within 10% of kernel 2.

## C: end to end (Qwen3-0.6B, Qwen3-1.7B; 512-token prompt, 128 new tokens)

- C1. All three configurations run with graphs (torch's CUDA graph API on ROCm, cupy launches
  inside the capture). Hypothesis: graph capture with cupy has not been tried on ROCm.
- C2. idx8 v4 (decode first, graph) gives exactly the BF16 graph run's 128 tokens on both models.
- C3. ms/token: BF16 graph < idx8 fused graph < idx8 v4 graph, on both models.

## Cost

- The whole script (A, B, C) takes under 1.5 h of droplet time, about $3.9 at $2.59/h.

## Check, 2026-11-25 (after the run; data in `SESSION.md`)

| | held? | measured |
|---|---|---|
| A1 | yes | warpSize 64, sharedMemPerBlock 65,536 |
| A2 | yes | all six configurations bit for bit |
| A3 | yes | stops before launch, 68,352 B requested |
| A4 | yes | within tolerance, same on rerun, mutant caught |
| A5 | yes | both mutants caught |
| A6 | yes | attempts 1 and 2 failed on the setup (two HIP runtimes, then mixed hiprtc headers), not on the kernels |
| D1 | yes | bit for bit |
| D2 | yes | all three variants |
| D3 | no | idx8 faster by raw time (DF11 / idx8 = 1.06, under the 1.1-2.0 range), slower against each run's own copy (2.35 against 2.23); not separated |
| D4 | yes | DF11 fused v3 39.32 ms, idx8 fused kernel 2 13.42 ms |
| B1 | yes | 1,938-1,954 GB/s (1,939 before the 2026-11-26 review) |
| B2 | yes | 2.35x the copy |
| B3 | no | at 256 threads 4 symbols took 33.10 ms, 3 symbols 33.63 ms: 4 symbols 1.6% faster |
| B4 | yes | 2 tiles 2.6% faster |
| B5 | no | 1.95x, under the predicted 2-5x |
| B6 | yes | kernel 5 2.7% faster than kernel 2 |
| C1 | yes, after a runtime fix | every configuration ran with graphs; first it failed on the raw tied embedding (`SESSION.md`, step 3) |
| C2 | yes | 128 equal tokens on both models (embedding/LM head in BF16 there, `SESSION.md`) |
| C3 | half | Qwen3-1.7B: 8.90 < 11.12 (fused) < 12.39 (v4), held. Qwen3-0.6B: 7.83 < 9.04 (v4) < 9.88 (fused), fused and v4 reversed |
| Cost | yes | about 42 min of droplet, about $1.8 (estimated from the list price) |
