# The fused DF11 decode + matvec: first GPU session

2026-09-28, RunPod Secure Cloud RTX A5000 (24 GB), driver 580.159.04, image
runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404, torch 2.9.1+cu128; rented 05:31:51 UTC,
deleted 05:47:54 (16 minutes, about $0.06). No A40 was available. Qwen3-8B (revision
b968826d) and Qwen3-0.6B (c1899de2), compressed by df11pack 0.1.0 in its default mode.
Code: the df11-new-decoders repository (see ../README.md). Batch-1 matvec over the 36 layers and the LM head of Qwen3-8B (7.57 B weights); times are
CUDA-event medians of 20 runs, launches from Python. Predictions and their checks:
`PREDICTIONS.md` (committed before each run).

| Qwen3-8B, RTX A5000 | ms | / cuBLAS | file |
|---|---|---|---|
| cuBLAS BF16 matvec | 23.89-24.15 | 1.00x | all runs |
| fused, variant 1 (block-wide sum per row segment) | 73.39-75.56 | 3.07-3.14x | here, `../fused2/`, `../fused3/`, `../fused_floor/` |
| fused, variant 2 (chunks, 8 weights per lane) | 108.01 | 4.50x | `../fused2/` |
| fused, variant 3 (chunks, consecutive weights per lane) | 115.33 | 4.79x | `../fused3/` |
| variant 1, decode passes only (no multiply, no write) | 44.11 | 1.85x | `../fused_floor/` |
| v2 decode (with write), then cuBLAS | 53.11-54.26 + cuBLAS | 3.2x | all runs |
| official DF11 decode, then cuBLAS | 93.06-93.43 + cuBLAS | 4.9x | `../fused2/` |

Correctness, every variant and both models: every unit within 2^-8 of the largest |y|,
the same bits on a second run, the sign-flip mutant caught, and at least 99.977% of
outputs equal to the float64 result rounded to BF16 (cuBLAS: 70.6% on the worst unit).

What this shows, on this GPU and model:
- The fused kernel works and is exact to the same standard as idx8's, but variant 1 is
  only 1.04x faster than decoding with our v2 decoder and then calling cuBLAS, and 1.6x
  faster than the official decode then cuBLAS.
- The two decode passes of the DF11 format alone cost 1.85x cuBLAS' whole matvec. The
  fused kernel cannot go below that without a faster decode of the format; idx8's fused
  kernel reached 1.14x cuBLAS (A40) because its index removes the counting pass.
- The multiply part adds 29 ms, more than cuBLAS' whole matvec; bandwidth alone (1 byte
  per weight of sign and mantissa, x from cache) would allow about half of that
  (estimate). The chunked variants were slower still, for a reason not found.
