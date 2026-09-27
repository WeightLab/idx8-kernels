# Predictions before the first GPU run of m3 (kernels_m3.py, bench_m3.py)

Written 2026-09-27, before any GPU run of the m3 kernels; committed before it.
Inputs: m3 sizes measured on Qwen3-0.6B (`sizes_qwen3-0.6b.json`: 10.76 bits per
weight); v4 and fused v2 on the A40 (`../fused/`).

- Every m3 decode is bit for bit the source; the m3 fused matvec gives the same
  bits as FusedMatvec2 on every unit; the sign-flip mutant is caught.
- Size, Qwen3-8B layers: m3 0.6-0.8% smaller than the idx8 units.
- m3 codes average about 5.9 bits (the exponent's ~2.7 plus about 3.2 for the top 3
  mantissa bits), so a 12-bit lookup gives about 1.8 symbols instead of v4's 2.9, and
  the slow path runs more often. Full decode: m3 1.3x slower than v4 (range 1.1-1.6).
- Fused: m3 1.2x slower than fused v2 (range 1.05-1.5); on the A40 it reads 5/8 of
  v2's raw bytes, which helps only where memory limits it.

## Check against the results (added 2026-09-27, after the run)

`bench_qwen3-8b_A40.json` (Qwen3-8B layers 0-7, 1.54 B weights, A40, 10:05-10:09 UTC),
`lookups_qwen3-0.6b_layer0_inline.txt` (CPU count; reproduced by `lookups.py`, `../lookups.txt`).

| prediction | result | |
|---|---|---|
| m3 decode bit for bit; fused m3 = fused v2 bits; mutant caught | all three | right |
| size 0.6-0.8% smaller than idx8 | 0.62% smaller (per layer 0.47-0.75%) | right |
| m3 codes about 5.9 bits, 1.8 symbols per lookup | 5.59 bits, 1.76 symbols per lookup (CPU count, Qwen3-0.6B layer 0) | right |
| full decode 1.3x slower than v4 (1.1-1.6) | 2.21x (22.72 vs 10.30 ms) | wrong |
| fused 1.2x slower than fused v2 (1.05-1.5) | 1.78x (12.62 vs 7.10 ms; cuBLAS 6.02) | wrong |
