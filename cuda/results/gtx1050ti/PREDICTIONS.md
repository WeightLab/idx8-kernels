# Predictions before the first idx8 run on the GTX 1050 Ti (author's desktop)

Written 2026-10-26, before any idx8 run on this GPU; committed before it. GPU: GTX 1050 Ti (compute capability 6.1,
6 SMs, 48 KB shared memory per block at most), the same desktop and model as
`../../../../df11-kernels/cuda/results/gtx1050ti/` (Qwen3-0.6B c1899de2, there: official DF11 56.63 ms, DF11 v2
29.77 ms, memory floor 14.56 ms over 28 units). idx8 file: df11pack 0.1.0 `--index idx8 --idx8-block 64`.
`bench.py --version 4 --threads 256 --syms 3` (256 threads: v4 at 768 threads needs more than 48 KB), then
`--version 3`.

- I1. `IDX8_SRC` compiles for compute capability 6.1 (hypothesis: it may not, if any kernel in it uses a feature of
  7.0 or newer; then the decode kernels are compiled from a trimmed source and that is recorded).
- I2. Every unit bit for bit against the source, idx8 v4 and v3, and the official DF11 kernel.
- I3. idx8 v4 / official DF11 time at least 1.8x (H1 of df11-kernels' SPEED_ACROSS_GPUS.md: on a GPU where the
  official kernel is limited by its own work, as here, the leaner decoders gain; idx8 v4 was 2x on an A100, 0.98x on
  an L40S).
- I4. idx8 v4 within 20% of DF11 v2's 29.77 ms.
