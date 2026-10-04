# Measurements printed but not saved as files

Some numbers in the README come from commands whose output was printed on the pod
and not written to a file, and the pods were deleted afterwards. They are copied
here verbatim from the session's terminal output (Claude Code session, 2026-09-25
and 2026-09-26). This is a transcription, not a data file: treat it as weaker
evidence than the JSON files next to it.

## A40 memory bandwidth (2026-09-25, RunPod A40, pod used for Result 3)

A 1 GiB `copy_` and a float32 `sum()`, 20 repetitions each, CUDA events:

```
copy GB/s (read+write) 562.388745691986
read GB/s 602.9623543684993
```

## Per-kernel GPU time of one generation step (2026-09-26, A100 SXM 80 GB, kernel v2)

`torch.profiler` over one decode step (batch 1, 512-token context), summed per
kernel name; first column ms, second the number of launches.

Qwen3-30B-A3B, idx8, routed experts (grouped path):

```
   15.23 ms    48  decode_idx8_multi
   11.30 ms    49  decode_idx8_v2
    7.39 ms   960  std::enable_if<!(false), void>::type internal::gemvx::kernel
    2.31 ms   672  void at::native::elementwise_kernel<128, 4, at::native::gpu_
    2.30 ms  1211  void at::native::vectorized_elementwise_kernel<4, at::native
    1.25 ms    49  ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_
```

Qwen3-8B, idx8:

```
   52.61 ms    37  decode_idx8_v2
    5.24 ms   109  ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_
    4.49 ms    72  ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn
    1.81 ms   875  void at::native::vectorized_elementwise_kernel<4, at::native
    1.02 ms   288  void at::native::elementwise_kernel<128, 4, at::native::gpu_
    0.76 ms    72  std::enable_if<!(false), void>::type internal::gemvx::kernel
```

## Kernel-only benchmark before the write-out rewrite (2026-09-26, A100 SXM 80 GB)

`bench.py` on the whole Qwen3-8B (units decoded once, median of 20, bit for bit
against the source), with the kernels as they were before the compile-time block
size and 8-byte stores. Summary lines:

```
v2, 256 threads: all_bit_identical True, total_ms df11 61.26, idx8 59.59
v3, 256 threads: all_bit_identical True, total_ms df11 59.81, idx8 66.89
v3, 128 threads: all_bit_identical True, total_ms df11 59.53, idx8 85.07
v3, 512 threads: all_bit_identical True, total_ms df11 60.48, idx8 57.71
```

## MoE step with kernel v3 (2026-09-26, A100 SXM 80 GB)

Same profiler method; the wall time here is one `model()` call outside `generate`,
with profiling on (the unprofiled figure in brackets), so it is not the
per-token time of `e2e.py`.

```
step wall 385.1 ms (unprofiled 140.0), GPU kernel time 37.4 ms, kernels 5158
   10.18 ms    48  decode_idx8_multi
    7.35 ms   960  std::enable_if<!(false), void>::type internal::gem
    6.50 ms    49  decode_idx8_v3
    2.30 ms   672  void at::native::elementwise_kernel<128, 4, at::na
    2.27 ms  1211  void at::native::vectorized_elementwise_kernel<4,
    1.31 ms    49  ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f
```

Decoding per step: 10.18 + 6.50 = 16.7 ms with v3, against 15.23 + 11.30 = 26.5 ms
with v2 above.

## Not recoverable

The README's "256 threads per block edged out 128" on the A40 (Result 1) comes from
a run whose output is neither saved nor in this transcript.
