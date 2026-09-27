# Predictions before the kernel v4 / CUDA graph run (A100 SXM 80 GB)

Written 2026-09-26, before any GPU run of this code, and committed on its own
before the run (norm 3.1). The run is `pod/run_v4.sh`. Measured inputs used here:
Result 6 of the README (v3: 36.7 ms, DF11 60.5 ms, e2e 37.1 / 47.9 / 60.3 / 75.0
ms/token), and a CPU count on 40 sampled blocks from each of 7 Qwen3-8B units
(`units.multi_lut`): 2.89 symbols per lookup with 3 symbols per entry, 3.59 with
4, 0.1% of lookups falling back to DF11's tables.

## Kernel, whole Qwen3-8B (bench.py, 8.19 B weights)

- Every kernel decodes every unit bit for bit.
- DF11: 60 ms (within 3% of 60.5). idx8 v3, 512 threads: 36.7 ms within 5%.
- idx8 v4, 3 symbols, 512 threads: **25 ms** (range 20-30), about 2.4x DF11. The
  lookup loop runs 1/2.89 as many times; the index prefix sum and the write-out do
  not change.
- v4, 4 symbols: not faster than 3 symbols (within 10%, likely slower). Its u64
  table needs 32 KB of shared memory, so an SM holds 2 blocks of 512 threads
  instead of 3, and it gains only 3.59/2.89 in lookups.
- Thread count: 512 best or tied, as for v3.

## End to end (e2e.py, batch 1, 512-token prompt, 128 new tokens)

Qwen3-8B:
- idx8 v4, pipelined (eager): 43 ms/token (v3: 47.9), 1.15x BF16.
- BF16 through the CUDA-graph loop: 31 ms/token (eager control 37.1).
- idx8 v4, graph, not pipelined: 55 ms/token (decode and compute add up).
- idx8 v4, graph, pipelined: 40 ms/token, 1.3x the BF16 graph.

Qwen3-30B-A3B:
- idx8 v4, pipelined (eager): 75 ms/token, unchanged from v3: the eager step is
  bound by launches and Python, not by the decoder.
- BF16 through the graph loop: 25 ms/token (eager grouped_mm control 60.3).
- idx8 v4, graph: 35 ms/token: about 1.4x the BF16 graph, and faster than the eager
  BF16 control.

Correctness:
- Graph capture works for every configuration (confidence moderate: the runtime
  launches cupy kernels inside the captured step).
- Every idx8 graph configuration gives exactly the tokens of the BF16 graph run.
- The BF16 graph run may not give exactly the eager control's tokens (static cache,
  different attention masking); low confidence either way.

## Added 2026-09-27 00:25 UTC, before running bench_parts.py (same pod)

Written after the kernel sweep above had run (v4, 3 symbols: 32.0-32.5 ms on the
whole Qwen3-8B) and before any run of `bench_parts.py`.

- Every decode-only checksum matches the full decode.
- Device-to-device copy: 1,600-1,800 GB/s (read + write).
- Decode only, whole Qwen3-8B: v4 22 ms, v3 27 ms; the BF16 staging and write-out
  are about 30% of a full decode.
- cuBLAS batch-1 BF16 matvec on the same 38 units' shapes: 10 ms in total.
- So a fused decode-in-matvec built on this decoder would take at least the
  decode-only time, about 2x the BF16 matvec: slower than BF16 at batch 1.

## Added 2026-09-27 00:35 UTC, before running bench_fused.py (same pod)

Written after bench_parts.py had run (v4 decode only 15.6 ms, full decode 30.2 ms,
cuBLAS matvec 12.0 ms on the 38 units, embedding included) and before any run of
the fused prototype. bench_fused.py leaves out the embedding (37 units).

- Every unit within 1e-4 of the float64 reference; the sign-flip mutant caught.
- Fused decode + matvec: 17 ms in total (range 14-22), about 1.5x cuBLAS on the
  same units, and about 2.2x faster than a v4 decode followed by cuBLAS.
