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

*Correction, 2026-09-27 (review): the time in this heading is wrong; the section was committed at 00:19 UTC (3ded6c0), before the run it predicts (bench_parts.py started at 00:24:33, run.log).*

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

*Correction, 2026-09-27 (review): the time in this heading is wrong; the section was committed at 00:27 UTC (d1213d0), before the run it predicts (bench_fused.py started at 00:27:41, run.log).*

Written after bench_parts.py had run (v4 decode only 15.6 ms, full decode 30.2 ms,
cuBLAS matvec 12.0 ms on the 38 units, embedding included) and before any run of
the fused prototype. bench_fused.py leaves out the embedding (37 units).

- Every unit within 1e-4 of the float64 reference; the sign-flip mutant caught.
- Fused decode + matvec: 17 ms in total (range 14-22), about 1.5x cuBLAS on the
  same units, and about 2.2x faster than a v4 decode followed by cuBLAS.

## Check against the results (added 2026-09-27, after the run)

Sources: `bench_*.json`, `e2e_Qwen3-8B_*.json`, `run.log` (30B rows), `parts_*.json`,
`fused_*.json`, all in this directory; `SESSION.md` for what failed and why.

| prediction | result | |
|---|---|---|
| every kernel bit for bit | all 8 bench runs `all_bit_identical: true` | right |
| DF11 ~60 ms, v3 36.7 ms ±5% | DF11 62.2-63.4, v3 38.8 and 38.5 | DF11 right (within 5%); v3 5.7% slower than Result 6, just outside |
| v4 3 symbols, 512 threads: 25 ms (20-30) | 32.45 ms (1.93x DF11); best 31.99 at 768 threads | wrong: the loop is not the only cost (see bench_parts below) |
| 4 symbols not faster than 3 | 38.27 vs 32.45 ms at 512 threads | right |
| 512 threads best or tied | 768 best (31.99), 512 1.4% slower | wrong, narrowly |
| 8B idx8 v4 pipelined eager: 43 ms/token | 50.07 (v3: 51.23) | wrong: v4 barely moves the eager step |
| 8B BF16 graph: 31 ms/token | 16.71 (eager 39.77) | wrong by 2x: eager overhead was far larger than guessed |
| 8B idx8 v4 graph, not pipelined: 55 | 44.96 | wrong (too pessimistic) |
| 8B idx8 v4 graph, pipelined: 40, 1.3x the BF16 graph | 44.27, 2.65x | wrong |
| 30B idx8 v4 pipelined eager: 75, unchanged | 78.24 (v3: 76.16) | unchanged from v3 within 3%, as predicted; 4.3% above the predicted 75 (row corrected in review, 2026-09-27) |
| 30B BF16 graph: 25 | capture fails: `torch._grouped_mm` synchronises (torch 2.9.1, A100) | wrong: not measurable |
| 30B idx8 v4 graph: 35 | not run (no BF16 graph reference; same `grouped_mm`) | untested |
| capture works everywhere | failed at first (runtime bug, fixed); MoE never | wrong |
| idx8 graph tokens = BF16 graph tokens | identical in all three 8B idx8 graph rows | right |
| BF16 graph may differ from eager | differs from token 81 on | right (low-confidence call) |
| decode-only checksums match | `all_checksums_ok: true` | right |
| copy 1,600-1,800 GB/s | 1,760.6 | right |
| decode only: v4 22, v3 27 ms; write-out ~30% | v4 15.57, v3 21.78; write-out 48% (v4) and 40% (v3) | wrong: the write-out costs more |
| cuBLAS matvec 10 ms (38 units) | 11.98 | about right |
| fused ~2x cuBLAS | 2.46x (29.22 vs 11.90 ms, 37 units) | about right |
| fused about 1.5x cuBLAS (second prediction section) | 2.46x | wrong (row added in review, 2026-09-27) |
| fused all within 1e-4, mutant caught | max 1.6e-7; mutant error 2 | right |
| fused 17 ms (14-22), 2.2x faster than decode + cuBLAS | 29.22 ms, 1.48x faster | wrong: the multiply half costs as much as the decode half |
