# Predictions for the first GPU run of the fused DF11 decode + matvec

Written 2026-09-28, before any GPU run of df11_fused_matvec (`pod/run_fused.sh`, commit
of this file's parent). Reference numbers: the cuBLAS BF16 matvec of Qwen3-8B (36 layers +
LM head) took 29.49 ms on an A40 (../idx8-decode README Result 8, measured); the official
DF11 decode took 69.09 ms on an A40 (`results/bench_qwen3-8b_A40.json`, measured); our v2
decoder was not measured on an A40, estimated at 44 ms from its 1.57x on an RTX 3090.

Qwen3-8B (and Qwen3-0.6B for correctness), whichever GPU the pod gets; the speed figures
are for an A40, and should hold as ratios on a similar GPU:

1. Correctness: every unit's largest error below 2^-8 of the largest |y|; the same bits
   on a second run; the sign-flip mutant caught; at least 99.9% of outputs equal to the
   float64 result rounded to BF16 on every unit (idx8's fused kernel: 99.98%); cuBLAS
   lower (idx8's run: 78.5% on the worst unit).
2. The CPU tests of the row split pass on the pod.
3. Speed, estimated: the fused kernel does both decode passes of v2 but no global write,
   so it costs about v2's decode time plus the multiply: fused / cuBLAS about 1.5x
   (range 1.2-2.0).
4. (v2 decode + cuBLAS) / fused about 1.6x (range 1.3-2.0); (official decode + cuBLAS) /
   fused about 2.2x (range 1.7-2.8).
5. This is a first version (byte loads, a block-wide reduction per row segment, groups at
   matrix boundaries decoded twice); if it is slower than predicted, the per-row
   reductions are the first suspect (hypothesis).

## Check of the first run (added 2026-09-28, after the run)

RTX A5000 (Secure Cloud; no A40 available), commit 2284774, variant 1 (a block-wide sum
per row segment). `fused_qwen3-8b_RTX_A5000.json`, `fused_qwen3-0.6b_RTX_A5000.json`,
`run_RTX_A5000.log`. The speed predictions were for an A40; the ratios are compared.

| prediction | result | |
|---|---|---|
| 1. all units within 2^-8, same bits on rerun, mutant caught | yes, both models | right |
| 1. at least 99.9% of outputs equal to the rounded float64 result on every unit | minimum 99.979% (8B), 99.967% (0.6B) | right |
| 1. cuBLAS lower | minimum 70.6% (8B) | right |
| 2. CPU tests of the row split pass on the pod | 4 tests OK | right |
| 3. fused / cuBLAS about 1.5x (1.2-2.0) | 3.12x (75.33 against 24.15 ms, Qwen3-8B) | wrong |
| 4. (v2 decode + cuBLAS) / fused about 1.6x (1.3-2.0) | 1.04x | wrong |
| 4. (official decode + cuBLAS) / fused about 2.2x (1.7-2.8) | 1.55x | wrong |
| 5. per-row reductions the first suspect | per layer: fused 1.86 ms, v2 decode alone 1.37 ms, so the multiply costs about 0.5 ms against cuBLAS' 0.62 ms for the whole matvec | consistent, not yet shown |

The speed predictions missed because they treated the multiply as nearly free next to the
decode; in variant 1 it is not.

## Added 2026-09-28, before the run of variant 2 (chunks of 256 weights per warp)

6. Variant 2, same checks as 1: all units within 2^-8, same bits on rerun, mutant caught,
   at least 99.9% equal to the rounded float64 result.
7. Speed on the RTX A5000, Qwen3-8B: the fused kernel still does both decode passes, so it
   cannot be much below v2's decode time without the write-out (estimated about 1.1 ms
   per layer); variant 2 fused / cuBLAS about 2.0x (range 1.6-2.5), and (v2 decode +
   cuBLAS) / fused about 1.6x (range 1.3-1.9).

## Check of the variant 2 run (added 2026-09-28, after the run)

Same pod (RTX A5000), commit 490d684; variant 2, then variant 1 again
(`results/fused2/`).

| prediction | result | |
|---|---|---|
| 6. variant 2 within 2^-8, same bits on rerun, mutant caught, at least 99.9% equal to the rounded float64 result | yes; minimum 99.979% | right |
| 7. variant 2 fused / cuBLAS about 2.0x (1.6-2.5) | 4.50x (108.01 against 24.01 ms): slower than variant 1 (3.14x in the same session) | wrong |
| 7. (v2 decode + cuBLAS) / fused about 1.6x (1.3-1.9) | 0.72x | wrong |

Hypothesis for the miss, not yet tested: in variant 2 a lane reads 8 consecutive weights
byte by byte, so each warp load touches bytes 8 apart (8 times the memory requests of
variant 1, where neighbouring lanes read neighbouring bytes).

## Added 2026-09-28, before the run of variant 3

Variant 3: variant 2's chunks (no block-wide barrier per row), read as variant 1 reads
(lane l takes weights l, l + 32, ... of its chunk).

8. Correctness as in 1 and 6.
9. If the hypothesis above is right, variant 3 is faster than variant 1: fused / cuBLAS
   about 2.5x (range 2.0-3.0) on the RTX A5000, Qwen3-8B.

## Check of the variant 3 run (added 2026-09-28, after the run)

Same pod, commit aab4b91 (`results/fused3/`): variant 3 correct (as 1 and 6) but
4.79x cuBLAS (115.33 against 24.08 ms), variant 1 3.13x in the same session. Prediction 9
wrong, and with it the strided-load hypothesis: the load pattern is not what makes the
chunked variants slow. The cause is not known.

## Added 2026-09-28, before the floor measurement (`time_fused_floor.py`)

10. Variant 1 with the multiply switched off (the two decode passes only, no write) costs
    most of the fused time: decode-only / cuBLAS about 2.2x (range 1.8-2.7) on the RTX
    A5000, Qwen3-8B, so the multiply adds under a third.

## Check of the floor measurement (added 2026-09-28, after the run)

Same pod, commit of `results/fused_floor/run_RTX_A5000.log` (`floor_qwen3-8b_RTX_A5000.json`).

| prediction | result | |
|---|---|---|
| 10. decode-only / cuBLAS about 2.2x (1.8-2.7) | 1.85x (44.11 against 23.89 ms) | right (low end) |
| 10. the multiply adds under a third of the fused time | it adds 29.28 ms of 73.39 (40%), more than cuBLAS' whole matvec | wrong |
