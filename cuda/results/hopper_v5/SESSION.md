# hopper_v5 session: fused kernel variant 5 on an H200 (2026-10-19)

Check of `PREDICTIONS.md` (committed 2026-10-18 before any run, not edited). One H200 unit, driver 580.173.02, CUDA 13.0 image,
torch 2.12.0+cu130, CuPy 14.2.0 (`pip_freeze.txt`, `nvidia_smi_q.txt`). Commit shipped to the pod: a33687083aa7 (`COMMIT`).
Script `pod/run_hopper.sh`, full log `run.log`; run 04:27 to 04:39:32 UTC (about 12 minutes of session; the pod was rented
for longer: price per hour and destroy time were not read by the assistant).
Models, checked against the Hub sha256 by `pod/hf_fetch.py`: DeepSeek-R1-Distill-Llama-8B 6a6f4aa4197940add57724a7707d069478df56b1, Qwen3-8B (see `fetch_*.log`).

## Result per prediction (all measured, this pod)
| | prediction | measured | verdict |
|---|---|---|---|
| H1 | v5 bit-identical to v4, all knob settings, Llama-8B and Qwen3-8B; identity mutant caught | `all_identical_to_variant4` true and `identity_mutant_caught` true in all 6 Llama sweeps and in the Qwen3-8B run (`bench_v5_*.json`) | **holds** |
| H2 | lm_head duration 0.70-0.95 of v4 | locked clocks 1073.1 / 980.8 us = 1.094; unlocked clocks, same session 828.4 / 748.6 us = 1.107 (`summary_locked.txt`, `summary_clocknone.txt`) | **refuted**: v5 about 9-11% slower |
| H3 | issue slots 60-75%, long scoreboard below 27% | issue slots 50.3% (v4 55.4%); long scoreboard 34% (v4 31%) | **refuted** (both) |
| H4 | MINB=4 / MINB=3 in 0.95-1.10 | bench_fused time ratio 4.140 / 4.028 = 1.028 (bench total, not ncu duration as the prediction worded it) | holds, by the bench total |
| H5 | tile-per-block within 5% of v4 | 4.0595 / 3.5856 ms = 1.132 | **refuted** (the sweep never got near v4, so this says only that v5 as a whole is slower) |
| H6 | e2e 56-75 tokens/s | idx8+v4+fused5+graph 19.34 ms/token = 51.7 tokens/s; v4 17.65 ms = 56.7; bf16+graph 9.56 ms = 104.6 (`e2e_Qwen3-8B_NVIDIA_H200.json`, `e2e.log`) | **refuted** (below the range, and below v4) |
| H7 | bench total v5 / v4 in 0.75-0.97 | 4.028 / 3.586 ms = 1.123 (Llama-8B, 8 units) | **refuted** |

Sweep, Llama-8B 8 units, `fused_ms` (v4: 3.586): (prefetch,minb,grid) = (1,3,persistent) 4.028; (0,3,persistent) 4.048;
(1,3,tiles) 4.060; (1,4,persistent) 4.140; (1,2,persistent) 3.996; (0,3,tiles) 4.065. Every setting is 11-15% slower than v4.
cuBLAS in the same runs: 1.46 ms; v4/cuBLAS 2.45, v5/cuBLAS 2.70-2.75.

## What this says, and what it does not
- Variant 5 is correct (bit-identical) and slower than variant 4 on this unit. It is not made the Hopper default; variant 4 stays.
- The design came from the stall samples of v4 (dependent loads at the start of a tile, block barrier, table loading).
  The data do not support the hypothesis that hiding those costs is what limits v4: with persistence, early loads and
  prefetch, the issue slots fell from 55.4% to 50.3% and the duration rose. Not determined from these data why
  (candidates, untested: 40 registers instead of 38 with a persistent-loop overhead, shared-memory bank conflicts
  unchanged at 49% of wavefronts, L1 prefetch competing with the shared-memory path).
- Still open: the instruction count per weight (decode loop plus multiply), unchanged by v5.
- The run-1 total (fused/cuBLAS 0.62-0.65) differs strongly from every fused/cuBLAS ratio here (2.4-2.75); it is the
  weaker, transcribed evidence and is not used.
- e2e JSON field `kernel: 4` is the old kernel option, not the fused variant; the v5 run is shown by the different
  `ms_per_token` and by the `fused_matvec5_idx8_v4` kernel name in the ncu runs; the e2e `ms_per_token` differs from v4's.
