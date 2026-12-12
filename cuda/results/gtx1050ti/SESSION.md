# idx8 on the author's desktop, GTX 1050 Ti, 2026-10-26

Same machine, software and model as [df11-kernels `cuda/results/gtx1050ti/SESSION.md`](https://github.com/WeightLab/df11-kernels/blob/main/cuda/results/gtx1050ti/SESSION.md) (GTX 1050 Ti,
compute capability 6.1, driver 560.94, CUDA 12.6, WSL2; Qwen3-0.6B c1899de2; cupy 14.2.0). idx8 file by df11pack
0.1.0 `--index idx8 --idx8-block 64` (`idx8_sha256.txt`). Predictions: `PREDICTIONS.md` (committed 14:40:59 UTC,
before the runs). Own hardware, no cost.

Runs (UTC; `run.log`):

1. 14:41-14:42 (30ef94d): both benches failed at once, no `decode.ptx` (no dfloat11 package on the path; the same
   mistake as df11-kernels' run that morning) (`run_failed_no_ptx.log`).
2. 14:43-14:44 (7ead5a4, `decode.ptx` from the WeightLab/dfloat11 clone, same sha256 as dfloat11 0.5.0's):
   `bench.py --version 4 --threads 256 --syms 3`, then `--version 3`.
3. 14:45-14:46: v4 again (`pod/run_gtx1050ti_v4_again.sh`), because run 2's v4 ran at a lower SM clock.

The SM clock was not stable: 1303-1354 MHz during both v4 runs except three samples of run 2's first v4 bench
(1050, 1050 and 1139 MHz at 14:44:08-14:44:10Z), 1708 MHz during v3 (`gpu_monitor*.csv`; their timestamps are local
time, UTC+1, while this file uses UTC; *corrected 2026-10-28*). The GPU
utilization stayed at 21-40% during the v4 runs (bench.py prepares each unit on the host between timings), and the
driver kept the lower clock. Both kernels of one run are timed unit by unit, interleaved, so the ratio within a run
holds where the clock was steady; in run 2's first v4 bench it was not for about 3 s of 43 s, so that ratio (1.47) is
weaker than run 3's (1.45). Times across runs are not comparable.

| run | SM clock | official DF11 ms | idx8 ms | official / idx8 | bit for bit (28 units) |
|---|---|---|---|---|---|
| v4, 256 threads, 3 symbols | 1303-1354 MHz | 71.06 | 48.27 | 1.47 | all, both kernels |
| v4 again | 1341 MHz | 69.33 | 47.71 | 1.45 | all, both kernels |
| v3, 256 threads | 1708 MHz | 55.08 | 44.72 | 1.23 | all, both kernels |

The official kernel's time follows the clock: 69.33-71.06 ms at about 1.34 GHz, 55.08 ms here and 56.63 ms in
df11-kernels' run at 1.70 GHz; 1.27x the clock for 1.22-1.29x the time (69.33 / 56.63 = 1.22, 71.06 / 55.08 = 1.29), as expected of a kernel limited by its own
work (estimate from two clocks).

Against the predictions:

| prediction | result | |
|---|---|---|
| I1 `IDX8_SRC` compiles for compute capability 6.1 | compiled, as is | right |
| I2 every unit bit for bit, idx8 v4, v3 and official DF11 | 28/28 in every run | right |
| I3 idx8 v4 / official DF11 at least 1.8x | 1.45-1.47x | wrong |
| I4 idx8 v4 within 20% of DF11 v2's 29.77 ms | v4 at about 1.34 GHz is 47.71 ms; at the same clock as v2 it would be about 56.63 / 1.45 = 39 ms (estimate), 31% slower than v2 | wrong |

On this GPU idx8 v4 decodes slower than df11-kernels' DF11 v2 (1.90x the official kernel against 1.45-1.47x). Not
investigated: the 256 threads per block forced by the 48 KB limit (v4 ran 768 elsewhere), which is one candidate.
