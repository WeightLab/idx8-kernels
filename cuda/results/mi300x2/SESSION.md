# Second MI300X session: decode tuning for 64 KiB of LDS (2026-11-26)

Measured unless marked. Droplet created by the user 00:34:19 UTC, destroyed 01:31:09 by the local watchdog (about 57 min,
about $2.5 at $2.59/h, estimated from the list price), shared with gguf-compression's first AMD run. One MI300X VF
(gfx942), ROCm 10.2 image, torch 2.16.0.dev20261125+rocm10.2, cupy-rocm-7-0 14.2.0 (`pip_freeze.txt`, `env.txt`).
Code: idx8-kernels b4aafa6 (5846444 + the predictions), then fc66726 (g fix) and fac0b41 (CU count, embedding rows), as
said per row. Predictions: `PREDICTIONS.md` (commit b4aafa6, before the run); check at the end of that file.

## Correctness

The new v4 kernels (`kernels.py` v4x: `g` = 3/4-symbol table read from global memory, `d` = no exponent stage, each
thread writes its own 64 weights, `gd` = both): 10 configurations, Qwen3-0.6B, every unit bit for bit
(`bench_qwen3-0.6b_v4s*_*.json`). Attempt 2 had crashed `g` and `gd` (hipErrorIllegalAddress): the table-load branch fell
into the flut copy with a null pointer (`run_attempt2_g_crash.log`; fixed in fc66726). Attempt 1 stopped on a missing
python3-venv (`run_attempt1_no_venv.log`).

## Decode speed, Qwen3-8B, 38 units (`bench_qwen3-8b_*.json`, each with its own BF16 copy, 8.36-8.46 ms)

| kernel, symbols, threads, tiles | ms |
|---|---|
| v4, 3, 256 | 33.44 |
| v4, 3, 512 (session 1's best) | 19.71 |
| v4, 3, 640 | 17.59 |
| g, 3, 256 / 384 / 512 / 768 | 19.25 / 18.49 / 19.74 / **16.19** |
| d, 3, 128 / 256 / 512 / 1024 | 40.98 / 49.42 / 69.30 / 70.88 |
| gd, 3, 128 / 256 / 512 / 1024 | 71.58 / 71.34 / 71.28 / 71.20 |
| d, 3, 256, 2 tiles; gd, 3, 256, 2 tiles; gd, 4, 256 | 53.53; 72.21; 69.05 |

Fastest: `g` at 768 threads, 16.19 ms, 1.22x faster than v4 at 512 (19.71). The direct-write kernels (`d`, `gd`) take 40.98-72.21 ms ("2-4x slower" before the 2026-11-26 review),
2.53-4.46x `g` 768 (2.08-3.66x v4 at 512). Hypothesis, not measured (no counter isolates it): the 8-byte stores 128 B
apart across a wave's lanes cost far more than the shared memory they free.

rocprofv3 (`rocprof/`, 4 units; 28 decode dispatches per configuration in all): mean occupancy 7.4 waves per CU for v4 at 512 threads, 10.9 for
`g` at 768, that is about one thread block per CU in both (8 and 12 waves per block); GRBM_GUI_ACTIVE means 14.6 M against 11.1 M cycles
(SQ_BUSY_CYCLES 57.3 M against 43.4 M; 1.32x either way); 52 VGPRs, 96 SGPRs; VALU utilization 88% in both. The trace's LDS size reads 0 (it does not report dynamic LDS).
The runtime's occupancy query (`kattr.py`) failed with hipErrorUnknown for every kernel; recorded, not used.

GPU clock (`gpu_monitor.txt`, amd-smi, 32 samples with the GPU at least 50% busy): GFX_0 median 2,094 MHz, min 1,789,
93.8% at or above 2,000 MHz.

## Fused kernels, Qwen3-8B, 37 units (`fused_qwen3-8b_*.json`; torch's BF16 matvec 6.52-7.12 ms in the same runs)

| kernel | ms | / torch matvec |
|---|---|---|
| kernel 2 | 13.49 | 2.00 |
| variant 3 (`--kernel 3`) | 14.02 | 2.09 |
| variant 4 (`--kernel 5`) | 13.10 | 1.90 |
| variant 5 persistent, minb 2 / 3 / 4, before fac0b41 | 1,143.0 / 761.6 / 574.7 | |
| variant 5 persistent, minb 2 / 3 / 4, after | **12.15** (12.16 before the 2026-11-26 review) / 12.50 / 12.60 | 1.83 / 1.76 / 1.93 |
| variant 5 tiles, minb 3, after | 13.05 | 1.95 |

Before fac0b41 the persistent grid was sized from `cp.cuda.Device().attributes["MultiProcessorCount"]`, which cupy on HIP
gave as 1: minb thread blocks for the whole GPU (time x minb constant, 2,285-2,299). All variant 5 runs gave variant 4's
bits (`extra1.log`).

## End to end, Qwen3-8B (512-token prompt, 128 new tokens, greedy; ms per token)

`e2e_qwen3-8b.json` (part 5) and `e2e_qwen3-8b_b.json` (5b, with fac0b41's runtime, which part 5's `g` row needed):

| config | part 5 | 5b | tokens against BF16 |
|---|---|---|---|
| BF16, eager / graph | 20.79 / 13.31 | 20.79 (part 5's control, reused, not re-measured) / 13.27 | |
| idx8 v4 graph | 31.07 | 31.17 | equal |
| idx8 `g` 768 graph | failed (shared memory, below) | 27.53 | equal |
| idx8 `g` 384 graph | | 29.29 | equal |
| fused variant 4 / 3 / 5 graph | 20.65 / 21.88 / 19.97 | 5: 20.01 | first differs at step 81 (Result 16) |

Part 5's `g` row failed: the embedding's row decoder always stages and keeps the table in shared memory, 68,608 B at 768
threads. A gguf build was compiling on the droplet during the last minutes of 5b; its controls match part 5 (13.27 against
13.31, 31.17 against 31.07).

## How it went, and what was wrong

- Commit fields in the data files (review 2026-11-26): `e2e_qwen3-8b_b.json` says b4aafa6 but ran fac0b41's runtime.py;
  `run.log` line 1 says b4aafa6 but the kernels already had the fc66726 fix (run 00:51:58, commit 00:52:17).
- Not covered by any run: the tail paths for a last block shorter than 64 weights (DIRECT's remainder loop); every Qwen
  unit is a multiple of 64, so the bit-for-bit runs cannot fail on a bug there.

- Part 5's first attempt stopped on the missing prompt text (`make_prompt_text.py` was not in the script).
- The occupancy API failed on HIP; Q1 and Q2 rest on rocprofv3 instead (Q2 not measured at 256 threads).
- The watchdog destroyed the droplet when the job chain was stopped for a gguf fix; this folder had been fetched first.
- Not done: a smaller stage per thread (the stage, 66 B per thread, is what keeps `g` at one block per CU); a DF11
  decoder sweep. Both are hypotheses for a next session.

## Commands run outside the script (the droplet's helper scripts were not fetched)

- Variant 5, after fac0b41: `bench_fused.py --idx8 IDX8_8B --source SRC8 --kernel 6 --decode-threads 512 --h5-minb M
  --h5-carveout default --h5-grid persistent|tiles` for M = 2, 3, 4 (persistent) and 3 (tiles).
- Part 5: `make_prompt_text.py`, then `e2e.py --source SRC8 --idx8 IDX8_8B --configs bf16+graph idx8+v4+graph
  idx8+v4+fused+graph idx8+v4+fused3+graph idx8+v4+x_g+t768+graph idx8+v4+fused5+graph`; 5b the same with
  `bf16+graph idx8+v4+graph idx8+v4+x_g+t768+graph idx8+v4+x_g+t384+graph idx8+v4+fused5+graph` and fac0b41's runtime.py.
