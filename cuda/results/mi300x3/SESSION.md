# Third MI300X session: half-stage v4 kernels, DF11 table bits (2026-11-26)

Measured unless marked. One MI300X VF (gfx942), ROCm 10.2 image, torch 2.16.0.dev20261125+rocm10.2, cupy-rocm-7-0
14.2.0 (`pip_freeze.txt`, `env.txt`). Code: idx8-kernels f0ff81d (6e0e818 + the predictions), df11-kernels cbdbd13 for this script's run (its `run.log`) and
0b299c5 for the DF11 redo.
Script `pod/run_mi300x3.sh`, run inside gguf-compression's `results/amd/run_s4.sh` (tmux) on droplet 623607727,
10:13-10:51 UTC; the DF11 part was redone by df11-kernels' `pod/run_mi300x3_floor.sh` (below). Predictions:
`PREDICTIONS.md` (commit f0ff81d, before the run); check at the end of that file.

## Correctness

All eight `h`/`gh` configurations (3 and 4 symbols, 256-1024 threads) decode Qwen3-0.6B bit for bit
(`bench_qwen3-0.6b_v4s*_{h,gh}_*.json`); every Qwen3-8B timing run below was bit for bit too.

## Decode speed, Qwen3-8B, 38 units (`bench_qwen3-8b_*.json`; BF16 copy 8.37-8.46 ms in each run)

| kernel, threads | round 1 ms | round 2 ms |
|---|---|---|
| v4, 512 (control) | 19.41 | 19.57 |
| `g`, 768 (control, session 2's best) | 15.99 | 16.14 |
| `h`, 256 / 512 / 768 / 1024 | 22.24 / 20.51 / 17.21 / **15.91** | |
| `gh`, 512 / 768 / 1024 | 16.83 / 16.67 / 17.50 | 768: 16.76 |

The half stage doubles occupancy and gains nothing. rocprofv3 MeanOccupancyPerCU (`rocprof/`, 4 units, 28 decode dispatches per
configuration): `g` 768 median 10.93 waves per CU (10.60-11.24), `gh` 768 21.98 (20.38-22.71), that is one block per CU
against two. Yet `gh` 768 is 4.0% slower than `g` 768 over both rounds (16.67 + 16.76 against 15.99 + 16.14; 4.2% in round 1). Fastest of the new kernels:
`h` at 1024 threads, 15.91 ms in one round, within 0.5-1.4% of `g` 768. Session 2's hypothesis H1 (the decode is limited
by waves per CU) is not supported past one block per CU: doubling the waves did not shorten the decode ("refuted" before the
2026-11-26 review). What limits it is not
located (the second write-out pass and two more syncs per tile are the cost the half stage adds, and `gh` uses 44
VGPRs against `g`'s 52; not separated). So "occupancy is not the limit" is the reading of one comparison in which
more than occupancy changed: a hypothesis, not isolated. The tail path of `idx8_body_half` for a last block shorter
than 64 weights is not covered by any run (Qwen units are multiples of 64).

GPU clock (`gpu_monitor.txt`, amd-smi, 41 samples with the GPU at least 50% busy): GFX_0 median 2,049 MHz, min 1,905.

## End to end, Qwen3-8B (512-token prompt, 128 new tokens, greedy; `e2e_qwen3-8b.json`)

| config | ms per token | tokens against BF16 |
|---|---|---|
| BF16 eager / graph | 22.15 / 13.17 | |
| idx8 v4 graph | 30.65 | equal |
| idx8 `g` 768 graph | 27.17 | equal |
| idx8 `gh` 768 / 1024 graph | 27.77 / 28.27 | equal |
| idx8 fused variant 5 graph | 19.90 | first differs at step 81 (Result 16) |

Controls against session 2 (`../mi300x2/SESSION.md`): BF16 graph 13.17 against 13.27, v4 30.65 against 31.17, `g`
27.17 against 27.53, fused 19.90 against 20.01.

## DF11 table bits (df11-kernels `results/mi300x3/`)

Part 4 of the script asked for 8 table bits first; `tables.fast_lut` accepts 9-16 (`assert 8 < bits`), and each of the
three runs stopped on it (`run.log`, three AssertionError tracebacks). Redone the same session after AM7 with 9-12 bits by
df11-kernels' `pod/run_mi300x3_floor.sh` (commit 0b299c5): Qwen3-0.6B bit for bit at 9, 10, 11, 12 bits (v2) and 12
(v1); Qwen3-8B, 38 units, two rounds, all bit for bit:

| DF11 v2 table bits | 9 | 10 | 11 (default) | 12 |
|---|---|---|---|---|
| Qwen3-8B ms, round 1 / 2 | 17.97 / 17.97 | **17.65 / 17.65** | 20.45 / 20.44 | 30.17 / 30.22 |
| Qwen3-0.6B ms | 1.265 | 1.197 | 1.343 | 1.915 |

10 bits is 1.16x faster than 11 on Qwen3-8B (20.44 / 17.65) and 1.12x on Qwen3-0.6B. Memory floor (`floor.py`) and its
predictions: df11-kernels `results/mi300x3/README.md`.

## How it went

- Droplet 623599870 (created by the user 09:36 UTC) was destroyed by the local watchdog at 09:43:59 before anything ran:
  the launcher built its bundle in a full /tmp, SSH was then refused, tmux never started, and the watchdog read "no
  sessions" as "done" (about 8 min, about $0.35, estimated from the list price). Launcher and watchdog fixed (not in
  any repo); droplet 623607727 (created by the user 10:08:44) ran this session.
- The same droplet then ran mixed-precision-quantization's session QA; duration and cost of the whole droplet are
  recorded there.
