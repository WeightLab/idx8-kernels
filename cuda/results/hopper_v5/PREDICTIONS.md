# Predictions: fused kernel variant 5 (persistent, prefetch) on an H200

Written 2026-10-18, before any run of variant 5 on a GPU, and committed on its own (NORMS 3.1). Not to be edited after
the run; the check goes in `SESSION.md`, dated, one line per prediction, misses kept.

Variant 5 (`fused_matvec5_idx8_v4` in `kernels.py`) is variant 4's decode and multiply, copied unchanged, in a persistent
loop over tiles with the tables loaded once per CUDA block, the next tile's `lengths` code and superblock base loaded at
the start of the current tile, its bitstream lines prefetched into L1 before the multiply, and launch bounds that
allow more resident blocks. It is opt-in (`fused=5`, `+fused5` in `e2e.py`, `bench_fused.py --kernel 6`); variant 4 stays
the default everywhere. The PTX of all 16 existing kernels is unchanged by the edit (checked with NVRTC for sm_80 and
sm_90, block labels renumbered). NVRTC for sm_90 reports 40 registers (4 bytes spilled) for variant 5 with
`H5_MINB=3` and 32 registers (48 bytes of spill) with `H5_MINB=4`; variant 4 uses 38.

Why this design (measured, not assumed): the Nsight Compute warp-stall samples of variant 4 on an H200 (lm_head,
`results/ncu_h200_run2/ncu_fused4.ncu-rep`, exported in `results/ncu_h200_run2/fused4_sass.csv`, summarised in
`sass_stalls.txt` by `sass_stalls.py`): 1,658 warp instructions per warp, 55% of them in the decode loop and 37.5% in the
once-per-warp code (multiply, set-up); the largest stall is the first use of the bitstream word (long scoreboard, the end
of the chain lengths -> prefix -> words: 14.4% of all stall samples on that one instruction and 4.8% on the next), then the
block barrier (13.8% of samples); the probe of "tables only" costs 15% of the kernel's time
(`results/ncu_h200_run2/phases_llama8b_NVIDIA_H200.json`: 2.21 of 14.42 ms).
Variant 4 on lm_head: 980 us, DRAM 15.0%, issue slots 55.4%, long scoreboard 31% of stall ratio; cuBLAS BF16: 240 us at
90%. Baseline for tokens per second (Qwen3-8B, same H200 model, 512 prompt tokens): bf16+graph 106.0, fused (variant 4)
+graph 56.4.

The design does not change the number of instructions per weight (decode and multiply are the same code), so it cannot
close the 4x gap to cuBLAS by itself; the predictions are for what the changes can reach. All items are hypotheses for
one H200 unit, one driver, one model.

## Predictions (thresholds fixed now)
- H1. Variant 5 output is bit-identical to variant 4's on every matrix of the first 8 units of Llama-8B and of Qwen3-8B,
  for every knob setting, and the identity check fails on a deliberately wrong decode (`bench_fused.py --kernel 6`:
  `all_identical_to_variant4` true, `identity_mutant_caught` true). Refuted by one differing BF16 value.
- H2. Variant 5 with the defaults (prefetch on, 3 blocks per SM, persistent grid), lm_head, ncu with locked clocks:
  duration between 0.70 and 0.95 of variant 4's (690 to 930 us at 980 us). Refuted if at least 0.97 (no gain) or below 0.55.
- H3. Issue slots active (`smsp__issue_active.avg.pct_of_peak_sustained_active`) of variant 5 on lm_head are between 60% and
  75% (variant 4: 55.4%); the long-scoreboard share of the stall ratio is below 27% (variant 4: 31%).
- H4. `H5_MINB=4` (32 registers, spills) against `H5_MINB=3`: duration ratio between 0.95 and 1.10, i.e. the spills cancel
  the extra resident block.
- H5. One tile per CUDA block (`--h5-grid tiles`, prefetch on) is within 5% of variant 4 in kernel time: the gain, if any,
  comes from persistence (tables once), not from the prefetch alone.
- H6. End to end, Qwen3-8B, H200, `idx8+v4+fused5+graph`: between 56 and 75 tokens/s (variant 4: 56.4). Refuted if
  at least 100 tokens/s, which would put idx8 level with bf16+graph (106.0).
- H7. `bench_fused.py` total for 8 units: variant 5 over variant 4 time between 0.75 and 0.97.

## Protocol notes written now
- Clock locking by `ncu` applies to durations; comparisons are within one clock mode, variant 4 re-measured in the same session.
- Knob sweep: (prefetch, minb, grid) in (1,3,persistent), (0,3,persistent), (1,3,tiles), (1,4,persistent), (1,2,persistent),
  (0,3,tiles). The default for Hopper is chosen only from this sweep, and only if H1 holds.
