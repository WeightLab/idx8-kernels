# Predictions: variant 5 with C0 (carveout, prefetch) and C1 (one refill check per two lookups) on an H200

Written 2026-10-19, before the code of C1 exists and before any run, committed on its own (NORMS 3.1). Not edited after the run;
the check goes in `SESSION.md`. Background and the estimates these come from: `results/hopper_v5/ANALYSIS.md`.

Knobs of `fused_matvec5_idx8_v4` (`bench_fused.py --kernel 6`):
- `H5_CARVEOUT`: 100 (as in the hopper_v5 run) or `default` (the driver chooses the split; variant 4 never sets it).
- `H5_PREFETCH`: 0 or 1, as before. `H5_MINB`: 2, 3 or 4, as before.
- `H5_PAIR` (new, C1): 0 = the decode loop of variant 4 (the PTX of variant 5 with `H5_PAIR=0` must not change);
  1 = after a fast lookup, a second lookup without a refill check (at least 20 valid bits remain, a fast lookup needs 12),
  and the refill uses a 32-bit word pointer increment instead of 64-bit index arithmetic.
Baseline: variant 4 in the same session (hopper_v5: 3.586 ms for 8 Llama-8B units; lm_head 980.8 us locked, 748.6 us unlocked).
All items are hypotheses for one H200 unit, Llama-8B unless stated, ratios are (time of the variant) / (time of variant 4).

- P1. Every setting is bit-identical to variant 4 (`all_identical_to_variant4` true, `identity_mutant_caught` true), on
  Llama-8B and Qwen3-8B. Refuted by one differing value.
- P2 (C0). Carveout default, prefetch 0, minb 3, persistent, pair 0: L1 hit rate of global loads (lm_head, ncu) at least 80%
  (v4 84.0%, hopper_v5 67.5%); bench time ratio between 0.88 and 1.00.
- P3 (C1 alone). Pair 1, one tile per CUDA block (grid tiles), carveout default, prefetch 0: ratio between 0.85 and 0.96.
  ncu, lm_head: warp instructions executed down 9% to 16% from variant 4 (425.3 M -> 357 to 387 M); the refill block runs
  10 to 13 times per warp (v4: 22.0; CPU model for pair: 11.27 on Qwen3-0.6B).
- P4 (C0 + C1). Pair 1, persistent, carveout default, prefetch 0, minb 3: ratio between 0.78 and 0.95, and the fastest
  of the settings run. If P4's setting is not faster than v4 by at least 3%, no default changes.
- P5. End to end, Qwen3-8B, the fastest setting from the sweep as `fused5`: 59 to 68 tokens/s (v4: 56.7; bf16+graph: 104.6).
  Refuted if at least 90.
- P6 (decoded cache, no new kernel). `idx8+v4+cache1.0+graph` within 5% of bf16+graph in tokens per second; `cache0.5`
  between v4 fused and bf16+graph. (The cache path decodes with the separate decoder plus cuBLAS, not the fused kernel.)

*Status 2026-10-28 (added below the predictions, which are unchanged): pending. The C1 code and
its CPU test exist (`test_h5_pair.txt`); `pod/run_c0c1.sh` has not run on a GPU.*
