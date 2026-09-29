# Predictions for pod/run_phi4.sh

Written 2026-09-29, before the run, committed before it. GPU: an A40 (the GPU of
`../night/`, for comparison).

A, DeepSeek-R1-Distill-Llama-8B:
1. FusedMatvecAny after the multi-pass change gives exactly the outputs it gave at 7b7a14d
   (0 differ): every Llama width needs one pass, and one pass runs the same arithmetic.
2. End to end with CUDA graphs, variant 4 ("+fused") gives exactly variant 2's 128 tokens
   ("+fused2"), since its outputs were identical in `../night/`.
3. Variant 4 is 0-3% faster per token than variant 2 (estimate: the kernel alone was 3.2%
   faster, and the matvecs are most but not all of a step).

B, Phi-4-reasoning-plus (hidden 5,120, down_proj 17,920 wide: 5 passes of 224 threads):
4. FusedMatvecAny on every unit: within 2^-8, the same bits on rerun, the sign mutant
   caught, at least 99.9% of outputs equal to the float64 result rounded to BF16.
5. The multi-pass mutant (every pass's sums written to the first pass's slots) fails the
   check on layer 0.
6. Time against the cuBLAS matvec: 1.1-1.4x (Mistral-Nemo, same kernel: 1.21x; the
   224-thread blocks of down_proj may cost more).
7. The runtime loads Phi-4 (module names from the pattern_dict; the load-time check of
   layer 0, down_proj included, passes). Decode first, CUDA graphs: all 128 tokens equal
   to BF16's graph run (as Mistral-Nemo on the L40S, `../families/`).
8. Fused, CUDA graphs: runs; 1.0-1.3x BF16's graph run per token (Mistral-Nemo 1.16x on the
   A40), in less GPU memory than BF16. Tokens: no prediction (Mistral-Nemo's fused run
   differed from BF16's graph run at token 9).

## Check, 2026-09-29 (after the run; the predictions above are unchanged)

The run got an RTX A6000 (no A40 available), so times are not comparable with `../night/`
directly. Files and the course of the session: `SESSION.md`.

1. Right. FusedMatvecAny's outputs on Llama-8B: 0 of 1,504,512 differ between 7b7a14d
   and this commit (`run_RTX_A6000.log`).
2. Right. Variant 4 gives exactly variant 2's 128 tokens (`e2e_llama8b_RTX_A6000.json`).
3. Right. Variant 4 is 1.9% faster per token (34.10 against 34.76 ms).
4. Right. Phi-4, all 41 units (40 layers + LM head), down_proj in 5 passes: within 2^-8,
   the same bits on rerun, sign mutant caught, at least 99.974% of outputs equal to the
   rounded float64 result (`fused_phi4_RTX_A6000_k4.json`).
5. Right. The multi-pass mutant fails on layer 0 (error inf, `run_RTX_A6000.log`).
6. Right. 1.11x the cuBLAS matvec (57.37 against 51.52 ms).
7. Wrong at first, right after a fix. The runtime did not run Phi-4 (the hook, see
   `SESSION.md`). After the fix: decode first with CUDA graphs gives all 128 tokens of
   BF16's graph run (`e2e_phi4_RTX_A6000_fix.json`).
8. Right. Fused with CUDA graphs: 1.19x BF16's graph run (66.23 against 55.74 ms per
   token), 24.6 GB against 29.6 GB; its 128 tokens equal BF16's graph run's.
