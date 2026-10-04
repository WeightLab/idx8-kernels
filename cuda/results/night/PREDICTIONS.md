# Predictions for pod/run_night.sh (idx8-decode parts)

Written 2026-09-28, before the run, committed before it. GPU: an L40S if available (the
reference numbers are from the L40S session, `../families/`).

Item 2, fused variant 4 (sign/mantissa bytes loaded before the decode), Llama-8B:
1. The same bits as variant 2 on every output (same sums, same order).
2. Hypothesis: overlapping those reads with the decode helps; variant 4 0-15% faster than
   variant 2 (17.91 ms). Low confidence: 40 registers instead of 32 may cost occupancy.

Item 3, FusedMatvecAny (widths not a multiple of 2048), Mistral-Nemo-Instruct-2407:
3. Exact as the other fused kernels: within 2^-8, the same bits on rerun, the mutant
   (x read one element late) caught, at least 99.9% of outputs equal to the rounded float64
   result.
4. Its time against cuBLAS: 0.8-1.3x (the MoE kernel it reuses has not been timed alone).
5. The fused runtime loads Mistral-Nemo (load-time check passes, embedding resident) and
   with CUDA graphs gives BF16's graph tokens for at least 64 of 128 (all 128 for the
   decode-first path in `../families/`); time per token below BF16's graph run (35.20 ms),
   estimated 25-35 ms from Llama-8B's 0.88x.

Item 6, 12-bit format coverage (`../../mantissa_compression/side_quests/twelve_bit_format`):
6. Qwen3-8B, Llama-8B and Mistral-Nemo: escapes below 0.05% of weights with the top 16
   exponents per tensor (Qwen3-0.6B: 0.0135%, measured).

## Check, 2026-09-28 (after the run; the predictions above are unchanged)

The run got an A40, not the L40S the predictions name, so the L40S reference times
(17.91 ms, 35.20 ms) do not apply; ratios on the same GPU are used instead. Files and
the course of the session: `SESSION.md`.

1. Right. Variant 4 gives exactly variant 2's outputs: 0 of 1,504,512 differ
   (`run_fix_A40.log`; the first run's "bit for bit" step compared only summary numbers).
2. Right. Variant 4 is 3.2% faster than variant 2 on this A40 (31.00 against 31.99 ms,
   `fused_llama8b_A40_k*.json`; 30.96 against 32.04 in the rerun).
3. Right, with a changed mutant. FusedMatvecAny on Mistral-Nemo: within 2^-8, the same
   bits on rerun, at least 99.967% of outputs equal to the rounded float64 result
   (`fused_nemo12b_A40_fix_k4.json`). The mutant as written (x read one element late)
   could not run: it broke the kernel's 16-byte loads (misaligned address). It now reads
   x 8 elements late, and is caught.
4. Right. 1.21x cuBLAS on Mistral-Nemo (51.61 against 42.70 ms), inside 0.8-1.3x.
5. Half. It loads and runs Mistral-Nemo fused with CUDA graphs, but its tokens first
   differ from BF16's graph run at token 9 (predicted: at least 64 of 128 equal), and it
   is slower than BF16's graph run on this GPU: 54.76 against 47.12 ms per token (1.16x;
   predicted below BF16's). BF16's graph run itself first differs from eager BF16 at
   token 55 (`e2e_nemo12b_A40.json`). The fused kernel sums in another order than
   cuBLAS (it differs from cuBLAS on up to 22% of outputs while matching the rounded
   float64 result on 99.97%), so a near tie can flip a token early; the weights are
   checked bit for bit in 3. These end-to-end times were measured while a CPU job
   (the Chroma byte check) ran on the same pod (`SESSION.md`). The 25-35 ms estimate came from the L40S; on the A40 the
   fused runtime was already 1.12x BF16 on Qwen3-8B (Result 8).
6. Right. Escapes with the top 16 exponents: Qwen3-8B 0.0219%, Llama-8B 0.0191%,
   Mistral-Nemo 0.0240%, all below 0.05%
   (`../../../mantissa_compression/side_quests/twelve_bit_format/`).
