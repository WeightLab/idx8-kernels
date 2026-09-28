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
