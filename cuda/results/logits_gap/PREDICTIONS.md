# Predictions: why the fused idx8 tokens diverge from BF16 (teacher-forced logit comparison)

Written 2026-10-18, before any run, and committed on its own (NORMS 3.1). Not to be edited after the run; the
check goes in `SESSION.md`, dated, one line per prediction, misses kept.

Question. `e2e.py` on Qwen3-8B (512 prompt tokens, 128 new, greedy) gave, for `idx8+v4+fused+graph`, tokens
different from `bf16+graph` with the first difference at index 81 (0-based) on an A100 SXM4 and on an RTX 6000 Ada
(`../ncu_rtx6000ada/e2e_Qwen3-8B_NVIDIA_RTX_6000_Ada_Generation.json`, `../next/e2e_Qwen3-8B_A100-SXM4.json`; path corrected 2026-10-28), and on the A100
also for `idx8+v4+fused`; on an A40 the same configurations gave identical tokens. The weights decode bit-exactly
(a separate check); what differs is the order of the float32 sums in the matvec. Script: `logits_gap.py`,
analysis `logits_gap_analysis.py` (tests in `test_logits_gap.py`). The model's logits are BF16, so ties and
near ties exist at the resolution of one BF16 step (2^(e-7) for a logit in [2^e, 2^(e+1))).

## Predictions (hypotheses; thresholds fixed now)
- L1. BF16 is repeatable: the logits of two identical BF16 runs are bit-identical (max abs difference 0).
  Refuted by any difference.
- L2. Teacher-forced on the BF16 tokens, the number of steps (of 128) where the fused argmax differs from the BF16
  argmax is between 0 and 3 on a GPU where `e2e.py` showed a divergence, and 0 to 1 elsewhere.
- L3. Every mismatch has a BF16 reference margin (reference logit of its top token minus the reference logit of the
  fused model's token) of at most 2 BF16 steps of the top logit. Refuted by a single mismatch with a larger margin.
- L4. On a GPU where `e2e.py` showed the divergence at index 81 (A100, RTX 6000 Ada), the teacher-forced mismatch
  appears at step 81 or at a step within 1 of it (the free-running fused model's first divergence is at 81 too).
  Refuted if the first mismatch is elsewhere.
- L5. Max over the vocabulary of |BF16 logit - fused logit| per step is at most 4 BF16 steps of the top logit at
  every step, typically 0 to 2.

## What would change the explanation
L3 refuted: the difference is larger than a rounding tie and the compressed path needs a look (decoding is checked
separately, so a fault in the fused sums would be the suspect). L1 refuted: the BF16 control is not deterministic on
that GPU and the comparison needs repeats.
