# Predictions for pod/run_families.sh

Written 2026-09-28, before the run, and committed before it (NORMS 3.1). Three families
not tested before: DeepSeek-R1-Distill-Llama-8B (Llama), Mistral-Nemo-Instruct-2407
(Mistral, 12.2 B), Phi-4-reasoning-plus (Phi-3 layout, 14.7 B), on one GPU (an A40 if
available). The df11-new-decoders results go to that repository's `results/families/`.

## Correctness

1. DF11 v2 decoder, official DF11 releases: every unit bit for bit against the source
   weights, all three models (as on Qwen3; the format is the same).
2. dfloat11 with the transformers-compat fix, transformers 5.17: all three load; our
   decoder and the official kernel give the same tokens and every module the same bits.
   Phi-4's names are unchanged in 5.17 (`../transformers5`-style name check), so no
   renaming is involved.
3. idx8 decode (df11pack `--index idx8`): bit for bit against the source and DF11, all
   three.
4. idx8 fused kernel 2 (Llama only): within 2^-8, the same bits on rerun, sign-flip
   mutant caught, at least 99.9% of outputs equal to the float64 result rounded to BF16.
5. idx8 runtime end to end: Llama pipelined and fused, Mistral pipelined; tokens equal
   to their reference for at least the first 64 of 128 (low confidence for the fused
   rows: on Qwen3-8B on the A100 they split at token 81).

## Speed (A40; ratios if another GPU)

6. DF11 v2 decoder: 1.4-1.6x the official kernel on each model (1.57x on Qwen3-8B,
   RTX 3090).
7. Llama-8B fused kernel 2 against cuBLAS: about 1.15x (range 1.0-1.4), as Qwen3-8B on
   the A40 (1.14x; the shapes are close).

## The phase probe (Llama-8B)

8. The probe with every phase costs within 10% of the runtime kernel (it adds two
   barriers).
9. Hypothesis under test: loading the 16 KB lookup table per CUDA block is a large part
   of each block's time. Prediction: the "tables" phase is at least 15% of a block's
   cycles (median), and "tables only" costs at least 15% of the full probe's time.
10. Decode is the largest phase: switching it off saves more time than switching off the
    multiply.
