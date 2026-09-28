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

## Check (added 2026-09-28, after the run)

NVIDIA L40S 48 GB (no A40 available), commits: idx8-decode 8c76d0e (first run), 911b2f8
(follow-up); df11-new-decoders 14ae637, d0eb81b and later (see `SESSION.md`); DFloat11 fix
18c2c9d, then 4ac4046 (gaps padding; amended before pushing to the fork as 54821e2, see SESSION.md). Files in this directory and in
`../../../df11-new-decoders/results/families/`.

| prediction | result | |
|---|---|---|
| 1. DF11 v2 decoder bit for bit, all three | all units of all three | right |
| 2. dfloat11 fix + our decoder: all three load, same tokens, every module the same bits | Llama and Phi-4: yes (34/34, 42/42). Mistral-Nemo: illegal memory access; its cause is a read past `gaps` in the official kernel (SESSION.md); with the gaps padding fix: same tokens, 42/42 | wrong as run, right after the fix |
| 3. idx8 decode bit for bit, all three | yes with kernel v1 (the first run used bench.py's default by mistake) and with v4 (follow-up) | right |
| 4. Llama fused kernel 2 exact, deterministic, mutant caught, >= 99.9% equal to the rounded float64 result | yes; 99.98% | right |
| 5. tokens equal to the reference for at least 64 of 128 | Mistral pipelined: all 128. Llama: every row, including BF16 graph against eager BF16 with the same weights, first differs at token 6 | wrong for Llama (a near tie in this prompt, not the weights) |
| 6. DF11 v2 decoder 1.4-1.6x the official kernel | 0.96-0.97x on all three: slower on the L40S | wrong |
| 7. Llama fused kernel about 1.15x cuBLAS (1.0-1.4) | 0.83x: faster than cuBLAS (17.91 against 21.62 ms) | wrong (better) |
| 8. probe within 10% of the runtime kernel | +3.5% | right |
| 9. tables phase >= 15% of a block's cycles; tables-only >= 15% of the probe's time | 8.9% of cycles (median); 16.2% of time | half right |
| 10. decode the largest phase | the multiply is: without it the probe saves 9.66 ms, without decode 5.42 ms | wrong |

Misses kept with their causes: 6 and 7 assumed speed ratios carry over between GPUs; they
do not (the L40S has a 96 MB L2 and 864 GB/s, specifications; both kernels' costs shift).
10 assumed decode dominates; the multiply reads the sign-and-mantissa byte of every weight
(7.5 GB for Llama-8B, 8.7 ms at 864 GB/s, estimate), which is most of its 9.66 ms.
