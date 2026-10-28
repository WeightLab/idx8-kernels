# Session log: second H200 session (Lium): profiling with the BF16 cuBLAS matvec, tokens per second, logit comparison

Predictions: the kernel-profiling items P3 and P7 of `../ncu_h200/PREDICTIONS.md` (commit d6a5f89, written before the first H200 run,
untested in it); the logit items L1 to L5 of `../logits_gap/PREDICTIONS.md` (commit 45c22a1, before this run). Everything else in this
folder (kernel on the layer matrices, decode kernel, phases, long context, Llama, fused variants 2 and 3, DF11 against idx8) was
exploratory: no prediction was written, no result here is a confirmation or a refutation of one.
Scripts: `pod/run_ncu.sh` (steps 1-5), `pod/run_extras.sh`, `pod/run_extras2.sh`, `pod/run_extras3.sh`, `pod/hf_fetch.py`,
`pod/cublas_bf16.py`, `logits_gap.py` (+ `logits_gap_analysis.py`, tests in `test_logits_gap.py`), `summarise.py` here (usage in its docstring).
Commits shipped to the pod: dcc517fc6e69 (`run_ncu.sh`, which ran steps 1-5, with the first single-prompt `logits_gap.py`: `logits_gap.json`),
e633e6817ab7 (extras); `logits_gap.py` was replaced on the pod by the corrected version (BF16 control as a teacher-forced rerun) before
`logits_gap_8prompts_v2.json` and `logits_gap_cublas_ws.json`, `run_extras2.sh` and `run_extras3.sh` were copied after those commits (repo history).

## Conditions
- Lium, 1x NVIDIA H200, the same host as the first H200 session (another port), driver 580.178.04, CUDA 13.0, power limit 700 W,
  167 GB RAM, 44 CPUs, 354 GB disk. `ncu` 2025.3.1.0 installed by the script. torch 2.12.0+cu130, cupy 14.2.0, transformers 5.17.0.
- Price per hour: not read by the assistant (the first H200 listing was 4.22 USD/h; this one was not seen). Destroyed: reported by the author at about 22:19 UTC on 2026-10-18 (exact time and invoice not read). From 21:35 that is about 45 minutes of rental.
- Models, all checked against the Hub's sha256 by `pod/hf_fetch.py`: DeepSeek-R1-Distill-Llama-8B at 6a6f4aa4197940add57724a7707d069478df56b1
  and Qwen3-8B at b968826d9c46dd6066d109eabc6255188de91218, compressed with `df11pack 0.1.0 --index idx8` (and DF11, default index, for the bench).
- Prompt text for `e2e.py` and `logits_gap.py`: the author's wikitext2 test file, sha256 bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a
  (not in this repo).
- The `.ncu-rep` reports (about 60 MB) are kept locally and not committed; the `*.raw.csv` and `*.csv` exports are, and `summarise.py` reads the raw ones.
- Timeline (UTC, 2026-10-18): 21:35 pod reached; 21:37 P1 OK; 21:38:53 to 21:42:48 the four ncu passes (each exit 0, `.csv.err` empty); 21:46:21 ALL DONE of
  `run_ncu.sh`; extras 21:46:37 to 21:51:00; extras2 21:52:38 to 21:59:08 (a first launch of extras2 at 21:51:12 was stopped and restarted with the corrected
  `logits_gap.py`); extras3 22:00:00 to 22:01:56. A kill by pattern inside an ssh command killed that ssh's own shell once (exit 255); no data lost.

## Kernel level (measured, ncu, `summary_*.txt`, `summarise.py`; lm_head = 128256x4096 rows, 1,051 MB in BF16)
Clocks locked by ncu (default) unless said.
| kernel | duration | DRAM throughput | note |
|---|---|---|---|
| fused_matvec4_idx8_v4, lm_head (7 identical launches) | 978.8 to 980.5 us | 15.0 to 15.1% (724 GB/s), 707 MB read | issue slots 55.4%, SM 54.9%, warps 73.3%, 38 registers, 53.6 KB smem, 3 blocks/SM (registers and smem), bank conflicts 46.1% |
| same, `--clock-control none` | 750 to 753 us | 19.6 to 19.7% | |
| cuBLAS BF16 `nvjet_sm90_tst_256x8_64x6_2x1_v_bz_TNT`, lm_head | 238.5 to 244.4 us | 89.6 to 91.8% (4.3 to 4.4 TB/s) | issue slots 8%, 168 registers, 220 KB smem, 14.7% warps |
| same, `--clock-control none` | 237.4 to 242.0 us | 90.5 to 92.3% | |
| fused, layer matrices (grids 1792/1792/2048: gate, up, down) | 119 to 123 us | 14 to 14.3%, 79 MB read | |
| cuBLAS BF16 gate/up/down shapes (117 MB) | 31.9 to 33.9 us (+3.5 us split-K reduce on some) | 74 to 78.5% | |
| fused, small matrices (q/o, k/v) | 17 to 57 us | 5.5 to 10.5% | |
Fused over cuBLAS duration on lm_head (same clock mode): 4.0x to 4.1x locked, 3.1x to 3.2x unlocked. On the layer matrices about 3.5x (gate/up/down).
Stalls of the fused kernel: long scoreboard 31 to 32% of the stall ratio (excluding "selected"), short scoreboard 20%, barrier 12 to 14%, wait 10%.
Plain idx8 decode kernel (`decode_idx8_v4s3`, `ncu_decode_v4.*`): 1,361 us per launch, DRAM 31.4% (1.51 TB/s read plus the BF16 write), issue slots 72%, long scoreboard 48%.
Phase probe (`phases_llama8b_NVIDIA_H200.json`, Llama-8B, all 33 units): runtime kernel 13.78 ms, probe all phases 14.42, tables only 2.21, no decode 8.96,
no multiply 7.81 ms; median block 47,764 cycles with decode 54%, multiply+reduce 21%, tables 10%, index 4%, write 2.5% (the L40S file has 25,537 median block cycles).

## Tokens per second (measured; `e2e_*.json`, 512 prompt tokens, 128 new, 3 repeats, one unit)
Speed ratio = time(bf16+graph) / time(config).
Qwen3-8B (`e2e_Qwen3-8B_NVIDIA_H200.json`, `..._fused23.json`): bf16 eager 27.97 ms/token (35.8 tok/s); bf16+graph 9.43 (106.0); idx8 plain 35.78 (28.0);
idx8+v4+fused 34.53 (29.0); idx8+v4+fused+graph 17.73 (56.4, 0.53x); fused2+graph 18.61 (53.7, 0.51x); fused3+graph 17.56 (57.0, 0.54x).
Qwen3-8B with a 4096-token prompt: bf16+graph 12.17 (82.2); idx8+v4+fused+graph 20.54 (48.7, 0.59x).
Llama-8B (`e2e_Llama8B_NVIDIA_H200.json`): bf16+graph 7.85 ms/token (127.4); idx8+v4+fused+graph 16.21 (61.7, 0.48x).
On this H200 idx8 is slower than BF16 with graph in every configuration measured. The `bench_fused.py` totals printed in the first H200 session
(fused 6.7 to 6.9 ms against cuBLAS 10.5 to 10.8 ms for 8 units, ratio 0.62 to 0.65) point the other way; the kernel durations above and the graph runs
agree with each other. The cuBLAS time in `bench_fused.py` is taken in a loop of separate calls and the eager BF16 step is 28 ms here, so launch
overhead is the suspected cause of the discrepancy (hypothesis, not tested).

## Decode throughput (measured; `bench_qwen3-8b_NVIDIA_H200_v*.json`, Qwen3-8B, 38 units, 8.19 G weights, every output bit-identical to the source)
Output GB/s: official DF11 kernel 519.7; idx8 v3 (256 threads, 4 tiles) 811.8 (1.56x); v3 (512, 2) 858.1 (1.65x); v4 3 symbols (256, 1) 1062.2 (2.04x).

## Logit comparison (measured; `logits_gap_8prompts_v2.json`, `logits_gap_cublas_ws.json`; first run `logits_gap.json`)
Qwen3-8B, eager decode with a static cache, one token per step, 8 prompts of 512 tokens (offsets 0, 150k, ... 1.05M characters into the wikitext file), 128 steps each,
the fused model fed the BF16 model's own tokens (teacher forcing), and the BF16 model run a second time on the same tokens as control.
- Argmax mismatches, fused against BF16: 16 of 1,024 steps. BF16 against its own rerun: 4 of 1,024. Every one of the 16 fused mismatches has a BF16 margin of 0 or exactly one BF16 step
  (0.125 at logits near 20); none is larger. With `CUBLAS_WORKSPACE_CONFIG=:4096:8` (4 prompts, 512 steps): fused 7, BF16 against itself 7.
- BF16 is not bit-repeatable: the two BF16 runs on the same tokens differ in the logits on every prompt (max abs difference 0.44 to 15.0; the 15.0 on offset 1,050,000
  is the same number as the fused model's difference, so it is a step where the first BF16 run is the outlier; not investigated), also with the cuBLAS workspace setting.
- Prompt 0 (the `e2e.py` prompt): the first BF16 top-2 margin of the whole sequence is at step 81 (0.125, the smallest of the 128; the next is 0.25); fused and BF16-rerun both mismatch there.
- Exact ties in the BF16 logits are common: most prompts have 1 to 6 steps with a top-2 margin of 0 and several with one BF16 step.

## Check of the predictions (2026-10-18; misses kept)
- ../ncu_h200 P3 (cuBLAS BF16 matvec 70 to 95% of peak DRAM): HELD, 89.6 to 91.8% locked and 90.5 to 92.3% unlocked on lm_head; 74 to 78.5% on gate/up/down.
- ../ncu_h200 P7 (fused/cuBLAS duration >= 1.0 under the same clock lock): HELD, 4.0 to 4.1x locked, 3.1 to 3.2x unlocked, lm_head.
  (Run 1 reported the opposite direction from `bench_fused.py` totals and labelled it weaker evidence; that direction is not supported by the kernel durations.)
- ../ncu_h200 P2, P4, P5, P6, P8 were checked in run 1 and the same kernel gave the same figures here (15.0% DRAM, long scoreboard first, 3 blocks/SM, 46.1% bank conflicts); not new evidence.
- logits_gap L1 (BF16 repeatable): MISSED. Not bit-repeatable on any prompt.
- L2 (0 to 3 mismatches on a GPU where e2e showed a divergence): held on 7 of 8 prompts, MISSED on one (4 mismatches);
  prompt 0 had 1. *Corrected 2026-10-28: first written "HELD", with the prediction narrowed to the e2e prompt, which
  `../logits_gap/PREDICTIONS.md` L2 does not say.*
- L3 (every mismatch within 2 BF16 steps): HELD, 16 of 16 at margin 0 or one step.
- L4 (first mismatch at step 81 or within 1, on a GPU where e2e showed 81): held in 2 of 3 runs, MISSED in one
  (*corrected 2026-10-28, first written "HELD"*): held on prompt 0 in the corrected run (step 81) and in the earlier 8-prompt run; the very first single-prompt run gave 0 mismatches
  (and no free-running divergence), so the step-81 flip is not reproducible run to run, as expected from L1.
- L5 (max abs logit difference over the vocabulary at most 4 BF16 steps at every step): MISSED. Per prompt the maximum was 0.45 to 15.0 for fused and 0.44 to 15.0 for BF16 against itself.

## What this does and does not show
- The fused path's argmax differs from BF16 only where the BF16 top two logits are equal or one BF16 step apart, and BF16 differs from itself in the same way at about a quarter of the rate (4 against 16 per 1,024 steps; equal, 7 against 7, with the workspace setting). That supports "near ties flipped by a different summation order"; it does not show the two orders are equally noisy.
- It does not explain the 0.44 to 15 logit differences of BF16 against itself, which are far above a rounding tie; the cause is not identified.
- One GPU model, one model (Qwen3-8B), 8 prompts, 128 steps each. The tokens-per-second figures are one unit and one run of three repeats.

## To do
- Find why two identical BF16 runs differ by up to 15 in a logit (which step, which op); possibly a nondeterministic kernel in the HF path.
- Profile the fused kernel against the Hopper design cuBLAS uses (few warps, 168 registers, 220 KB smem, near-peak DRAM): the fused kernel has 73% warps and 15% DRAM.
