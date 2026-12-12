# Results index

Added 2026-10-28 (review `REVIEW_2026-10-28.md`, B1). The results themselves live in `README.md` (one
section per result) and in each session's folder under `results/`; this file lists them so none is
missed, and repeats no number (NORMS 4.3).

| result | date (as the README gives it) | GPU | models | where | data |
|---|---|---|---|---|---|
| 1: idx8 vs DF11 decode, bit for bit | 2026-09-25 | A40 | Qwen3-8B | README Result 1 | `results/qwen3-8b_NVIDIA_A40_v2.json` |
| 2: Qwen3-14B | (not dated) | H100 PCIe | Qwen3-14B | README Result 2 | `results/RESULTS_qwen3-14b.md` |
| 3: end to end, and the limit | (not dated) | A40 | Qwen3-8B | README Result 3 | `results/` (named there) |
| 4: mixture of experts | (not dated) | A100 SXM | Qwen3-30B-A3B | README Result 4 | `results/PREDICTIONS_qwen3-30b-a3b.md`, files named there |
| 5: kernel work | (not dated) | A100 SXM | named there | README Result 5 | `results/` (named there) |
| 6: kernel v3 | (not dated) | A100 SXM | named there | README Result 6 | `results/kernel_v3/` |
| 7: v4, CUDA graphs, fused prototype | 2026-09-26 | A100 SXM | Qwen3-8B | README Result 7 | `results/v4/` |
| 8: fused kernel in the runtime | 2026-09-27 | A40 | Qwen3-8B | README Result 8 | `results/fused/` |
| 9: fused runtime, dense and MoE | 2026-09-28 | A100 SXM | Qwen3-8B, Qwen3-30B-A3B | README Result 9 | `results/next/` |
| 10: three families, fused phases | 2026-09-28 | L40S | Llama-8B, Mistral-Nemo, Phi-4 | README Result 10 | `results/families/` |
| 11: any width, variant 4 | 2026-09-28 | A40 | Mistral-Nemo, Llama-8B | README Result 11 | `results/night/` |
| 12: Phi-4, variant 4 default | 2026-09-29 | RTX A6000 | Phi-4-reasoning-plus, Llama-8B | README Result 12 | `results/phi4/` |
| m3: top 3 mantissa bits coded | 2026-09-27 | A40 | Qwen3-0.6B, Qwen3-8B | README "m3" | `results/m3/` |
| fused DF11 kernel (set aside) | 2026-09-28 | RTX A5000 | Qwen3-8B | `results/df11_fused/README.md` | `results/df11_fused/` |
| 13: Nsight Compute | 2026-10-18 | H200 | Llama-8B, Qwen3-8B | README Result 13 | `results/ncu_h200/`, `results/ncu_h200_run2/` |
| 14: tokens per second | 2026-10-18 | H200, RTX 6000 Ada | Qwen3-8B, Llama-8B | README Result 14 | `results/ncu_h200_run2/`, `results/ncu_rtx6000ada/` |
| 15: fused variant 5 (slower) | 2026-10-19 | H200 | Llama-8B, Qwen3-8B | README Result 15 | `results/hopper_v5/` |
| 16: logit gap | 2026-10-18 | H200 | Qwen3-8B | README Result 16 | `results/logits_gap/`, `results/ncu_h200_run2/` |
| 17: AMD part A | 2026-10-17 | Radeon Vega iGPU (gfx90c) | Qwen3-0.6B | README Result 17, `AMD.md` | `results/ryzen5500u_gfx90c/` |
| 18: GTX 1050 Ti | 2026-10-26 | GTX 1050 Ti | Qwen3-0.6B | README Result 18 | `results/gtx1050ti/` |
| 19: AMD MI300X | 2026-11-25 | MI300X (VF) | Qwen3-0.6B, 1.7B, 8B | README Result 19, `AMD.md` | `results/mi300x/` |
| 20: 64 KiB of LDS (`g`, `d`, `gd`) | 2026-11-26 | MI300X (VF) | Qwen3-0.6B, 8B | README Result 20 | `results/mi300x2/` |
| 21: half stage (`h`, `gh`); DF11 table bits | 2026-11-26 | MI300X (VF) | Qwen3-0.6B, 8B | README Result 21 | `results/mi300x3/`, [df11-kernels `cuda/results/mi300x3/`](https://github.com/WeightLab/df11-kernels/tree/main/cuda/results/mi300x3) |

Planned, not run: ~~`results/mi300x/`~~ (ran 2026-11-25, Result 19), `results/hopper_c0c1/` (predictions and CPU tests only),
`results/ncu_l40s/`, `results/ncu_a6000/` (replaced by other sessions). Terminal output that was not
saved as files: `results/SESSION_OUTPUTS.md` (weaker evidence, NORMS 1.2).
