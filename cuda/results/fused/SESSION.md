# GPU session 2026-09-27: the fused decode + matvec in the runtime (A40)

| | |
|---|---|
| pod | 1x NVIDIA A40 (46,068 MiB), Secure Cloud, EU-SE-1, 50 GB RAM, 80 GB container disk |
| image | `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` (torch 2.9.1+cu128), driver 570.195.03 |
| libraries | cupy 14.2.0, transformers 5.17.0, df11pack 0.1.0 release binary; `pip_freeze.txt` |
| up | 08:41-08:52 UTC (about 11 min) |
| cost | about $0.19 for the day: $1.43 before, $1.24 after, including a first A40 pod (08:26-08:40) that never left "awaiting_container" and was deleted unused |
| memory check | 30 GiB allocated in Python without error (printed on the terminal, not saved) |
| clocks | `gpu_monitor.csv`, one sample every 2 s: of the 69 samples with utilisation above 50%, 53 at 1740 MHz, the rest 1605-1725 MHz; up to 71 C |
| why an A40 | no RTX 4090 in stock; not run on the A100 yet |

## What ran (UTC), all logged in `run.log`

1. 08:42-08:49 `pod/run_fused.sh` (commit 6a1cccf): tiny model (`fused_tiny_k*.json`,
   `e2e_tiny.json`), Qwen3-8B (`fused_qwen3-8b_A40_k2.json`, `..._k1.json`,
   `e2e_Qwen3-8B_NVIDIA_A40.json`), then Nsight Compute, which was denied:
   `ERR_NVGPUCTRPERM` (`ncu.log`).
2. 08:50-08:52 fused variant 3 (commit d6c9846): `fused_tiny_k3.json`,
   `fused_qwen3-8b_A40_k3.json`. Correct, and 1.67x slower than variant 2.

## Notes

- `e2e_tiny.json` uses a random 2-layer model (`tiny_model.py`); its tokens are
  meaningless, it only checks that every configuration runs and agrees. There the
  BF16 graph run departs from eager `generate` at token 23, and the eager fused run
  departs at the same token (the fused graph run matches the BF16 graph run).
- The last `bench_fused.py --units 2` output in `ncu.log` ran under Nsight Compute's
  launcher; its times are not used.
