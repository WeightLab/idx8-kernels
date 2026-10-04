# GPU session 2026-09-27: m3 on the GPU (A40)

| | |
|---|---|
| pod | 1x NVIDIA A40 (46,068 MiB), Secure Cloud; datacenter not recorded (created with no datacenter set), 503 GiB RAM (free -g) |
| image | `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` (torch 2.9.1+cu128), driver 580.159.04 |
| libraries | `pip_freeze_A40.txt` (cupy, transformers 5.17.0); df11pack 0.1.0 release binary |
| up | 10:04-10:14 UTC (about 10 min), shared with ../mantissa_compression's rebuilding_the_tail perplexity run |
| cost | $0.11 for both runs: the account balance fell from 1.1635 before creation to 1.0488 after deletion |
| memory check | 24 GiB allocated in Python without error (printed on the terminal, not saved) |
| clocks | `gpu_monitor_A40.csv`, one sample every 2 s: the samples with utilisation above 50% range 1380-1740 MHz, most at 1425-1455 MHz; lower than the 1740 MHz of the Result 8 A40 |

What ran: `pod/run_m3.sh` (commit 50956ea), 10:05-10:09 UTC, `run_A40.log` ->
`bench_qwen3-8b_A40.json`. The FusedMatvec2 and cuBLAS times per layer here (0.89
and 0.75 ms mean per layer) are close to Result 8's A40 (0.867 and 0.758 ms mean per layer), despite
the lower clock; all m3 comparisons are within this run.

`lookups_qwen3-0.6b_layer0_inline.txt` came from an uncommitted inline script; `lookups.py`
and `../lookups.txt` (2026-09-27, after the review) reproduce its numbers and replace it.
