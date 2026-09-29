# GPU session for pod/run_phi4.sh, 2026-09-29

RunPod Secure Cloud NVIDIA RTX A6000 48 GB (46,068 MiB; no A40 was available in Secure or
Community Cloud), driver 580.159.03, Intel Xeon Gold 6342, image
runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404, torch 2.9.1+cu128, transformers 5.17.0
(`pip_freeze_RTX_A6000.txt`). Container memory limit 50 GB, 200 GB disk; 44 GB GPU and
40 GB host allocations checked before the run. Rented 07:00:40 UTC at $0.53/h, deleted
07:22:50 after every file was fetched (22 minutes; balance 8.42 before, 8.25 after,
$0.17). GPU clocks every 5 s: `gpu_monitor_RTX_A6000.csv`, `gpu_monitor_fix_RTX_A6000.csv`.

Predictions (`PREDICTIONS.md`) were committed before the run; they name an A40.

What happened, in order:

1. `pod/run_phi4.sh`, idx8-decode 89affc9 (`run_RTX_A6000.log`, `console_RTX_A6000.log`).
   Its install line lacked pyarrow, so the prompt file was not built at the start
   (ModuleNotFoundError in the console log); it was installed and the file built by hand
   (checksum ok) before the first end-to-end step. The Llama-8B part and the Phi-4 kernel
   part ran as planned. Both Phi-4 runtime configurations failed: "'Linear' object has no
   attribute 'weight'". The runtime decoded a unit in a hook on the unit's first linear,
   and Phi-4's layer units start with o_proj, which runs after qkv_proj (our mistake).
2. idx8-decode 50db579 moves the hook to the unit's own module; `pod/run_phi4_fix.sh`
   (`run_fix_RTX_A6000.log`) reran Phi-4 end to end, and Llama-8B end to end to check that
   the move changes nothing there (its fused tokens: 0 of 128 differ from step 1's).
