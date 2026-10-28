*Status 2026-10-28: this session never ran. No L40S with profiling was rented; the Nsight Compute
session ran on an H200 instead (`../ncu_h200/`). The template below was left unfilled; kept as the
record of the plan, not a result.*

# Session log: Nsight Compute on the fused kernel (to fill during the session)

Predictions: `PREDICTIONS.md` (commit 819e6bc, before this file and the scripts).
Scripts: `pod/run_ncu.sh`, `pod/ncu_check.sh`, `pod/watch_pod.sh`. None has run on a GPU yet
(2026-10-17); `ncu_check.sh` and `watch_pod.sh` were tested against stand-in `ncu`/`ssh`/`rsync`,
including cases that must fail.

Fill before starting the pod (the author decides the budget):

- provider / node / GPU model (must be an L40S with the "GPU Profiling (ncu)" filter on):
- price per hour for the whole node (all GPUs are rented, so the node's total):
- maximum spend and maximum minutes (the second goes to `watch_pod.sh`):
- watcher started at (UTC):

Fill after:

- start, end, duration, cost; pod destroyed at (UTC):
- results fetched to `results/ncu_l40s/` before the pod was destroyed (yes/no):
- driver, ncu version, commit shipped (`COMMIT`):
- check of each prediction P1-P7, one line each, misses kept:
