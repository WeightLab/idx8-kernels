# Session 2026-10-19T07:47Z, Intel HD Graphics 500: the PAIR variants

Written 2026-10-28 from `session.log` (review M7; the session had no README). Run by `run_gpu_session.sh` at commit
d7fe772 (`env.txt`) with `VARIANTS="v4s3p v4s3gp"`, `SKIP_MUTANTS` unset, and
`CONFIGS=v4s3g:96,v4s3gp:96,v4s3g:64,v4s3gp:64,v4s3g:192,v4s3gp:192,v4s3g:224,v4s3gp:224,v4s3g_nw:96,v4s3gp_nw:96`.
Every step exited 0. Load average 0.23 before, 4.84 after (`conditions_*.txt`). The BF16 copy ran at 96 work-items
(the first configuration). GPU clock not recorded. Results: `../../RESULTS.md` section 11.

The CPU (pocl) runs of the same day, `../tests_pocl_cpu_20261019.txt` and `../mutants_pair_pocl_cpu_20261019.txt`, have
no header: they ran at commit b057d8b (`PREDICTIONS.md`, "Session with PAIR"); date, command and pocl version not
recorded.
