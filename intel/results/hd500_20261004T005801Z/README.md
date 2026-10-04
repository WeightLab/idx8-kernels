# Session 2026-10-04T00:58Z, Intel HD Graphics 500: tables out of local memory

Run by `run_gpu_session.sh` at commit 488eaf6 with
`KINFO_CONFIGS=v3:64,v3:128,v3:256,v4s3:128,v4s3:256,v3g:64,v3g:128,v3g:256,v3c:64,v3c:128,v3c:256,v4s3g:128,v4s3g:256`,
`VARIANTS="v3g v3c v4s3g"`,
`CONFIGS=v3:64:8,v3:128:8,v3:256:8,v3g:64:8,v3g:128:8,v3g:256:8,v3c:64:8,v3c:128:8,v3c:256:8,v4s3:128:8,v4s3g:128:8,v4s3g:256:8`.
The home directory in the logs is written as `~`. Load average 5.48 before, 9.31 after.

`mutants_intel.txt` here is incomplete: at this commit one mutant's pattern was stale (the
runner stopped after 11 of 20, all caught) and two mutants were missing; fixed in ae53393
and rerun in `../hd500_20261004T011259Z/` (20 of 20 caught).
