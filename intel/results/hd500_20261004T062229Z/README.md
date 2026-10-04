# Session 2026-10-04T06:22Z, Intel HD Graphics 500: v4 with tables out of local memory; write-out cost

Run by `run_gpu_session.sh` at commit 8acc3f1 with
`KINFO_CONFIGS=v4s3g:96,v4s4g:128,v4s3c:128,v4s3g_nw:128,v3g_nw:64`, `VARIANTS="v4s4g v4s3c"`,
`CONFIGS=v4s3g:64:8,v4s3g:96:8,v4s3g:128:8,v4s3g:192:8,v4s3g:256:8,v4s4g:64:8,v4s4g:128:8,v4s4g:256:8,v4s3c:64:8,v4s3c:128:8,v3g:64:8,v3g_nw:64:8,v4s3g_nw:64:8,v4s3g_nw:128:8`.
The home directory in the logs is written as `~`. Load average 0.08 before, 9.61 after.

`mutants_intel.txt`: 21 of 22 caught. The survivor (the decode-only sum dropping the top
bit of multi-lookup symbols) is equivalent on real model data, whose short codes are
exponents below 128; looking for data that kills it found a bug in fast_lut (fixed in
1abf961, see RESULTS.md section 5). This session ran the old fast_lut, which gives the
same tables as the fixed one on every Qwen3-0.6B unit (0 entries differ), so its checks
and timings stand.
