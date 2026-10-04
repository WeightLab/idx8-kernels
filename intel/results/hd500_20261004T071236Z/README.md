# Session 2026-10-04T07:12Z, Intel HD Graphics 500: the DF11 decoder

Run by `run_gpu_session.sh` at commit 5ccd7ce with `VARIANTS="" SKIP_BENCH=1`,
`DF11_VARIANTS="df11p df11m11 df11m12"`,
`DF11_CONFIGS=df11p:128,df11m11:64,df11m11:128,df11m11:256,df11m12:128,df11m12:256`.
The home directory in the logs is written as `~`. Load average 5.87 before, 7.34 after.

`mutants_intel.txt`: 32 of 33 caught. "df11: lengths table off by one" made the kernel loop
forever; after 44 minutes its test process was stopped by hand (kill -9, so the file says
"crashed (exit -9)"): it is a hang, counted as caught. The runner had no timeout then; it
has one since 383ec6f. "df11: window-end cut one bit late" survived: it only matters for a
1-bit code, which no test unit had; testdata/dominant (383ec6f) has one and catches it.
