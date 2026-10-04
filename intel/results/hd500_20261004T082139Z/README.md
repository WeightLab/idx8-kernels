# Session 2026-10-04T08:21Z, Intel HD Graphics 500: the 1-bit-code unit; the mutant runner's timeout

Run by `run_gpu_session.sh` at commit 9225c29 with `VARIANTS="" SKIP_BENCH=1`: tests and
the 33 mutants. The home directory in the logs is written as `~`. 32 of 33 caught: the
1-bit-code mutant by test_dominant_one_bit_code, the hang reported by the 600 s timeout;
"df11: scan barrier between read and add removed" (a race) was not caught here, though
it was in session 7 (see ../hd500_20261004T084835Z/).
