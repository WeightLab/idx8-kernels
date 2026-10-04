# Session 2026-10-04T08:48Z, Intel HD Graphics 500: the missing-barrier mutant, three times

Run by `run_gpu_session.sh` at commit cefabf9 with `VARIANTS="" SKIP_BENCH=1
MUTANT_ONLY="scan barrier between read and add removed" MUTANT_REPEAT=3`: the tests, then
that one mutant in three runs (`mutants_intel.txt`, `..._repeat2.txt`, `..._repeat3.txt`).
Caught in all three; in two of them only by test_repeated_decodes (new in cefabf9). The
home directory in the logs is written as `~`.
