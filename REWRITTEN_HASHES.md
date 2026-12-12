# Rewritten commit hashes (2026-10-07)

**Repository regenerated on 2026-12-12.** GitHub kept serving the commits removed by the rewrite below
by their old hashes, which would have exposed the machine name once the repository went public. The
repository was therefore recreated: the clean history was pushed to a new WeightLab/idx8-kernels and the
old repository removed. Nothing in the history changed on 2026-12-12: the same 185 commits, hashes,
authors, dates and files (the same commit hashes, which cover every file, parent, author, date and message: `history/verify_2026-12-12.md`).
The old hashes listed below no longer exist anywhere public.

On 2026-10-07 the history was rewritten to remove the name of the Intel test machine
(NORMS 7.3): its host name, in the `env.txt` and JSON files of `intel/results/hd500_*/`, is
now `intel-host`; the early session script `run_<name>.sh` is `run_gpu_session.sh` in every
commit, and its output folder `results/<name>_<date>/` is `results/hd500_<date>/`. Two commit
messages changed with them (the script's name; one cited hash). Nothing else changed.
The 24 commits below got new hashes. The docs and raw logs still cite the old ones
(predictions and logs are not edited after the fact, NORMS 1.3, 3.2): look them up here.

| old | new | subject |
|---|---|---|
| d1e3752 | 72bad88 | run_gpu_session.sh: the first GPU session (tests, mutants, check on NEO and rusticl, timing), before the run |
| d56498c | 067d1a9 | First GPU result: bit for bit on the HD Graphics 500 (NEO and rusticl), 117 M weights/s, 10.8x a BF16 copy |
| 225d79d | 5dc2305 | Session README: name the script by its role, not its old file name |
| 381ff4d | c106e75 | Kernels v3 and v4 (3 and 4 symbols) in OpenCL; 18 mutants caught on CPU OpenCL; predictions for the second GPU run |
| e5a05f7 | bf47c72 | Second GPU run: v3 at 256 work-items 2.6x v1 (298 M weights/s), all variants bit-exact on NEO and rusticl |
| f311729 | f1ab849 | Tiles per work-group in bench configs (variant:size:tiles); Decoder.work_groups; predictions for the third GPU run |
| 8a4c9ee | 6be0d88 | Third GPU run: tiles per work-group do not matter; the work-group size does (256: 1.75x faster than 64/128) |
| 488eaf6 | 5b1727b | Tables in global or constant memory (v3g, v3c, v4s3g); kinfo.py; predictions for the fourth GPU run |
| ae53393 | b97405f | mutants.py: fix a stale pattern and add the two mutants that were never inserted; check all patterns first |
| 9c6acb6 | 9fb4a6c | Fourth GPU run: local memory was the limit; v4 (3 symbols) with tables in global memory reaches 473 M weights/s |
| 8acc3f1 | 2040093 | v4s4g, v4s3c and decode-only variants (v3g_nw, v4s3g_nw); 22 mutants; predictions for the fifth GPU run |
| 1abf961 | f0a16e9 | Fix fast_lut (a bug inherited from idx8-decode): zero padding reached DF11's leftover LUT bytes |
| 452a0f1 | b75695b | Fifth GPU run written up (v4s3g at 96 work-items: 699 M weights/s, 1.8x a BF16 copy; write-out 32-44%); the fast_lut bug; predictions for the sixth run |
| 8ee5e0f | 042e4c1 | Sixth GPU run: the fast_lut fix confirmed on the GPU (23/23 mutants); v4s3g at 96 work-items repeats (0.657 s) |
| 5ccd7ce | 58ebf97 | DF11 decoder for Intel (standard DFloat11 files): df11_cl.py, tests, 10 mutants, check/bench scripts; predictions for its first GPU run |
| 383ec6f | 6bea762 | A 1-bit-code synthetic unit (testdata/dominant) for both decoders; mutant runner gets a timeout |
| 47256e9 | d658e8d | Seventh GPU run: the DF11 decoder is bit for bit on the HD Graphics 500; best 339 M weights/s (3.7x a BF16 copy) |
| 9225c29 | 0b93e77 | Predictions for the eighth GPU run (1-bit-code unit, mutant runner timeout), before the run |
| cefabf9 | 2c5a222 | Eighth GPU run: 32/33 mutants (a missing barrier is a race, caught on some runs only); repeated-decode test; predictions for a ninth run |
| f1dc5bc | 8ff221e | Ninth GPU run: the missing-barrier mutant caught in 3 of 3 runs by the repeated-decode test |
| f6b1aed | 81e4a81 | Move everything into intel/, ahead of merging into idx8-kernels |
| 361ec44 | 53824f2 | Merge idx8-intel (OpenCL decoders for Intel GPUs) as intel/, with its history |
| c372b31 | 70a4986 | Root README: one folder per backend; links and paths after the move |
| b6f8351 | c5dfda8 | intel/: move the DF11 kernel to df11-kernels/intel; skip one mutant on CPU |
