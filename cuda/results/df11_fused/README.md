# Fused decode + matvec on standard DFloat11 files (data)

A fused DF11 kernel (decode each window group into shared memory, multiply by x, never
write the weights) was tried on standard DF11 files on 2026-09-28. It is exact and
deterministic, but slower than hoped: on an RTX A5000 with Qwen3-8B the best variant
took 3.07x the cuBLAS BF16 matvec's time, and the DF11 format's two decode passes alone
took 1.85x (`fused/README.md`). This is the data behind the note in df11-new-decoders'
README; it sits here, with the idx8 kernels, because the idx8 index is what removes that
decode cost.

The code that produced it is in the df11-new-decoders repository (now `df11-kernels/cuda`, since
2026-10-04), commit 006c373 (b55bbe5 before that repository's regeneration on 2026-12-12; see
[df11-kernels `REWRITTEN_HASHES.md`](https://github.com/WeightLab/df11-kernels/blob/main/REWRITTEN_HASHES.md))
(`df11_kernels.py` `df11_fused_matvec*`, `bench_fused.py`, `time_fused_floor.py`,
`test_fused.py`, `reference.py` `fused_*`, `pod/run_fused.sh`). Moved here
2026-09-28 from its `results/`; the subdirectories keep their names, so the links
between them hold.

- `fused/`: session log and summary (`README.md`), predictions and their checks
  (`PREDICTIONS.md`), variant 1 on both models.
- `fused2/`, `fused3/`: variants 2 and 3, each with variant 1 again in the same session.
- `fused_floor/`: variant 1 with the multiply switched off (the decode passes only).
