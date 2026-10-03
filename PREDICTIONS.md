# Predictions

Each section is committed before its run; outcomes are added below it, never edited in.

## First GPU run: correctness, mutants and speed on the HD Graphics 500

Written 2026-10-03, before any run on the GPU. Known: on the CPU (pocl) the tests pass and
all 9 mutants are caught (`results/mutants_pocl_cpu.txt`); a quick setup check on the GPU
(not recorded as a result) copied 16 M floats at 8.4 GB/s (2 reads + 1 write).

1. All 28 units decode bit for bit on the GPU with Intel's driver (NEO), and with Mesa's
   (rusticl).
2. On the GPU, 8 of the 9 mutants are caught. The one without the barrier before the
   prefix sum survives: the GPU runs the 32 work-items of a superblock in lockstep
   (one subgroup), so the race the barrier prevents does not happen on this device.
3. Copying BF16 runs at 7-9 GB/s of reads plus writes: 1.7-2.3 G weights per second.
4. Decoding runs at 0.3-1.5 G weights per second: 1.5-7 times the time of the copy. The
   decoder is limited by its serial per-symbol work (one work-item walks 64 symbols),
   not by memory.

### Outcome (added 2026-10-03, after the run; 1-4 unchanged)

Data: `results/hd500_20261003T191615Z/`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 1 | 28 units bit for bit with NEO and rusticl | 28 of 28 with each (440,401,920 weights); 8 sampled blocks per unit equal to the CPU reference | right |
| 2 | 8 of 9 mutants caught; the missing-barrier one survives (lockstep) | 9 of 9 caught, the barrier one by all four decoding tests | miss: the race shows on this GPU |
| 3 | copy at 7-9 GB/s, 1.7-2.3 G weights/s | 5.07 GB/s, 1.27 G weights/s | miss: below the range |
| 4 | decode 0.3-1.5 G weights/s, 1.5-7x the copy's time | 0.117 G weights/s, 10.8x | miss: slower than predicted |

## Second GPU run: kernels v3 and v4 on the HD Graphics 500

Written 2026-10-03, before any run of v3/v4 on the GPU. Known: session 1 (v1: 3.765 s for
the 28 units, 10.8x a BF16 copy; compute-bound); on the CPU (pocl) all four variants
decode the test unit bit for bit and all 18 mutants are caught
(`results/mutants_pocl_cpu.txt`). On the A100 (idx8-decode README Results 6-7) v3 was
1.2-1.3x faster than v2, and v4 with 3 symbols 1.2x faster than v3; 4 symbols lost.

5. v3, v4 with 3 symbols and v4 with 4 symbols decode all 28 units bit for bit with
   Intel's driver and with Mesa's.
6. All 18 mutants are caught on the GPU.
7. With Intel's driver, at its best work-group size of 64 / 128 / 256: v3 is 1.5-3x
   faster than v1 (1.3-2.5 s for the 28 units); v4 with 3 symbols a further 1.1-1.4x;
   v4 with 4 symbols slower than with 3. The best still takes 3-7x the time of the
   copy: compute-bound. The best work-group size is 128.
8. The copy takes 0.30-0.40 s again (session 1: 0.348 s).
