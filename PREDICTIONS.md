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

### Outcome, second GPU run (added 2026-10-03, after the run; 5-8 unchanged)

Data: `results/hd500_20261003T230551Z/`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 5 | v3, v4s3, v4s4 bit for bit with NEO and rusticl | 28 of 28 units for each of the 4 variants with each driver (8 checks) | right |
| 6 | 18 of 18 mutants caught on the GPU | 18 of 18 | right |
| 7 | best v3 1.5-3x faster than v1 (1.3-2.5 s); v4s3 a further 1.1-1.4x; v4s4 slower than v4s3; best 3-7x the copy; best work-group 128 | v3 at 256: 1.477 s, 2.59x faster than v1 (3.822 s); v4s3 at best 1.781 s, slower than v3; v4s4 3.198 s at 128 (slower than v4s3's 1.781); best 4.25x the copy; best size 256 for v3, 128 for v4s3 | half: v3's gain and the distance to the copy right; v4 does not beat v3 here, and the best size is 256 |
| 8 | copy 0.30-0.40 s | 0.347 s | right |
