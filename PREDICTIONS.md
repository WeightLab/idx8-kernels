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
