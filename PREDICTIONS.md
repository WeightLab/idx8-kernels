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
