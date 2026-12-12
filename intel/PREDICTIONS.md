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

## Third GPU run: tiles per work-group (v3, and v4 with 3 symbols)

Written 2026-10-03, before the run. Known (session 2): v3 took 2.679 s at 64 work-items
(480 work-groups per unit), 2.648 s at 128 (240), 1.477 s at 256 (120), all with 8 tiles
per work-group. Each work-group loads its tables (about 9.5 KB for v3) once, then decodes
its tiles. Every unit has 245,760 idx8 blocks. Kernels unchanged since session 2 (only the
host code computing the number of work-groups moved into `Decoder.work_groups`), so the
mutants are not rerun; the tests are.

Configurations: v3 at 256 work-items with 1, 2, 4, 8, 16, 32 tiles (960 down to 30
work-groups); v3 at 64 / 128 work-items with 32 / 16 tiles (120 work-groups, as 256 with
8) and with 64 / 32 tiles (60, as 256 with 16); v4 with 3 symbols at 128 / 256 work-items
with 16 / 8 tiles (120).

9. At 256 work-items, the time falls from 1 to 8 tiles and stays within 10% of the
   8-tile time (1.48 s) from 8 to 32 tiles.
10. At the same number of work-groups (120, and 60), the three work-group sizes run within
    20% of each other: the number of work-groups (table loads per weight), not the size,
    explains session 2's jump at 256.
11. v4 with 3 symbols at 120 work-groups stays slower than v3 at 120.
12. Every configuration decodes every unit bit for bit (bench.py refuses to time otherwise).

### Outcome, third GPU run (added 2026-10-03, after the run; 9-12 unchanged)

Data: `results/hd500_20261003T233319Z/`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 9 | at 256: time falls from 1 to 8 tiles; within 10% of the 8-tile time from 8 to 32 | 1.515 s (1 tile), 1.526 (2), 1.487 (4), 1.475 (8), 1.469 (16), 1.470 (32): flat within 3.9% over the whole range | half: flat beyond 8, as predicted, but barely any fall before it |
| 10 | at the same number of work-groups the three sizes run within 20% | at 120 groups: 2.587 s (64), 2.599 (128), 1.475 (256); at 60: 2.548, 2.586, 1.469 | miss: the work-group size, not the number of groups, makes the difference |
| 11 | v4 (3 symbols) at 120 groups slower than v3 at 120 | v4 1.739 s (128) and 1.847 (256); v3 2.599 (128) and 1.475 (256) | half: true at 256; at 128 v4 is faster than v3 |
| 12 | every configuration bit for bit | 12 of 12 (bench.py checks before timing) | right |

## Fourth GPU run: why the work-group size matters (tables out of local memory)

Written 2026-10-04, before the run. Known (session 3): v3 takes 1.47-1.53 s at 256
work-items whatever the number of tiles or work-groups, and 2.55-2.60 s at 64 or 128.
Hypothesis under test: how many work-groups the GPU runs at once is limited by local
memory, because each work-group holds its own copy of the tables (v3: 8 KB fast table +
1.3 KB of DF11 tables, on top of its staging buffer); and/or the compiler picks a
different SIMD width for each size. New variants keep the tables in global memory (v3g,
v4s3g) or constant memory (v3c); everything else is identical. kinfo.py asks the driver
what it compiled.

13. The driver reports one SIMD width per kernel, the same whatever work-group size it is
    launched with (it is chosen when the kernel is compiled): the SIMD half of the
    hypothesis is false. Local memory per work-group for v3: about 14 KB at 64 work-items,
    18 KB at 128, 27 KB at 256 (on the CPU driver: 27,136 bytes at 256).
14. With the tables out of local memory (v3g, v3c), 64 and 128 work-items run within 15% of
    v3 at 256 (1.47 s), and so does 256: the local-memory limit on concurrent
    work-groups was what made 64 and 128 slow.
15. v3g and v3c run within 20% of each other.
16. v3g, v3c and v4s3g decode all 28 units bit for bit with both drivers; all 20 mutants
    are caught on the GPU.

### Outcome, fourth GPU run (added 2026-10-04, after the runs; 13-16 unchanged)

Data: `results/hd500_20261004T005801Z/` and, for the mutants, `results/hd500_20261004T011259Z/`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 13 | one SIMD width per kernel whatever the size; v3 local memory about 14 / 18 / 27 KB | SIMD 32 for every kernel and size; v3 14,336 / 18,432 / 27,648 bytes | right |
| 14 | with tables in global or constant memory, 64 / 128 / 256 within 15% of v3 at 256 (1.47 s) | v3g 1.504 / 1.517 / 1.557 s, v3c 1.500 / 1.537 / 1.545 s, against v3 at 256 1.474 s (at most 5.6% slower) | right |
| 15 | v3g and v3c within 20% of each other | within 1.4% at each size | right |
| 16 | v3g, v3c, v4s3g bit for bit with both drivers; 20 of 20 mutants caught | 6 of 6 checks, 28 of 28 units each; 20 of 20 mutants (after fixing the runner: ae53393) | right |

Not predicted: v4 with 3 symbols and tables in global memory is the fastest kernel so far
(0.932 s at 128 work-items, 1.58x v3's best).

## Fifth GPU run: v4 with tables out of local memory, and the cost of the write-out

Written 2026-10-04, before the run. Known (session 4): v4s3g 0.932 s at 128 work-items,
0.994 s at 256; v3g 1.50-1.56 s at every size; v3g and v3c within 1.4%. On the A100
(idx8-decode Result 7) the write-out was 48% of v4's decode time and 40% of v3's. A smoke
test on the CPU (pocl, not recorded) gave v4s3g decode-only at about 58% of the full time.

New variants: v4s4g (4 symbols, tables in global memory), v4s3c (3 symbols, constant
memory), and v3g_nw / v4s3g_nw (decode only: each block's exponent sum instead of the
weights, checked against the source's sums).

17. v4s3g is fastest at 96 or 128 work-items, within 10% of 0.932 s; no size goes under
    0.85 s.
18. v4s4g is 10-40% slower than v4s3g at the same size: its 32 KB table fits the GPU's
    cache less well.
19. v4s3c runs within 10% of v4s3g.
20. The write-out (full decode minus decode-only) is 35-55% of v4s3g's time and 25-45% of
    v3g's.
21. v4s4g and v4s3c decode all 28 units bit for bit with both drivers; the decode-only
    variants match the source's exponent sums; all 22 mutants are caught on the GPU.

### Outcome, fifth GPU run (added 2026-10-04, after the run; 17-21 unchanged)

Data: `results/hd500_20261004T062229Z/`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 17 | v4s3g fastest at 96 or 128, within 10% of 0.932 s; no size under 0.85 s | 96: 0.630 s (fastest); 64 0.842, 128 0.956, 192 0.710, 256 1.006 | miss: 96 is 32% faster than the best before |
| 18 | v4s4g 10-40% slower than v4s3g at the same size | 64: 0.874 vs 0.842 (+4%); 128: 0.910 vs 0.956 (-5%); 256: 0.944 vs 1.006 (-6%) | miss: about the same |
| 19 | v4s3c within 10% of v4s3g | 64: +8.8%; 128: -1.4% | right |
| 20 | write-out 35-55% of v4s3g's time, 25-45% of v3g's | v4s3g 37.6% (64), 44.4% (128); v3g 32.0% | right |
| 21 | v4s4g, v4s3c bit for bit; decode-only sums match; 22 of 22 mutants caught | 4 of 4 checks; sums match (bench.py); 21 of 22 mutants | half: one mutant survived, which led to the fast_lut bug |

## Sixth GPU run: the fast_lut fix on the GPU, and the work-group sizes of v4s3g again

Written 2026-10-04, before the run. Code at the fix (1abf961) plus this section. Known:
session 5 timed v4s3g at 0.842 / 0.630 / 0.956 / 0.710 / 1.006 s at 64 / 96 / 128 / 192 /
256 work-items, once.

22. On the GPU the tests pass with both drivers' worth of variants, including the synthetic
    unit and the fast-table property test; all 23 mutants are caught, the one that survived
    session 5 included.
23. The sizes repeat: v4s3g at 96 within 10% of 0.630 s and the fastest of 64 / 96 / 128 /
    160 / 192 / 224 / 256; 192 second.
24. The checks with the fixed table: v3 and v4s3g decode all 28 units bit for bit (the fix
    changes no entry on this model).

### Outcome, sixth GPU run (added 2026-10-04, after the run; 22-24 unchanged)

Data: `results/hd500_20261004T064606Z/`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 22 | tests pass on the GPU (synthetic unit and fast-table test included); 23 of 23 mutants caught | 9 tests pass; 23 of 23 caught, both top-bit mutants by test_large_exponents | right |
| 23 | v4s3g at 96 within 10% of 0.630 s and fastest of 64-256; 192 second | 96: 0.657 s (+4.3%), fastest; then 224 (0.664), 192 (0.679), 160 (0.793), 64 (0.911), 128 (0.946), 256 (0.992) | half: 96 repeats as the fastest; 224 is second, 192 third |
| 24 | v3 and v4s3g bit for bit with the fixed table | 28 of 28 units, both drivers | right |

## Seventh GPU run: the DF11 decoder (standard DFloat11 files) on the HD Graphics 500

Written 2026-10-04, before any run of it on the GPU. New: `df11_cl.py`, a port of
df11-new-decoders' version 2 for the official DF11 format (`gaps` + `output_positions`,
512 windows per group, so 512 / T windows per work-item); variants df11p (DF11's tables
only), df11m11 / df11m12 (up to 3 codes per lookup, 11- or 12-bit tables, global memory).
Data: the same Qwen3-0.6B in DF11 format (`results/compress_qwen3-0.6b_df11.log`). Known:
on the CPU every variant decodes unit 0 and the synthetic unit bit for bit at 64/128/256;
the best idx8 kernel on this GPU takes 0.63-0.66 s for the 28 units (v4s3g, 96).

25. All three DF11 variants decode all 28 units bit for bit with Intel's driver and with
    Mesa's.
26. All 33 mutants (10 on the DF11 kernel) are caught on the GPU.
27. The DF11 decoder is slower than the best idx8 kernel: its best configuration takes
    1.0-2.0 s for the 28 units (it decodes every code twice, and a work-item walks
    512 / T windows in a row); df11m11 and df11m12 are 1.3-2x faster than df11p.
28. Among 64 / 128 / 256 work-items, 256 (2 windows per work-item) is the fastest for
    df11m11.

### Outcome, seventh GPU run (added 2026-10-04, after the run; 25-28 unchanged)

Data: `results/hd500_20261004T071236Z/`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 25 | df11p, df11m11, df11m12 bit for bit with both drivers | 6 of 6 checks, 28 of 28 units each | right |
| 26 | 33 of 33 mutants caught on the GPU | 32 of 33 (one hang stopped by hand counted as caught); the survivor needs a 1-bit code | half |
| 27 | best DF11 configuration 1.0-2.0 s; df11m11 / df11m12 1.3-2x faster than df11p | df11m11 at 256: 1.299 s; at 128 df11m11 1.933 s against df11p 3.245 s (1.68x) | right |
| 28 | 256 work-items fastest for df11m11 | 1.299 s at 256, 1.933 at 128, 3.448 at 64 | right |

## Eighth GPU run: the 1-bit-code unit and the mutant runner's timeout, on the GPU

Written 2026-10-04, before the run (code at 383ec6f and later write-ups; kernels unchanged
since 5ccd7ce).

29. The tests of both decoders pass on the GPU, testdata/dominant (a 1-bit code) included.
30. All 33 mutants are caught: "window-end cut one bit late" by the 1-bit-code test, and
    "lengths table off by one" reported as a hang by the runner's timeout (600 s), without
    being stopped by hand.

### Outcome, eighth GPU run (added 2026-10-04, after the run; 29-30 unchanged)

Data: `results/hd500_20261004T082139Z/`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 29 | tests of both decoders pass on the GPU, the 1-bit-code unit included | 10 idx8 tests pass; the DF11 tests pass in the mutant runner's unmodified check | right |
| 30 | 33 of 33 caught; the 1-bit-code mutant by its test; the hang reported by the timeout | 32 of 33: the 1-bit-code mutant caught by test_dominant_one_bit_code; the hang reported as "did not finish in 600 s"; but "df11: scan barrier between read and add removed", caught in session 7, was not caught this time | half: a race shows on some runs only |

## Ninth GPU run: the missing-barrier mutant against a repeated-decode test

Written 2026-10-04, before the run. New test (test_df11_cl.test_repeated_decodes): the
real unit decoded 8 times at each of 64 / 128 / 256 work-items.

31. With the new test, the missing-barrier mutant is caught in each of 3 runs.

### Outcome, ninth GPU run (added 2026-10-04, after the run; 31 unchanged)

Data: `results/hd500_20261004T084835Z/`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 31 | the missing-barrier mutant caught in each of 3 runs | caught in 3 of 3; in runs 2 and 3 only by test_repeated_decodes | right |

## Note, 2026-10-04: the DF11 kernel moved

The DF11 kernel (predictions 25-31 above, unchanged) moved to df11-kernels/intel on
2026-10-04; its predictions from then on are there.

## Session with PAIR (one refill check per two lookups), 2026-10-19

Written 2026-10-19 before any GPU run of the PAIR variants (commit b057d8b; on pocl CPU the 10 tests pass and both pair
mutants are caught, `results/tests_pocl_cpu_20261019.txt`, `results/mutants_pair_pocl_cpu_20261019.txt`). Background:
on an H200 the refill block of the CUDA v4 loop ran in 93% of loop iterations because a warp runs it when any lane needs
it (idx8-kernels/cuda `results/hopper_v5/ANALYSIS.md`); the HD 500 runs work-items in SIMD subgroups the same way.

1. v4s3p and v4s3gp decode all 28 units bit for bit with Intel's driver and with rusticl; the 10 tests pass on the GPU
   and all 25 mutants are caught (the two new ones by the v4s3p/v4s3gp tests).
2. Speed, Intel's driver, 96 work-items, same session: v4s3gp / v4s3g time ratio between 0.85 and 0.97 (faster by 3-15%).
   Refuted if at least 1.00. At 64, 192 and 224 work-items the ratio is below 1.00 too.
3. Decode only (`_nw`): v4s3gp_nw / v4s3g_nw at 96 work-items between 0.80 and 0.95 (the write-out is unchanged, so the
   relative gain on the decode alone is larger).

Numbering note (2026-10-28): the predictions of this session restart at 1; below, "PAIR 1-3" names them.

Outcomes (added 2026-10-28 from `RESULTS.md` section 11, data `results/hd500_20261019T074742Z/`): PAIR 1 right (bit for
bit with both drivers, 10 tests pass, 25 of 25 mutants caught); PAIR 2 right (0.930 at 96; 0.926, 0.942, 0.953 at 64,
192, 224); PAIR 3 right (0.889).

## Note, 2026-10-28: paths

"idx8-decode README Results 6-7" and "idx8-decode Result 7" above now mean `../cuda/README.md` (idx8-decode became
idx8-kernels/cuda on 2026-10-04). The DF11 kernel's move noted on 2026-10-04 was committed on 2026-10-06 (c5dfda8).
In the check of prediction 17, "96 is 32% faster" is the time reduction (0.630 s against 0.932 s); as a speed ratio
it is 1.48 times. The predictions above are unchanged (NORMS 3.2).

*2026-12-12: those Results are now in `../cuda/RESULTS.md`, under the same numbers.*
