# Predictions: third MI300X session (half-stage v4; DF11 table bits)

Written 2026-11-26, before the run, committed on their own (NORMS 3.1). Script `pod/run_mi300x3.sh`. Not to be edited after
the run; the check goes below, dated.

Before: session 2 (`../mi300x2/SESSION.md`): `g` at 768 threads 16.19 ms on Qwen3-8B (v4 at 512: 19.71), about one thread
block per CU (rocprofv3 10.9 waves). The new `h`/`gh` kernels (`kernels.py` idx8_body_half): the stage is 32 + MS bytes per
thread (v4: 64 + MS - 1) and each block is written out in two halves. From the code, `gh` at 768 threads needs about
1.3 KB + 768 x 35 B = 28 KB, so two blocks fit in 64 KiB; the cost is a second write-out pass and two more syncs per tile,
and write-outs of 64-byte runs instead of whole tiles.

- M1. All eight h/gh configurations decode Qwen3-0.6B bit for bit.
- M2. `gh` at 768 threads reads at least 15 waves per CU in rocprofv3's MeanOccupancyPerCU (`g` 768: about 11).
- M3. The fastest h/gh configuration on Qwen3-8B is at least 10% faster than `g` at 768 in the same session. Low
  confidence: the half write-out may cost what the occupancy gives.
- M4. `h` (table in shared memory) is slower than `gh` at the same thread count.
- M5. End to end, the best h/gh decode gives BF16's tokens and at most 0.95x `g` 768's time per token.
- M6. DF11 v2: every table size from 8 to 12 bits bit for bit on Qwen3-0.6B; on Qwen3-8B the fastest is 10 or 11 bits
  (session 1: 11 bits 20.97 ms, 12 bits 30.54).
- Cost: this part under 45 min of droplet.

## Check, 2026-11-26 (after the run; data in `SESSION.md`)

| | held? | measured |
|---|---|---|
| M1 | yes | 8 of 8 bit for bit |
| M2 | yes | `gh` 768 median 21.98 waves per CU (`g` 768: 10.93) |
| M3 | no | fastest new configuration `h` 1024 15.91 ms against `g` 768 15.99 / 16.14: 0.5-1.4% faster, not 10% |
| M4 | 2 of 3 | `h` slower than `gh` at 512 (20.51 / 16.83) and 768 (17.21 / 16.67), faster at 1024 (15.91 / 17.50) |
| M5 | no | `gh` 768 27.77 ms/token against `g` 768 27.17 (1.022x); tokens equal (`h` 1024 not run end to end) |
| M6 | in part | 8 bits not run (outside the code's 9-16; the script's error); 9-12 bit for bit; fastest on 8B 10 bits (17.65 ms) |
| Cost | yes | 38 min (10:13-10:51 UTC), with the AM7 run of gguf-compression |

The occupancy prediction held and the speed predictions built on it missed: twice the waves per CU, no faster decode.
