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
