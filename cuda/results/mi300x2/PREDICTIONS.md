# Predictions: second MI300X session (decode tuning for 64 KiB of LDS)

Written 2026-11-26, before the run, committed on their own (NORMS 3.1). Script: `pod/run_mi300x2.sh`. Not to be
edited after the run; the check goes below, dated.

## What we know before the run

Session 1 (`../mi300x/SESSION.md`), measured: on Qwen3-8B, v4 (3 symbols) took 33.63 ms at 256 threads and 19.83 ms at
512; 768 threads did not fit (68,352 B of shared memory against 65,536). Fused kernel 2 took 1.95x torch's matvec.

From the code (`kernels.py`, Idx8Unit), not measured: v4's dynamic shared memory is `n_luts x 256` (DF11's tables, about
1.3 KB on Qwen3-0.6B) + 16,384 B (the 3-symbol table, 4,096 x 4 B) + `threads x 66` B (the exponent stage). That is
34,560 B at 256 threads and 51,456 B at 512 on Qwen3-0.6B. The MI300X has 64 KiB of LDS per compute unit (AMD.md),
so in both cases one thread block fits per CU: 4 or 8 wave64 per CU.

**Hypothesis H1:** the v4 decode on the MI300X is limited by how few waves fit per CU (shared memory), not by
the arithmetic of a wave. The new kernels (2026-11-26, `kernels.py` v4x) cut shared memory: `g` reads the 3-symbol
table from global memory (16 KiB less), `d` writes each thread's 64 weights directly without the stage (no per-thread
shared memory, but 8-byte stores 128 B apart across lanes), `gd` both.

**About the wave64 question:** the format's superblock is 32 blocks, so the prefix sum is over 32 lanes; on a wave64
it runs as two half-waves (5 shuffle steps per 64 weights decoded per thread). We do not change it: from the code, it
is a small part of a thread's work (5 shuffles against at least 22 table lookups for 64 weights at 3 symbols per
lookup). Hypothesis, not measured; a counter in part 4 (VALU instructions) bears on it only indirectly.

## Predictions

Part 1, attributes (`kattr_qwen3-8b.json`, the runtime's occupancy answer):
- Q1. v4 3 symbols, plain, at 256 and 512 threads: 1 block per CU.
- Q2. `g` at 256 threads: at least 2 blocks per CU; `gd` at 256 threads: at least 4.

Part 2, correctness:
- Q3. The ten new-kernel configurations decode Qwen3-0.6B bit for bit.

Part 3, speed (Qwen3-8B; times are whole-model sums, each run with its own BF16 copy):
- Q4 (H1). The fastest new configuration takes at most 0.77x the plain v4 at 512 threads of the same session (at
  least 1.3x faster).
- Q5. The fastest configuration overall is one without the stage (`d` or `gd`). Low confidence: the uncoalesced
  stores may cost more than the occupancy gains.
- Q6. Plain v4 at 640 threads (still one block per CU) is within 10% of 512 threads.
- Q7. Fused variant 3 (`--kernel 3`, 20 B of stage per thread, about 28 KB in all) is at least 5% faster than kernel 2
  (68 B per thread, about 52 KB). Reason: H1 applied to the fused kernel.
- Q8. Fused variant 5 with minb 2, 3, 4: all within 5% of each other (its prefetch knob does nothing on AMD).

Part 4, rocprofv3:
- Q9. The kernel trace reports an LDS size per work-group equal to our dynamic shared memory, rounded up to the
  allocation granularity.

Part 5, end to end (Qwen3-8B, 512-token prompt, 128 new tokens):
- Q10. idx8 v4 graph, plain, within 5% of session 1 (31.08 ms/token).
- Q11. If Q4 holds: the run with the fastest decode at most 0.85x the plain v4 graph per token, with BF16's tokens.

Clock (from `gpu_monitor.txt`):
- Q12. The GPU clock during the decode runs is at least 2,000 MHz (MI300X peak engine clock 2,100 MHz, specification).

Cost: under 1 h of droplet, under $2.6 at $2.59/h.

## Check, 2026-11-26 (after the run; data in `SESSION.md`)

| | held? | measured |
|---|---|---|
| Q1 | not testable as written | the occupancy query failed on HIP; rocprofv3: 7.4 waves per CU at 512 threads, consistent with one block |
| Q2 | not tested | no occupancy answer; `g` at 256 not profiled |
| Q3 | yes | 10 of 10 bit for bit (after the fc66726 fix) |
| Q4 | no | fastest `g` 768, 16.19 ms against 19.71: 0.82x, not 0.77x or under |
| Q5 | no | `d` and `gd` 41-72 ms, the slowest of all |
| Q6 | no | 640 threads 17.59 ms, 10.8% faster than 512 |
| Q7 | no | variant 3 14.02 ms against kernel 2 13.49: 3.9% slower |
| Q8 | no as run, yes after fac0b41 | as run 1,143 / 762 / 575 ms (CU count read as 1); fixed 12.15 / 12.50 / 12.60, within 4% |
| Q9 | not testable | the kernel trace reports LDS 0 for dynamic shared memory |
| Q10 | yes | 31.07 and 31.17 ms/token against 31.08 |
| Q11 | no (Q4 missed) | `g` 768 27.53 against 31.17: 0.883x; tokens equal |
| Q12 | yes | median 2,094 MHz with the GPU busy, 93.8% of samples at or above 2,000 |
| Cost | yes | about 57 min of droplet, about $2.5, shared with gguf-compression's run |

H1 in part: the plain v4 kernel is at one block per CU and `g` gains 1.22x by freeing 16 KiB, but `g` at 768 threads is
itself still one block per CU (rocprofv3), and removing the stage entirely (`d`) costs more than it frees.

*Note 2026-11-26 (review):* Q2 is "not tested" and is counted among the 3 not testable. Q12 held for the median only (so "4 held" counts a partial hold):
the minimum was 1,789 MHz and 6.2% of busy samples were under 2,000 MHz. The 12.16 above was corrected to 12.15
(`fused_ms` 12.15458).
