# idx8 against DF11: the same bitstream, decoded 2× faster (Qwen3-8B, A100)

Status 2026-09-27 (updated after Result 8): draft, not published, not yet reviewed by
fresh eyes (NORMS 6.1).

*Status note 2026-10-28 (review `REVIEW_2026-10-28.md`, B3): this text describes Results 1-8 and
was not rewritten after them. Superseded statements are struck below with their resolution. Since
then: v4 was compared with DF11 on an L40S (0.98x, three models), an H200 (2.04x by output rate,
Qwen3-8B) and a GTX 1050 Ti (1.45-1.47x, Qwen3-0.6B); the fused runtime ran on Llama, Mistral and
Phi-4; the fused kernel was profiled on one H200 (README Results 10-18). The title's 2x holds only
for its scope (Qwen3-8B, A100).*
The numbers are copied from the README results named in each table, which remain
the place they live; every one traces to a file in `results/`.

## What is compared

DFloat11 (DF11) stores BF16 weights as Huffman-coded exponents plus raw
sign/mantissa bytes, and decodes them on the GPU before each matmul. idx8 files
(written by df11pack `--index idx8`) hold the **same** bitstream, lookup tables and
raw bytes; only the index that tells each GPU thread where to start differs:

- DF11: `gaps` + `output_positions`, 5 bits per 64-bit window of bitstream; its
  kernel decodes in two passes with a block-wide prefix sum.
- idx8: one byte per block of 64 weights (the block's bit length, minus a minimum),
  a 32-bit base per 32 blocks, an escape list for the rare overlong block. One pass;
  each thread finds its start with a warp prefix sum. On Qwen3-8B the idx8 index is 34%
  smaller than DF11's, which makes the files 0.66% smaller.

Scope of every number below unless said: Qwen3-8B (8.19 B weights in 38 units), batch 1, the
official DF11 kernel (`decode.ptx` from `dfloat11` 0.5.0, launched as it launches
it, not retuned), an A100 SXM 80 GB unless said. Every decode is checked bit for bit
against the source weights.

## The kernel, step by step

Kernel time for the whole model, against DF11 timed in the same run (README Results 6,
with its 2026-09-27 correction, and 7):

| idx8 kernel | what changed | DF11 / idx8 |
|---|---|---|
| v2 | one byte of exponent staged per weight; sign/mantissa read in the coalesced write-out, as DF11 does | 1.03× |
| v2, new write-out | block size fixed at compile time; four weights per 8-byte store | 1.32× |
| v3, 512 threads | bits kept in a 64-bit register, refilled every dozen or so symbols; one 4,096-entry table gives symbol and length in one lookup | 1.66× |
| v4, 768 threads | a 12-bit window gives up to three symbols per lookup (2.89 on average, `results/lookups.txt`) | **1.98×** |

On the A40 (README Result 1) v2 was 1.03×, and on an H100 PCIe (Result 2, Qwen3-14B)
1.15×. ~~v3 and v4 were compared with DF11 only on the A100.~~ (Superseded 2026-10-28: also
on an L40S, an H200 and a GTX 1050 Ti, README Results 10, 13, 18; on the L40S v4 is 0.98×.)

What idx8 itself contributes is the start-finding: one pass and a warp prefix sum,
where DF11's kernel makes two passes with a block-wide prefix sum. That alone is
worth 1.03-1.15× (v2; the H100 figure is Qwen3-14B). The later steps are ordinary kernel work that the one-pass
layout makes simple; some of it could be applied to a DF11 kernel too, which we did
not measure. The multi-symbol lookup is a known technique (NWC decodes two codes per
12-bit lookup, see README "Related work").

## What limits it now

Two measurements from Result 7:

- **Half of a decode is writing BF16.** v4 without the staging and write-out takes
  15.6 ms instead of 30.2 ms. The decoding itself consumes 712 GB/s of compressed
  input.
- **With the Python overhead gone, the decoder dominates.** Generating with a
  CUDA graph, BF16 takes 16.7 ms per token and idx8 v4 44.3 ms (2.65×). In eager
  `generate`, BF16's 39.8 ms hid most of that difference. Pipelining the decode
  against the matmuls gains nothing inside the graph; our reading, not profiled, is
  that the decoder fills the SMs.

So a standalone decoder, however fast, pays twice per token for the BF16 copy of the
weights: once to write it, once for the matmul to read it.

## Fusing the decode into the matmul

At batch 1 a token's matmuls are matrix-vector products that read each weight once.
A fused kernel decodes each weight in registers or shared memory and multiplies it
there, never writing BF16. The prior art (README "Related work") agrees that this
regime is hard: Tan et al. report their fused rANS kernel as decoder-bound at small
batch; Cloudflare's Unweight loses 40.7% at batch 1 on an H100; NWC is the only
measured batch-1 win we found, on an RTX 4070 and an A16, with its own code, and projects
about 0.9× cuBLAS's speed on an A100.

Our prototype (`fused_matvec_idx8_v4`, one optimisation round) reads the DF11
bitstream unchanged. On the 36 layers and the LM head: 29.2 ms, against 11.9 ms for
the cuBLAS BF16 matvec and 43.2 ms for decode-then-matvec: 1.48× faster than
decode-then-matvec and 2.46× slower than the BF16 matvec. *Corrected 2026-10-28, from
README Result 7's correction of 2026-09-27: the timed call also zeroed, exported and
converted the output, so 29.2 ms overstates the kernel by an amount not measured; the
ratios and the 0.35 TB/s below inherit that.*

Where its time goes, estimated from the decode-only figure measured in another run
on the same pod (the same kernel's total varied 12% between those runs, single units
up to 17%; the files behind these two figures are not named and were not rechecked on
2026-10-28): about half
decoding, half rebuilding each BF16 weight and multiplying. Neither is limited by
memory (29 ms to read 10.2 GB of compressed data is 0.35 TB/s, against 1.76 TB/s of
measured copy bandwidth); that they are limited by instruction issue is a hypothesis,
~~not profiled~~ (2026-10-28: profiled since on one H200, for the runtime's variant 4 on
lm_head: issue slots 55.4%, DRAM 15%, no unit saturated, README Result 13; not settled).

**In the runtime (README Result 8, A40).** The prototype made deterministic (one
launch per matrix, rows summed in a fixed order, BF16 out) runs every linear layer of
a one-token step. On an A40, Qwen3-8B through the CUDA-graph loop: 38.5 ms per token
against 34.3 for BF16 (1.12×) and 88.4 for decode-then-matmul, in 13.4 GB against
16.7 GB, with all 128 tokens equal to BF16's. The kernel alone is 1.14× cuBLAS there,
and its outputs are closer to the exact result than cuBLAS' (99.98% against 78.5%
correctly rounded on the worst unit). A variant with less shared memory per thread
was 1.67× slower. It also changes the loop's structure, so this does not show what
limits the kernel; occupancy was not measured (Nsight Compute was denied on RunPod).
(2026-10-28: measured since on one H200, Lium: 3 blocks per SM, 75% theoretical and 73.3%
achieved, README Result 13.)

## Threats to validity

- ~~The comparison with DF11 for v3 and v4 is on one GPU model (A100 SXM); the fused
  kernel was measured on the A100 and the A40; one model family (Qwen3).~~ (Superseded
  2026-10-28: see the status note at the top; for this text's numbers the scope is still
  the A100, the A40 and Qwen3.)
- Sessions differ: DF11 took 60.5 ms in one A100 SXM session and 63.1 ms in another
  (the second logged its clocks: 1410 MHz whenever utilisation was above 50%, down
  to 1155 MHz at lower load; the first did not log clocks). Ratios within a run
  are the comparable figures.
- The DF11 kernel is compared as shipped. A retuned DF11 kernel (register bit
  buffer, multi-symbol table) would gain some of the same; how much is unmeasured.
- Batch 1 only; at larger batches the matmul work grows and the decoder matters less.

## Next

1. ~~Make the fused kernel reproducible and put it in the runtime.~~ Done
   2026-09-27 (README Result 8).
2. ~~Measure the fused runtime on the A100 (about $1 of GPU time).~~ Done 2026-09-28
   (README Result 9).
3. Find what limits the fused kernel. Nsight Compute was denied on RunPod
   (`ERR_NVGPUCTRPERM`); a local GPU or a host that allows counters would answer it
   directly instead of by trial variants. Partly answered 2026-09-28 without counters
   (README Result 10): a probe copy of the kernel with phases switched off, on an L40S
   with Llama-8B, puts the multiply (reading every weight's sign/mantissa byte) first
   and the decode second; the table load is about 16%. The variant that loads those
   bytes before decoding gives the same outputs and takes 3.4% less time on an A40 (32.04 / 30.96 ms;
   README Result 11, 2026-09-28; first written 3.2%, corrected 2026-10-28); it is the runtime's default since 2026-09-29 (Result 12).
4. MoE: ~~a fused expert kernel would also remove the synchronising `grouped_mm`
   that stops CUDA graphs there.~~ Written and checked on a tiny random MoE
   2026-09-27 (README, "Mixture of experts"); ~~Qwen3-30B-A3B not yet measured.~~
   Measured 2026-09-28 (README Result 9).
