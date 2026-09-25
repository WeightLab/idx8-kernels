# idx8-decode

Does the idx8 index decode faster than DFloat11's? A GPU kernel that decodes
[df11pack](https://github.com/ArnauFerma/df11pack)'s `--index idx8` files, and a
benchmark against the official DF11 kernel on the same weights.

Both formats hold the same Huffman-coded exponents, DF11 lookup tables and raw
sign/mantissa bytes; only the index differs:

- **DF11** (`gaps` + `output_positions`): 5 bits per 64-bit window of bitstream,
  decoded in two passes with a block-wide prefix sum.
- **idx8** (from `../bf16-exponent-compression`): one u8 length per block of 64
  weights, a u32 base per 32 blocks, and an escape table for the rare overlong
  block. One pass; each thread finds its start with a warp prefix sum.

On Qwen3-8B idx8 files are 0.66% smaller. Which decodes faster has never been
measured on the same data; this repo measures it.

## Files

- `units.py`: reads df11pack units, plus a CPU reference of the idx8 kernel.
- `kernels.py`: the idx8 CUDA kernel, and the official `decode.ptx` launched as
  `dfloat11` 0.5.0 launches it.
- `bench.py`: decodes every unit with both kernels, checks both against the source
  bit for bit, and times them (CUDA events, median of 20 runs).
- `pod/run.sh`: the whole run on a rented GPU, compression included.

## Result (2026-09-25): idx8 decodes 3.4% faster than DF11, bit for bit

Qwen3-8B, all 38 units (8.19 billion weights), NVIDIA A40, compressed by df11pack
both ways on the pod. Both kernels decode every unit back to the source weights
bit for bit. Times are CUDA-event medians of 20 runs.

| kernel | total decode | output throughput | vs DF11 |
|---|---|---|---|
| DF11, official `decode.ptx` | 68.9 ms | 237.7 GB/s | — |
| idx8 v1 | 170.4 ms | 96.1 GB/s | 0.40× |
| **idx8 v2** | **66.7 ms** | **245.7 GB/s** | **1.034×** |

idx8 files are also 0.66% smaller. v2 is faster on the embedding and `lm_head`
units (622M weights, 1.09–1.15×) and level with DF11 on the layers (0.93–1.03×).

**What v1 → v2 changed:** v1 read each thread's sign/mantissa bytes during the
decode, 64 bytes apart across a warp, so every load was 32 separate transactions.
v2 stages only the exponent symbols (bytes) in shared memory and reads the
sign/mantissa bytes in the coalesced write-out, as the official kernel does. That
also halves the shared memory per block. v2 is 2.6× faster than v1; 256 threads
per block edged out 128.

**Limits:** one GPU architecture (Ampere). The DF11 kernel is the official build,
launched exactly as `dfloat11` 0.5.0 launches it; it was not re-tuned. Data:
`results/qwen3-8b_NVIDIA_A40.json` (v1) and `..._v2.json`, with the pod log.

## Result 2: Qwen3-14B on an H100 PCIe

idx8 decodes **15.4% faster than DF11** (64.1 ms against 74.0 ms for the whole
model; on the A40 it was 3.4%), bit for bit. Four mantissa bits + idx8 put the
weights in 49% of BF16 (14.5 GB) at +0.07% perplexity, better than INT8 (+0.26%)
and FP8 (+0.27%). All compressed formats are about 2.5× slower than plain BF16 at
batch 1, estimated, because the whole model is decompressed per token. Details,
and a check of each prediction made before the run: `results/RESULTS_qwen3-14b.md`.

## Related work (checked 2026-09-25)

Other systems also entropy-code the BF16 exponent and decode on the GPU: DFloat11
(arXiv:2504.11651), NeuZip (arXiv:2410.20650, ANS, layer by layer), Huff-LLM
(arXiv:2502.00922), ZipServ (arXiv:2603.17435) and Cloudflare's Unweight (2026).
As far as their papers describe, each defines its own format. What is specific
here: idx8 decodes **DF11's own bitstream and lookup tables**, so it is a
drop-in index for files df11pack writes. It replaces only the index, which is
0.66% smaller and, on the A40, 3.4% faster to decode, bit for bit. The lossy
"idx8 + 4-bit mantissa" variant is not new as an idea: NeuZip already keeps only
the top mantissa bits for inference (0, 1 or 3). What is measured here is its cost
on this index and kernel.

## Reproduce

- CPU reference (no GPU): `IDX8_DIR=... SOURCE_DIR=... python -m unittest -v`.
  It decodes real idx8 units back to the source bit for bit, escapes included;
  the tests fail if the prefix sum, the escapes or the LUT levels are broken.
- GPU: `pod/run.sh` on a rented pod, then
  `python bench.py --df11 ... --idx8 ... --source ... --version 2`.

## Licence

MIT. `decode.ptx` is not redistributed; it is loaded from the installed `dfloat11`
package (Apache-2.0).
