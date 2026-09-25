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

## Status (2026-09-25)

- The CPU reference decodes real idx8 units (Qwen3-0.6B) back to the source bit
  for bit, including every escaped block; tests fail if the prefix sum, the
  escapes or the LUT levels are broken:

      IDX8_DIR=... SOURCE_DIR=... python -m unittest -v

- The CUDA kernel transcribes that reference. It has not yet run on a GPU.

## Licence

MIT. `decode.ptx` is not redistributed; it is loaded from the installed `dfloat11`
package (Apache-2.0).
