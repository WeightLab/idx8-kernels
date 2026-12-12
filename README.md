# idx8-kernels

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

Decoders for [df11pack](https://github.com/WeightLab/df11pack)'s `--index idx8` files:
lossless BF16 weights with Huffman-coded exponents and an 8-bit block index. One folder per
backend; each holds its own code, tests, methodology and results.

| folder | backend | details |
|---|---|---|
| [`cuda/`](cuda/) | NVIDIA GPUs (CUDA) | [cuda/README.md](cuda/README.md) |
| [`intel/`](intel/) | Intel GPUs (OpenCL); its kernel for standard DFloat11 files moved to df11-kernels/intel (decided 2026-10-04, committed 2026-10-06) | [intel/README.md](intel/README.md) |

Results, with the GPUs and models they cover, are in each folder's `RESULTS.md` (how they were measured: its
`METHODOLOGY.md`); they are not repeated here. Outside work used, with licences: `ATTRIBUTION.md`.

Until 2026-10-04, `cuda/` was the repository `idx8-decode` and `intel/` was `idx8-intel`.
Both histories are in this repository's log.

Related: [df11-kernels](https://github.com/WeightLab/df11-kernels), decoders for standard
DFloat11 files; [dfloat11-weightlab](https://github.com/WeightLab/dfloat11-weightlab), DFloat11 with these decoders
integrated.

## How this was made

The repository was regenerated on 2026-12-12 to keep a machine name out of its public history (old commits
rewritten in October were still reachable on GitHub); history and dates unchanged, see `REWRITTEN_HASHES.md`.

Written with Claude Code (Anthropic), under the author's direction. Claude Code wrote most of
the code, the kernels and the documentation and ran the tests and measurements; the author
chose what to build and measure, and decides what to publish. Every commit carries a
`Co-Authored-By` trailer.

Commit hashes cited before 2026-10-07 may be old ones: see [REWRITTEN_HASHES.md](REWRITTEN_HASHES.md).

The rules the work follows are in [NORMS.md](NORMS.md); how to report a problem is in
[REPORTING.md](REPORTING.md).
