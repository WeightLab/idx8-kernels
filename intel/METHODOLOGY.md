# Methodology

## Question

Does the idx8 decoder of `../idx8-decode` (v1 kernel, CUDA) decode df11pack `--index idx8`
files bit for bit on an Intel integrated GPU when ported to OpenCL, and how long does it
take compared with copying the same number of BF16 weights on that GPU?

## Data

Qwen/Qwen3-0.6B at c1899de (`model.safetensors` SHA-256 f47f7117...874b), compressed by
df11pack 0.1.1 (commit 16ba538) with `--index idx8 --safe`: 28 units (one per layer, 7
matrices each), 1,433.6 MiB -> 865.7 MiB. Command, version and output:
`results/compress_qwen3-0.6b.log`. The embedding is not compressed (tied, stored as is).

## Hardware and software

- GPU: Intel HD Graphics 500 (Apollo Lake, Gen9, 12 execution units, up to 750 MHz),
  sharing the system's memory, in a Celeron J3455 machine (3.4 GB RAM, Ubuntu 26.04.1,
  kernel 7.0) that also runs other services. Drivers: Intel compute runtime (NEO) 24.35
  ("legacy" branch for Gen9), and Mesa 26.0.8's rusticl.
- Development and CPU tests: pocl 7 (OpenCL on the CPU) on an Intel Core i3-2365M.
- Python 3, numpy, pyopencl; exact versions in each result file.

## Correctness protocol

- `check.py`: every unit decoded on the device and compared bit for bit with the source
  BF16 weights; a sample of 8 blocks per unit also compared with the CPU reference decoder
  (`idx8_format.decode_block`, the same as idx8-decode's).
- `test_idx8_cl.py`: one unit against the source, a second work-group size, extra
  escapes injected into the index (output must not change), a partial last block, and a
  rejected work-group size.
- `mutants.py`: 9 one-line bugs in the kernel; the tests must fail on each (unmodified
  tests must pass first; a crash caused by a mutant counts as a failure).

## Timing protocol

`bench.py`: per unit, OpenCL profiling time of the kernel alone (no host transfers),
median of 20 launches after one warm-up launch; output checked against the source before
timing. Baseline: a kernel that copies the same number of BF16 values (2 bytes read, 2
written per weight), timed the same way. Totals are sums of the per-unit medians.

## Threats to validity

- The machine runs other services; their memory traffic shares the GPU's memory. Each
  session records the load (free memory, load average) before and after.
- A copy is the lower bound of moving BF16 weights, not an inference workload.
- One small model, one GPU, one driver per run.

## Reproducing

`results/compress_qwen3-0.6b.log` (compression), then on the GPU machine:
`python check.py work/qwen3-0.6b-idx8 SOURCE --platform "Intel(R) OpenCL" --out ...` and
`python bench.py ...`; the session logs in `results/` give the exact commands.
