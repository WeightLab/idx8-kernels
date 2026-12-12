# Methodology

## Question

Do the idx8 decoders of `../cuda` (CUDA v1, v3, v4; later the PAIR variant) decode df11pack `--index idx8`
files bit for bit on an Intel integrated GPU when ported to OpenCL, and how long do they
take compared with copying the same number of BF16 weights on that GPU?

*Updated 2026-10-28 (review `REVIEW_2026-10-28.md`): the question, tests, mutants, baseline and threats below describe
the work through 2026-10-19; the 2026-10-03 version asked about v1 only.*

## Data

Qwen/Qwen3-0.6B at c1899de (`model.safetensors` SHA-256
f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b, computed 2026-10-28 from the local source file), compressed by
df11pack 0.1.1 (commit 16ba538) with `--index idx8 --safe`: 28 units (one per layer, 7
matrices each), 1,433.6 MiB -> 865.7 MiB. Command, version and output:
`results/compress_qwen3-0.6b.log`. The embedding is not compressed (tied, stored as is).

## Hardware and software

- GPU: Intel HD Graphics 500 (Apollo Lake, Gen9, 12 execution units, up to 750 MHz),
  sharing the system's memory, in a Celeron J3455 machine (3,439 MiB RAM = 3.36 GiB, Ubuntu 26.04.1,
  kernel 7.0) that also runs other services. The 750 MHz and the OS release are from the machine's setup
  (2026-10-03), not from a result file; the kernel version is in each `env.txt`. The GPU clock was not recorded in
  sessions up to 2026-10-19; `run_gpu_session.sh` samples it during the session from 2026-10-28 on. Drivers: Intel compute runtime (NEO) 24.35
  ("legacy" branch for Gen9), and Mesa 26.0.8's rusticl.
- Development and CPU tests: pocl 7 (OpenCL on the CPU) on an Intel Core i3-2365M.
- Python 3, numpy, pyopencl; exact versions in each result file.

## Correctness protocol

- `check.py`: every unit decoded on the device and compared bit for bit with the source
  BF16 weights; a sample of 8 blocks per unit also compared with the CPU reference decoder
  (`idx8_format.decode_block`, the same as idx8-kernels/cuda's).
- `test_idx8_cl.py` (10 tests): every variant on one unit against the source, at a second work-group size, with
  extra escapes injected into the index (output must not change), with a partial last block, the decode-only
  (`_nw`) variants against per-block exponent sums, the synthetic large-exponent unit, the 1-bit-code unit
  (`testdata/dominant`), a rejected work-group size, and the fast table against a full walk (every position of the
  synthetic unit; the first 200,000 positions of 2 of the 28 real units).
- `mutants.py`: 25 one-line bugs in the kernels (v1 and v3/v4/PAIR); the tests must fail on each (unmodified tests
  must pass first; a crash caused by a mutant counts as a failure; a kill by signal 9, e.g. out of memory, is reported
  as inconclusive from 2026-10-28; a hang past 600 s counts as caught). One mutant is skipped on CPU devices
  (`GPU_ONLY`, RESULTS section 10).

## Timing protocol

`bench.py`: per unit, OpenCL profiling time of the kernel alone (no host transfers),
median of 20 launches after one warm-up launch; output checked against the source before
timing. Baseline: a kernel that copies the same number of BF16 values (2 bytes read, 2
written per weight; one 16-bit value per work-item), timed the same way, at the work-group size of the session's
first configuration (`bench.py`): 64 in most sessions, 256 on 2026-10-03T23:33Z, 96 on 2026-10-19. Copy ratios
therefore compare only within a session. The copy kernel is not shown to reach the GPU's memory limit (a float copy in
the setup check moved 8.4 GB/s against its 5.07 GB/s; `results/transcribed_unrecorded.md`). Totals are sums of the
per-unit medians.

## Threats to validity

- The machine runs other services; their memory traffic shares the GPU's memory. Each
  session records the load (free memory, load average) before and after.
- This copy kernel bounds what a decode can save only as far as it is a good copy; it is not an inference workload.
- No GPU clock recorded before 2026-10-28 (NORMS 1.4).
- One small model, one GPU, one driver per run.

## Reproducing

`results/compress_qwen3-0.6b.log` (compression), then on the GPU machine `run_gpu_session.sh` (it sets
`IDX8_SOURCE`, the source model directory the tests read: Qwen/Qwen3-0.6B at c1899de; without it they look for
`../../bf16-exponent-compression/real_model`, a local download), or by hand
`python check.py work/qwen3-0.6b-idx8 SOURCE --platform "Intel(R) OpenCL" --out ...` and `python bench.py ...`; each
session's `session.log` and README give the exact commands and configurations. On a CPU without OpenCL, RESULTS
section 5 is reproduced by `results/fast_lut_bug_20261028/repro_fast_lut.py`.
