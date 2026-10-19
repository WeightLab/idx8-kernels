# idx8-kernels/intel

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

**Moved 2026-10-04:** until then this was the repository `idx8-intel`; it is now the Intel (OpenCL) folder of idx8-kernels, next to `../cuda`. The OpenCL kernel for standard DFloat11 files, made here, moved the same day to df11-kernels/intel. Its history came along, so the commit hashes cited here are in this repository's log.

An OpenCL port of the idx8 decoder (`../cuda`) for Intel GPUs: does the decoder
that decodes df11pack's `--index idx8` files bit for bit on NVIDIA GPUs also run, exactly,
on an Intel integrated GPU, and how fast compared with reading the BF16 weights directly?

Hardware: an Intel Celeron J3455 with HD Graphics 500 (Gen9, 12 execution units), the
author's machine reached over the network. Intel's OpenCL driver (NEO 24.35) and Mesa's
(rusticl) both run on it.

Status (2026-10-19): fastest kernel v4s3gp (PAIR, section 11), 867 M weights per second at 96 work-items, 1.65 times the time of a BF16 copy, bit for bit with both drivers (`RESULTS.md` section 11).

Status (2026-10-04): bit for bit on the HD Graphics 500 with Intel's and Mesa's drivers on
all 28 units of Qwen3-0.6B. The fastest kernel (v4, 3 symbols per lookup, tables in global
memory, 96 work-items) runs at 670-699 M weights per second, 1.8-1.9 times the time of
copying the BF16 weights (`RESULTS.md`). On the way, a bug in the fast table shared with
idx8-kernels/cuda and df11-kernels/cuda was found and fixed in all three (section 5).

## Files

- `idx8_cl.py`: the OpenCL kernels (ports of idx8-kernels/cuda's v1, v3 and v4; tables in local, global
  or constant memory) and their host code. `kinfo.py`: what the driver compiled.
- `idx8_format.py`: reads df11pack idx8 units; CPU reference decoder (from idx8-kernels/cuda).
- `make_testdata.py`, `testdata/`: synthetic units (large exponents; a 1-bit code).
- `check.py`: every unit against the source, bit for bit. `bench.py`: decode vs BF16 copy.
- `test_idx8_cl.py` (tests), `mutants.py` (kernel mutants the tests must catch).
- `run_gpu_session.sh`: one session on the GPU machine. `results/`: every output.
- `METHODOLOGY.md`, `PREDICTIONS.md`, `RESULTS.md`.

Norms: `../NORMS.md`; reporting problems: `../REPORTING.md`.

## How this was made

The code, the measurements and these notes were made with Claude Code (Anthropic), under
the author's direction.
