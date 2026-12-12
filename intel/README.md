# idx8-kernels/intel

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

**Moved 2026-10-04:** until then this was the repository `idx8-intel`; it is now the Intel (OpenCL) folder of idx8-kernels, next to `../cuda`. The OpenCL kernel for standard DFloat11 files, made here, moved to df11-kernels/intel (decided 2026-10-04, committed 2026-10-06, c5dfda8). Its history came along, but the history was rewritten on 2026-10-07 to remove the test machine's name: hashes cited here from before that date are old ones, mapped to the current ones in [`../REWRITTEN_HASHES.md`](../REWRITTEN_HASHES.md).

An OpenCL port of the idx8 decoder (`../cuda`) for Intel GPUs: does the decoder
that decodes df11pack's `--index idx8` files bit for bit on NVIDIA GPUs also run, exactly,
on an Intel integrated GPU, and how fast compared with reading the BF16 weights directly?

Hardware: an Intel Celeron J3455 with HD Graphics 500 (Gen9, 12 execution units), the
author's machine reached over the network. Intel's OpenCL driver (NEO 24.35) and Mesa's
(rusticl) both run on it.

Status (2026-10-19), measured on Qwen3-0.6B (28 units, 440,401,920 weights), one session: the fastest of the 10
configurations timed that day is v4s3gp (PAIR, `RESULTS.md` section 11) at 96 work-items, 867 M weights per second,
1.65 times the time of this repository's BF16 copy kernel run at 96 work-items; bit for bit with both drivers. Times
from different sessions are not comparable (shared machine; the copy's work-group size changes with the session, see
`METHODOLOGY.md`).

~~Status (2026-10-04)~~ *(superseded by the status above, 2026-10-19; kept as written)*: bit for bit on the HD Graphics 500 with Intel's and Mesa's drivers on
all 28 units of Qwen3-0.6B. The fastest kernel (v4, 3 symbols per lookup, tables in global
memory, 96 work-items) runs at 670-699 M weights per second, 1.8-1.9 times the time of
copying the BF16 weights at 64 work-items (`RESULTS.md`). On the way, a bug in the fast table shared with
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

## How to reproduce

`METHODOLOGY.md`, "Reproducing": the compression command, the GPU session script, and the CPU-only reproduction of
section 5 (`results/fast_lut_bug_20261028/`).

Norms: `../NORMS.md`; reporting problems: `../REPORTING.md`.

## How this was made

The code, the measurements and these notes were made with Claude Code (Anthropic), under
the author's direction. Every commit carries a `Co-Authored-By` trailer.
