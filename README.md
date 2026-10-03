# idx8-intel

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

An OpenCL port of the idx8 decoder (`../idx8-decode`) for Intel GPUs: does the decoder
that decodes df11pack's `--index idx8` files bit for bit on NVIDIA GPUs also run, exactly,
on an Intel integrated GPU, and how fast compared with reading the BF16 weights directly?

Hardware: an Intel Celeron J3455 with HD Graphics 500 (Gen9, 12 execution units), the
author's machine reached over the network. Intel's OpenCL driver (NEO 24.35) and Mesa's
(rusticl) both run on it.

Status (2026-10-03): the port decodes all 28 units of Qwen3-0.6B bit for bit on the HD
Graphics 500 with Intel's and Mesa's drivers, in four variants. The fastest (v3, 256
work-items) runs at 298 M weights per second, 2.6 times v1 and 4.25 times the time of
copying the BF16 weights (`RESULTS.md`).

## Files

- `idx8_cl.py`: the OpenCL kernels (ports of idx8-decode's v1, v3 and v4) and their host code.
- `idx8_format.py`: reads df11pack idx8 units; CPU reference decoder (from idx8-decode).
- `check.py`: every unit against the source, bit for bit. `bench.py`: decode vs BF16 copy.
- `test_idx8_cl.py` (tests), `mutants.py` (kernel mutants the tests must catch).
- `run_gpu_session.sh`: one session on the GPU machine. `results/`: every output.
- `METHODOLOGY.md`, `PREDICTIONS.md`, `RESULTS.md`.

Norms: `NORMS.md`; reporting problems: `REPORTING.md`.

## How this was made

The code, the measurements and these notes were made with Claude Code (Anthropic), under
the author's direction.
