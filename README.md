# idx8-intel

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

An OpenCL port of the idx8 decoder (`../idx8-decode`) for Intel GPUs: does the decoder
that decodes df11pack's `--index idx8` files bit for bit on NVIDIA GPUs also run, exactly,
on an Intel integrated GPU, and how fast compared with reading the BF16 weights directly?

Hardware: an Intel Celeron J3455 with HD Graphics 500 (Gen9, 12 execution units), the
author's machine reached over the network. Intel's OpenCL driver (NEO 24.35) and Mesa's
(rusticl) both run on it.

Status (2026-10-03): started. Norms: `NORMS.md`; reporting problems: `REPORTING.md`.

## How this was made

The code, the measurements and these notes were made with Claude Code (Anthropic), under
the author's direction.
