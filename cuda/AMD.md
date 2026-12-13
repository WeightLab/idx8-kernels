# Running these kernels on AMD GPUs and APUs: what it takes

*Status, 2026-10-16:* item 1 below is done for every kernel here and in
`df11-kernels/cuda`: shuffles go through `SHFL_UP32` / `SHFL_DOWN32`, 32 lanes wide
(`__shfl_*_sync` with a 32-bit mask on CUDA, HIP's `__shfl_*` with width 32 on AMD). The
sources compile with hiprtc for gfx942 and gfx1100, and NVRTC's PTX is unchanged
(`port_check.py`); `_launch` checks the shared-memory limit on AMD (item 2); the benches skip
the official DF11 kernel there (item 4) and time a BF16 copy instead. Compilation is cupy
for ROCm 7 (item 3). ~~Not yet run on AMD hardware~~ (superseded 2026-10-17): part A
(correctness) passed on a Radeon Vega iGPU, gfx90c, wave64: every idx8 decoder tested bit for
bit, 28/28 units of Qwen3-0.6B, a wave64 mutant caught, FusedMatvecAny within 2^-8
(`results/ryzen5500u_gfx90c/README.md`). The MI300X session ran on 2026-11-25
(`results/mi300x/SESSION.md`, `RESULTS.md` Result 19): the decoders tested there (6 idx8, 4 DF11 configurations) bit for bit too.
*Status, 2026-11-26:* items 2 and 5 were worked on the MI300X (`RESULTS.md` Results 20-21). Shared memory: the v4 decode at
512 threads is one block per CU; reading the 3-symbol table from global memory (`--v4x g`) frees 16 KiB and runs 768
threads, 1.22x faster than v4 at 512 threads and 1.09x faster than the best v4 of the session (640 threads; Result 20). Halving the exponent stage (`h`, `gh`) then doubles the waves per CU (22 against 11)
without a faster decode (Result 21): past one block per CU, occupancy does not seem to be the limit (hypothesis: `gh`
also changes the write-out and registers; not separated); what is, is not located. Kernels without the stage (`d`,
`gd`) take 2.5-4.5x the time of `g` 768 ("2-4x slower" before the 2026-11-26 review). DF11 v2 is fastest at 10 table bits there (1.16x the default 11) and runs
at 2.42x the memory floor ([df11-kernels `cuda/results/mi300x3/README.md`](https://github.com/WeightLab/df11-kernels/blob/main/cuda/results/mi300x3/README.md)). In llama.cpp ([gguf-compression](https://github.com/WeightLab/gguf-compression) sections 98-99; public since 2026-12-12) the
fused idx8 kernel holds no table in shared memory (about 1 KiB per block for partial sums); one tile per block is now
its HIP default (faster on Qwen3-8B on one MI300X, measured there, section 99).

Investigation, 2026-09-27. When it was written nothing had run on AMD hardware; each fact is
from AMD's documentation (checked that day, links below) or from this repository's code.

## What our code depends on

- The kernels (`kernels.py`, `kernels_m3.py`) are CUDA C compiled at run time by cupy
  through NVRTC. They use warp shuffles with a 32-bit full mask (`__shfl_up_sync`,
  `__shfl_down_sync`, `0xffffffff`), `__byte_perm`, `__uint_as_float`, dynamic shared
  memory up to about 52-69 KB, 8- and 16-byte vector loads, and `atomicAdd` (the
  prototype only).
- The idx8 index is built around 32-lane warps: a superblock is 32 blocks, and a warp's
  prefix sum finds each thread's start.
- The runtime (`runtime.py`, `e2e.py`) uses PyTorch, transformers, cupy streams through
  DLPack, and CUDA graphs.
- The DF11 comparisons load NVIDIA's `decode.ptx` from the `dfloat11` package: NVIDIA only.

## What AMD's documentation says

- **Wavefront size** ([GPU specifications](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html)):
  64 on Instinct GPUs (MI250X, MI300X); "32 or 64" on Radeon RDNA3 and RDNA4 (RX 7900 XTX,
  RX 9070 XT).
- **Shared memory (LDS) per compute unit**: 64 KiB on MI250X and MI300X, 128 KiB on the
  RDNA3/RDNA4 Radeons listed there.
- **Warp shuffles** ([HIP C++ language extensions](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html)):
  "the __sync variants are available in ROCm 7.0 (and enabled by default...)"; they
  "require a 64-bit unsigned integer mask". HIP's shuffles also take a width argument.
- **`__byte_perm`** is in HIP's math API
  ([reference](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/math_api.html)).
- **APUs** ([compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)):
  the Ryzen AI Max series (Radeon 8060S/8050S, gfx1151, "Strix Halo") and Ryzen AI 9 HX
  370/375/470/475 (Radeon 890M/880M, gfx1150) are listed. The Radeon 780M (gfx1103, Ryzen
  7000/8000 APUs) is not; community reports describe it working with workarounds.
- **cupy on ROCm** is experimental and, per its install guide, built from source
  (`CUPY_INSTALL_USE_HIP=1`); its RawKernel compiles through hiprtc.

## What has to change

1. **Warp-size independence.** Keep the 32-block superblock (it is part of the file
   format) and make the prefix sum work in groups of 32 lanes: shuffles with width 32
   and 64-bit masks for the lanes of that half-wave. On RDNA, compiling for wave32 avoids
   the question entirely; on Instinct (wave64) the width argument is required.
2. **Shared-memory budgets.** On a 64 KiB LDS (Instinct), the configurations above
   64 KiB (kernel v4 at 768 threads, 68,352 B) do not fit; the 512-thread ones (about
   52 KB) do. RDNA's 128 KiB fits all of them. CUDA's opt-in above 48 KB
   (`max_dynamic_shared_size_bytes`) has no role on AMD. Measured on the MI300X (2026-11-25/26): v4 at 768 threads
   needs 68,352 B and fails; `--v4x g` at 768 fits (Result 20).
3. **Compilation.** Either cupy built for ROCm, or compiling the same source through
   PyTorch's extension loader (which runs hipify on ROCm builds). The kernel source can
   stay one file, with a few macros for masks and widths.
4. **DF11 baseline.** NVIDIA's `decode.ptx` cannot run on AMD: comparisons with DF11 there
   need a port of its decoder (or are left out, comparing against BF16 only).
5. **Retuning.** Thread counts, rows per block and the table sizes were tuned on
   NVIDIA; AMD's integer throughput, LDS banks and wave64 will want their own sweep.

Everything above the kernels (the format, df11pack's files, the CPU reference and its
tests, the runtime's logic) is vendor-neutral.

## Why APUs are interesting (hypothesis, not measured)

An APU shares system memory with the CPU: large (up to 128 GB on some Ryzen AI Max
systems) but slow next to a discrete GPU's. Generating one token at a time is limited by
how many bytes are read, and our fused decoder reads about two thirds of BF16's bytes
(measured on Qwen3-8B: 11.1 GB against 16.4 GB, `RESULTS.md` Result 3). Per token, the fused
runtime took 1.12x the time of BF16 with a CUDA graph on the A40 (Result 8,
`results/fused/e2e_Qwen3-8B_NVIDIA_A40.json`) and 1.92x on the A100 (Result 9, 32.40 / 16.88
ms, `results/next/e2e_Qwen3-8B_A100-SXM4.json`); the A40 has about a third of the A100 SXM's
bandwidth (0.7 against 2.0 TB/s, specifications). *Corrected 2026-10-28: this paragraph first set the A40's
per-token 1.12x against the A100 prototype kernel's 2.46x, which is a kernel-only ratio and
overstated (Result 7).* On a
lower-bandwidth APU it might match or beat BF16, as NWC reports for its kernel on an
NVIDIA A16. The large memory would also let a lossless compressed model reach sizes that
BF16 cannot. Both need measuring on the hardware.

## How to test

RunPod listed no AMD GPUs on 2026-09-27. Options: another cloud with Instinct MI300X (used on 2026-11-25: AMD Developer Cloud),
or a Ryzen AI Max machine. The CPU tests run anywhere; the first GPU check would be
`bench.py`-style bit-for-bit decoding against the source on a tiny model, then the
fused path against BF16.
