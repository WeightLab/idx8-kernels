# Part A on a Radeon Vega iGPU (gfx90c), 2026-10-17

Correctness only, on Qwen3-0.6B (revision c1899de289a04d12100db370d81485cdf75e47ca). Machine:
Ryzen 5 5500U with Radeon Graphics (gfx90c, wave64), 14 GiB RAM shared with the GPU, Ubuntu
26.04.1 live USB, kernel 7.0.0-30. ROCm 7.11.0 from AMD's pip wheels (gfx90X-dcgpu family,
gfx90c not in it), cupy-rocm-7-0 14.2.0, Python 3.14.4. No HSA_OVERRIDE_GFX_VERSION.
Code: idx8-kernels be44246, df11-kernels af6e38e (fused rows: 31d7aeb and 188dae9, Python 3.13.16). Predictions and their check: `PREDICTIONS.md`.

| check | result | file |
|---|---|---|
| idx8 v1 256, v2/v3/v4 512 (3 symbols), v4 512 4 tiles, v4 256 4 symbols | bit for bit, 28/28 units each | `bench_qwen3-0.6b_Radeon_Graphics_*.json` |
| idx8 v4 at 768 threads | stops before launch: 68,352 B > 65,536 B | `run_Radeon_Graphics.log` |
| DF11 v2 11, v1 12, v2 12, v2 10 bits | bit for bit, 28/28 units | [df11-kernels `cuda/results/ryzen5500u_gfx90c/bench_qwen3-0.6b_Radeon_Graphics.json`](https://github.com/WeightLab/df11-kernels/blob/main/cuda/results/ryzen5500u_gfx90c/bench_qwen3-0.6b_Radeon_Graphics.json) |
| wave64 mutant (lane = tid & 63, shuffles 64 wide), idx8 v4 | caught (not bit identical), 3 units | `mutant_wave64_idx8_Radeon_Graphics.json` |
| same mutant, DF11 v2 11 bits | caught, 3 units | [df11-kernels `cuda/results/ryzen5500u_gfx90c/mutant_wave64_df11_Radeon_Graphics.json`](https://github.com/WeightLab/df11-kernels/blob/main/cuda/results/ryzen5500u_gfx90c/mutant_wave64_df11_Radeon_Graphics.json) |
| idx8 FusedMatvecAny (`bench_fused.py --kernel 4`; not fused variant 4, which is `--kernel 5` and was not tested here), without torch (added later the same day) | 28/28 units within 2^-8 (largest 3.20e-3), same bits on rerun, sign-flip mutant caught; at least 99.95% of outputs equal the float64 result rounded to BF16 | `fused_qwen3-0.6b_Radeon_Graphics_k4.json` |
| DF11 fused v1, v2, v3, without torch (same) | 28/28 units within 2^-8 (largest 2.86e-3), same bits on rerun, mutant caught; at least 99.96% equal to the rounded result | [df11-kernels `cuda/results/ryzen5500u_gfx90c/fused_qwen3-0.6b_Radeon_Graphics_v*.json`](https://github.com/WeightLab/df11-kernels/blob/main/cuda/results/ryzen5500u_gfx90c/fused_qwen3-0.6b_Radeon_Graphics_v*.json) |
| idx8 fused kernels 1, 2, 3, 5 | not tested: they need in_features % 2048 == 0, and Qwen3-0.6B's are 1024 and 3072 | |

Timings in these files are for this iGPU and say nothing about the MI300X.

How the run went (`run_Radeon_Graphics.log` and `attempt1_stdout.txt` are attempt 1, from
`pod/run_mi300x.sh` with `PART=a RES=ryzen5500u_gfx90c ROCM_FAMILY=gfx90X ROCM_WHL=7.11.0`):

1. The wheel fallback found no hipcc and no ROCm root. The script now sets both
   (be44246). The first launch of this run was stopped after one minute, because rocminfo
   was not on PATH and files were named `unknown_gpu`; those files were deleted.
2. The idx8 checks passed. The DF11 pack then hit "No space left on device": /tmp was an
   11 GB tmpfs holding the venv. The venv went to RAM because the live USB's persistence
   partition writes too slowly. The idx8 mutant passed because it does not use the DF11 pack.
3. The script's `pip install accelerate` pulled a CUDA torch, which was partly installed
   when the disk filled. The fused benches stopped at `import torch`. In this attempt
   `test_fused` (CPU) reported OK with the DF11 pack missing, so it is not counted.
4. The DF11 steps were rerun by hand (`df11_step_Radeon_Graphics.log`) after repacking.
   The first try stopped at `thrust/detail/config/namespace.h` not found
   (`df11_step_attempt1_stdout.txt`). cupy's own kernels include rocThrust, which the
   wheel ROCm lacks. The thrust, rocprim and hipcub headers were taken from
   rocm-sdk-devel 7.11.0 (same index) into `_rocm_sdk_core/include`, and the rerun passed.
5. torch 2.9.1+rocm7.11.0 (the only ROCm build for this family, Python 3.13) ships gfx906,
   gfx908 and gfx90a code. On gfx90c, natively or as gfx900, it fails with "device kernel
   image is invalid". As gfx906 (override 9.0.6) it runs and returns NaN, so its results
   are not trusted.

On the MI300X, an image with system ROCm and torch avoids items 1, 3, 4 and 5. Hypothesis.

Fused kernels without torch (`fused_notorch_Radeon_Graphics.log`). The benches were
changed to run without torch: `bench_fused.py --no-torch`, or torch missing, in idx8-kernels
31d7aeb and df11-kernels 188dae9. The reference y = W x is then computed in float64 with
numpy on the CPU, from the source weights, and there is no cuBLAS baseline. The run used
the Python 3.13 venv of item 5, with torch hidden from Python, so the benches took the
no-torch path on their own. Because of this, these files have no rocBLAS times and no
`frac_equal_to_cublas`.
