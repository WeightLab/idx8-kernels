# GPU session for pod/run_families.sh, 2026-09-28

RunPod Secure Cloud NVIDIA L40S 48 GB (A40 unavailable in Secure and Community), driver
595.91.07, image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404, torch 2.9.1+cu128,
transformers 5.17.0 (`pip_freeze_L40S.txt`). Rented 08:08:19 UTC, deleted 09:01:05 (53
minutes at $1.09/h; balance 9.94 before, 8.88 after). 44 GB GPU allocation and 150 GB disk
checked before the run.

Models (full revisions in `pod/run_families.sh`): DeepSeek-R1-Distill-Llama-8B,
Mistral-Nemo-Instruct-2407, Phi-4-reasoning-plus, with the official DF11 releases of each.

What happened, in order (`run_L40S.log`, `run_fix_L40S.log`):

1. `pod/run_families.sh` (idx8-decode 8c76d0e). Everything ran except:
   - idx8 decode was benchmarked with `bench.py`'s default kernel, v1, not the runtime's
     v4: the script did not pass `--version 4 --threads 768 --syms 3` (our mistake). The
     v1 figures (`bench_*_L40S.json`, 0.51-0.53x DF11) are v1's, not idx8 v4's.
   - Mistral-Nemo's source repository also holds `consolidated.safetensors` (Mistral's own
     tensor names); it was compressed along, and the idx8 runtime refused the unknown
     tensors (`e2e_nemo12b_L40S.json` of that run, overwritten later).
   - Mistral-Nemo through dfloat11 + our decoder stopped with "an illegal memory access".
2. Before it ran, `pod/run_families_fix.sh` was found to hold revision hashes typed from
   memory, not fetched (5 of 6 wrong); they were replaced with the ones from Hugging Face
   used in step 1, so no download used a wrong one.
   `pod/run_families_fix.sh` (911b2f8): idx8 v4 decode on all three
   (`bench_*_L40S_v4.json`); Mistral-Nemo downloaded without `consolidated.*`, then the
   end to end (`e2e_nemo12b_L40S.json`); the illegal access under compute-sanitizer, which
   ran out of memory (its own overhead) before reaching the fault: inconclusive.
3. By hand, df11-new-decoders d0eb81b-d2d1c0b (commands in `run_fix_L40S.log`):
   - our decoder alone under compute-sanitizer memcheck: the generation (every module
     decoded each step) completed with no memory error reported;
   - the plain run again: the same fault, at the same place (deterministic);
   - `dfloat11_fix/gaps_overread.py`: tested the hypothesis "decode.cu reads past gaps" on
     the module with the least room in one load layout: no fault (1 byte read past, 448
     bytes of room). Refuted for that layout, which turned out not to be the failing one;
   - `dfloat11_fix/find_faulting_module.py`: the fault is the official kernel on
     model.layers.21, whose gaps buffer ends exactly at its memory segment's end
     (room 0); with a padded copy of gaps, every module decodes. Our decoder guards that
     read and decodes the same module without a fault.
   - DFloat11 fix 4ac4046 pads gaps in the loader: the same sequence decodes every module;
     the full run gives the same tokens with both kernels, 42/42 modules identical
     ([df11-kernels `cuda/results/families/e2e_dfloat11_nemo12b_L40S.json`](https://github.com/WeightLab/df11-kernels/blob/main/cuda/results/families/e2e_dfloat11_nemo12b_L40S.json)).

After the session (2026-09-28): the gaps padding commit 4ac4046 (named in
`run_fix_L40S.log`) was reviewed independently before pushing. Its message was made more
exact, its code comment quotes the kernel's real index, and `compress_model`'s correctness
check pads gaps too (not run: it needs a GPU). It was amended to 54821e2 and pushed to the
public fork. The loader change is the one tested on the pod; the CPU checks were rerun on
54821e2 (end to end on four models and three transformers versions, 20 releases loaded,
11 mutants caught). Across all 973 compressed units of the 20 official releases (file
headers), decode.cu reads exactly one byte past gaps (data and script added 2026-09-29:
[df11-kernels `cuda/results/dfloat11_fix/gaps_bound.txt`](https://github.com/WeightLab/df11-kernels/blob/main/cuda/results/dfloat11_fix/gaps_bound.txt), `dfloat11_fix/gaps_bound.py`).
