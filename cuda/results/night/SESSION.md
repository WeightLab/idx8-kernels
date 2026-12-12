# GPU session for pod/run_night.sh, 2026-09-28

RunPod Secure Cloud NVIDIA A40 48 GB (46,068 MiB reported), driver 570.195.03, Intel Xeon
Gold 6342, image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404, torch 2.9.1+cu128,
transformers 5.17.0, cupy 14.2.0 (`pip_freeze_A40.txt`). Rented 22:07:06 UTC at $0.49/h,
balance 8.84 before; deleted 22:55:59 after every file was fetched (48 minutes 53 s; balance
8.44 after, $0.40).

The predictions (`PREDICTIONS.md` here, [df11-kernels `cuda/results/adapter/`](https://github.com/WeightLab/df11-kernels/tree/main/cuda/results/adapter),
mantissa_compression's `side_quests/seed_hunt/PREDICTIONS.md` (that repository is not public)) were committed
before the run. They name an L40S; the run got an A40.

Commits on the pod: idx8-decode 8a279cf, df11-new-decoders f42c68a, mantissa_compression
9b10e4b, df11pack 27f9e85, DFloat11 a3dd379 (fix branch). GPU clocks every 5 s:
`gpu_monitor_A40.csv`, `gpu_monitor_f_A40.csv`.

What happened, in order:

1. `pod/run_night.sh` (`run_A40.log`):
   - A, Chroma1-HD byte comparison (CPU, background): failed at once. The pod has no
     `/usr/bin/time`, so df11pack never ran (exit 127), and the script went on to compare
     an absent output. Fixed in df11pack (`phase0/check_comfyui_release.sh` runs without
     GNU time, and stops on a failed compress), rerun by hand at 22:14: identical
     ([df11pack `phase0/results/comfyui/chroma1-hd.txt`](https://github.com/WeightLab/df11pack/blob/main/phase0/results/comfyui/chroma1-hd.txt); the failed record is kept
     next to it). That rerun (22:14:59 to about 22:16:45, CPU and disk) overlapped the
     Mistral-Nemo end-to-end timings of C (22:14:43 to 22:17:05), which are therefore
     weaker evidence of speed; their tokens and memory are not affected.
   - B, Llama-8B: 12-bit coverage; fused kernel 2 and variant 4 (`fused_llama8b_A40_k2.json`,
     `_k5.json`). The step "variant 4 against variant 2, bit for bit" compared only summary
     numbers, not the outputs (our mistake); the outputs are compared in step 3.
   - C, Mistral-Nemo: coverage; `bench_fused --kernel 4` (FusedMatvecAny) stopped with
     "CUDA error: misaligned address" in its mutant, which read x 2 bytes late while the
     kernel reads x 16 bytes at a time (our mistake). Nothing was printed or saved for
     the unmutated run before it. The fused runtime end to end ran
     (`e2e_nemo12b_A40.json`, `control_nemo12b_A40.json`).
   - D, Qwen3-8B coverage; E, the dfloat11 adapter timing
     ([df11-kernels `cuda/results/adapter/`](https://github.com/WeightLab/df11-kernels/tree/main/cuda/results/adapter)).
   - F: the quantizer mutants (all caught, `quant_methods_mutants_A40.txt` in seed_hunt),
     then perplexity on Qwen3-0.6B. BF16, RTN, NF4 and GPTQ finished (printed in the log,
     not saved as JSON: the script writes at the end). SeedLM, searching seeds in torch,
     measured about 1e-5 s per weight (while a test shared the GPU), so an estimated hour or more per bit width on Qwen3-0.6B and
     about 4.5 hours on SmolLM2-1.7B. Stopped by hand at about 22:30.
2. mantissa_compression b5686d4: `seedlm_fast`, the seed search as one CUDA kernel
   (2.2e-7 s per weight on this A40); on 3000 random blocks per bit width it picks the
   same seed as the torch search on every block; a new mutant is caught.
   `pod/run_night_f.sh` (`run_f_A40.log`) reran F with it, every method.
3. `pod/run_night_fix.sh` (`run_fix_A40.log`, idx8-decode 7b7a14d): FusedMatvecAny with the
   mutant reading x 8 elements late, on Mistral-Nemo; on Llama-8B kernels 2, 5 and 4 on the
   same inputs, outputs compared bit for bit.

Results of step 3 (`fused_*_fix_*.json`): FusedMatvecAny on Mistral-Nemo within 2^-8 on
every unit, the same bits on rerun, the mutant caught, at least 99.967% of outputs equal
to the float64 result rounded to BF16; 51.61 ms against 42.70 ms for cuBLAS (1.21x; 40 layers + LM head). On
Llama-8B, variant 4 (kernel 5) gives exactly kernel 2's outputs (0 of 1,504,512 differ);
FusedMatvecAny differs from kernel 2 on 234 of them (another summation order, both within
2^-8) and takes 34.10 ms against kernel 2's 32.04 and variant 4's 30.96 (cuBLAS 28.28-28.36 ms in the three runs).

Also found: killing processes with `pkill -f PATTERN` over ssh twice killed the ssh command
itself, whose command line contained the pattern; processes are now stopped by PID.
