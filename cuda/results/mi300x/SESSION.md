# First AMD datacenter session: one MI300X, 2026-11-25

All numbers below are measured, from the files named, unless marked otherwise.

Machine: AMD Developer Cloud (DigitalOcean GPU droplet `gpu-mi300x1-192gb-devcloud`, region atl1), one
AMD Instinct MI300X VF (gfx942, virtual function), 20 vCPU (Xeon Platinum 8568Y+), 235 GiB RAM. Image "ROCm 10.2
Software" (Ubuntu 24.04.5, kernel 6.8.0-149, ROCm 10.2.0, driver 7.1.3). Software of the runs that count (attempt 3
and the part C reruns): torch 2.16.0.dev20261125+rocm10.2 (nightly, HIP runtime 7.17.26434, the same as the
system's), cupy-rocm-7-0 14.2.0, transformers 5.17.0, Python 3.12.3 (`pip_freeze_MI300X_VF.txt`,
`env_MI300X_VF.txt`). Code: idx8-kernels 0317304 and df11-kernels 16f6f55, plus two changes made during the
session and committed after it in aabe3ef (below). Paid from AMD Developer Program credits: droplet up 23:12-23:53:39 UTC,
about 42 min, about $1.8 at $2.59/h (estimated from the list price; the bill was not read).

Predictions, written 2026-10-16: `PREDICTIONS.md`; their check is at its end.

## Correctness (part A, Qwen3-0.6B, and part H)

| check | result | file |
|---|---|---|
| device | warpSize 64, sharedMemPerBlock 65,536 | `run_MI300X_VF.log` (cupy probe) |
| idx8 v1 256, v2/v3/v4 512 (3 symbols), v4 512 4 tiles, v4 256 4 symbols | bit for bit, every unit | `bench_qwen3-0.6b_MI300X_VF_*.json` |
| idx8 v4 at 768 threads | stops before launch: 68,352 B > 65,536 B | `run_MI300X_VF.log` |
| idx8 FusedMatvecAny (kernel 4) against torch float64 | within tolerance, same bits on rerun, sign-flip mutant caught; at least 99.97% of outputs equal the float64 result rounded to BF16 | `fused_qwen3-0.6b_MI300X_VF_k4.json` |
| DF11 v2 11, v1 12, v2 12, v2 10 bits | bit for bit | [df11-kernels `cuda/results/mi300x/bench_qwen3-0.6b_MI300X_VF.json`](https://github.com/WeightLab/df11-kernels/blob/main/cuda/results/mi300x/bench_qwen3-0.6b_MI300X_VF.json) |
| DF11 fused v1, v2, v3 | within tolerance, same bits on rerun, mutant caught | [df11-kernels `cuda/results/mi300x/fused_qwen3-0.6b_MI300X_VF_v*.json`](https://github.com/WeightLab/df11-kernels/tree/main/cuda/results/mi300x) |
| wave64 mutants (lane = tid & 63, shuffles 64 wide), idx8 v4 and DF11 v2 | both caught (not bit identical) | `run_MI300X_VF.log` |
| H: fused variant 5 (pair 0 and 1, persistent and tiles) against variant 4, Qwen3-1.7B, without torch | identical, identity and sign mutants caught, 4 of 4 | `fused5_qwen3-1.7b_MI300X_VF_*.json` |
| H: DF11 fused variant 4 against variant 3, Qwen3-0.6B | identical, mutants caught | [df11-kernels `cuda/results/mi300x/fused4_qwen3-0.6b_MI300X_VF.json`](https://github.com/WeightLab/df11-kernels/blob/main/cuda/results/mi300x/fused4_qwen3-0.6b_MI300X_VF.json) |

## Speed (part B, Qwen3-8B, 38 units, 8,190,427,136 weights; fused: 37 units, 7,568,097,280 weights)

Decode, whole model, each run against a BF16 copy timed in the same run (`bench_qwen3-8b_MI300X_VF_*.json`):

| kernel | idx8 ms | BF16 copy ms | idx8 / copy | idx8 output GB/s |
|---|---|---|---|---|
| v3, 512 threads | 23.93 | 8.41 | 2.84 | 685 |
| v4, 256, 3 symbols | 33.63 | 8.45 | 3.98 | 487 |
| v4, 256, 4 symbols | 33.10 | 8.45 | 3.92 | 495 |
| v4, 512, 3 symbols | 19.83 | 8.44 | 2.35 | 826 |
| v4, 512, 3 symbols, 2 tiles | 19.31 | 8.38 | 2.30 | 848 |

The BF16 copy wrote 1,938-1,954 GB/s of output (1,939 before the 2026-11-26 review) (3.9 TB/s of traffic counting the read).

DF11 decoders, same model ([df11-kernels `cuda/results/mi300x/bench_qwen3-8b_MI300X_VF.json`](https://github.com/WeightLab/df11-kernels/blob/main/cuda/results/mi300x/bench_qwen3-8b_MI300X_VF.json)): v2 11 bits
20.97 ms, v2 12 bits 30.54 ms, v1 12 bits 29.20 ms; BF16 copy in that run 9.42 ms. Time DF11 v2 11 bits / time
idx8 v4 512 = 20.97 / 19.83 = 1.06 across the two runs; each against its own run's copy, 2.23 (DF11) and 2.35 (idx8).
The copy itself moved 8.38-9.42 ms between runs, so these two decoders are not separated by this session.
*Note 2026-11-26 (review):* sessions 1-3 suggest a fixed difference between the two bench scripts' copies, not drift:
DF11's `bench.py` copy 9.42 (session 1), 9.615 and 9.591 ms (session 3); idx8's 8.36-8.46 ms in 35 runs. So the
"each against its own run's copy" ratios compare different copies (not located).

Fused decode + matvec against torch's BF16 matvec (rocBLAS/hipBLASLt), all 37 units (`fused_qwen3-8b_MI300X_VF_k*.json`):

| kernel | fused ms | torch matvec ms | fused / matvec | plain v4 decode ms |
|---|---|---|---|---|
| idx8 kernel 2 | 13.42 | 6.87 | 1.95 | 17.87 |
| idx8 kernel 5 (variant 4) | 13.06 | 6.94 | 1.88 | 17.83 |
| idx8 kernel 4 (FusedMatvecAny) | 16.66 | 6.80 | 2.45 | 17.86 |
| DF11 fused variant 3 | 39.32 | 7.07 | 5.56 | (DF11 v2 18.59) |

## End to end (part C; 512-token prompt, 128 new tokens, greedy; `e2e_qwen3-*_MI300X_VF.json`)

ms per new token; tokens compared with the BF16 graph run.

| model | BF16 graph | idx8 v4 graph | idx8 fused (variant 4) graph | tokens |
|---|---|---|---|---|
| Qwen3-0.6B (*) | 7.83 | 9.04 (1.15x) | 9.88 (1.26x) | both equal to BF16 |
| Qwen3-1.7B (*) | 8.90 | 12.39 (1.39x) | 11.12 (1.25x) | both equal to BF16 |
| Qwen3-8B | 13.20 | 31.08 (2.35x) | 20.60 (1.56x) | v4 equal; fused first differs at step 81 |

(*) Tied embeddings: df11pack leaves the shared embedding/LM-head matrix raw, so in these two models that matrix
runs in BF16 and only the 28 layers are decoded. Qwen3-8B has every matrix compressed (36 layers, embedding, LM head).

GPU memory, Qwen3-8B: peak 16.73 GB (BF16 graph) against 2.36 GB plus 11.08 GB of compressed weights, 13.45 GB
(idx8 v4 graph).

The fused run's divergence at step 81 is the near-tie that Result 16 (README) measured on NVIDIA for the same
model, prompt and step: the fused kernel is within tolerance but not bit-identical to the BF16 matvec, so a
near-tie can flip. Not re-measured here (no logits were saved in this session).

## How the session went

*Note 2026-11-26 (review):* the commit field of `e2e_qwen3-{0.6b,1.7b,8b}_MI300X_VF.json` says 0317304, but part C ran
with aabe3ef's runtime.py (as the README's pin table says).

*Note 2026-11-26 (review):* part H's persistent grid already showed the CU-count bug fixed after session 2 (fac0b41):
`fused5_qwen3-1.7b_*_persistent.json` took 37.86 and 33.03 ms against 1.26 and 1.15 ms with tiles. Part H was read for
correctness only, and the symptom was missed here.


1. The image has ROCm 10.2 and no torch. torch 2.13.0+rocm7.1 from download.pytorch.org was installed first.
   **Attempt 1** (`attempts/attempt1_stdout.txt`): idx8 and DF11 decoders bit for bit; every torch-using step
   aborted in `hipGetDeviceCount` ("hipApiName has non-null function pointer ... first instance"): two HIP runtimes
   in one process, torch's 7.1 and the system's 7.17 that cupy linked. Part H (no torch) passed.
2. **Attempt 2** (`attempts/attempt2_stdout.txt`): cupy pointed at torch's libraries by `LD_LIBRARY_PATH`; hiprtc 7.1
   then compiled with ROCm 10.2's headers (`__builtin_amdgcn_s_cluster_barrier` undeclared), so every kernel
   failed to compile. **Script bug found here:** the CHECK lines read the JSON files attempt 1 had left, and printed
   `True` for decoders that had just crashed. Stopped; `pod/run_mi300x.sh` now deletes each part's result files
   before running it, and takes the venv from `VENV`. Attempt 1's files are kept in `attempts/attempt1_results/`.
3. **Attempt 3** (`attempts/attempt3_stdout.txt`, `run_MI300X_VF.log`): torch nightly for ROCm 10.2 in a second
   venv; one HIP runtime. A, B and H passed; C failed before any kernel ran: `KeyError('model.embed_tokens.luts')`.
   `runtime.py` assumed the embedding and LM head were always compressed; df11pack leaves a tied one raw. Not a GPU
   problem: the predictions picked two tied-embedding models that the runtime had never run.
4. `runtime.py` fixed (a raw tied embedding is loaded as BF16 and the LM head tied to it); C rerun on both models,
   both pass. The failed C files are in `attempts/attempt1_results/` (`e2e_*_failed.json`).
5. Qwen3-8B end to end added (not in the predictions), so that every matrix is decoded. Its first launch died with
   the ssh session after the download (only `bash -c` had been detached, not the pipe to `tee`); relaunched from a
   script (`pod/run_mi300x_e2e8.sh`), `attempts/e2e_qwen3-8b_stdout.txt`.

Other notes: the image's ufw rate-limits ssh (`22/tcp LIMIT`), which refused connections during polling; one
multiplexed ssh connection avoids it. `gpu_monitor_MI300X_VF.txt` has 4 samples only, taken during part H (23:34:25-23:34:40; 1,550-2,100 MHz, 198-237 W;
"is empty" before the 2026-11-26 review): `rocm-smi --csv` prints nothing on ROCm 10.2 (deprecated since 10.1), so
**no GPU clocks or power were recorded during the part B timings** (NORMS 1.4 not met for
this session; the monitor needs `amd-smi` before the next AMD session).
