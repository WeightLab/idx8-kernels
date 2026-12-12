# idx8-kernels/cuda

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

**Moved 2026-10-04:** until then this was the repository `idx8-decode`; it is now the CUDA folder of idx8-kernels, next to `../intel`. Its history came along, so the commit hashes cited here are in this repository's log. The scripts in `pod/` are kept as they ran. The 8 written before the move (`run.sh`, `run14b.sh`, `run_families.sh`, `run_families_fix.sh`, `run_night.sh`, `run_night_fix.sh`, `run_phi4.sh`, `run_phi4_fix.sh`) expect the old layout on the pod (`idx8-decode/`, `df11-new-decoders/`, `mantissa_compression/`, `df11pack/` side by side), so to rerun one, upload this folder under its old name; the later ones use `idx8-kernels/`.

Does the idx8 index decode faster than DFloat11's? A GPU kernel that decodes
[df11pack](https://github.com/WeightLab/df11pack)'s `--index idx8` files, and a
benchmark against the official DF11 kernel on the same weights.

Both formats hold the same Huffman-coded exponents, DF11 lookup tables and raw
sign/mantissa bytes; only the index differs:

- **DF11** (`gaps` + `output_positions`): 5 bits per 64-bit window of bitstream,
  decoded in two passes with a block-wide prefix sum.
- **idx8** (from [bf16-exponent-compression](https://github.com/ArnauFerma/bf16-exponent-compression)): one u8 length per block of 64
  weights, a u32 base per 32 blocks, and an escape table for the rare overlong
  block. One pass; each thread finds its start with a warp prefix sum.

On Qwen3-8B idx8 files are 0.66% smaller. We found no measurement of which
decodes faster on the same data; this repo measures it.

## Tested on (updated 2026-11-26)

Only these combinations were tested; each result below names its files.

| what | models | GPUs |
|---|---|---|
| idx8 decode, bit for bit against the source | Qwen3-0.6B, 8B, 14B; DeepSeek-R1-Distill-Llama-8B; Mistral-Nemo-Instruct-2407; Phi-4-reasoning-plus | A40 (Result 1), A100 SXM, H100 PCIe, L40S |
| idx8 decode v3 and v4, bit for bit (Result 13) | Qwen3-8B | H200 |
| fused decode + matvec (kernel 2; variant 4, the default since 2026-09-29) | Qwen3-8B; DeepSeek-R1-Distill-Llama-8B (variant 4: Llama on the A40 and RTX A6000; Qwen3-8B and Llama on the H200; Qwen3-8B on the RTX 6000 Ada) | A100 SXM, A40, L40S, RTX A6000, H200, RTX 6000 Ada |
| fused variant 5, bit-identical to variant 4 (Result 15) | DeepSeek-R1-Distill-Llama-8B, Qwen3-8B | H200 |
| idx8 decoders v1-v4 (HIP), bit for bit, and FusedMatvecAny within 2^-8 (Result 17) | Qwen3-0.6B | AMD Radeon Vega iGPU (gfx90c, Ryzen 5 5500U) |
| idx8 v1-v4 and DF11 decoders bit for bit, fused kernels, variant 5 = 4, runtime end to end (Result 19); v4 `g`, `d`, `gd`, `h`, `gh` and DF11 v2 at 9-12 table bits bit for bit (Results 20-21) | Qwen3-0.6B, 1.7B, 8B | AMD Instinct MI300X (VF) |
| fused, any width a multiple of 64 (FusedMatvecAny) | Mistral-Nemo-Instruct-2407; Phi-4-reasoning-plus; DeepSeek-R1-Distill-Llama-8B | A40, RTX A6000 |
| idx8 decode (v4 at 256 threads, v3), bit for bit (`results/gtx1050ti/SESSION.md`, 2026-10-26) | Qwen3-0.6B | GTX 1050 Ti (compute capability 6.1) |
| decode_idx8_v4s3 inside the WeightLab/dfloat11 clone (now [dfloat11-weightlab](https://github.com/WeightLab/dfloat11-weightlab); branch idx8) in ComfyUI: image equal to the BF16 reference pixel for pixel ([df11-kernels `cuda/results/gtx1050ti_comfyui/SESSION.md`](https://github.com/WeightLab/df11-kernels/blob/main/cuda/results/gtx1050ti_comfyui/SESSION.md), 2026-10-26) | Lumina-Image-2.0, Anima Turbo v1.1 | GTX 1050 Ti |
| runtime end to end, tokens against BF16 | Qwen3-8B, Qwen3-30B-A3B, DeepSeek-R1-Distill-Llama-8B, Mistral-Nemo (decode first on the L40S, fused on the A40), Phi-4-reasoning-plus (RTX A6000); Qwen3-8B and Llama-8B on the H200, Qwen3-8B on the RTX 6000 Ada (Result 14) | A100 SXM, A40, L40S, RTX A6000, H200, RTX 6000 Ada |

All with batch size 1, one GPU, transformers 5.17.0, and torch 2.9.1 up to 2026-09-29, 2.12.0 in the H200 and RTX 6000 Ada
sessions, 2.14.1 on the GTX 1050 Ti, 2.16.0.dev (nightly, ROCm 10.2) on the MI300X, none on gfx90c (the versions the pod scripts pin; each session's `pip_freeze_*.txt` or
SESSION.md has the rest). What we expect beyond this, not tested: the decode is exact on any model df11pack compresses, since
the format does not depend on the architecture, and on other GPUs the kernels compile for (it was exact on every GPU above,
compute capability 6.1 to 9.0, one AMD wave64 iGPU and the MI300X). The fused runtime also needs input widths
that are multiples of 64, and a model whose linear layers have no bias; the runtime
takes module names from the compressed model's pattern_dict, and was run on the Qwen3,
Llama, Mistral and Phi-3 (Phi-4) layouts. Speed depends on the GPU (measured, idx8 v4 decode with 3 symbols per lookup;
DF11 kernel time / idx8 time, or output rate where noted): 1.98x on an A100 (Qwen3-8B, 768 threads, Result 7), 2.04x by
output rate on an H200 (Qwen3-8B, 256 threads, Result 13), 1.45-1.47x on a GTX 1050 Ti (Qwen3-0.6B, 256 threads, Result
18), 0.98x on an L40S (Llama-8B, Mistral-Nemo, Phi-4, 768 threads, Result 10). Per token, the fused runtime with a CUDA graph
took 0.88x the time of BF16 with a graph on the L40S (Llama-8B, Result 10) and 0.94x on the RTX 6000 Ada (Qwen3-8B, Result
14), and more on the A40 (1.12x, Qwen3-8B, Result 8), the A100 (1.92x, Qwen3-8B, Result 9) and the H200 (1.69-2.06x,
Qwen3-8B and Llama-8B, Result 14). Measure on yours.

Found a problem, or a number that does not match? Please tell us: `../REPORTING.md` says
what helps.

## Files

- `units.py`: reads df11pack units, plus a CPU reference of the idx8 kernel;
  `test_units.py` checks it against real units.
- `kernels.py`: the idx8 decode kernels (v1-v4; one unit, several units in one
  launch, or chosen rows), the official `decode.ptx` launched as `dfloat11`
  0.5.0 launches it, and the fused decode + matvec kernels (FusedMatvec2 variants 2-5,
  FusedMatvecAny, FusedMoE).
- `bench.py`: decodes every unit with both kernels, checks both against the source
  bit for bit, and times them (CUDA events, median of 20 runs).
- `pod/run.sh`: the whole run on a rented GPU, compression included.
- `m4.py`: the lossy idx8 + 4-bit mantissa variant (round, repack, CPU decode);
  `test_m4.py` checks it. `sizes.py`: bits per weight of each variant.
  `speed.py`: BF16 generation speed and per-format estimates.
  `pod/run14b.sh`: the Qwen3-14B run (Result 2).
- `runtime.py`: runs a model from compressed weights (sync, pipelined, cached);
  `e2e.py` times generation against BF16, `diag.py` profiles one step.
  `pod/run_e2e.sh`: the dense end-to-end run (Result 3).
- `arch/qwen3-moe.toml`: df11pack definition with one unit per expert;
  `pod/run_moe.sh` runs the MoE test (Result 4).
- `pod/run_speed.sh`: the A100 runs of Results 5 (`STEP=rows`) and 6 (`STEP=v3`).
- Fused experts: `kernels.py` `FusedMoE`, `tiny_model.py --moe`, `pod/run_next.sh`.
- m3: `m3.py` (format, encoder, CPU decoder; `test_m3.py`), `kernels_m3.py`,
  `bench_m3.py`, `pod/run_m3.sh`.
- Result 8: `kernels.py` `FusedMatvec2`, `runtime.py` `fused=`, `tiny_model.py`
  (a random 2-layer Qwen3 for smoke tests), `pod/run_fused.sh`.
- Result 7: kernel v4 (`kernels.py`, `units.multi_lut`), the CUDA-graph loop
  (`e2e.py` `measure_graph`, checked on the CPU by `test_e2e_loop.py`),
  `bench_parts.py` (decode without the write-out, cuBLAS matvec, copy bandwidth),
  `bench_fused.py` (the fused prototype); `pod/run_v4.sh` and `pod/run_v4_graph.sh`.
- Result 10: `pod/run_families.sh` and `pod/run_families_fix.sh` (three more families),
  `time_fused_phases.py` with `kernels.py` `fused_matvec2_probe_idx8_v4` (where the fused
  kernel's time goes, without GPU counters), `make_prompt_text.py` (the prompt text).
- From 2026-10-16 (Results 13-18): `port_check.py` (compiles the kernels for NVIDIA and AMD
  without a GPU), `hostref.py` (host BF16 reference when torch cannot run; `test_hostref.py`),
  `logits_gap.py` and `logits_gap_analysis.py` (teacher-forced logit comparison;
  `test_logits_gap.py`), `warp_loop_model.py` (CPU model of the fused kernel's decode loop),
  `test_h5_schedule.py` and `test_h5_pair.py` (variant 5's tile schedule and paired lookups,
  re-written in Python), `pod/run_ncu.sh`, `pod/ncu_check.sh`, `pod/watch_pod.sh`,
  `pod/hf_fetch.py`, `pod/cublas_bf16.py`, `pod/run_extras*.sh`, `pod/run_hopper.sh`,
  `pod/run_c0c1.sh`, `pod/run_mi300x.sh`, `pod/run_gtx1050ti*.sh`.
- `AMD.md`: what running on AMD takes, and the gfx90c status. (`WRITEUP.md`, an unreviewed draft account of Results
  1-8, was removed on 2026-12-12 before publication; it is in the history.)
- `kattr.py`: registers, shared memory and resident blocks per compute unit of the decode and fused kernels on the
  GPU it runs on (used in `results/mi300x2/`, `kattr_*.json`).
- `results/df11_fused/`: the fused DF11 kernel tried on standard DFloat11 files (2026-09-28).
- `results/`: the measurements. `results/SESSION_OUTPUTS.md` is a transcription
  of terminal output that was printed on the pods but not saved as files.

## Result (2026-09-25): idx8 decodes 3.4% faster than DF11, bit for bit

Qwen3-8B, all 38 units (8.19 billion weights), NVIDIA A40, compressed by df11pack
both ways on the pod. Both kernels decode every unit back to the source weights
bit for bit. Times are CUDA-event medians of 20 runs.

| kernel | total decode | output throughput | vs DF11 |
|---|---|---|---|
| DF11, official `decode.ptx` | 68.9 ms | 237.7 GB/s | — |
| idx8 v1 | 170.4 ms | 96.1 GB/s | 0.40× |
| **idx8 v2** | **66.7 ms** | **245.7 GB/s** | **1.034×** |

idx8 files are also 0.66% smaller. v2 is faster on the embedding and `lm_head`
units (622M weights each, 1.11–1.15×) and level with DF11 on the layers (0.92–1.04×).

**What v1 → v2 changed:** v1 read each thread's sign/mantissa bytes during the
decode, 64 bytes apart across a warp, so every load was 32 separate transactions.
v2 stages only the exponent symbols (bytes) in shared memory and reads the
sign/mantissa bytes in the coalesced write-out, as the official kernel does. That
also halves the shared memory per block. v2 is 2.6× faster than v1. It runs 256
threads per block; it was compared with 128, but that run's output was not saved.

**Limits:** one GPU architecture (Ampere). The DF11 kernel is the official build,
launched exactly as `dfloat11` 0.5.0 launches it; it was not re-tuned. Data:
`results/qwen3-8b_NVIDIA_A40.json` (v1) and `..._v2.json`. The pod log,
`results/pod_run_A40.log`, is saved for the v1 run only.

## Result 2: Qwen3-14B on an H100 PCIe

idx8 decodes **15.4% faster than DF11** (64.1 ms against 74.0 ms for the whole
model; on the A40 it was 3.4%), bit for bit. Four mantissa bits + idx8 put the
weights in 49% of BF16 (14.5 GB) at +0.07% perplexity, better than INT8 (+0.26%)
and FP8 (+0.27%). All compressed formats are about 2.5× slower than plain BF16 at
batch 1, estimated, because the whole model is decompressed per token. Details,
and a check of each prediction made before the run: `results/RESULTS_qwen3-14b.md`.

## Result 3: measured end to end, and where the limit is

Qwen3-8B generating on an A40 (batch 1, greedy, 512-token prompt, 128 new tokens),
with the weights compressed on the GPU and each unit decompressed just before use
(`runtime.py`, `e2e.py`). Every configuration produced exactly the BF16 tokens.

| configuration | ms/token | GPU memory, weights + rest |
|---|---|---|
| BF16 (control) | 35.4 (41.1 in the second run) | 16.5 GB |
| DF11 | 105.6 | 11.2 + 3.4 GB |
| idx8 | 100.2 | 11.1 + 3.4 GB |
| idx8, pipelined (decode k+1 during k) | 99.6 → **93.4** with stream priorities | 11.1 + 3.4 GB |
| idx8, pipelined, 4.1 GB decompressed cache | 79.4 | 8.3 + 7.5 GB |
| idx8, pipelined, 8.2 GB decompressed cache | 67.4 | 5.7 + 11.3 GB |

Why pipelining barely helps here (`diag.py`, profiler timeline of one step,
`results/diag.json`): decompression and compute do overlap completely, but the
decode kernels then take 91 ms instead of 59, so the two compete for the GPU. We
first read this as a memory-bandwidth limit (per token: 11.1 GB in, 16.4 GB of
BF16 out and read back, 44 GB at the 560-600 GB/s measured on this A40, a floor of
73-78 ms; the bandwidth figures are in `results/SESSION_OUTPUTS.md`, a
transcription of terminal output). Result 5 corrects that: on an A100, with 3× the
bandwidth, the decode kernel takes about as long as here, so it is limited by computation, not memory.
The two halves compete for the SMs.

A cache trades memory for speed almost linearly. In total GPU memory (compressed
weights + the rest, `results/e2e_Qwen3-8B_NVIDIA_A40_priority.json`) no cache took
14.5 GB, a quarter of the model cached 15.8 GB and half 17.0 GB, against 16.5 GB
for BF16: it crosses BF16 near 40%. These cache rows were measured with a runtime
that also allocated working buffers for the cached embedding and LM head, about
2.5 GB never used; the runtime now allocates buffers only for uncached units. The
rows have not been re-measured (that needs a GPU run).

The bandwidth floor still holds once the kernel is fast enough: past it, the only
way down is not to write the BF16 weights at all, and decompress inside the
matmul, reading 11.1 GB per token instead of 16.4.

## Result 4: mixture of experts, only the routed experts decompressed

Qwen3-30B-A3B on an A100 SXM 80 GB, same test as Result 3. Compressed by df11pack
with `arch/qwen3-moe.toml`: one unit per expert (6,144 of them), plus attention,
embedding and LM head. The runtime decompresses only the 8 experts the router
picks per layer, optionally keeping recent ones in an LRU cache. Its expert loop
is transformers' "eager" one, so the control is BF16 with eager experts.
Every configuration produced exactly the control's tokens.

| configuration | ms/token | vs control | GPU memory, total |
|---|---|---|---|
| BF16, eager experts (control) | 192.2 | 1.00× | 61.2 GB |
| BF16, default `grouped_mm` experts (speed only) | 64.3 | 0.33× | 61.2 GB |
| idx8, routed experts only | 223.9 | 1.17× | 42.5 GB |
| idx8, pipelined | 226.1 | 1.18× | 42.5 GB |
| idx8 + 6.1 GB expert cache (45% hits) | 197.3 | 1.03× | 48.6 GB |
| idx8 + 15.3 GB expert cache (67% hits) | 183.8 | 0.96× | 57.7 GB |

On the same expert loop, compression costs 17% instead of the dense model's 2.8×,
because a token touches about 3.3 B of the 30.5 B weights. With a 15 GB cache it is
4% faster than the control while still using less memory. That last gap is most
likely the loop, not the compression: the runtime reads the routed experts to the
host once per layer, while transformers' eager loop synchronises once per expert
(not measured separately). Hit rates include the prefills, which touch every expert.

The real bar is the default `grouped_mm` path: 64 ms, 3.0× faster than the control and
3.5× faster than idx8 without a cache. Both eager loops are bound by launches and host synchronisation, not by decompression.
Beating it needs the runtime to feed grouped_mm too: decompress the routed experts
without a host round trip and run them as one grouped matmul.
Predictions made before the run, and how they fared: `results/PREDICTIONS_qwen3-30b-a3b.md`.

## Result 5: kernel work, measured on an A100 SXM 80 GB

Two new kernels (`kernels.py`), each checked at load time against the existing one:

- `decode_idx8_rows`: decodes only the embedding rows of the tokens in the batch.
  idx8 can start at any row when a row is a whole number of superblocks (32
  blocks of 64 weights): Qwen3-8B's 4,096 and Qwen3-30B-A3B's 2,048 are. For
  other hidden sizes (Qwen3-14B: 5,120) the runtime decodes the whole embedding.
- `decode_idx8_multi`: decodes several units in one launch, picked by indices
  that stay on the GPU. For a MoE layer the indices are the router's top-k, and
  the experts land in transformers' own layout, so its default `grouped_mm`
  forward runs unchanged, with no host round trip.

| model | configuration | ms/token | vs BF16 | GPU memory |
|---|---|---|---|---|
| Qwen3-8B | BF16 (control) | 39.3 | 1.00× | 16.5 GB |
| | idx8, whole embedding decoded | 76.0 | 1.93× | 14.5 GB |
| | idx8, embedding rows only | 71.9 | 1.83× | 13.2 GB |
| | idx8, rows, pipelined | **63.2** | **1.61×** | 13.2 GB |
| Qwen3-30B-A3B | BF16, default `grouped_mm` (control) | 67.3 | 1.00× | 61.2 GB |
| | idx8, routed experts, one launch per layer | 81.0 | 1.20× | 43.1 GB |
| | the same, pipelined | **79.8** | **1.19×** | 43.1 GB |

Every configuration produced exactly the control's tokens. The MoE was 3.3× slower
than this control with the per-expert loop (Result 4); now it is 1.19×.
Pipelining helps on the A100 (12% on the 8B), where BF16 is bound by Python
overhead and leaves the GPU idle part of each step.

Where the time goes (profiler, one step; per-kernel times in
`results/SESSION_OUTPUTS.md`, a transcription of terminal output): the 8B's decode
kernels take 52.6 ms for 7.57 B weights (36 layers and the LM head), about 480 GB/s of traffic
(1.35 bytes read and 2 written per weight), a quarter of what the A100 can move;
on the A40, with a third of the bandwidth, they took 59 ms. The kernel is bound by
computation, so the next gain is in the kernel itself, not in scheduling around it.
On the MoE, a step spends 15.2 ms in the 48 expert launches and 11.3 ms decoding
attention and the LM head, against about 23 ms of compute (`compute_busy_ms` in
`results/diag_moe.json`). That file's first row, "all cached (compute only)", is
not compute only: the runtime caches no unit of a MoE model, so it decodes like the
others (`diag.py` now skips that row for MoE models). Its `step_ms` times one
`model()` call outside `generate`, not the per-token time of `e2e.py`.

## Result 6: a faster kernel (v3), A100 SXM 80 GB

What limited the decoder was work per weight, not memory (Result 5). Three changes:

- The block size is a compile-time 64, not a runtime value: the write-out no
  longer divides per weight. It also writes four weights per 8-byte store.
- v3: each thread keeps its bitstream in a 64-bit register and loads a word only
  every dozen or so symbols. It decodes with a 4,096-entry table (`units.py`
  `fast_lut`) that gives symbol and length in one lookup, and walks DF11's tables
  only for codes longer than 12 bits (under 0.1% of Qwen3-8B's stream).
- 512 threads per CUDA block (swept 256 to 1,024 in `results/kernel_v3/`; 128 was
  tried only before the write-out change, in `results/SESSION_OUTPUTS.md`).

Whole Qwen3-8B decoded once, kernel time only, bit for bit against the source
(`bench.py`, `results/kernel_v3/`; the "as in Results 1-5" row is from before
the write-out change and is in `results/SESSION_OUTPUTS.md`, a transcription):

| kernel | ms | vs DF11 |
|---|---|---|
| DF11 (official) | 60.5 | 1.00× |
| idx8 v2, as in Results 1-5 | 59.6 | 1.02× |
| idx8 v2, new write-out | 45.3 | 1.34× |
| **idx8 v3, 512 threads** | **36.7** | **1.65×** |

*Correction, 2026-09-27:* the "vs DF11" column divides every row by one DF11 time
(60.5 ms, from the v2 256-thread run). Each run timed DF11 again; against the DF11
of its own run the rows are 1.03x (59.59 / 61.26 ms, `results/SESSION_OUTPUTS.md`),
1.32x (45.26 / 59.80 ms, `..._v2_t512_x2.json`) and 1.66x (36.74 / 61.03 ms,
`..._v3_t512_x1.json`).

*Correction, 2026-10-04:* `units.fast_lut`, the 12-bit table behind v3 and v4 (and
`multi_lut`), was wrong for some DF11 tables. It decoded each 12-bit window followed by
zeros, assuming a prefix code decodes the same whatever follows it; after a code longer
than 12 bits the zeros can reach a position the official encoder fills with a leftover
byte, and return a wrong short code. Found in ../intel (its RESULTS section 5) on a
synthetic unit with large exponents (`testdata/`), where v3/v4 got 821 of 131,072 weights
wrong. Fixed the same day: an entry is kept only if all 16 values of the next 4 bits give
the same symbol within the first two tables; `test_units.LargeExponents` fails on the old
version. No result in this README is affected: every GPU run here checked its output
against the source bit for bit, and the fixed table equals the old one on every unit of the
Qwen3-0.6B and Qwen3-8B files measured here (0 entries differ).

v3 at 256 threads was *slower* than v2 (66.9 ms) before the write-out change
(`results/SESSION_OUTPUTS.md`); the thread count matters more than anything else here.

End to end (same test as before, tokens identical to the control in every row):

| model | configuration | ms/token | vs BF16 | GPU memory |
|---|---|---|---|---|
| Qwen3-8B | BF16 (control) | 37.1 | 1.00× | 16.5 GB |
| | idx8 v2, pipelined | 50.8 | 1.37× | 13.2 GB |
| | **idx8 v3, pipelined** | **47.9** | **1.29×** | 13.3 GB |
| Qwen3-30B-A3B | BF16, `grouped_mm` (control) | 60.3 | 1.00× | 61.9 GB |
| | idx8 v2, pipelined | 75.0 | 1.24× | 43.1 GB |
| | idx8 v3, pipelined | 75.0 | 1.24× | 43.2 GB |

On the MoE the faster kernel changes nothing end to end. A profiled step spends
37 ms on the GPU (16.7 ms decoding, down from 26.5 with v2), out of 75: the rest
is Python and kernel launches, about 5,000 per step (profiles in
`results/SESSION_OUTPUTS.md`, a transcription). ~~The next gain there is in
launch overhead (CUDA graphs, fewer launches), not in decompression.~~ 2026-09-27:
the MoE step cannot be captured as a CUDA graph with transformers' `grouped_mm`
experts on this setup (Result 7); fewer launches remain untried.

## Result 7: v4, CUDA graphs and a fused prototype, A100 SXM 80 GB

One session, 2026-09-26/27; its log, what failed and why, and the check of every
prediction are in `results/v4/` (`SESSION.md`, `PREDICTIONS.md`). Everything below
is measured, bit for bit against the source unless said otherwise.

**Kernel v4** decodes up to three symbols per lookup: `units.multi_lut` maps the next
12 bits of the stream to the codes that lie wholly inside them (2.89 symbols per
lookup on 280 sampled Qwen3-8B blocks, a CPU count: `lookups.py`, `results/lookups.txt`). Whole Qwen3-8B, DF11 timed in the
same run (`results/v4/bench_*.json`):

| kernel | idx8 | DF11, same run | DF11 / idx8 |
|---|---|---|---|
| v3, 512 threads | 38.80 ms | 63.11 ms | 1.63× |
| v4, 3 symbols, 512 threads | 32.45 ms | 62.79 ms | 1.93× |
| **v4, 3 symbols, 768 threads** | **31.99 ms** | 63.23 ms | **1.98×** |
| v4, 4 symbols, 512 threads | 38.27 ms | 63.34 ms | 1.66× |

Four symbols need a 64-bit table, twice the shared memory, and lose. Both DF11 and v3
ran about 5% slower than in Result 6, on another pod; compare within a row.

**Where a decode's time goes** (`bench_parts.py`, `results/v4/parts_qwen3-8b_A100-SXM4.json`):
v4 without the BF16 staging and write-out takes 15.57 ms instead of 30.19 ms, so the
write-out is 48% of the decode (v3: 40%). The cuBLAS batch-1 matvec on the same
38 units' shapes takes 11.98 ms; device-to-device copy moves 1,761 GB/s.

**End to end with CUDA graphs**, Qwen3-8B (batch 1, 512-token prompt, 128 new tokens;
`results/v4/e2e_Qwen3-8B_NVIDIA_A100-SXM4-80GB.json` and `..._graph.json`). The graph
rows use `measure_graph`: a static KV cache and one decode step replayed per token.

| configuration | eager `generate` | CUDA graph | GPU memory, graph run |
|---|---|---|---|
| BF16 | 39.77 ms/token | **16.71** | 16.7 GB |
| idx8 v3, pipelined | 51.23 | 48.93 | 13.4 GB |
| idx8 v4, pipelined | 50.07 | **44.27** (2.65× BF16) | 13.4 GB |
| idx8 v4, not pipelined | | 44.96 | 13.4 GB |

Every idx8 row gives exactly its control's tokens (the eager BF16 control, or the BF16
graph run for graph rows). The BF16 graph run itself departs from eager `generate`
at token 81 of 128; we did not look into why. Most of eager BF16's 39.8 ms is spent
outside the GPU. Once the graph removes that, an idx8 token costs its decode on top
of the matmuls, and pipelining adds nothing (44.96 against 44.27 ms). Our reading,
not profiled: the decoder fills the SMs, so it is now the limit.

Qwen3-30B-A3B (rows in `results/v4/run.log` only; `SESSION.md` says why): eager
control 63.77 ms/token, idx8 v3 pipelined 76.16, v4 pipelined 78.24, tokens identical.
Its decode step cannot be captured as a graph: `torch._grouped_mm` (torch 2.9.1, A100)
makes a synchronising call, BF16 or compressed alike.

**Fused decode + matvec, a prototype** (`kernels.py` `fused_matvec_idx8_v4`,
`bench_fused.py`, `results/v4/fused_qwen3-8b_A100-SXM4_t512.json`). Each thread
decodes a block as v4 does, then multiplies it with its 64 activations; nothing is
written to global memory but the outputs. On the 36 layers and the LM head (7.57 B
weights): **29.22 ms**, against 11.90 ms for the cuBLAS matvec (2.46× slower) and
43.18 ms for a v4 decode followed by the cuBLAS matvec (1.48× faster). Its largest
error is 1.6e-7 of the largest output, against a float64 reference from the source
weights; cuBLAS' own (BF16 output) is 1.6e-3 to 3.4e-3; a sign-flip mutant is caught.
It is not in the runtime: rows are summed with fp32 `atomicAdd`, so the result is
not reproducible bit for bit from run to run. It had one optimisation round.
*Correction, 2026-09-27 (review):* the timed function for this prototype also zeroed
the output, exported it through DLPack and converted it to float64 on every call, so
29.22 ms overstates the kernel by an amount not measured (`bench_fused.py` now times
the zeroing and the launch only).

## Result 8: the fused decode + matvec in the runtime, A40

2026-09-27, on an NVIDIA A40 (not repeated on the A100 yet); session log and
prediction check in `results/fused/` (`SESSION.md`, `PREDICTIONS.md`).

`kernels.py` `fused_matvec2_idx8_v4` is the Result 7 prototype made usable: one
launch per matrix, each CUDA block holding whole rows and summing them in a fixed
order, BF16 out. With `runtime.py` `fused=2`, a one-token step runs every linear
layer this way and never writes the BF16 weights; the prompt still decodes whole
units. Qwen3-8B, 36 layers + LM head (`results/fused/fused_qwen3-8b_A40_k*.json`):

| | time | vs cuBLAS matvec, same run |
|---|---|---|
| cuBLAS BF16 matvec | 29.49 ms | 1.00× |
| fused, kernel 2 (runtime) | **33.61 ms** | 1.14× |
| fused, Result 7 prototype (timed with extra per-call work, see Result 7) | 32.23 ms | 1.10× |
| v4 decode, then cuBLAS | 82.51 ms | 2.80× |

Kernel 2 gives the same bits on every run, and at least 99.98% of its outputs equal
the float64 result rounded to BF16; cuBLAS' outputs do so for 78.5% on the worst
unit. A sign-flip mutant is caught. A variant decoding in chunks of 8 (`fused=3`,
less shared memory) was slower: 55.99 ms.

End to end, same test as Result 7 (`results/fused/e2e_Qwen3-8B_NVIDIA_A40.json`):

| configuration | ms/token | vs BF16, same loop | GPU memory |
|---|---|---|---|
| BF16, eager `generate` | 40.14 | 1.00× | 16.5 GB |
| BF16, CUDA graph | 34.28 | 1.00× | 16.7 GB |
| idx8 v4 decode, pipelined, graph | 88.40 | 2.58× | 13.4 GB |
| **idx8 fused, graph** | **38.47** | **1.12×** | 13.4 GB |
| idx8 fused, eager `generate` | 48.39 | 1.21× | 13.3 GB |

All 128 tokens of every idx8 row equal its control's (the BF16 graph run, or eager
BF16). On the A40 the fused runtime is 2.3× faster than decoding the weights first,
and 12% slower than BF16 in 80% of its GPU memory. The A40 has about a third of the
A100's memory bandwidth (0.7 against 2.0 TB/s, specifications); our hypothesis is
that this slows BF16 more than the fused kernel, which is limited by its decoder.
~~The fused runtime has not been measured on the A100 yet.~~ Measured 2026-09-28: Result 9.

**Mixture of experts** (status 2026-09-28: measured on Qwen3-30B-A3B, Result 9). `kernels.py` `FusedMoE` runs the routed experts
of a one-token step fused, picked on the GPU from the router's output, so the step
never calls `grouped_mm` and can be captured as a CUDA graph. At load the runtime
checks layer 0's first and last expert against float64 products of the decoded
weights. So far it has run only on a random 2-layer MoE with Qwen3-30B-A3B's expert
shapes (hidden 2,048, expert width 768) but 16 experts, 4 per token, where every path gave the BF16 control's tokens (`results/next/SESSION.md`);
the Qwen3-30B-A3B and A100 runs (`PART=full bash pod/run_next.sh`, done 2026-09-28: Result 9), with their
predictions already in `results/next/PREDICTIONS.md`.

## Result 9: the fused runtime on the A100, dense and mixture of experts

2026-09-28, A100 SXM4 80 GB; session log `results/next/SESSION.md`, predictions and their
check `results/next/PREDICTIONS.md` (8 of 10 right). Same test as Results 7 and 8:
512-token prompt, 128 new tokens, greedy.

Fused kernel 2 alone (Qwen3-8B, 36 layers + LM head, `results/next/fused_qwen3-8b_A100-SXM4_k2.json`):
30.41 ms against 11.79 ms for the cuBLAS BF16 matvec (2.58x); 1.41x faster than v4
decode then cuBLAS; the same bits on every run; at least 99.98% of outputs equal to the
float64 result rounded to BF16 (cuBLAS: 78.5% on the worst unit).

End to end (`results/next/e2e_Qwen3-8B_A100-SXM4.json`, `e2e_Qwen3-30B-A3B_A100-SXM4.json`):

| model | configuration | ms/token | GPU memory |
|---|---|---|---|
| Qwen3-8B | BF16, eager (control) | 38.24 | 16.5 GB |
| | BF16, CUDA graph | 16.88 | 16.7 GB |
| | idx8 v4 pipelined, graph | 44.37 | 13.4 GB |
| | **idx8 fused, graph** | **32.40** | 13.9 GB |
| | idx8 fused, eager | 47.58 | 13.9 GB |
| Qwen3-30B-A3B | BF16, eager experts (control) | 63.50 | 61.9 GB |
| | idx8 v4 pipelined | 75.34 | 43.2 GB |
| | idx8 fused experts, eager | 69.00 | 43.2 GB |
| | **idx8 fused experts, graph** | **23.06** | 43.3 GB |

- Qwen3-8B: the fused graph run takes 1.92x the BF16 graph run's time, in 83% of its
  memory, and is 1.37x faster than idx8 decoding first. On the A40 (Result 8) it was
  1.12x BF16: the A100's 2.0 TB/s (specification) helps BF16 more than the fused kernel, which is
  limited by decoding (the A40 hypothesis of Result 8, consistent with this).
  Tokens: the fused runs first differ from their reference at token 81 of 128, as the
  BF16 graph run does from eager BF16 (sums rounded in another order; a near tie).
- Qwen3-30B-A3B: every idx8 row gives exactly the eager control's 128 tokens. The fused
  graph run is 2.75x faster than the eager BF16 control in 70% of its memory. It is not
  compared with a BF16 graph run: the BF16 MoE step (grouped_mm) cannot be captured
  (Result 7), and transformers' faster BF16 expert path (`grouped_mm`, 60.3 ms/token on an A100
  SXM in Result 7, another session) is not graph-captured either.

## Result 10: three more families, and where the fused kernel's time goes, L40S

2026-09-28, NVIDIA L40S 48 GB (no A40 was available); session log
`results/families/SESSION.md`, predictions and their check `results/families/PREDICTIONS.md`
(4 right, 1 half, 5 wrong; the misses are kept there with their causes).

Correctness (`results/families/bench_*_L40S_v4.json`, `fused_llama8b_L40S_k2.json`,
`e2e_*_L40S.json`):

- idx8 v4 decode: every unit bit for bit against the source, on DeepSeek-R1-Distill-Llama-8B,
  Mistral-Nemo-Instruct-2407 and Phi-4-reasoning-plus.
- Fused kernel 2 on the Llama model: within 2^-8, the same bits on every run, sign-flip
  mutant caught, at least 99.98% of outputs equal to the float64 result rounded to BF16.
  Not run on Mistral-Nemo or Phi-4: their input width (5,120) is not a multiple of 2,048.
  (2026-09-28: FusedMatvecAny now covers Mistral-Nemo, Result 11.)
- Runtime end to end: Mistral-Nemo, idx8 decoded then cuBLAS, with CUDA graphs: all 128
  tokens equal to BF16's graph run. Llama: every configuration, BF16's graph run against
  eager BF16 included (same weights), first differs at token 6, so this prompt gives no
  token evidence on that model; its weights are checked bit for bit above.

Speed on this GPU:

| DeepSeek-R1-Distill-Llama-8B, L40S | ms |
|---|---|
| cuBLAS BF16 matvec (all layers + LM head) | 21.62 |
| fused kernel 2 | **17.91** (0.83x cuBLAS) |
| BF16 generation, CUDA graph | 23.64 per token (16.3 GB) |
| **idx8 fused, CUDA graph** | **20.88 per token** (13.7 GB) |

On the L40S the fused runtime is faster than BF16 (0.88x its time per token) in 84% of its
memory; on the A100 it took 1.92x (Result 9), on the A40 1.12x (Result 8). The idx8 v4
decode alone is 0.98x DF11's speed here, against 2x on the A100.

Where the fused kernel's time goes (`results/families/phases_llama8b_L40S.json`,
`time_fused_phases.py`). Nsight Compute cannot read the GPU counters on RunPod, so a probe
copy of the kernel switches phases off one at a time (it costs 3.5% more than the runtime
kernel):

| probe, Llama-8B, L40S | ms |
|---|---|
| every phase | 18.27 |
| lookup tables loaded, nothing else | 2.96 |
| no decode (constant exponents) | 12.85 |
| no multiply (no reads of x or of the sign/mantissa bytes) | 8.61 |

The multiply phase costs more than the decode (9.66 against 5.42 ms saved). It reads the
sign-and-mantissa byte of every weight: 7.5 GB, about 8.7 ms at the L40S's 864 GB/s
(specification; estimate). So on this GPU the fused kernel is close to the memory limit of
the bytes it must read; the per-block table load, our first hypothesis, is about 16% of
the time.

## Result 11: fused kernels for any width, and a faster variant, A40

2026-09-28, NVIDIA A40; session log `results/night/SESSION.md`, predictions and their
check `results/night/PREDICTIONS.md` (4 right, 1 half, 1 right with a changed mutant).

- `kernels.py` `FusedMatvecAny` runs one matrix whose input width is a multiple of 64,
  not of 2,048, through the MoE kernel with one unit selected; the runtime uses it for
  such widths. Mistral-Nemo-Instruct-2407 (hidden size 5,120), all 40 layers + LM head
  (`results/night/fused_nemo12b_A40_fix_k4.json`): within 2^-8, the same bits on every
  run, at least 99.967% of outputs equal to the float64 result rounded to BF16, a
  mutant caught; 51.61 ms against 42.70 ms for the cuBLAS BF16 matvec (1.21x).
- Variant 4 of kernel 2 (`fused_matvec4_idx8_v4`, `bench_fused --kernel 5`) reads each
  weight's sign/mantissa bytes before decoding the exponents. On DeepSeek-R1-Distill-Llama-8B
  it gives exactly kernel 2's outputs (0 of 1,504,512 differ) and takes 3.4% less time
  (30.96 against 32.04 ms, 32.04 / 30.96 = 1.035; cuBLAS 28.28 ms;
  `results/night/fused_llama8b_A40_fix_k*.json`). *Corrected 2026-10-28: first written
  "3.2% faster", the ratio of an earlier run (31.99 / 31.00).*
  ~~The runtime still uses kernel 2.~~ Since 2026-09-29 it is the runtime's default
  (Result 12). On the same matrices FusedMatvecAny takes 34.10 ms
  (6% more than kernel 2), and 234 outputs differ from kernel 2's (another summation
  order, both within 2^-8).
- Mistral-Nemo end to end, fused, CUDA graph (`results/night/e2e_nemo12b_A40.json`):
  54.76 ms per token against 47.12 for BF16's graph run (1.16x), in 20.5 GB against
  24.8 GB. Its tokens first differ from BF16's graph run at token 9 of 128, and BF16's
  graph run from eager BF16 at token 55, so this prompt gives no token evidence here;
  the weights are checked bit for bit above. These times were measured while a CPU job
  (df11pack's Chroma byte check) ran on the same pod: weaker evidence, to be repeated.

## Result 12: Phi-4, and variant 4 as the default, RTX A6000

2026-09-29, NVIDIA RTX A6000 (no A40 was available); session log `results/phi4/SESSION.md`,
predictions and their check `results/phi4/PREDICTIONS.md` (7 right, 1 right only after a
fix, kept there with the failure).

- The runtime takes each unit's modules from the compressed model's pattern_dict, and
  decodes a unit on entry to its own module (a decoder layer), not to its first linear:
  Phi-4's layer units start with `o_proj`, which runs after `qkv_proj`, and the first run
  failed on that.
- FusedMatvecAny covers a row longer than one CUDA block holds in several passes:
  Phi-4's `down_proj` (17,920 wide) in 5 passes of 224 threads. With one pass it
  computes what it did: on Llama-8B, 0 of 1,504,512 outputs differ from the earlier code.
  A mutant of the multi-pass code is caught.
- Phi-4-reasoning-plus, all 40 layers + LM head (`results/phi4/fused_phi4_RTX_A6000_k4.json`):
  within 2^-8, the same bits on every run, at least 99.974% of outputs equal to the
  float64 result rounded to BF16; 57.37 ms against 51.52 ms for the cuBLAS matvec (1.11x).
- Phi-4 end to end, 512-token prompt, 128 new tokens, CUDA graphs
  (`results/phi4/e2e_phi4_RTX_A6000_fix.json`):

| configuration | ms/token | vs BF16 graph | GPU memory | tokens |
|---|---|---|---|---|
| BF16, CUDA graph | 55.74 | 1.00x | 29.6 GB | equal to eager BF16's |
| idx8 decode first, graph | 149.72 | 2.69x | 23.4 GB | all 128 equal to BF16's graph run |
| **idx8 fused, graph** | **66.23** | **1.19x** | 24.6 GB | all 128 equal to BF16's graph run |

- Variant 4 is now what `+fused` runs (`+fused2`: variant 2; the older pod scripts are
  pinned to it). On Llama-8B end to end it gives exactly variant 2's 128 tokens and is
  1.9% faster per token: 34.10 against 34.76 ms, BF16's graph run 30.29
  (`results/phi4/e2e_llama8b_RTX_A6000.json`). On that model, idx8 decoded first gives
  all 128 of eager BF16's tokens; BF16's own graph run differs from them from token 10,
  and the fused runs from token 6.

## Results 13-18 (2026-10-16 to 2026-10-26)

Added 2026-10-28 (review `REVIEW_2026-10-28.md`, B1). Each session's folder holds its predictions (committed before
the run), its log, its data and the check of each prediction; the numbers below are copied from there (measured unless
labelled).

**Result 13: Nsight Compute on an H200** (`results/ncu_h200/`, `results/ncu_h200_run2/`, 2026-10-18). On lm_head of
DeepSeek-R1-Distill-Llama-8B (128,256 x 4,096), clocks locked by ncu: `fused_matvec4_idx8_v4` 978.8-980.5 us, DRAM
15.0-15.1% of peak (724 GB/s), issue slots 55.4%, 3 blocks per SM (75% theoretical occupancy, 73.3% achieved), bank
conflicts 46.1% of shared-memory wavefronts; cuBLAS BF16 matvec 238.5-244.4 us at 89.6-91.8% of DRAM peak. Fused /
cuBLAS duration 4.0-4.1x locked, 3.1-3.2x with `--clock-control none`. No unit of the GPU is saturated by the fused kernel
(SM 54.9%); one matrix on one H200. Plain decode on Qwen3-8B (38 units, 8.19 G weights, every output bit identical):
output 519.7 GB/s for the official DF11 kernel, 811.8 for v3 (256 threads, 4 tiles, 1.56x), 858.1 for v3 (512, 2;
1.65x), 1,062.2 for v4 (3 symbols, 256 threads; 2.04x). Predictions P2, P4, P6 missed (`results/ncu_h200/SESSION.md`).

**Result 14: tokens per second on an H200 and an RTX 6000 Ada** (`results/ncu_h200_run2/`, `results/ncu_rtx6000ada/`,
2026-10-18; 512 prompt tokens, 128 new, 3 repeats, one unit each). Time per token, idx8+v4+fused+graph / bf16+graph:

| GPU, model | bf16+graph ms | idx8 fused+graph ms | ratio | file |
|---|---|---|---|---|
| H200, Qwen3-8B | 9.43 | 17.73 | 1.88 | `ncu_h200_run2/e2e_Qwen3-8B_NVIDIA_H200.json` |
| H200, Qwen3-8B, 4096-token prompt | 12.17 | 20.54 | 1.69 | same folder |
| H200, DeepSeek-R1-Distill-Llama-8B | 7.85 | 16.21 | 2.06 | `ncu_h200_run2/e2e_Llama8B_NVIDIA_H200.json` |
| RTX 6000 Ada, Qwen3-8B | 21.40 | 20.12 | 0.94 | `ncu_rtx6000ada/e2e_Qwen3-8B_NVIDIA_RTX_6000_Ada_Generation.json` |

On the H200, the `fused2` and `fused3` configurations of `e2e.py` gave 1.97 and 1.86. One run of three repeats per configuration, not interleaved:
differences of a few percent are not established. The RTX 6000 Ada was ordered as an RTX A6000; its counters were closed,
so no profile (`ncu_a6000/` holds predictions for the A6000 that never ran).

**Result 15: fused variant 5 is slower than variant 4** (`results/hopper_v5/`, H200, 2026-10-19). Variant 5 (persistent
blocks, early loads, prefetch) gives bit-identical outputs to variant 4 in every setting, and takes more time: lm_head
1.094x variant 4's duration (locked clocks), bench total 1.123x (Llama-8B, 8 units), every setting of the sweep 11-15%
slower; per token 19.34 against 17.65 ms (Qwen3-8B). Predictions H2, H3, H5, H6, H7 refuted; the analysis of why is in
`results/hopper_v5/ANALYSIS.md` (a smaller L1 from the shared-memory carveout is the leading hypothesis, not isolated).
Variant 4 stays the default. A follow-up (C0: carveout, C1: one refill check per two lookups) has predictions and a CPU
test in `results/hopper_c0c1/`; it has not run on a GPU.

**Result 16: why the fused tokens diverge from BF16** (`results/logits_gap/PREDICTIONS.md`, check and data in
`results/ncu_h200_run2/`, H200, 2026-10-18). Teacher-forced on BF16's tokens, Qwen3-8B, 8 prompts x 128 steps: the
fused model's argmax differs from BF16's at 16 of 1,024 steps, and BF16 differs from its own rerun at 4 of 1,024; every
fused mismatch has a BF16 top-2 margin of 0 or one BF16 step. On the `e2e.py` prompt the smallest top-2 margin of the
sequence (0.125) is at step 81, where the free-running divergence appears. Reading: the divergence is a near-tie at
BF16 resolution, flipped by a different order of the float32 sums; BF16 itself is not bit-repeatable on this GPU.
Predictions: L1 and L5 missed, L2 held on 7 of 8 prompts, L3 held, L4 held in 2 of 3 runs.

**Result 17: AMD, part A on a Radeon Vega iGPU (gfx90c)** (`results/ryzen5500u_gfx90c/README.md`, 2026-10-17;
`AMD.md`). Through HIP (cupy for ROCm 7, hiprtc), Qwen3-0.6B: idx8 v1 (256 threads), v2/v3/v4 (512, 3 symbols), v4 (512,
4 tiles) and v4 (256, 4 symbols) bit for bit on 28 of 28 units; v4 at 768 threads refused before launch (68,352 B of
shared memory > 65,536 B); a wave64 mutant caught; FusedMatvecAny within 2^-8 of a float64 reference (largest error
3.20e-3), no torch. Timings on this iGPU are not used. The MI300X ran on 2026-11-25 (Result 19).

**Result 18: GTX 1050 Ti** (`results/gtx1050ti/SESSION.md`, 2026-10-26). Qwen3-0.6B, 28 units, all bit for bit:
official DF11 / idx8 time 1.47 and 1.45 for v4 (256 threads, 3 symbols; two runs) and 1.23 for v3 (256 threads). The SM
clock moved between runs (about 1.34 GHz for v4, 1.71 GHz for v3), so times across runs are not comparable; ratios are
within a run. The same kernel decodes inside the DFloat11 clone in ComfyUI (Tested on, above).

**Result 19: AMD Instinct MI300X** (`results/mi300x/SESSION.md`, 2026-11-25; one MI300X VF, ROCm 10.2, torch nightly
for ROCm 10.2). The 6 idx8 and 4 DF11 decoder configurations of part A bit for bit on Qwen3-0.6B, both wave64 mutants caught, the fused kernels
within tolerance, variant 5 identical to variant 4. Qwen3-8B: idx8 v4 (512 threads, 3 symbols) 19.83 ms, 2.35x the
BF16 copy of the same run; DF11 v2 (11 bits) 20.97 ms in another run, not separated from idx8. Fused kernel 2 / torch
matvec 1.95 (A100: 2.58, Result 9). End to end, Qwen3-8B, ms per token: BF16 graph 13.20, idx8 v4 graph 31.08 (same
128 tokens), idx8 fused graph 20.60 (first differs at step 81, the near-tie of Result 16). No GPU clocks were
recorded in this session. Predictions: 16 of 20 held, B3, B5 and D3 missed, C3 half (`results/mi300x/PREDICTIONS.md`).

**Result 20: tuning for the MI300X's 64 KiB of LDS** (`results/mi300x2/SESSION.md`, 2026-11-26). Qwen3-8B, decode:
`g` (the 3-symbol table read from global memory, `--v4x g`) at 768 threads 16.19 ms against v4 at 512 19.71 (1.22x;
against the best v4 of the session, 640 threads 17.59 ms, `bench_qwen3-8b_v4s3_base_t640_x1.json`: 1.09x),
bit for bit; kernels without the exponent stage (`d`, `gd`) 2.5-4.5x the time of `g` 768 ("2-4x slower", no reference named, before
the 2026-11-26 review). Fused variant 5, with the persistent grid
sized from the right CU count (fac0b41), 12.15 ms (12.16 before the 2026-11-26 review), 1.83x torch's matvec (variant 4 1.90x). End to end: `g` 27.53
ms/token against 31.17 for v4 (same tokens), fused variant 5 20.01 against BF16 13.27. Predictions: 4 held, 6 missed,
3 not testable (`results/mi300x2/PREDICTIONS.md`).

**Result 21: half-stage v4 kernels and DF11 table bits on the MI300X** (`results/mi300x3/SESSION.md`, 2026-11-26).
`gh` (half the exponent stage, table in global memory) at 768 threads doubles the waves per CU (rocprofv3 21.98 against
10.93 for `g`) and is 4% slower (16.67 ms against 15.99 on Qwen3-8B, round 1), so past one block per CU occupancy does not seem to be
what limits the decode (hypothesis: `gh` also adds a write-out pass and syncs and uses fewer registers; not separated); the fastest new configuration (`h` 1024, 15.91 ms) ties `g` 768. All eight bit for bit; end to end
`gh` 27.77 ms/token against `g` 27.17. DF11 v2 at 10 table bits 17.65 ms against 20.44 at 11 (1.16x, bit for bit).
Predictions: 3 held (cost included, as in Results 19-20), 2 missed, 2 in part (`results/mi300x3/PREDICTIONS.md`).

Not run: `results/ncu_l40s/` (an L40S profiling plan, replaced by the H200 sessions) and `results/ncu_a6000/`.

## m3: coding the top 3 mantissa bits too (2026-09-27)

The mantissa_compression repository (not public) measured that the top mantissa bits are slightly
compressible, and that coding them with the exponent only pays with an idx8-style
index (its FINDINGS.md, section 5). `m3.py` is that format made real: the exponent and
the top 3 mantissa bits as one 11-bit symbol, one canonical Huffman code per unit,
idx8 index; sign and the low 4 bits raw. `kernels_m3.py` decodes it on the GPU, in
full or fused into the matvec.

- **Size** (measured, lossless, every checked block bit for bit): Qwen3-0.6B layers,
  10.760 bits per weight against 10.835 for idx8 and 10.907 for DF11 (-1.35% against
  DF11; `results/m3/sizes_qwen3-0.6b.json`). Qwen3-8B layers 0-7: 0.62% smaller than
  idx8 (`results/m3/bench_qwen3-8b_A40.json`).
- **Speed** (A40, the same layers): full decode 2.21x slower than v4, fused matvec
  1.78x slower than FusedMatvec2 (2.10x cuBLAS against 1.18x). Its fused outputs are
  the same bits as FusedMatvec2's. The m3 codes average 5.59 bits (Qwen3-0.6B layer 0),
  against 2.64 for DF11's exponent codes (Qwen3-8B sample), so a 12-bit lookup yields
  1.76 symbols (Qwen3-0.6B layer 0) instead of v4's 2.89 (Qwen3-8B sample); CPU
  counts, `lookups.py`, `results/lookups.txt`.

With these kernels, 0.6% of size costs 1.8x the fused matvec's time on these layers
(per-token time not measured): not worth it for speed. It would matter only where size is what counts (storage, download), or
with a decoder that takes more bits per lookup.

**Standard DF11 files.** A decoder for DFloat11's own format (its `gaps` and
`output_positions` index, not idx8), built with this repository's techniques, lives in
its own repository, [df11-kernels/cuda](https://github.com/WeightLab/df11-kernels/tree/main/cuda).

## Related work (checked 2026-09-25)

Other systems also entropy-code the BF16 exponent and decode on the GPU: DFloat11
(arXiv:2504.11651), NeuZip (arXiv:2410.20650, ANS, layer by layer), Huff-LLM
(arXiv:2502.00922) and Cloudflare's Unweight (2026). ZipServ (arXiv:2603.17435)
also compresses BF16 weights losslessly for GPU inference, but with a fixed-length
bitmap format instead of entropy coding.
As far as their papers describe, each defines its own format. What is specific
here: idx8 decodes **DF11's own bitstream and lookup tables**, so it is a
drop-in index for files df11pack writes. It replaces only the index, which makes the
files 0.66% smaller (the index itself is 34% smaller) and, on the A40, 3.4% faster
to decode, bit for bit. The lossy
"idx8 + 4-bit mantissa" variant is not new as an idea: NeuZip already keeps only
the top mantissa bits for inference (0, 1 or 3). What is measured here is its cost
on this index and kernel.

Fused decode + matmul, checked 2026-09-27 against each primary text:

- Tan et al. (arXiv:2606.15789) fuse rANS decoding into the GEMM tiles. Their
  section V-D says that at small batch sizes "the kernel is decoder-bound" and
  "degrades gracefully to an unfused decode-then-GEMM schedule at low batch".
- ZipServ (arXiv:2603.17435, ASPLOS '26) fuses a fixed-length 3-bit exponent code
  (11.3 bits per weight on average, their section 4.2) into a tensor-core GEMM,
  benchmarked at batch sizes 8, 16 and 32 on RTX 4090 and L40S.
- Cloudflare's Unweight (technical report Cf-TR-2026.04.v1, 2026-04-17) reconstructs
  BF16 tiles in shared memory for Hopper tensor cores; its Table 9 (H100 SXM5) gives
  168 → 100 tokens/s at batch 1 (-40.7%), and it expects that below batch ~32 "a
  simpler ALU-based decode+matmul kernel ... would likely perform better".
- NWC (github.com/parda21/NWC, read at commit 648b35f) is such a kernel: its own
  prefix code, decoded in registers inside a batch-1 matvec, measured faster than
  cuBLAS on an RTX 4070 and an NVIDIA A16; for the A100 its table *projects* about
  0.9x cuBLAS's speed (slower). It also decodes two codes per 12-bit lookup, as v4 does.

Our fused prototype differs in reading df11pack's DF11 bitstream and tables
unchanged. On an A100 it took 2.46x cuBLAS's time (Result 7); NWC has not measured an
A100, and its projection there is about 0.9x cuBLAS's speed.

## How this was made

Written with Claude Code (Anthropic), under the author's direction. Claude Code
wrote most of the code, the CUDA kernels and the documentation and ran the tests and measurements; the author chose
what to build and measure, and decided what to publish. Every commit carries a
`Co-Authored-By` trailer, so who did what can be checked in the git history.

The rules the work follows (evidence, wording, logs, tests, publishing) are in
[NORMS.md](../NORMS.md), shared by all the repos of this project.

## Reproduce

- Local test data (`work/`, not committed), made with df11pack 0.1.0 in its default
  mode from Qwen3-0.6B (Qwen/Qwen3-0.6B at c1899de289a04d12100db370d81485cdf75e47ca, downloaded to `SRC`), layers only:
  `df11pack compress SRC --arch qwen3-4b -o work/qwen3-0.6b-df11`,
  and the same with `--index idx8 -o work/qwen3-0.6b-idx8`.
- CPU reference (no GPU): `IDX8_DIR=... SOURCE_DIR=... python -m unittest -v`.
  It decodes blocks of real idx8 units (first, last, every escape and a random
  sample) back to the source bit for bit;
  the tests fail if the prefix sum, the escapes or the LUT levels are broken.
- GPU, on a rented pod, from this directory. The headers of `pod/run_e2e.sh`,
  `pod/run_moe.sh` and `pod/run_speed.sh` name the commit whose code produced
  Results 3-6; today's code runs the same configurations, with the differences
  noted there.
  - Result 1: `pod/run.sh` (kernel v1), then
    `python bench.py --df11 ... --idx8 ... --source ... --version 2`.
  - Result 2: `pod/run14b.sh`. Result 3: `pod/run_e2e.sh`. Result 4: `pod/run_moe.sh`.
  - Result 5: `STEP=rows bash pod/run_speed.sh`. Result 6: `STEP=v3 bash pod/run_speed.sh`;
    its headline kernel alone: `python bench.py ... --version 3 --threads 512`.
  - Result 7: `W=/dev/shm/w X=/root/x bash pod/run_v4.sh`, then `pod/run_v4_graph.sh`
    (code of commit d6e0723 reproduces both), then `python bench_parts.py --idx8 ...
    --source ...` and `python bench_fused.py --idx8 ... --source ... --threads 512`
    (commit 199a15d). Headline kernel alone: `python bench.py ... --version 4 --threads 768 --syms 3`.
  - Result 8: `W=/root/w X=/root/x bash pod/run_fused.sh` (commit 6a1cccf); variant 3:
    `python bench_fused.py --idx8 ... --source ... --kernel 3` (commit d6c9846).
  - Fused experts, tiny models: `PART=tiny W=/root/w X=/root/x bash pod/run_next.sh`
    (commit 0ef70b3).
  - Results 9-18: each session's `SESSION.md` (or `README.md`) names the script, the
    environment variables and the commit shipped to the pod (added 2026-10-28):

    | result | folder | script | commit |
    |---|---|---|---|
    | 9 | `results/next/` | `PART=full bash pod/run_next.sh` | ec8b504 |
    | 10 | `results/families/` | `pod/run_families.sh`, then `pod/run_families_fix.sh` | 8c76d0e, 911b2f8 |
    | 11 | `results/night/` | `pod/run_night.sh`, `pod/run_night_fix.sh` | 8a279cf |
    | 12 | `results/phi4/` | `pod/run_phi4.sh`, `pod/run_phi4_fix.sh` | 89affc9, 50db579 |
    | 13 | `results/ncu_h200/`, `results/ncu_h200_run2/` | `RUN=ncu_h200 bash pod/run_ncu.sh`; `pod/run_extras*.sh` | d6a5f89; dcc517f, e633e68 (the later `logits_gap.py` and extras2/3 were copied to the pod after these; see M2 below) |
    | 14 | `results/ncu_h200_run2/`, `results/ncu_rtx6000ada/` | `pod/run_ncu.sh` (`SKIP_NCU=1` on the RTX 6000 Ada) | dcc517f; d18778b |
    | 15 | `results/hopper_v5/` | `pod/run_hopper.sh` | a336870 |
    | 16 | `results/ncu_h200_run2/` | `pod/run_extras2.sh`, `pod/run_extras3.sh` | not pinned: copied to the pod after e633e68 |
    | 17 | `results/ryzen5500u_gfx90c/` | `PART=a bash pod/run_mi300x.sh` (variables in its README) | be44246; fused rows 31d7aeb |
    | 18 | `results/gtx1050ti/` | `pod/run_gtx1050ti.sh`, `pod/run_gtx1050ti_v4_again.sh` | 7ead5a4 |
    | 19 | `results/mi300x/` | `VENV=<venv with torch for the system ROCm> bash pod/run_mi300x.sh` (`PART=abc`, then `PART=h`), `pod/run_mi300x_e2e8.sh` | aabe3ef (0317304 ran A, B, H; part C ran with aabe3ef's runtime.py) |
    | 20 | `results/mi300x2/` | `pod/run_mi300x2.sh` (parts 1-4); variant 5 and part 5 rerun by hand with the same `bench_fused.py`/`e2e.py` flags, listed in SESSION.md | b4aafa6, fc66726, fac0b41 |
    | 21 | `results/mi300x3/`, [df11-kernels `cuda/results/mi300x3/`](https://github.com/WeightLab/df11-kernels/tree/main/cuda/results/mi300x3) | `pod/run_mi300x3.sh` inside gguf-compression's `results/amd/run_s4.sh` (gguf-compression is not public; the chain only ran this script); DF11 part redone by df11-kernels' `pod/run_mi300x3_floor.sh` | f0ff81d; df11-kernels 2884bd1 for the script's run, 975305a for the DF11 redo (cbdbd13, 0b299c5 before its regeneration) |

    Not pinned (review M2): the exact code of `logits_gap_8prompts_v2.json`,
    `logits_gap_cublas_ws.json` and the extras2/3 runs was copied to the pod after the recorded
    commits; the repository history after e633e68 holds it, but no single commit is named.
  - m3: sizes, `python m3.py --model SRC --idx8
    work/qwen3-0.6b-idx8 --df11 work/qwen3-0.6b-df11 --out results/m3/sizes_qwen3-0.6b.json`
    (commit d265f22); GPU, `W=/root/w X=/root/x bash pod/run_m3.sh` (commit 50956ea).
  - CPU lookup counts: `python lookups.py --idx8 IDX8_DIR` (Qwen3-8B compressed with `--index idx8`) and
    `python lookups.py --m3-source SRC`.

## Licence

MIT. `decode.ptx` is not redistributed; it is loaded from the installed `dfloat11`
package (Apache-2.0).
