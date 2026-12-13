# idx8-kernels/cuda

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

**Moved 2026-10-04:** until then this was the repository `idx8-decode`; it is now the CUDA folder of idx8-kernels, next to `../intel`. Its history came along, so the commit hashes cited here are in this repository's log (those written before 2026-10-07: `../REWRITTEN_HASHES.md`). The scripts in `pod/` are kept as they ran. The 8 written before the move (`run.sh`, `run14b.sh`, `run_families.sh`, `run_families_fix.sh`, `run_night.sh`, `run_night_fix.sh`, `run_phi4.sh`, `run_phi4_fix.sh`) expect the old layout on the pod (`idx8-decode/`, `df11-new-decoders/`, `mantissa_compression/`, `df11pack/` side by side; mantissa_compression is not public), so to rerun one, upload this folder under its old name; the later ones use `idx8-kernels/`.

Does the idx8 index decode faster than DFloat11's? A GPU kernel that decodes
[df11pack](https://github.com/WeightLab/df11pack)'s `--index idx8` files, and a
benchmark against the official DF11 kernel on the same weights.

Both formats hold the same Huffman-coded exponents, DF11 lookup tables and raw
sign/mantissa bytes; only the index differs:

- **DF11** (`gaps` + `output_positions`): 5 bits per 64-bit window of bitstream,
  decoded in two passes with a block-wide prefix sum.
- **idx8** (from [bf16-exponent-compression](https://github.com/WeightLab/bf16-exponent-compression)): one u8 length per block of 64
  weights, a u32 base per 32 blocks, and an escape table for the rare overlong
  block. One pass; each thread finds its start with a warp prefix sum.

On Qwen3-8B idx8 files are 0.66% smaller (10,569.8 against 10,639.7 MiB, `results/pod_run_A40.log`). We found no
measurement of which decodes faster on the same data; this repo measures it.

**Status (2026-12-12):** idx8 decodes bit for bit on every GPU and model tested. Its decode speed against DF11's, and
the fused runtime's time per token against BF16's, depend on the GPU: faster on some, slower on others (the measured
range is under "Tested on").

Every result, by date, with its data: `RESULTS.md`. How they were measured: `METHODOLOGY.md`. AMD: `AMD.md`.

## Tested on (updated 2026-11-26)

Only these combinations were tested; each result in `RESULTS.md` names its files.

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
- `lookups.py`: symbols per 12-bit lookup, counted on the CPU (`results/lookups.txt`; m3 in `RESULTS.md`).
- `index_sizes.py`: bytes of the DF11 and idx8 indexes in a df11pack output (`results/index_sizes_qwen3-0.6b.txt`).
- `kattr.py`: registers, shared memory and resident blocks per compute unit of the decode and fused kernels on the
  GPU it runs on (used in `results/mi300x2/`, `kattr_*.json`).
- `results/df11_fused/`: the fused DF11 kernel tried on standard DFloat11 files (2026-09-28).
- `results/`: the measurements. `results/SESSION_OUTPUTS.md` is a transcription
  of terminal output that was printed on the pods but not saved as files.

## Reproduce

- Local test data (`work/`, not committed), made with df11pack 0.1.0 in its default
  mode from Qwen3-0.6B (Qwen/Qwen3-0.6B at c1899de289a04d12100db370d81485cdf75e47ca, downloaded to `SRC`), layers only:
  `df11pack compress SRC --arch qwen3-4b -o work/qwen3-0.6b-df11`,
  and the same with `--index idx8 -o work/qwen3-0.6b-idx8`.
- Prompt text for `e2e.py`, `speed.py` and `logits_gap.py`: `python make_prompt_text.py` downloads the WikiText-2 test
  split and writes it where they read it, `../../mantissa_compression/data/` (a folder name kept from the layout the
  pod scripts expect; that repository is not public and is not needed).
- CPU tests (no GPU): `IDX8_DIR=work/qwen3-0.6b-idx8 SOURCE_DIR=SRC python -m unittest -v` (`test_m4` needs `M4_*`
  inputs and skips without them); `python test_h5_pair.py --idx8 work/qwen3-0.6b-idx8` runs on its own.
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
  - Results 9-21: each session's `SESSION.md` (or `README.md`) names the script, the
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
    | 21 | `results/mi300x3/`, [df11-kernels `cuda/results/mi300x3/`](https://github.com/WeightLab/df11-kernels/tree/main/cuda/results/mi300x3) | `pod/run_mi300x3.sh` inside [gguf-compression](https://github.com/WeightLab/gguf-compression)'s `results/amd/run_s4.sh` (public since 2026-12-12; the chain only ran this script); DF11 part redone by df11-kernels' `pod/run_mi300x3_floor.sh` | f0ff81d; df11-kernels 2884bd1 for the script's run, 975305a for the DF11 redo (cbdbd13, 0b299c5 before its regeneration) |

    Not pinned (review M2): the exact code of `logits_gap_8prompts_v2.json`,
    `logits_gap_cublas_ws.json` and the extras2/3 runs was copied to the pod after the recorded
    commits; the repository history after e633e68 holds it, but no single commit is named.
  - m3: sizes, `python m3.py --model SRC --idx8
    work/qwen3-0.6b-idx8 --df11 work/qwen3-0.6b-df11 --out results/m3/sizes_qwen3-0.6b.json`
    (commit d265f22); GPU, `W=/root/w X=/root/x bash pod/run_m3.sh` (commit 50956ea).
  - CPU lookup counts: `python lookups.py --idx8 IDX8_DIR` (Qwen3-8B compressed with `--index idx8`) and
    `python lookups.py --m3-source SRC`.

## How this was made

Written with Claude Code (Anthropic), under the author's direction. Claude Code
wrote most of the code, the CUDA kernels and the documentation and ran the tests and measurements; the author chose
what to build and measure, and decided what to publish. Every commit carries a
`Co-Authored-By` trailer, so who did what can be checked in the git history.

The rules the work follows (evidence, wording, logs, tests, publishing) are in
[NORMS.md](../NORMS.md), shared by all the repos of this project.

## Licence

MIT. `decode.ptx` is not redistributed; it is loaded from the installed `dfloat11`
package (Apache-2.0).
Outside work this folder uses, and its licences: `../ATTRIBUTION.md`.
