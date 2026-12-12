# Methodology

Written 2026-10-28 (review `REVIEW_2026-10-28.md`, B1) from the code, `README.md` and the session
folders; it describes the work as done from 2026-09-25 to 2026-10-26, and was extended on 2026-12-12 to the MI300X
sessions (2026-11-25/26). Each result's own conditions are
in its session folder; where those disagree with this file, the session folder is the record.

## Question

Does df11pack's idx8 index (one 8-bit length per 64-weight block, a 32-bit base per 32 blocks)
decode faster on a GPU than DFloat11's index on the same Huffman-coded exponents, bit for bit? Then:
can a fused decode + matvec run a model's batch-1 generation from the compressed weights, and how
does it compare with BF16?

## Data

Models (revisions and checksums in each session's log or pod script): Qwen3-0.6B, 1.7B (MI300X, Result 19), 8B, 14B,
Qwen3-30B-A3B, DeepSeek-R1-Distill-Llama-8B, Mistral-Nemo-Instruct-2407, Phi-4-reasoning-plus.
Compressed with df11pack 0.1.0 (0.1.1 in the MI300X sessions and for `testdata/`; default index for DF11, `--index idx8` for idx8) on the pod or
locally (`README.md`, Reproduce). Each result names the models it used (`RESULTS.md`). The prompt text
of `e2e.py` and `logits_gap.py` from 2026-10-18 on is the WikiText-2 test split (Salesforce/wikitext,
wikitext-2-raw-v1, revision b08601e0, CC BY-SA), not in the repository: `make_prompt_text.py` downloads it and checks
its sha256 against the one the sessions recorded. ~~Its source and regeneration are not recorded (review M8).~~
*2026-12-12: they were, in `make_prompt_text.py`; checked that day (1,287,656 bytes, same sha256).*

## Hardware and software

Rented single-GPU pods (RunPod for Results 1-12, Lium for Results 13, 14 and 16; the provider of Result 15 is not recorded): A40, A100 SXM 80 GB, H100 PCIe,
L40S, RTX A6000, RTX A5000 (`results/df11_fused/`), H200, RTX 6000 Ada; one AMD Instinct MI300X VF (AMD Developer Cloud, a DigitalOcean GPU droplet,
Results 19-21, 2026-11-25/26); locally a GTX 1050 Ti and an AMD Radeon Vega iGPU (gfx90c).
cupy compiles the kernels at run time (NVRTC; hiprtc on AMD). torch, transformers, driver and CUDA
versions per session in `pip_freeze_*.txt`, `nvidia_smi_q.txt` or `SESSION.md`. Price, duration and
destroy time are recorded for some sessions and missing for others (hopper_v5, ncu_h200_run2,
ncu_rtx6000ada: review M3).

## Correctness protocol

- Decode: every unit decoded by each kernel is compared bit for bit with the source BF16 weights
  (`bench.py`, `all_bit_identical`), not only with the other kernel. CPU reference: `units.py`, tested
  on real units (`test_units.py`).
- Fused kernels: y = W x in float64 from the source weights is the reference; the largest error
  relative to the largest |y| must stay below 1e-4; a decode with every sign flipped must fail the
  same check (`bench_fused.py`, `mutant_caught`). Variants are also compared value by value with
  each other (`identity_mutant_caught`).
- End to end: each `e2e.py` configuration records whether its greedy tokens equal the BF16 reference;
  the fused configurations may differ (other rounding of the sums; `RESULTS.md` Result 16).
- AMD: a wave64 mutant (lane = tid & 63) must break bit identity.
- Unit tests able to fail: mutants for `test_logits_gap.py`, `test_h5_schedule.py`, `test_hostref.py`,
  `test_h5_pair.py` (recorded in the session folders).

## Timing protocol

- Kernels: CUDA events, median of 20 launches after 3 warm-up launches (`kernels.time_kernel`), per
  unit; totals are sums of per-unit medians. DF11 and idx8 are timed in the same run, unit by unit.
- End to end: `e2e.py`, 512 prompt tokens and 128 new (4096 in one H200 row), greedy, 3 repeats after
  a warm-up; "graph" rows replay one decode step captured as a CUDA graph.
- Nsight Compute: clocks locked by ncu unless `--clock-control none` is stated.
- AMD (gfx90c, MI300X): the official DF11 kernel is NVIDIA PTX and cannot run, so a BF16 device-to-device copy
  of the same size, timed the same way, is the baseline; kernel occupancy on the MI300X from rocprofv3 and `kattr.py`.
  In the first MI300X session no GPU clocks were recorded during the part B timings (4 samples, during part H).
- GPU clocks are logged during the run in the sessions that have a `gpu_monitor*.csv`; on the GTX 1050 Ti
  the clock moved between runs, so only ratios within a run are used. The GTX 1050 Ti monitor
  timestamps are local time (UTC+1), its SESSION.md uses UTC (review M5).

## Accounting

Ratios are written with their direction (time A / time B). GB is 10^9 bytes. Decode rates are output
bytes (BF16) per second unless stated.

## Threats to validity

- One unit of each GPU, one session each; sessions on the same GPU type differ (`RESULTS.md` Result 7: DF11
  60.5 ms in one A100 session, 63.1 ms in another).
- e2e rows are one run of 3 repeats, configurations not interleaved: differences of a few percent are
  not established.
- The decode speed ratio depends on the GPU (0.98x to 2.04x, `README.md` "Tested on"); no single figure
  holds across GPUs.
- `.ncu-rep` reports are kept only on the author's machine (gitignored); the committed CSV exports
  hold the numbers used, but the SASS-level analyses depend on the reports (review M4).
- `results/SESSION_OUTPUTS.md` is a transcription of terminal output, weaker evidence than a data file.
- Some pod scripts were changed after the commit recorded for a session and copied to the pod (README
  Reproduce, "Not pinned").

## Reproducing

`README.md`, Reproduce: commands for Results 1-8 and m3, and a table of script and commit for Results
9-21.

## Raw data

`results/` and its session folders (`RESULTS.md` maps each result to its folder). The GTX 1050 Ti
session's software versions are in [df11-kernels `cuda/results/gtx1050ti/`](https://github.com/WeightLab/df11-kernels/tree/main/cuda/results/gtx1050ti).
