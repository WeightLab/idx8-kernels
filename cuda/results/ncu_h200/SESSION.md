# Session log: Nsight Compute on the fused kernel, H200 (Lium)

Predictions: `PREDICTIONS.md` (commit d6a5f89, before any run). Scripts: `pod/run_ncu.sh`
(`RUN=ncu_h200`), `pod/ncu_check.sh`, `pod/watch_pod.sh`. Commit shipped to the pod:
d6a5f896f33c5943650f0ff742a7d6d83a9b4b6c. Analysis script: `summarise.py` (output `summary.txt`).

## Conditions
- Provider / node / GPU: Lium, Helsinki (Finland), 1x NVIDIA H200 (SPOT), "GPU Profiling" badge,
  image daturaai/pytorch 2.12.0-py3.12-cuda13.0.2-devel-ubuntu24.04.
- Price: 4.22 USD/hour, billed per second, no minimum. Author's budget 10 EUR; an auto-termination
  of 2 h was set on the listing and removed by the author during the session.
- Pod read at 2026-10-18T18:34Z: driver 580.178.04, CUDA 13.0, power limit 700 W, 167 GB RAM.
- ncu was not in the image: installed by hand with `apt-get install cuda-nsight-compute-13-0`
  (ncu 2025.3.1.0). That step is not in `pod/run_ncu.sh` at this commit.
- Model: DeepSeek-R1-Distill-Llama-8B at revision 6a6f4aa4197940add57724a7707d069478df56b1;
  shard 1 sha256 7e6b2474…9edb and shard 2 19fb83b7…e742, both checked against the Hugging Face API.
- Raw `.ncu-rep` reports (32 MB) are kept locally and not committed (`.gitignore`); the same data
  is in the `*.raw.csv` files, which `summarise.py` reads.

## Timeline (UTC, 2026-10-18)
- 18:34 pod reached; 18:35 run started; 18:36:09 P1 passed (counters readable; kernel built and ran on
  compute capability 9.0 with CUDA 13 on the tiny model).
- 18:36 to 19:46: the model download stalled (6.19 of 8.67 GB of shard 1 written, no growth). It was
  not noticed for about 60 minutes because `watch_pod.sh` only looks for DONE or FAILED. Cost of
  the stall: about 4 USD. Fixed by finishing the file with checked `curl` ranges. A first assembled
  copy had the wrong sha256 (a corrupt piece, cause not identified; `curl --retry` on a range with
  `-o` is the suspect) and was discarded; the tail was fetched again with exact-size checks and the
  hash then matched.
- 20:04:53 run restarted; 20:05:25 to 20:06:53 the three ncu passes (each exit 0, `.csv.err` empty);
  20:06:55 ALL DONE. Results fetched to this folder by hand and by `watch_pod.sh` (exit 0).
- Pod destroyed: reported by the author at about 20:16 UTC on 2026-10-18 (exact time not read from the provider). Cost: at 4.22 USD/h from 18:34 to the
  destroy time; 93 minutes to 20:07 is about 6.5 USD (provider invoice not read).

## What was profiled (deviation from the predictions' wording)
- The fused kernel `fused_matvec4_idx8_v4` was captured on 8 launches: 7 on the same matrix
  (grid 16032 blocks of 512 threads = lm_head, 128256 rows; 706 MB read) and 1 on a small one (grid 512).
  The predictions said "the large MLP matrices"; the profiled matrix is lm_head.
- The "cuBLAS" pass captured the first 6 launches that were not idx8 kernels: a random-number
  kernel, element-wise copies and one `gemv2T_kernel_val<int,int,double,...>`. That gemv is the
  float64 reference of `bench_fused.py` (`w.double() @ x.double()`, 4.2 GB read), not the BF16 cuBLAS
  matvec. The BF16 matvec was not captured, so P3 was not measured.

## Check of each prediction (2026-10-18; misses kept)
- P1 (builds for cc 9.0 under CUDA 13, counters readable): HELD. Six ctc__ metrics were unavailable
  (warning in the logs); all metrics used below were read.
- P2 (DRAM 25-60% of peak): MISSED, low. Measured 15.05% (724 GB/s of the 4.8 TB/s peak) on the 7
  lm_head launches (clock-locked); 19.7% with `--clock-control none` (749 us against 980 us). The
  refutation line was "below 15%"; 15.05% is just above it. The range itself was missed.
- P3 (cuBLAS BF16 matvec 70-95% of peak): NOT MEASURED (see above). The float64 gemv that was captured
  reached 95.5% (4.59 TB/s), which shows an H200 can be driven to that on a streaming gemv; it says
  nothing about the BF16 kernel.
- P4 (long scoreboard not the largest stall): MISSED. Long scoreboard is the largest, 32% of the stall
  ratio (excluding "selected"), then short scoreboard 20% (shared-memory lookups), barrier 15%, wait 10%.
  It is under 35%, as predicted, but the prediction was "not the largest".
- P5 (theoretical occupancy below 100% limited by shared memory or registers, achieved below
  theoretical): HELD. 38 registers per thread (40 allocated), 53.6 KB shared memory per block:
  3 blocks per SM by both registers and shared memory (48 of 64 warps, 75%); achieved 73.3%.
- P6 (bank conflicts under 20% of shared-memory wavefronts): MISSED. 30.4 M conflicts over 66.0 M
  wavefronts = 46.1% (loads 15.5 M and stores 14.9 M).
- P7 (fused/cuBLAS >= 1.0 under the same ncu lock): NOT MEASURED as written (no BF16 cuBLAS kernel
  captured). From the `bench_fused.py` totals printed in the logs (8 units, 2.05 G weights, 1 repeat,
  ncu attached, so weaker evidence than a clean run): fused 6.87 ms against cuBLAS 10.50 ms in
  `ncu_cublas.log` (0.65) and 6.70 against 10.79 ms in `ncu_fused4_clocknone.log` (0.62). Both are
  below 1.0, the opposite of the prediction's direction.
- P8 (decision rule): the branch "DRAM in 25-60% or lower: not bandwidth-limited on this GPU" applies
  in the sense that DRAM is at 15%. Other counters on lm_head: SM throughput 54.9%, issue slots active
  55.4%, ALU pipe 51% of peak, shared-memory wavefronts 34% of peak. No unit is saturated; this is
  one matrix on one H200 and does not settle the L40S or A100.

## To do after this session
- Add `ncu` installation and a download stall check to `pod/run_ncu.sh`; select the BF16 matvec
  kernel by name (the regex captured setup kernels).
- Re-run on one more GPU only if the question is still open; this file is not a statement about
  other architectures.
