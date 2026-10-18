# Session log: RTX 6000 Ada (Lium), counters check and tokens per second

Predictions: `PREDICTIONS.md` (commit d18778b, before the run). Scripts: `pod/run_ncu.sh` (with `SKIP_NCU=1` for
the second part), `pod/ncu_check.sh`, `pod/hf_fetch.py`, `pod/watch_pod.sh`. Commit on the pod: d18778bad13dd64e4d05aeef5ea7bd05b87e1cdc
(`SKIP_NCU` and the wikitext check were added to `pod/run_ncu.sh` after it and copied to the pod; see the repo history).

## Conditions
- Provider Lium. The pod was ordered as an RTX A6000; `nvidia-smi` reports "NVIDIA RTX 6000 Ada Generation",
  49140 MiB, power limit 300 W (default and maximum), driver 595.84, CUDA 13.2, 125 GB RAM, 32 CPUs, 1.2 TB disk.
  Not an Ampere A6000; the predictions written for the A6000 (`../ncu_a6000/`) were not used, and nothing ran under them.
- Price per hour and destroy time: not read by the assistant (the author said 0.42 USD/h for the A6000 listing;
  this pod's listing was not seen). Destroyed: reported by the author at about 21:25 UTC on 2026-10-18 (exact time and invoice not read).
- The pod was created with the first SSH key; the access took a recreated pod (the key of the first pod had been
  deleted locally by the assistant after the H200 session, an avoidable delay).
- Software: torch 2.12.0+cu130, cupy 14.2.0, transformers 5.17.0, python 3.12.3, ncu 2025.3.1.0 installed by the script.
- Prompt text for `e2e.py`: wikitext2 test file from the author's copy (1,287,656 bytes), sha256
  bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a, copied to the pod; the file is not in this repo.
- Model: Qwen/Qwen3-8B at revision b968826d9c46dd6066d109eabc6255188de91218, downloaded with `pod/hf_fetch.py`
  (16.40 GB, 11 files, all checked; about 20 MB/s on this node), compressed with `df11pack 0.1.0 --index idx8`.

## Timeline (UTC, 2026-10-18)
- 21:05 pod reached. 21:07 first launch: `ncu` installed by the script; 21:08:09 P1 failed:
  `ERR_NVGPUCTRPERM` (counters closed on this node; this pod had not been rented with the profiling filter).
  The tiny-model benchmark under `ncu` itself ran (all_ok true, mutant caught, fused/cuBLAS 0.858 on a tiny shape).
- 21:08:46 relaunch with `SKIP_NCU=1` (tokens per second only): download 21:08 to 21:21; the first `e2e.py` run
  crashed on a missing prompt file (`mantissa_compression/data/wikitext2_test.txt` was not on the pod);
  the file was copied (sha256 above) and the script relaunched at 21:21:48; DONE at 21:23.
  `gpu_monitor.csv` is that last launch only (the monitor is overwritten at each launch).
- The first watcher saw DONE after the crash (the script touches DONE at its end whatever `e2e.py` returned);
  `pod/run_ncu.sh` does not check the `e2e.py` exit status. Noted for a fix.

## Tokens per second (measured; `e2e_Qwen3-8B_NVIDIA_RTX_6000_Ada_Generation.json`, `e2e.log`)
Qwen3-8B, 512 prompt tokens, 128 new tokens, 3 repeats (as `e2e.py` records), GPU clocks 2.4 to 2.5 GHz in the monitor.

| configuration | ms/token | tokens/s | vs BF16+graph | tokens equal to reference |
|---|---|---|---|---|
| bf16 (eager control) | 22.34 | 44.8 | 0.96x | reference |
| bf16+graph | 21.40 | 46.7 | 1.00x | yes |
| idx8 (decode, then cuBLAS) | 52.43 | 19.1 | 0.41x | yes (vs control) |
| idx8+v4+fused | 26.76 | 37.4 | 0.80x | yes (vs control) |
| idx8+v4+fused+graph | 20.12 | 49.7 | 1.06x | no: first divergence at new token 81 (vs bf16+graph) |

Speed ratio is time(bf16+graph) / time(config). GPU peak memory: 16.5 GB for BF16, 2.2 to 2.8 GB for idx8
(plus the 11.08 GB of compressed weights held on the GPU in these configurations: `compressed_GB` in the JSON).
One unit, one run of three repeats, no interleaving of the configurations; differences of a few percent are
not established. The fused+graph divergence is the rounding difference of the fused sums that `e2e.py` documents.

## Check of the predictions (2026-10-18; misses kept)
- P1 (counters readable, kernel runs on cc 8.9 with CUDA 13): MISSED for the counters (`ERR_NVGPUCTRPERM`);
  HELD for the kernel (it built and ran, results exact against the float64 reference in the tiny run and in the e2e).
- P2 to P8 (DRAM %, cuBLAS %, stalls, occupancy, bank conflicts, fused/cuBLAS under ncu, decision rule):
  NOT MEASURED, the counters were closed.
- P9 (bf16+graph 40 to 58 tokens/s; idx8+v4+fused+graph over bf16+graph 0.8 to 1.3; plain idx8 slower than the
  eager control): HELD on all three (46.7 tokens/s; ratio 1.06; 19.1 against 44.8 tokens/s).
- P10 (idx8 gives exactly the control's tokens; fused may differ): HELD (idx8: identical; fused eager: identical;
  fused+graph: differs from token 81, as allowed).

## To do
- Profile on a node with open counters (Lium "GPU Profiling" filter); this pod was not one.
- `pod/run_ncu.sh`: done after this session (commit below): it now stops with FAILED when `e2e.py` exits non-zero, not tested on a pod.
