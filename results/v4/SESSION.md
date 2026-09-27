# GPU session 2026-09-26/27: kernel v4, CUDA graphs, fused prototype

One RunPod pod, deleted at the end. Everything it produced is in this directory;
`run.log` is the pod's own log of every step.

| | |
|---|---|
| pod | 1x NVIDIA A100-SXM4-80GB, Secure Cloud, US-KS-2, 32 vCPU, 251 GB RAM |
| image | `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` (torch 2.9.1+cu128), driver 580.159.04 |
| libraries | cupy 14.2.0, transformers 5.17.0, dfloat11 0.5.0 (`decode.ptx` only), df11pack 0.1.0 release binary; full list `pip_freeze.txt` |
| up | 2026-09-26 23:54:09 to 2026-09-27 00:32:38 UTC (38.5 min) |
| cost | $0.95: the account balance fell from 2.4707 to 1.5248. (38.5 min at the listed $1.59/h would be $1.02; the billed window is not known exactly.) |
| memory check | 48 GiB allocated in Python without error (norm 8.1; printed on the terminal, not saved); models in `/dev/shm` (117 GB) since `/workspace` was a network volume |
| clocks | `gpu_monitor.csv`, `gpu_monitor_part2.csv`, one sample every 2 s: every sample with utilisation above 50% shows 1410 MHz SM (111 and 69 samples); at lower utilisation the clock was also at 1155 MHz (151 and 88 samples) or in between. The 2 s samples cannot show the clock during each short kernel run. |

## What ran, in order (UTC)

1. 23:56 `pod/run_v4.sh` failed at once: `/dev/shm` is mounted `noexec`, so the venv
   could not live there (fixed in commit 629976d: venv and binary in `X`).
2. 23:56-00:09 `pod/run_v4.sh` (commit 629976d): the kernel sweep (`bench_*.json`),
   then the Qwen3-8B end to end (`e2e_Qwen3-8B_NVIDIA_A100-SXM4-80GB.json`). All
   idx8 graph configs failed: `cudaErrorStreamCaptureInvalidated`.
3. 00:10-00:14, while the 30B downloaded: the capture failure was reproduced with a
   bare decode (captures fine) and then a tiny random Qwen3 (2 layers, hidden 2,048)
   compressed locally with df11pack. Cause: `runtime.py` made a new cupy view of the
   torch buffer (`cp.from_dlpack`) at every decode, and the DLPack export
   synchronises streams. Fixed in fe36818 (one view per buffer, made before capture);
   the tiny model then captured, pipelined or not.
4. 00:14 the 30B end to end of step 2 had started with the old code; it was stopped.
   Its BF16 control had already been saved (`control_Qwen3-30B-A3B.json`).
5. 00:16-00:24 `pod/run_v4_graph.sh` (commit dd2c150): the 30B end to end, then the
   8B graph configs (`e2e_Qwen3-8B_NVIDIA_A100-SXM4-80GB_graph.json`). On the 30B the
   BF16 graph capture itself failed; the next config then ran out of GPU memory (the
   failed capture's traceback kept the 61 GB model alive) and `e2e.py` stopped before
   writing its JSON. The 30B rows that ran are in `run.log` only (lines after
   "Qwen3-30B-A3B (part 2)"). Both problems are fixed in d6e0723 (model freed outside
   the `except` block; the JSON is written after every config).
6. 00:24 `bench_parts.py` (commit d6e0723): `parts_qwen3-8b_A100-SXM4.json`.
7. 00:26 why the MoE step does not capture, on a tiny random Qwen3-MoE (script
   `dbg_moe.py` in this directory; output below).
8. 00:27-00:31 the fused prototype, three development runs on the first 3 units
   (output below), then the full run at 512 threads (commit 199a15d):
   `fused_qwen3-8b_A100-SXM4_t512.json`.

## Output printed but not saved as files

Transcribed from the session's terminal output. Weaker evidence than the JSON files.

Tiny Qwen3-MoE (16 experts, 2 layers, BF16, `grouped_mm` experts), one decode step
with `torch.cuda.set_sync_debug_mode("error")`, then captured:

```
  File ".../transformers/integrations/moe.py", line 334, in _grouped_mm
    return torch._grouped_mm(input.to(weight.dtype), weight, offs=offs)
RuntimeError: called a synchronizing CUDA operation
experts impl grouped_mm
capture FAILED global AcceleratorError("CUDA error: operation failed due to a previous error during capture ...
capture FAILED relaxed AcceleratorError("CUDA error: operation failed due to a previous error during capture ...
```

Fused prototype, first 3 units (`bench_fused.py --units 3`), before and after the
four-weights-at-a-time rewrite (commits d1213d0 and 199a15d; c70245a in between
failed with a misaligned 8-byte shared-memory load):

```
d1213d0, threads 256
lm_head                  fused 2.910 ms  cuBLAS 0.714 ms  v4 decode 2.368 ms  err 9.86e-08 (cuBLAS 1.85e-03) ok=True
model.layers.0           fused 0.791 ms  cuBLAS 0.309 ms  v4 decode 0.712 ms  err 1.22e-07 (cuBLAS 1.61e-03) ok=True
model.layers.1           fused 0.837 ms  cuBLAS 0.307 ms  v4 decode 0.747 ms  err 5.47e-08 (cuBLAS 2.27e-03) ok=True
d1213d0, threads 768
lm_head                  fused 2.538 ms  cuBLAS 0.714 ms  v4 decode 2.238 ms  err 9.86e-08 (cuBLAS 1.85e-03) ok=True
model.layers.0           fused 0.734 ms  cuBLAS 0.304 ms  v4 decode 0.712 ms  err 1.22e-07 (cuBLAS 1.61e-03) ok=True
model.layers.1           fused 0.925 ms  cuBLAS 0.312 ms  v4 decode 0.870 ms  err 9.77e-08 (cuBLAS 2.27e-03) ok=True
199a15d, threads 256
mutant (signs flipped): error 2, caught=True
lm_head                  fused 2.604 ms  cuBLAS 0.713 ms  v4 decode 2.605 ms  err 9.69e-08 (cuBLAS 1.85e-03) ok=True
model.layers.0           fused 0.716 ms  cuBLAS 0.306 ms  v4 decode 0.712 ms  err 1.40e-07 (cuBLAS 1.61e-03) ok=True
model.layers.1           fused 0.764 ms  cuBLAS 0.305 ms  v4 decode 0.747 ms  err 8.57e-08 (cuBLAS 2.27e-03) ok=True
199a15d, threads 512
mutant (signs flipped): error 2, caught=True
lm_head                  fused 2.254 ms  cuBLAS 0.713 ms  v4 decode 2.605 ms  err 9.69e-08 (cuBLAS 1.85e-03) ok=True
model.layers.0           fused 0.654 ms  cuBLAS 0.306 ms  v4 decode 0.712 ms  err 1.40e-07 (cuBLAS 1.61e-03) ok=True
model.layers.1           fused 0.703 ms  cuBLAS 0.304 ms  v4 decode 0.747 ms  err 8.57e-08 (cuBLAS 2.27e-03) ok=True
```

## Things to know when reading the numbers

- The same kernel moved between scripts on this pod: v4 (768 threads) decoded a
  Qwen3-8B layer in 0.71 ms in `parts_*.json` and 0.71-0.89 ms in `fused_*.json`
  (7 minutes later). Compare rows within one file, not across files.
- DF11 and v3 took 63.1 and 38.8 ms here, 60.5 and 36.7 ms in README Result 6 (another
  A100 SXM pod, whose clock was not logged); here it was 1410 MHz above 50% utilisation (see "clocks"). Ratios inside one run are the
  comparable figures.
- The first `e2e_Qwen3-8B_*.json` keeps the failed graph rows as errors; the graph
  rows that count are in `..._graph.json`, same control.
