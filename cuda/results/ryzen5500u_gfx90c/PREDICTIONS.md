# Predictions: part A on an integrated AMD GPU (Ryzen 5 5500U, Radeon Vega, gfx90c)

Written 2026-10-17, before any run on this GPU, and committed on their own (NORMS 3.1).
Script: `pod/run_mi300x.sh` with `PART=a RES=ryzen5500u_gfx90c`, ROCm 7.11.0 wheels of the
gfx90X family (repo.amd.com) and `HSA_OVERRIDE_GFX_VERSION=9.0.0`, on an Ubuntu 26.04.1
live session. Correctness only: this GPU shares system memory, so no timing is meant to
say anything about the MI300X. Not to be edited after the run; the check goes below, dated.

gfx90c is not in ROCm's support list. The override makes the runtime treat it as gfx900,
whose instruction set is the base of gfx90c (hypothesis, not checked against ISA docs).

- L1. With the override, the cupy probe passes: warpSize 64, sharedMemPerBlock 65,536.
  Hypothesis; the most likely failure point of the whole run.
- L2. If L1 holds, the predictions A2-A5 of `../mi300x/PREDICTIONS.md` hold here: every idx8
  and DF11 decode bit for bit, v4 at 768 threads stops cleanly, fused kernels within
  tolerance with the mutant caught, both wave64 mutants caught.
- L3. A failure, if any, is in the runtime (override, iGPU memory, hangs), not in the
  kernels. Hypothesis.

## Check, 2026-10-17 (after the run; the predictions above are unchanged)

Run with `HSA_OVERRIDE_GFX_VERSION` unset, not 9.0.0 as written above: the probe passed
natively on gfx90c, so the override was not needed. Details: `README.md` here.

- L1. Hit, and more: the cupy probe passed without the override (arch gfx90c:xnack+,
  warpSize 64, sharedMemPerBlock 65,536) and with 9.0.0 (gfx900). Measured.
- L2. Hit for everything that ran; part not tested.
  Ran: the six idx8 decode configurations bit for bit on all 28 layer units; v4 at
  768 threads stopped before launch (68,352 bytes requested, 65,536 available); the four
  DF11 decoders bit for bit on all 28 units; both wave64 mutants caught (3 units each).
  Not tested: idx8 fused kernel 4 and DF11 fused variants 1-3. They need torch on the
  GPU, and no ROCm torch build runs on gfx90c (`torch_probe.txt`).
- L3. Hit: every failure was in the setup, none in the kernels. The setup failures were:
  /tmp full while packing DF11, no torch, and the wheel ROCm without hipcc on PATH,
  ROCM_HOME or the rocThrust headers.

Added 2026-10-17, later: the fused kernels ran without torch (`README.md`, last section).
idx8 fused kernel 4 and DF11 fused variants 1-3 were within tolerance on 28/28 units, gave
the same bits on rerun, and caught the mutant. That completes L2 for A4 and D2. Kernels 1,
2, 3 and 5 are not covered: they need in_features divisible by 2048, which Qwen3-0.6B
does not have.
