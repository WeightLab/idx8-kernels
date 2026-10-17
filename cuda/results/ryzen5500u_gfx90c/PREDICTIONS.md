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
