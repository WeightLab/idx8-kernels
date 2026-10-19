# Predictions: variant 5 on the gfx90c laptop (PART=h of pod/run_mi300x.sh)

Written 2026-10-19, before any run of variant 5 on an AMD GPU (it was built for NVIDIA only until commit after e5f5c95).
Correctness only; timings on this iGPU say nothing about the H200 or the MI300X.

- Q1. For H5_PAIR 0 and 1, grid persistent and tiles, Qwen3-1.7B (revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e),
  8 units: every output bit-identical to variant 4 on this GPU (`all_identical_to_variant4` True), within 2^-8 of the
  float64 reference (`all_ok` True), and both mutants caught (`identity_mutant_caught`, `mutant_caught` True).
  Refuted by one False. A refutation with pair 1 only would point at the C1 loop (the CPU check `test_h5_pair.py` covers
  the loop logic but not the compiled code); with pair 0 too, at the port (wave64, launch bounds, hiprtc).
