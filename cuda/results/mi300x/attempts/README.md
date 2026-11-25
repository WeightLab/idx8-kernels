# Failed attempts of the 2026-11-25 MI300X session (kept, NORMS 4.7)

Why each failed: `../SESSION.md`, "How the session went".

- `attempt1_stdout.txt`, `attempt2_stdout.txt`, `attempt3_stdout.txt`: the script's stdout of each attempt.
- `attempt1_results/`: the result files attempt 1 wrote (decoders valid; the torch-using steps aborted, so the
  fused files are missing), copied before attempt 2 ran. `e2e_qwen3-*_failed.json` are attempt 3's part C
  outputs before the runtime fix (`KeyError` on the tied embedding), moved here when C was rerun.
- `e2e_qwen3-8b_stdout.txt`: stdout of the Qwen3-8B end-to-end run.
