# GPU sessions for pod/run_next.sh

## 2026-09-27, PART=tiny, A40 (Secure, CA-MTL-1)

Pod up about 09:23-09:26 UTC; balance 1.2108 before, 1.1817 after (about $0.03).
Before it, pod creation failed for an A40 in EU-SE-1 and for RTX A4000, RTX PRO 4000,
RTX 4000 Ada (Secure) and RTX 3090, RTX 4090, A40, RTX A5000, RTX A4000 (Community):
"no longer any instances available". Code: commit 0ef70b3. Log: `run_tiny_A40.log`.

Random 2-layer models (`tiny_model.py`), 512-token prompt, 32 new tokens, one repeat:
their tokens mean nothing, the run checks that every path runs and agrees.

- Dense (`e2e_tiny_dense_A40.json`): the fused graph run gives the BF16 graph run's
  tokens; the BF16 graph run and the eager fused run both depart from eager BF16 at
  token 23, as on the first A40 session.
- MoE (`e2e_tiny_moe_A40.json`): the runtime loaded with fused experts, so the
  load-time check passed; decoded experts (grouped_mm), fused experts eager, and
  fused experts as a CUDA graph all give exactly the eager BF16 control's 32 tokens.
  The graph run: 1.91 ms/token, against 4.44 for eager BF16 (not captured here: a BF16
  MoE step failed to capture on the A100, README Result 7).

## 2026-09-28, PART=full, A100 SXM4 80 GB (Secure)

Pod rented 06:23:37 UTC, deleted 06:43:41 (about 20 minutes at $1.59/h; balance 10.37
before, 9.94 after). Driver 580.126.16, image runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404,
torch 2.9.1+cu128, transformers 5.17.0, cupy-cuda12x 14.2.0 (`pip_freeze_full_A100-SXM4.txt`).
80 GB GPU allocation and 150 GB disk checked before the run. Code: commit ec8b504.

1. First attempt (`*_attempt1.*`): the fused kernel ran; the 8B end to end stopped at
   once: e2e.py reads its prompt from `../mantissa_compression/data/wikitext2_test.txt`,
   a file in no repository, not copied to the pod. Stopped by hand. Fix:
   `make_prompt_text.py` regenerates it (WikiText-2 raw test split, dataset revision
   b08601e0, SHA-256 checked; regenerated here byte for byte), and `pod/run_next.sh`
   calls it.
2. Second run, `PART=full bash pod/run_next.sh` with the file uploaded: the fused kernel
   and the 8B end to end complete. The 30B BF16 control ran (63.50 ms/token, 61.9 GB),
   then every idx8 row failed: CuPy out of memory with 18.2 GB allocated
   (`e2e_Qwen3-30B-A3B_A100-SXM4_oom.json`). Hypothesis, not tested: the control model's
   memory was not released in that process.
3. The 30B rows again in a new process, reusing the saved control (the exact command is
   the last block of `run_full_A100-SXM4.log`): all complete. `pod/run_next.sh` now runs
   the 30B control in its own process (`e2e.py --control-only`), as here.
