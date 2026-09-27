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
