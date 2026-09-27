# Predictions before pod/run_next.sh

Written 2026-09-27, before any run of the fused experts (`FusedMoE`), and committed
before the run (norm 3.1).

## PART=tiny (random 2-layer models; an A40)

- The runtime loads the tiny MoE with fused experts: the load-time check (first and
  last expert of layer 0 against float64 products) passes.
- idx8 v4 with decoded experts (grouped_mm) gives exactly the eager control's tokens.
- The fused MoE step can be captured as a CUDA graph (it never calls grouped_mm).
- Fused, eager and graph, give the same tokens as each other; against the eager
  control they may differ after some tokens (sums rounded differently); low confidence.
- Tiny dense: the fused graph run gives exactly the BF16 graph run's tokens, as on
  2026-09-27 (`results/fused/e2e_tiny.json`).

### Check (added 2026-09-27, after the PART=tiny run)

| prediction | result | |
|---|---|---|
| load-time check of the fused experts passes | passed (the runtime loaded) | right |
| decoded experts = eager control tokens | identical | right |
| fused MoE step captures as a graph | captured, 1.91 ms/token | right |
| fused eager and graph agree; may differ from control | both identical to the control (32 tokens) | right |
| tiny dense fused graph = BF16 graph tokens | identical | right |
