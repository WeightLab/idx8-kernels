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

## PART=full (A100 SXM 80 GB), written 2026-09-27 before the run

Inputs: README Results 7 (A100: fused prototype 29.2 ms, cuBLAS 11.9 ms; graph
BF16 16.7, idx8 v4 pipelined 44.3 ms/token; 30B eager control 63.8) and 8 (A40).

- Qwen3-8B fused kernel 2: 30 ms (25-35), about 2.5x cuBLAS; same on rerun; mutant caught.
- Qwen3-8B, CUDA graph: fused 34 ms/token (28-40), about 2x BF16's graph run and
  1.3x faster than idx8 v4 pipelined; tokens identical to BF16's graph run.
- Qwen3-30B-A3B: the load-time check passes; fused eager about 70 ms/token (launch
  bound, like the other eager rows); fused graph 18 ms/token (13-25): a token touches
  about 3.3 B weights, 0.44 of the 8B's 7.57 B, so about 0.44 x 30 ms of fused
  matvecs plus the rest. That would be about 3.5x faster than the eager BF16 control.
- 30B tokens: fused rows identical to the eager control for at least the first 20
  tokens; low confidence beyond that.

### Check (added 2026-09-28, after the PART=full run)

A100 SXM4 80 GB, commit ec8b504 (the predictions: bd545ec). Files in this directory;
session: `SESSION.md`.

| prediction | result | |
|---|---|---|
| 8B fused kernel 2: 30 ms (25-35), about 2.5x cuBLAS | 30.41 ms, 2.58x (11.79 ms); 30.30 ms, 2.58x in the first attempt | right |
| same on rerun; mutant caught | yes; yes | right |
| 8B graph: fused 34 ms/token (28-40), about 2x BF16's graph run | 32.40 ms/token, 1.92x (16.88) | right |
| 8B graph: 1.3x faster than idx8 v4 pipelined | 1.37x (44.37 ms/token) | right |
| 8B graph: tokens identical to BF16's graph run | first different token: 81 of 128 (as eager fused against eager BF16, and BF16 graph against eager BF16) | wrong |
| 30B: load-time check passes | passed (the runtime loaded) | right |
| 30B fused eager about 70 ms/token | 69.00 | right |
| 30B fused graph 18 ms/token (13-25) | 23.06 | right (upper end) |
| 30B fused graph about 3.5x faster than the eager BF16 control | 2.75x (63.50 / 23.06) | wrong |
| 30B tokens identical to the eager control for at least 20 tokens | all 128, every idx8 row | right |

The two misses: the 8B graph token prediction assumed the A40 result (all 128 equal)
would hold on the A100; with fp32 sums in another order the greedy path can split at a
near tie, and here it did at token 81 for every non-control row. The 30B speed-up
estimate took fused matvecs as the whole step; the rest of the step (attention,
router, launches inside the graph) is not proportional to the weights touched.
