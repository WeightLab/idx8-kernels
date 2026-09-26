# Predictions before the MoE run (Qwen3-30B-A3B, A100 SXM 80 GB)

Written before any result, 2026-09-25. It was committed together with the
results (commit 7113f4e), so git cannot show that it predates them.

- Every compressed configuration produces exactly the eager BF16 tokens.
- BF16, eager experts (the control): about 55 ms/token. The Python loop over
  8 experts x 48 layers makes it bound by kernel launches, not bandwidth.
- BF16, default (grouped_mm) experts: faster, about 35 ms/token.
- idx8, routed experts only, no cache: about 72 ms/token, 1.3x the eager control.
  A token decompresses about 3.3 B weights (0.6 B of them embedding and LM head),
  not 30.5 B. Compare the dense 8B: 2.8x.
- An LRU expert cache of 10% / 25% of the BF16 size: hit rates of about 25% / 45%
  on decode steps, 68 / 64 ms/token.
- Pipelining changes almost nothing (as on the dense model).

## Check against the results

| prediction | result | |
|---|---|---|
| tokens identical | identical in every configuration | right |
| BF16 eager ~55 ms/token | 192.2 | wrong by 3.5×: the eager loop is far slower than guessed |
| BF16 grouped_mm ~35 ms/token | 64.3 | wrong, same direction |
| idx8 no cache ~1.3× eager | 1.17× | about right |
| LRU hit rates ~25% / ~45% | 45% / 67% (prefills included) | too pessimistic; not like for like: the prediction was for decode steps only |
| pipelining changes nothing | 223.9 → 226.1 | right |
