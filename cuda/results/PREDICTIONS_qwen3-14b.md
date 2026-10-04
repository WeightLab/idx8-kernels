# Predictions for the Qwen3-14B / H100 run

Written 2026-09-25, while the pod was still downloading the model and before any
result existed. Not to be edited after the results; compare against them.

## Accuracy (perplexity, WikiText-2)

1. BF16 = DF11 = idx8, exactly (bit-identical weights). Certain.
2. Mantissa 5 and 4 bits: practically indistinguishable from BF16 and from each
   other; a smaller gap than on Qwen3-0.6B (+0.20%).
3. INT8 then FP8: slightly worse than 4 bits, gaps smaller than on 0.6B.
4. Mantissa 3 bits: clearly the worst, similar to or below FP8.

Ranking: BF16 = DF11 = idx8 > m5 ≈ m4 > INT8 > FP8 ≈ m3.

## Speed (generation, batch 1)

1. BF16 fastest: no decompression.
2. DF11, idx8, idx8 + 4 bits clearly slower, possibly several times: every
   weight is decompressed for every token.
3. idx8 a few percent faster than DF11 (as on the A40, 3.4%), but on the H100
   this could go either way. idx8 + 4 bits a little faster than idx8 (reads 5
   raw bits per weight instead of 8).
4. Real INT8/FP8 would be faster than BF16; not measured here.

## Memory for the weights

BF16 about 30 GB; DF11 and idx8 about 20 GB (68%); idx8 + 4 bits about 15 GB
(about half), comparable to INT8/FP8.

## Least certain

idx8 against DF11 on the H100, and how large the slowdown against BF16 is.
