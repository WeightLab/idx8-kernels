# Qwen3-14B on an H100 PCIe: results against the predictions

2026-09-25. Predictions in `PREDICTIONS_qwen3-14b.md`, written before the run and
not edited. Data: `qwen3-14b_*.json` and `pod_run_H100_qwen3-14b.log`.

## Accuracy: perplexity, WikiText-2 test, 32,768 tokens, float32 compute

| format | bits/weight | perplexity | vs BF16 |
|---|---|---|---|
| BF16 (control) | 16 | 11.0395 | — |
| DF11, idx8 (lossless) | 10.91 / 10.84 | = BF16 | bit-identical, checked on every unit |
| mantissa 5 bits | — | 11.0532 | +0.12% |
| **mantissa 4 bits** | **7.91 (DF11) / 7.83 (idx8)** | **11.0475** | **+0.07%** |
| INT8, per channel | ~8 | 11.0684 | +0.26% |
| FP8 E4M3, per channel | ~8 | 11.0693 | +0.27% |
| mantissa 3 bits | — | 11.0931 | +0.49% |

## Size of the weights

| format | GB | vs BF16 |
|---|---|---|
| BF16 | 29.54 | — |
| DF11 | 20.14 | 68% |
| idx8 | 20.00 | 68% (−0.66% vs DF11) |
| 4 bits + DF11 | 14.60 | 49% |
| 4 bits + idx8 | 14.46 | 49% |

## Speed: decompressing the whole model, and generating

| | whole-model decompression | time per token (batch 1) | tokens/s |
|---|---|---|---|
| BF16 (control) | — | **45.5 ms, measured** | 22.0 |
| DF11 | 74.0 ms | 119.5 ms, estimated | 8.4 |
| **idx8** | **64.1 ms** | 109.6 ms, estimated | 9.1 |
| 4 bits + idx8 | 73.0 ms | 118.5 ms, estimated | 8.4 |

Decompression is measured per unit and summed (CUDA events, median of 20). Every
unit decoded bit-identical to its source: DF11 and idx8 to the original, 4 bits +
idx8 to the rounded model. Time per token for the compressed formats is the
measured BF16 step plus the whole-model decompression, which is what a DF11-style
runtime pays at batch 1: an estimate, not a measurement.

The BF16 step (45.5 ms, via transformers `generate`) divides the generation time,
less the prefill, by the 128 new tokens; the prefill already yields the first
token, so the right divisor is the 127 decode steps (`speed.py` now uses it). That
makes the step 0.8% longer, about 45.9 ms; not re-run. It is far above the bandwidth
floor (29.5 GB at 2 TB/s is about 15 ms). With an optimised runtime the BF16 step
would shrink and the relative cost of decompression would grow.

## Against the predictions

| prediction | result |
|---|---|
| BF16 = DF11 = idx8 | ✅ bit-identical |
| m5 ≈ m4 ≈ BF16, a smaller gap than on 0.6B | ✅ +0.12% / +0.07% (0.6B: +0.20%) |
| INT8, FP8 slightly worse than m4, gaps smaller | ✅ +0.26% / +0.27%, now nearly tied |
| m3 clearly the worst | ✅ +0.49% |
| BF16 fastest | ✅ |
| compressed formats clearly slower, possibly several times | ✅ 2.4–2.6× slower (estimated) |
| idx8 a few percent faster than DF11 | ✅ direction, more than predicted: **15.4% faster** (A40: 3.4%) |
| 4 bits + idx8 faster than idx8 | ❌ **wrong**: 14% slower than idx8, level with DF11 |
| memory: DF11 ~68%, 4 bits ~half | ✅ 68% / 49% |

The miss is not explained; our hypothesis, not measured: at the time of this run
the 4-bit kernel was v2 with only the write-out changed, which reads a sign bitmap
and 4-bit nibbles, two loads per weight with bit and nibble extraction from bytes
shared by 8 and 2 threads, instead of one whole byte. Less data read did not make
it faster. Not investigated further. (Since then v2 and v3 have a faster
write-out, Result 6 in the README, while `decode_idx8_m4` keeps the old
per-weight stores and runtime block size; they did not differ at the time.)
