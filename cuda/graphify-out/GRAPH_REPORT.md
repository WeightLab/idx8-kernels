# Graph Report - idx8-decode  (2026-09-26)

## Corpus Check
- Corpus is ~39,048 words - fits in a single context window. You may not need a graph.

## Summary
- 217 nodes · 457 edges · 11 communities
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 38 edges (avg confidence: 0.89)
- Token cost: 46,231 input · 0 output

## Community Hubs (Navigation)
- Benchmark & Unit Decoders
- 4-bit Mantissa Variant
- CUDA Decode Kernels
- Compressed-Weights Runtime
- Formats, Tools & Pod Setup
- Profiling & End-to-End Harness
- Speed Findings (MoE, Cache, Fusion)
- Speed Pod Script
- 14B Pod Script
- End-to-End Pod Script
- MoE Pod Script

## God Nodes (most connected - your core abstractions)
1. `idx8-decode` - 24 edges
2. `CompressedModel` - 23 edges
3. `Dir` - 23 edges
4. `Idx8Unit` - 12 edges
5. `Qwen3-14B on H100 PCIe: results vs predictions` - 12 edges
6. `words_be()` - 11 edges
7. `idx8 index` - 11 edges
8. `main()` - 10 edges
9. `load_unit()` - 10 edges
10. `idx8_index()` - 10 edges

## Surprising Connections (you probably didn't know these)
- `BF16 step far above bandwidth floor` --semantically_similar_to--> `Decompress inside the matmul`  [INFERRED] [semantically similar]
  results/RESULTS_qwen3-14b.md → README.md
- `INT8 quantization` --semantically_similar_to--> `idx8 + 4-bit mantissa (lossy)`  [INFERRED] [semantically similar]
  results/PREDICTIONS_qwen3-14b.md → README.md
- `CompressedModel` --uses--> `Idx8Unit`  [INFERRED]
  runtime.py → kernels.py
- `CompressedModel` --uses--> `Df11Unit`  [INFERRED]
  runtime.py → kernels.py
- `CompressedModel` --uses--> `Dir`  [INFERRED]
  runtime.py → units.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **idx8 kernel evolution v1 to v3** — readme_idx8_v1_kernel, readme_idx8_v2_kernel, readme_idx8_v3_kernel, readme_fast_lut [EXTRACTED 1.00]
- **MoE routed-expert decompression path** — readme_arch_qwen3_moe_toml, readme_routed_expert_decompression, readme_decode_idx8_multi, readme_grouped_mm, readme_lru_expert_cache [INFERRED 0.85]
- **Pre-registered predictions checked against results** — results_predictions_qwen3_14b_predictions, results_results_qwen3_14b_results, results_predictions_qwen3_30b_a3b_predictions [INFERRED 0.85]

## Communities (11 total, 0 thin omitted)

### Community 0 - "Benchmark & Unit Decoders"
Cohesion: 0.09
Nodes (34): main(), DF11 (official kernel) vs idx8 (this repo's kernel): decode speed on the same…, source_names(), Df11Unit, Idx8M4Unit, idx8 + 4-bit mantissa: the exponent part of an idx8 unit, with the raw part…, A DF11 unit resident on the GPU, decoded by the official kernel with the…, Median kernel time in milliseconds, measured with CUDA events. (+26 more)

### Community 1 - "4-bit Mantissa Variant"
Cohesion: 0.10
Nodes (27): json, main(), pack_m4(), idx8 + 4-bit mantissa: a lossy variant, for measurement. The exponent is…, Round BF16 bit patterns to `keep` mantissa bits, nearest-even; a carry rolls…, tensors: list of (name, dtype, shape, bytes), written in the given order., sign_mantissa bytes (sign bit 7, mantissa bits 6..0, low 3 bits zero) -> (sign…, Write each unit's m4 raw part as {unit}.m4_signs and {unit}.m4_nibbles. (+19 more)

### Community 2 - "CUDA Decode Kernels"
Cohesion: 0.11
Nodes (21): idx8_kernel(), Idx8Unit, _launch(), GPU decoders for df11pack units: the idx8 kernel written here, and the official…, Where to decode: the caller's buffer (any CUDA array of >= n uint16, e.g. a…, An idx8 unit resident on the GPU, ready to decode. version 1: output staged as…, Decode rows ids[0..n_ids) (device int64 address) of a [rows, row_len] unit into…, sel_ptr: device address of n_sel int64 unit indices; outputs as addresses. (+13 more)

### Community 3 - "Compressed-Weights Runtime"
Cohesion: 0.14
Nodes (11): Idx8Multi, Decode several idx8 units of equal size in one launch (decode_idx8_multi), the…, CompressedModel, forward(), hook(), hook(), forward(), _cupy_u16() (+3 more)

### Community 4 - "Formats, Tools & Pod Setup"
Cohesion: 0.13
Nodes (25): log(), run.sh script, arch/qwen3-moe.toml, Claude Code, Official DF11 decode.ptx kernel, DF11 index (gaps + output_positions), df11pack, DFloat11 (arXiv:2504.11651) (+17 more)

### Community 5 - "Profiling & End-to-End Harness"
Cohesion: 0.13
Nodes (20): argparse, cupy, main(), Why does pipelining not help? Profile decode steps of the compressed runtime…, Median wall time of one generation step (batch 1, KV cache of the prompt)., step_ms(), timeline(), free() (+12 more)

### Community 6 - "Speed Findings (MoE, Cache, Fusion)"
Cohesion: 0.16
Nodes (14): collections, NVIDIA A100 SXM 80 GB, Decompress inside the matmul, Decompressed weight cache, Kernel launch / Python overhead, LRU expert cache, Pipelined decompression (decode k+1 during k), Qwen3-30B-A3B (+6 more)

### Community 7 - "Speed Pod Script"
Cohesion: 0.73
Nodes (5): die(), fetch(), log(), run(), run_speed.sh script

### Community 8 - "14B Pod Script"
Cohesion: 1.00
Nodes (3): die(), log(), run14b.sh script

### Community 9 - "End-to-End Pod Script"
Cohesion: 1.00
Nodes (3): die(), log(), run_e2e.sh script

### Community 10 - "MoE Pod Script"
Cohesion: 1.00
Nodes (3): die(), log(), run_moe.sh script

## Knowledge Gaps
- **8 isolated node(s):** `bf16-exponent-compression (sibling repo)`, `Decompressed weight cache`, `Qwen3-8B`, `NVIDIA A40`, `Huff-LLM (arXiv:2502.00922)` (+3 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 60 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `idx8-decode` connect `Formats, Tools & Pod Setup` to `Benchmark & Unit Decoders`, `4-bit Mantissa Variant`, `CUDA Decode Kernels`, `Profiling & End-to-End Harness`, `Speed Findings (MoE, Cache, Fusion)`?**
  _High betweenness centrality (0.233) - this node is a cross-community bridge._
- **Why does `Dir` connect `Benchmark & Unit Decoders` to `4-bit Mantissa Variant`, `Compressed-Weights Runtime`, `Speed Findings (MoE, Cache, Fusion)`?**
  _High betweenness centrality (0.170) - this node is a cross-community bridge._
- **Why does `CompressedModel` connect `Compressed-Weights Runtime` to `Benchmark & Unit Decoders`, `CUDA Decode Kernels`, `Profiling & End-to-End Harness`, `Speed Findings (MoE, Cache, Fusion)`?**
  _High betweenness centrality (0.156) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `CompressedModel` (e.g. with `Df11Unit` and `Idx8Multi`) actually correct?**
  _`CompressedModel` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Are the 4 inferred relationships involving `Dir` (e.g. with `CompressedModel` and `M4Reference`) actually correct?**
  _`Dir` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Are the 5 inferred relationships involving `Qwen3-14B on H100 PCIe: results vs predictions` (e.g. with `DF11 index (gaps + output_positions)` and `NVIDIA H100 PCIe`) actually correct?**
  _`Qwen3-14B on H100 PCIe: results vs predictions` has 5 INFERRED edges - model-reasoned connections that need verification._
- **What connects `bf16-exponent-compression (sibling repo)`, `Decompressed weight cache`, `Qwen3-8B` to the rest of the system?**
  _8 weakly-connected nodes found - possible documentation gaps or missing edges._