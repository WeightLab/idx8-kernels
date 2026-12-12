# Attribution

Outside work this repository uses, as code, data, format or idea. Our code is MIT (`LICENSE`). Licences read on
2026-12-12.

- **LeanModels/DFloat11** (Apache-2.0, https://github.com/LeanModels/DFloat11): the DFloat11 format (Huffman-coded
  BF16 exponents, its lookup tables, `gaps` and `output_positions`), which idx8 keeps except for the index, and its
  decoder `decode.cu`, against which the NVIDIA decode results are measured (on AMD and Intel GPUs, and for the
  fused kernels, the baselines are a BF16 copy, cuBLAS or torch's matvec, and BF16 generation). No upstream source is copied here; the official kernel
  (`decode.ptx`) is loaded from the installed `dfloat11` package and not redistributed (`cuda/kernels.py`).
- **WeightLab/bf16-exponent-compression** (MIT, same author): the idx8 index (one 8-bit length per 64-weight block, a
  32-bit base per 32 blocks, an escape table) was designed and measured there.
- **WeightLab/df11pack** (MIT, same author): writes the DF11 and idx8 files every result decodes.
- **mantissa_compression** (same author, not public): the measurement that the top mantissa bits are slightly
  compressible, which `cuda/m3.py` turns into a format (`cuda/RESULTS.md`, "m3").
- **WeightLab/df11-kernels** (MIT, same author): `intel/`'s DF11 kernel moved there on 2026-10-04; the DF11 results of
  the AMD sessions are kept there and cited by URL.
- **NWC** (parda21/NWC, Apache-2.0, https://github.com/parda21/NWC, read at commit 648b35f): related work only, cited in
  `cuda/RESULTS.md` ("Related work"); none of its code is used.
- **WikiText-2** (Salesforce/wikitext, wikitext-2-raw-v1, revision b08601e0; CC BY-SA 3.0 and GFDL per its dataset
  card): the prompt text of `cuda/e2e.py`, `cuda/speed.py` and `cuda/logits_gap.py`, downloaded by
  `cuda/make_prompt_text.py`, not redistributed.
- **Models measured**, not redistributed; each result names the model and revision it used: Qwen3-0.6B, 1.7B, 8B, 14B
  and Qwen3-30B-A3B (Qwen, Apache-2.0), DeepSeek-R1-Distill-Llama-8B (DeepSeek, MIT; derived from Llama-3.1-8B, originally
  under the Llama 3.1 licence, per its model card), Mistral-Nemo-Instruct-2407 (Mistral AI and NVIDIA, Apache-2.0), Phi-4-reasoning-plus (Microsoft, MIT).
  `cuda/tiny_model.py` copies a Qwen3 tokenizer from a local model directory at run time; no tokenizer is committed.
- **Test data**: `cuda/testdata/` and `intel/testdata/` are synthetic (random weights made by `intel/make_testdata.py`),
  compressed with df11pack.
