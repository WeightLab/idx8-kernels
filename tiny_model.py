"""A small random Qwen3 (BF16, untied embedding, 2 layers) for smoke tests of the
runtime and kernels before a full model is timed. Hidden size 2,048 lets the
embedding use row decoding; the MLP width 6,144 gives down_proj three superblocks
per row. The tokenizer is copied from a real Qwen3 directory.

    python tiny_model.py OUT_DIR --tokenizer-from QWEN3_DIR
"""
import argparse, os, shutil, sys
from pathlib import Path

# This directory's kernels.py would shadow transformers' optional `kernels` package.
_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]
import torch  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tokenizer-from", type=Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=2048, intermediate_size=6144, num_hidden_layers=2,
                      num_attention_heads=16, num_key_value_heads=8, head_dim=128, tie_word_embeddings=False)
    Qwen3ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(a.out)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        if (a.tokenizer_from / f).exists():
            shutil.copy(a.tokenizer_from / f, a.out / f)


if __name__ == "__main__":
    main()
