"""A small synthetic unit whose most frequent exponents are 128 or more (weights of
absolute value 2 and above), so that the decoders' multi-symbol lookups carry symbols with
the top bit set: real model weights never do (their common exponents are below 128), and a
mutant that drops that bit survived the real-data tests (results/hd500_20261004T*). The
source BF16 file and its df11pack idx8 compression are written to testdata/ and committed.

    python make_testdata.py ../../df11pack/target/release/df11pack              (testdata/source, idx8)
    python make_testdata.py ../../df11pack/target/release/df11pack --dominant   (testdata/dominant/)
"""

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "testdata"
ARCH = """name = "synth-large-exponents"
layout = "transformers"
format_version = "0.2.0"
threads_per_block = [512]
bytes_per_thread = 8
source = "idx8-intel test data: one synthetic unit with large exponents"

[[unit]]
pattern = 'model\\.layers\\.\\d+\\.mlp'
attrs = ["up_proj", "down_proj"]
"""


def bf16(x):
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return (((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)  # round to nearest even


def write_safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for name, a in tensors.items():
        b = a.tobytes()
        header[name] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def compress(df11pack, out, idx8):
    cmd = [
        df11pack,
        "compress",
        "--arch",
        str(OUT / "arch.toml"),
        "--safe",
        "-o",
        str(out / ("idx8" if idx8 else "df11")),
    ]
    subprocess.run(cmd + (["--index", "idx8"] if idx8 else []) + [str(out / "source")], check=True)


def dominant(df11pack):
    """testdata/dominant/: 70% of the weights share one exponent (126: |w| in [0.5, 1)), so
    the Huffman code gives it a 1-bit code, which a decoder must handle at a window's end."""
    rng = np.random.default_rng(2027)
    out = OUT / "dominant"
    (out / "source").mkdir(parents=True, exist_ok=True)
    w = {}
    for a in ("up_proj", "down_proj"):
        x = rng.standard_normal((256, 256)) * 0.05
        dom = rng.random((256, 256)) < 0.7
        x[dom] = rng.uniform(0.5, 1.0, int(dom.sum())) * np.sign(rng.standard_normal(int(dom.sum())))
        w[f"model.layers.0.mlp.{a}.weight"] = bf16(x)
    write_safetensors(out / "source" / "model.safetensors", w)
    e = (np.concatenate(list(w.values())) >> 7) & 0xFF
    print(f"dominant: share of exponent 126: {(e == 126).mean():.3f}")
    compress(df11pack, out, idx8=True)  # the DF11 form is made by df11-kernels/intel/make_testdata.py


def main(df11pack):
    rng = np.random.default_rng(2026)
    src = OUT / "source"
    src.mkdir(parents=True, exist_ok=True)
    w = {
        f"model.layers.0.mlp.{a}.weight": bf16(rng.standard_normal((256, 256)) * 8.0) for a in ("up_proj", "down_proj")
    }
    write_safetensors(src / "model.safetensors", w)
    (OUT / "arch.toml").write_text(ARCH)
    e = (np.concatenate(list(w.values())) >> 7) & 0xFF
    print(f"share of exponents >= 128: {(e >= 128).mean():.3f}")
    subprocess.run(
        [
            df11pack,
            "compress",
            "--arch",
            str(OUT / "arch.toml"),
            "--index",
            "idx8",
            "--safe",
            "-o",
            str(OUT / "idx8"),
            str(src),
        ],
        check=True,
    )


if __name__ == "__main__":
    if "--dominant" in sys.argv:
        dominant(sys.argv[1])
    else:
        main(sys.argv[1])
