"""Bytes of each tensor kind in a df11pack output directory, summed over its safetensors files (headers only): the
size of the DF11 index (gaps, output_positions) against the idx8 index (idx8_*).

    python index_sizes.py DF11_DIR IDX8_DIR
"""
import collections
import glob
import json
import struct
import sys


def sizes(d):
    c = collections.Counter()
    for f in sorted(glob.glob(d + "/*.safetensors")):
        with open(f, "rb") as b:
            h = json.loads(b.read(struct.unpack("<Q", b.read(8))[0]))
        for k, v in h.items():
            if k != "__metadata__":
                c[k.rsplit(".", 1)[-1]] += v["data_offsets"][1] - v["data_offsets"][0]
    return c


df11, idx8 = sizes(sys.argv[1]), sizes(sys.argv[2])
a = df11["gaps"] + df11["output_positions"]
b = sum(v for k, v in idx8.items() if k.startswith("idx8_"))
for name, c in (("df11", df11), ("idx8", idx8)):
    print(name, dict(sorted(c.items())))
print(f"DF11 index {a} bytes, idx8 index {b} bytes, idx8 / DF11 {b / a:.4f}")
