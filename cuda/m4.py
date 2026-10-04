"""idx8 + 4-bit mantissa: a lossy variant, for measurement.

The exponent is Huffman-coded and indexed exactly as in idx8. The raw part, 8 bits
per weight in DF11 (sign + 7 mantissa bits), shrinks to 5: a sign bitmap (1 bit)
and 4-bit mantissa nibbles. Built without changing df11pack:

  1. round_model(): copy a model with every 2-D weight's mantissa rounded to 4 bits
     (round to nearest, ties to even, on the raw bits);
  2. compress the copy with `df11pack compress --index idx8` (its low 3 mantissa
     bits are now zero, so nothing is lost);
  3. repack(): turn each unit's `sign_mantissa` bytes into the 5-bit form, checking
     the dropped bits really are zero.

    python m4.py round  SRC_DIR  OUT_DIR  [--keep 4]
    python m4.py repack IDX8_DIR OUT_DIR
"""
import argparse, json, shutil, struct, sys
from pathlib import Path

import numpy as np

from units import Dir, header


def round_bf16(u16, keep):
    """Round BF16 bit patterns to `keep` mantissa bits, nearest-even; a carry rolls
    into the exponent, as rounding should."""
    drop = 7 - keep
    u = u16.astype(np.uint32)
    odd = (u >> drop) & 1
    return ((((u + (1 << (drop - 1)) - 1 + odd) >> drop) << drop) & 0xFFFF).astype(np.uint16)


def write_safetensors(path, tensors, metadata=None):
    """tensors: list of (name, dtype, shape, bytes), written in the given order."""
    hdr, off = {}, 0
    for name, dtype, shape, data in tensors:
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
    if metadata:
        hdr["__metadata__"] = metadata
    js = json.dumps(hdr, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for *_, data in tensors:
            f.write(data)


def round_model(src, out, keep):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.suffix == ".json" or f.name in ("tokenizer.json", "merges.txt", "vocab.json"):
            shutil.copy(f, out / f.name)
    rounded = 0
    for f in sorted(src.glob("*.safetensors")):
        base, h = header(f)
        items = []
        with open(f, "rb") as fh:
            for name, v in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0]):
                a, b = v["data_offsets"]
                fh.seek(base + a)
                data = fh.read(b - a)
                if v["dtype"] == "BF16" and len(v["shape"]) == 2:
                    data = round_bf16(np.frombuffer(data, "<u2"), keep).tobytes()
                    rounded += (b - a) // 2
                items.append((name, v["dtype"], v["shape"], data))
        write_safetensors(out / f.name, items)
        print(f"  {f.name}: rounded", file=sys.stderr, flush=True)
    print(f"rounded {rounded:,} weights to {keep} mantissa bits")


def pack_m4(sign_mantissa):
    """sign_mantissa bytes (sign bit 7, mantissa bits 6..0, low 3 bits zero) ->
    (sign bitmap, big-endian bit order; nibbles, two per byte, high nibble first)."""
    sm = sign_mantissa
    assert not np.any(sm & 0x07), "low 3 mantissa bits are not zero: not a 4-bit model"
    signs = np.packbits((sm >> 7).astype(np.uint8), bitorder="big")
    nib = (sm >> 3) & 0x0F
    if nib.size % 2:
        nib = np.append(nib, 0)
    return signs, ((nib[0::2] << 4) | nib[1::2]).astype(np.uint8)


def unpack_m4(signs, nibbles, n):
    """Inverse of pack_m4, as the kernel reads it: weight g's sign is bit 7-(g&7)
    of signs[g>>3]; its nibble is the high half of nibbles[g>>1] when g is even."""
    g = np.arange(n)
    s = (signs[g >> 3] >> (7 - (g & 7))) & 1
    q = np.where(g & 1, nibbles[g >> 1] & 0x0F, nibbles[g >> 1] >> 4)
    return ((s << 7) | (q << 3)).astype(np.uint8)


def repack(idx8_dir, out):
    """Write each unit's m4 raw part as {unit}.m4_signs and {unit}.m4_nibbles."""
    d, out = Dir(idx8_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    total = {"sign_mantissa": 0, "m4": 0}
    for u in d.units():
        sm = d.read(f"{u}.sign_mantissa")
        signs, nib = pack_m4(sm)
        assert np.array_equal(unpack_m4(signs, nib, sm.size), sm), u
        write_safetensors(out / (u.replace(".", "_") + ".m4.safetensors"),
                          [(f"{u}.m4_signs", "U8", [signs.size], signs.tobytes()),
                           (f"{u}.m4_nibbles", "U8", [nib.size], nib.tobytes())])
        total["sign_mantissa"] += sm.size
        total["m4"] += signs.size + nib.size
    print(json.dumps(total))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["round", "repack"])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--keep", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "round":
        round_model(a.src, a.out, a.keep)
    else:
        repack(a.src, a.out)


if __name__ == "__main__":
    main()
