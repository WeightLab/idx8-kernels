"""Read df11pack compression units (DF11 or idx8 index) and their source weights,
plus a CPU reference decoder that follows the idx8 GPU kernel step by step."""
import json, struct
from pathlib import Path

import numpy as np

ESCAPE = 255
SUPERBLOCK = 32
DF11_FIELDS = ("luts", "encoded_exponent", "sign_mantissa", "output_positions", "gaps")
IDX8_FIELDS = ("luts", "encoded_exponent", "sign_mantissa", "idx8_lengths",
               "idx8_superblocks", "idx8_meta", "idx8_escape_blocks", "idx8_escape_lengths")


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return 8 + n, h


class Dir:
    """Every tensor in every .safetensors of a directory, read on demand."""

    def __init__(self, d):
        self.index = {}
        for f in sorted(Path(d).glob("*.safetensors")):
            base, h = header(f)
            for name, v in h.items():
                self.index[name] = (f, base + v["data_offsets"][0],
                                    v["data_offsets"][1] - v["data_offsets"][0], v)

    def names(self):
        return list(self.index)

    def read(self, name):
        f, off, n, _ = self.index[name]
        with open(f, "rb") as fh:
            fh.seek(off)
            return np.frombuffer(fh.read(n), np.uint8)

    def units(self):
        return sorted({n.rsplit(".", 1)[0] for n in self.index if n.endswith(".encoded_exponent")},
                      key=lambda s: [int(t) if t.isdigit() else t for t in s.replace(".", " ").split()])


def load_unit(d, unit, fields):
    return {k: d.read(f"{unit}.{k}") for k in fields}


def words_be(stream):
    """The exponent bitstream as big-endian u32 words, padded by two words so a
    32-bit window never reads past the end (the kernel's peek32)."""
    pad = (-stream.size) % 4 + 8
    b = np.concatenate([stream, np.zeros(pad, np.uint8)])
    return b.view(">u4").astype(np.uint32)


def idx8_index(t):
    meta = t["idx8_meta"].view("<i8")
    return {"block": int(meta[0]), "minlen": int(meta[1]), "total_bits": int(meta[2]),
            "lengths": t["idx8_lengths"],
            "superblocks": t["idx8_superblocks"].view("<u4"),
            "esc_blocks": t["idx8_escape_blocks"].view("<u4"),
            "esc_lengths": t["idx8_escape_lengths"].view("<u4")}


FAST_BITS = 12


def fast_lut(luts):
    """A one-lookup table for kernel v3: entry x (the next FAST_BITS bits of the
    stream) is length << 8 | symbol when the code there is at most FAST_BITS long,
    else 0 (the kernel then walks DF11's tables). A prefix code decodes the same
    whatever follows it, so decoding x followed by zeros is enough."""
    L = luts.reshape(-1, 256)
    lens = L[-1].astype(np.int64)
    w = np.arange(1 << FAST_BITS, dtype=np.uint32) << (32 - FAST_BITS)
    table = np.zeros(w.size, np.int64)
    sym = np.full(w.size, -1, np.int64)
    for shift in (24, 16, 8, 0):
        v = L[table, (w >> shift) & 0xFF].astype(np.int64)
        new = (sym < 0) & (v < 240)
        sym[new] = v[new]
        table = np.where((sym < 0) & (v >= 240), 256 - v, table)
    length = np.where(sym >= 0, lens[np.maximum(sym, 0)], 99)
    ok = length <= FAST_BITS
    return np.where(ok, (length << 8) | np.maximum(sym, 0), 0).astype(np.uint16)


def decode_block_fast(t, ix, words, b, n, flut):
    """decode_block through fast_lut, as kernel v3 does; must agree with it."""
    luts = t["luts"].reshape(-1, 256)
    lens = luts[-1]
    ls = block_lengths_for_warp(ix, b)
    p = int(ix["superblocks"][b // SUPERBLOCK]) + sum(ls[:-1])
    start, end = b * ix["block"], min((b + 1) * ix["block"], n)
    out = np.empty(end - start, np.uint16)
    sm = t["sign_mantissa"]
    for i in range(start, end):
        w = peek32(words, p)
        e = int(flut[w >> (32 - FAST_BITS)])
        if e:
            sym, length = e & 0xFF, e >> 8
        else:
            table, shift = 0, 24
            while True:
                v = int(luts[table, (w >> shift) & 0xFF])
                if v >= 240:
                    table, shift = 256 - v, shift - 8
                    continue
                sym, length = v, int(lens[v])
                break
        s = int(sm[i])
        out[i - start] = ((s & 0x80) << 8) | (sym << 7) | (s & 0x7F)
        p += length
    return out


def source_bf16(src, unit, tensors):
    """The unit's source weights, concatenated in the definition's order, as u16."""
    return np.concatenate([src.read(f"{unit}.{a}.weight").view("<u2") for a in tensors])


# ---- CPU reference of the idx8 kernel, one block at a time ----

def block_lengths_for_warp(ix, b):
    """Lengths of the blocks of b's warp, as the kernel's lanes compute them."""
    first = b - b % SUPERBLOCK
    out = []
    for i in range(first, b + 1):
        code = int(ix["lengths"][i])
        if code == ESCAPE:
            k = np.searchsorted(ix["esc_blocks"], i)
            assert k < ix["esc_blocks"].size and ix["esc_blocks"][k] == i, f"escape {i} missing"
            out.append(int(ix["esc_lengths"][k]))
        else:
            out.append(code + ix["minlen"])
    return out


def peek32(words, p):
    wi, s = p >> 5, p & 31
    hi = int(words[wi])
    return hi if s == 0 else ((hi << s) & 0xFFFFFFFF) | (int(words[wi + 1]) >> (32 - s))


def decode_block(t, ix, words, b, n):
    """Decode block b exactly as the kernel does; returns BF16 bits (u16)."""
    luts = t["luts"].reshape(-1, 256)
    tables = luts.shape[0] - 1
    lens = luts[tables]
    ls = block_lengths_for_warp(ix, b)
    p = int(ix["superblocks"][b // SUPERBLOCK]) + sum(ls[:-1])
    start, end = b * ix["block"], min((b + 1) * ix["block"], n)
    out = np.empty(end - start, np.uint16)
    sm = t["sign_mantissa"]
    for i in range(start, end):
        w = peek32(words, p)
        table, shift = 0, 24
        while True:
            v = int(luts[table, (w >> shift) & 0xFF])
            if v >= 240:
                table, shift = 256 - v, shift - 8
                continue
            sym, length = v, int(lens[v])
            break
        s = int(sm[i])
        out[i - start] = ((s & 0x80) << 8) | (sym << 7) | (s & 0x7F)
        p += length
    return out
