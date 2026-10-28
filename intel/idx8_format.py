"""Read df11pack idx8 units and their source weights, plus CPU reference decoders that
follow the idx8 kernels step by step (v1: decode_block; v3: fast_lut, decode_block_fast;
v4: multi_lut, decode_block_multi). A copy of ../cuda/units.py at commit 780990c,
except fast_lut, corrected here on 2026-10-04 (see its docstring)."""

import json
import struct
from pathlib import Path

import numpy as np

ESCAPE = 255
SUPERBLOCK = 32
DF11_FIELDS = ("luts", "encoded_exponent", "sign_mantissa", "output_positions", "gaps")
IDX8_FIELDS = (
    "luts",
    "encoded_exponent",
    "sign_mantissa",
    "idx8_lengths",
    "idx8_superblocks",
    "idx8_meta",
    "idx8_escape_blocks",
    "idx8_escape_lengths",
)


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
                self.index[name] = (f, base + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v)

    def names(self):
        return list(self.index)

    def read(self, name):
        f, off, n, _ = self.index[name]
        with open(f, "rb") as fh:
            fh.seek(off)
            return np.frombuffer(fh.read(n), np.uint8)

    def units(self):
        return sorted(
            {n.rsplit(".", 1)[0] for n in self.index if n.endswith(".encoded_exponent")},
            key=lambda s: [int(t) if t.isdigit() else t for t in s.replace(".", " ").split()],
        )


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
    return {
        "block": int(meta[0]),
        "minlen": int(meta[1]),
        "total_bits": int(meta[2]),
        "lengths": t["idx8_lengths"],
        "superblocks": t["idx8_superblocks"].view("<u4"),
        "esc_blocks": t["idx8_escape_blocks"].view("<u4"),
        "esc_lengths": t["idx8_escape_lengths"].view("<u4"),
    }


FAST_BITS = 12


def fast_lut(luts):
    """A one-lookup table for kernel v3: entry x (the next FAST_BITS bits of the
    stream) is length << 8 | symbol when the code there is at most FAST_BITS long,
    else 0 (the kernel then walks DF11's tables).

    Corrected 2026-10-04 (idx8-kernels/intel): the version copied from idx8-kernels/cuda decoded x
    followed by zeros, assuming a prefix code decodes the same whatever follows it. DF11's
    tables (official encoder, df11pack --luts compat) hold leftover bytes at positions a
    real stream never reaches; the zero padding can reach them, after a code longer than
    FAST_BITS, and return a short code's symbol that is wrong (a synthetic unit,
    testdata/, showed it; the two real models checked, Qwen3-0.6B and Qwen3-8B, did not). Now an entry is kept only if all 16
    values of the 4 bits after x decode, within the first two tables (16 real bits), to
    the same symbol of length <= FAST_BITS; one of those values is the real stream's, so
    the symbol is the one a full walk finds."""
    L = luts.reshape(-1, 256)
    lens = L[-1].astype(np.int64)
    x = np.arange(1 << FAST_BITS, dtype=np.int64)
    agreed = np.full(x.size, -1, np.int64)
    ok = np.ones(x.size, bool)
    for c in range(1 << (16 - FAST_BITS)):
        w = ((x << (16 - FAST_BITS)) | c) << 16  # 16 real bits, zeros after
        v = L[0, (w >> 24) & 0xFF].astype(np.int64)
        jump = v >= 240
        v2 = L[np.where(jump, 256 - v, 0), (w >> 16) & 0xFF].astype(np.int64)
        sym = np.where(jump, v2, v)
        resolved = sym < 240  # within the first two tables
        ok &= resolved & ((agreed < 0) | (agreed == sym))
        agreed = np.where(agreed < 0, sym, agreed)
    length = np.where(ok, lens[np.clip(agreed, 0, 255)], 99)
    ok &= length <= FAST_BITS
    return np.where(ok, (length << 8) | np.clip(agreed, 0, 255), 0).astype(np.uint16)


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


def multi_lut(luts, max_syms=3):
    """Kernel v4's table: up to max_syms symbols per lookup. Entry x (the next
    FAST_BITS bits of the stream) holds the codes that lie wholly inside x, at most
    max_syms of them: symbol k in bits 8k..8k+7, their total length at bit
    8 * max_syms (4 bits), their count above it (3 bits). Count 0: the first code is
    longer than FAST_BITS. max_syms 3 fits in u32 entries, 4 needs u64."""
    assert max_syms in (3, 4)
    one = fast_lut(luts).astype(np.int64)  # length << 8 | symbol, or 0
    mask = (1 << FAST_BITS) - 1
    x = np.arange(1 << FAST_BITS, dtype=np.int64)
    rest, used = x.copy(), np.zeros_like(x)
    count, syms = np.zeros_like(x), np.zeros_like(x)
    live = np.ones(x.size, bool)
    for k in range(max_syms):
        e = one[rest]  # the code at the top of what is left
        ln = e >> 8
        ok = live & (e != 0) & (used + ln <= FAST_BITS)
        syms |= np.where(ok, (e & 0xFF) << (8 * k), 0)
        used = np.where(ok, used + ln, used)
        count += ok
        rest = np.where(ok, (rest << ln) & mask, rest)
        live &= ok
    lsh = 8 * max_syms
    table = syms | (used << lsh) | (count << (lsh + 4))
    return table.astype(np.uint32 if max_syms == 3 else np.uint64)


def decode_block_multi(t, ix, words, b, n, mlut, max_syms):
    """decode_block through multi_lut, as kernel v4 does; must agree with it. A
    lookup may decode past the block's last symbol (the kernel writes those into
    spare bytes); they are dropped."""
    luts = t["luts"].reshape(-1, 256)
    ls = block_lengths_for_warp(ix, b)
    p = int(ix["superblocks"][b // SUPERBLOCK]) + sum(ls[:-1])
    start, end = b * ix["block"], min((b + 1) * ix["block"], n)
    cnt = end - start
    exps = np.zeros(cnt + max_syms - 1, np.int64)
    lsh = 8 * max_syms
    i = 0
    while i < cnt:
        w = peek32(words, p)
        e = int(mlut[w >> (32 - FAST_BITS)])
        k = e >> (lsh + 4)
        if k:
            for j in range(max_syms):
                exps[i + j] = (e >> (8 * j)) & 0xFF
            i += k
            p += (e >> lsh) & 15
            continue
        table, shift = 0, 24
        while True:
            v = int(luts[table, (w >> shift) & 0xFF])
            if v >= 240:
                table, shift = 256 - v, shift - 8
                continue
            break
        exps[i] = v
        i += 1
        p += int(luts[-1][v])
    exps = exps[:cnt]
    sm = t["sign_mantissa"][start:end].astype(np.int64)
    return (((sm & 0x80) << 8) | (exps << 7) | (sm & 0x7F)).astype(np.uint16)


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


def unit_weight_names(directory, unit):
    """The source weight names a DF11 or idx8 unit holds, in its order, from the
    pattern_dict in the directory's config.json (dfloat11_config or
    df11pack_idx8_config): "{unit}.{attr}.weight" per attr, or "{unit}.weight" for a unit
    that is one tensor."""
    import re

    cfg = json.loads((Path(directory) / "config.json").read_text())
    pd = (cfg.get("dfloat11_config") or cfg.get("df11pack_idx8_config"))["pattern_dict"]
    for pattern, attrs in pd.items():
        if re.fullmatch(pattern, unit):
            return [f"{unit}.{a}.weight" for a in attrs] if attrs else [f"{unit}.weight"]
    raise KeyError(f"{unit}: no pattern in {directory}/config.json")
