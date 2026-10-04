"""Lookup tables built on the host from a unit's DF11 tables: one code per lookup (fast_lut),
up to three (multi_lut), and the lengths inside a multi-code entry (multi_lut_prefix). A copy of
../../df11-kernels/cuda/tables.py at commit 8fcf9be (fast_lut with the 2026-10-04 correction)."""
import numpy as np

FAST_BITS = 12


def fast_lut(luts, bits=FAST_BITS):
    """A one-lookup table: entry x (the next `bits` bits of the stream) is
    length << 8 | symbol when the code there is at most `bits` long,
    else 0 (the kernel then walks DF11's tables).

    Corrected 2026-10-04 (found in ../idx8-intel, RESULTS section 5): this used to decode x
    followed by zeros, assuming a prefix code decodes the same whatever follows it. DF11's
    tables (official encoder) hold leftover bytes at positions a real stream never reaches;
    after a code longer than `bits` the zero padding can reach them and return a wrong short
    code. Now an entry is kept only if every value of the bits after x, up to 16, decodes
    within the first two tables (16 real bits) to the same symbol of length <= `bits`."""
    assert 8 < bits <= 16
    L = luts.reshape(-1, 256)
    lens = L[-1].astype(np.int64)
    x = np.arange(1 << bits, dtype=np.int64)
    agreed = np.full(x.size, -1, np.int64)
    ok = np.ones(x.size, bool)
    for c in range(1 << (16 - bits)):
        w = ((x << (16 - bits)) | c) << 16           # 16 real bits, zeros after
        v = L[0, (w >> 24) & 0xFF].astype(np.int64)
        jump = v >= 240
        v2 = L[np.where(jump, 256 - v, 0), (w >> 16) & 0xFF].astype(np.int64)
        sym = np.where(jump, v2, v)
        resolved = sym < 240                         # within the first two tables
        ok &= resolved & ((agreed < 0) | (agreed == sym))
        agreed = np.where(agreed < 0, sym, agreed)
    length = np.where(ok, lens[np.clip(agreed, 0, 255)], 99)
    ok &= length <= bits
    return np.where(ok, (length << 8) | np.clip(agreed, 0, 255), 0).astype(np.uint16)


def multi_lut(luts, max_syms=3, bits=FAST_BITS):
    """The multi-code table: up to max_syms symbols per lookup. Entry x (the next
    `bits` bits of the stream) holds the codes that lie wholly inside x, at most
    max_syms of them: symbol k in bits 8k..8k+7, their total length at bit
    8 * max_syms (4 bits), their count above it (3 bits). Count 0: the first code is
    longer than `bits`. max_syms 3 fits in u32 entries, 4 needs u64."""
    assert max_syms in (3, 4)
    one = fast_lut(luts, bits).astype(np.int64)       # length << 8 | symbol, or 0
    mask = (1 << bits) - 1
    x = np.arange(1 << bits, dtype=np.int64)
    rest, used = x.copy(), np.zeros_like(x)
    count, syms = np.zeros_like(x), np.zeros_like(x)
    live = np.ones(x.size, bool)
    for k in range(max_syms):
        e = one[rest]                           # the code at the top of what is left
        ln = e >> 8
        ok = live & (e != 0) & (used + ln <= bits)
        syms |= np.where(ok, (e & 0xFF) << (8 * k), 0)
        used = np.where(ok, used + ln, used)
        count += ok
        rest = np.where(ok, (rest << ln) & mask, rest)
        live &= ok
    lsh = 8 * max_syms
    table = syms | (used << lsh) | (count << (lsh + 4))
    return table.astype(np.uint32 if max_syms == 3 else np.uint64)


def multi_lut_prefix(luts, bits=FAST_BITS):
    """For multi_lut(luts, 3): entry x holds the length of its first code (bits 0-3) and
    of its first two (bits 4-7), so a decoder can keep only the codes that start
    before a limit (DF11's windows). 0 where the entry has fewer codes."""
    one = fast_lut(luts, bits).astype(np.int64)
    mask = (1 << bits) - 1
    x = np.arange(1 << bits, dtype=np.int64)
    rest, used = x.copy(), np.zeros_like(x)
    live = np.ones(x.size, bool)
    cum = []
    for k in range(2):
        e = one[rest]
        ln = e >> 8
        ok = live & (e != 0) & (used + ln <= bits)
        used = np.where(ok, used + ln, used)
        cum.append(np.where(ok, used, 0))
        rest = np.where(ok, (rest << ln) & mask, rest)
        live &= ok
    return (cum[0] | (cum[1] << 4)).astype(np.uint16)
