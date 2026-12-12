"""m3: a lossless format that Huffman-codes the exponent together with the top 3
mantissa bits (an 11-bit symbol, 2,048 possible), indexed with idx8, and keeps sign
and the low 4 mantissa bits raw (5 bits per weight). The size gain was measured in
mantissa_compression (not public; its FINDINGS.md, section 5: -1.3% against DF11); this file is
the format itself, a CPU reference decoder and the tables its GPU kernels use.

A unit (the weights of one or more matrices, concatenated):
- `words`: the bitstream, big-endian u32 words, MSB first, padded by two words.
- `code_len`: 2,048 bytes, the code length of each symbol (0: absent); the code is
  canonical, so this is all a decoder needs.
- `signs`: bit 7 - (g & 7) of signs[g >> 3] is weight g's sign.
- `nibbles`: the high half of nibbles[g >> 1] for even g, the low half for odd g.
- idx8 index, as df11pack writes it: `lengths` (u8 per 64-weight block, bits minus
  `minlen`, 255 = escaped), `superblocks` (u32 bit offset per 32 blocks),
  `esc_blocks` / `esc_lengths`.

    python m3.py --model DIR [--units N] [--out results/X.json]    # sizes, and a check
"""
import argparse, heapq, json, time
from pathlib import Path

import numpy as np

BLOCK, SUPER, ESCAPE = 64, 32, 255
NSYM, MAXLEN, FAST_BITS = 2048, 32, 12


# ------------------------------------------------------------------ the code

def huffman_lengths(counts, limit=MAXLEN):
    """Code lengths of a Huffman code for these counts, at most `limit` bits: if the
    plain code is longer, the smallest counts are raised and the code rebuilt."""
    counts = np.asarray(counts, np.int64)
    used = np.flatnonzero(counts)
    if used.size == 1:
        out = np.zeros(counts.size, np.int64)
        out[used] = 1
        return out
    c = counts.astype(np.float64)
    while True:
        heap = [(c[s], i, [int(s)]) for i, s in enumerate(used)]
        heapq.heapify(heap)
        depth = np.zeros(counts.size, np.int64)
        k = len(heap)
        while len(heap) > 1:
            a, _, sa = heapq.heappop(heap)
            b, _, sb = heapq.heappop(heap)
            for s in sa + sb:
                depth[s] += 1
            heapq.heappush(heap, (a + b, k, sa + sb))
            k += 1
        if depth.max() <= limit:
            return depth
        floor = np.sort(c[used])[len(used) // 64] + 1       # flatten the rarest symbols
        c[used] = np.maximum(c[used], floor)


def canonical(lengths):
    """Canonical codes (value, length) per symbol, and the per-length tables a
    decoder walks: first code, index of the first symbol, symbols sorted."""
    lengths = np.asarray(lengths, np.int64)
    order = sorted((int(l), s) for s, l in enumerate(lengths) if l)
    codes = np.zeros(lengths.size, np.int64)
    first = np.zeros(MAXLEN + 2, np.int64)
    offset = np.zeros(MAXLEN + 2, np.int64)
    count = np.bincount([l for l, _ in order], minlength=MAXLEN + 2)
    code, idx = 0, 0
    for L in range(1, MAXLEN + 1):
        code <<= 1
        first[L], offset[L] = code, idx
        for j in range(count[L]):
            codes[order[idx + j][1]] = code + j
        code += count[L]
        idx += count[L]
    syms = np.array([s for _, s in order], np.int64)
    return codes, first, offset, count, syms


# ------------------------------------------------------------------ encoding

def fields(u16):
    u = u16.astype(np.int64)
    return (u >> 4) & 0x7FF, u >> 15, u & 0xF           # symbol, sign, low 4 bits


def pack_bits(values, nbits, chunk=1 << 24):
    """Concatenate `values` (each nbits[i] <= 32 bits, MSB first) into big-endian u32
    words, plus two words of padding. Bit fields never overlap, so adding them into
    their words (a float64 sum, exact below 2^53) is the same as OR-ing them."""
    pos = np.concatenate([[0], np.cumsum(nbits)])
    n_words = int((pos[-1] + 31) // 32) + 2
    acc = np.zeros(n_words, np.float64)
    for s in range(0, values.size, chunk):
        v = values[s:s + chunk].astype(np.uint64)
        l = nbits[s:s + chunk].astype(np.int64)
        p = pos[s:s + v.size]
        wi, off = p >> 5, p & 31
        x = v << (64 - l - off).astype(np.uint64)          # code at the top of a 64-bit window
        acc += np.bincount(wi, weights=(x >> np.uint64(32)).astype(np.float64), minlength=n_words)
        acc += np.bincount(wi + 1, weights=(x & np.uint64(0xFFFFFFFF)).astype(np.float64), minlength=n_words)
    return acc.astype(np.uint64).astype(np.uint32), pos


def encode(u16):
    """A unit's BF16 bits (uint16) -> dict of m3 arrays."""
    n = u16.size
    assert n % BLOCK == 0, "units here are whole blocks"
    sym, sign, low = fields(u16)
    lengths = huffman_lengths(np.bincount(sym, minlength=NSYM))
    codes, *_ = canonical(lengths)
    nb = lengths[sym]
    words, pos = pack_bits(codes[sym], nb)
    block_bits = nb.reshape(-1, BLOCK).sum(1)
    minlen = int(block_bits.min())
    rel = block_bits - minlen
    esc = np.flatnonzero(rel >= ESCAPE)
    idx_len = np.where(rel >= ESCAPE, ESCAPE, rel).astype(np.uint8)
    sb_bits = pos[:-1:BLOCK * SUPER]
    assert pos[-1] < 1 << 32, "bitstream offsets must fit in u32"
    s = sign.astype(np.uint8).reshape(-1, 8)
    signs = np.packbits(s, axis=1, bitorder="big").reshape(-1)
    lo = low.astype(np.uint8).reshape(-1, 2)
    nibbles = (lo[:, 0] << 4) | lo[:, 1]
    return {"words": words, "code_len": lengths.astype(np.uint8), "signs": signs, "nibbles": nibbles,
            "lengths": idx_len, "superblocks": sb_bits.astype(np.uint32), "minlen": minlen,
            "esc_blocks": esc.astype(np.uint32), "esc_lengths": block_bits[esc].astype(np.uint32),
            "n": n, "total_bits": int(pos[-1])}


def size_bytes(m):
    """Bytes a file would hold: bitstream (without padding), raw parts, index, code lengths."""
    return {"bitstream": (m["total_bits"] + 7) // 8, "signs": m["signs"].size, "nibbles": m["nibbles"].size,
            "index": m["lengths"].size + 4 * m["superblocks"].size + 8 * m["esc_blocks"].size + 8,
            "code_lengths": NSYM}


# ------------------------------------------------------------------ decoding tables

def fast_table(code_len):
    """kernel table: entry x (the next 12 bits) holds up to two whole codes inside x:
    symbol 0 in bits 0-10, symbol 1 in bits 11-21, their total length at bit 22
    (4 bits), their count at bit 26 (2 bits). Count 0: the first code is longer."""
    codes, first, offset, count, syms = canonical(code_len)
    L = np.asarray(code_len, np.int64)
    one_sym = np.full(1 << FAST_BITS, -1, np.int64)
    one_len = np.zeros(1 << FAST_BITS, np.int64)
    for s in np.flatnonzero((L > 0) & (L <= FAST_BITS)):
        lo = int(codes[s]) << (FAST_BITS - L[s])
        one_sym[lo:lo + (1 << (FAST_BITS - L[s]))] = s
        one_len[lo:lo + (1 << (FAST_BITS - L[s]))] = L[s]
    x = np.arange(1 << FAST_BITS)
    ok0 = one_sym >= 0
    rest = (x << one_len) & ((1 << FAST_BITS) - 1)
    s1, l1 = one_sym[rest], one_len[rest]
    ok1 = ok0 & (s1 >= 0) & (one_len + l1 <= FAST_BITS)
    cnt = ok0.astype(np.int64) + ok1
    tot = np.where(ok1, one_len + l1, np.where(ok0, one_len, 0))
    e = np.where(ok0, one_sym, 0) | (np.where(ok1, s1, 0) << 11) | (tot << 22) | (cnt << 26)
    return e.astype(np.uint32)


def slow_tables(code_len):
    """For codes the fast table cannot give: per length, the first code and its
    left-aligned 32-bit limit, the index of its first symbol; the sorted symbols."""
    codes, first, offset, count, syms = canonical(code_len)
    limit = np.zeros(MAXLEN + 1, np.uint64)          # codes of length L are < limit[L] (left-aligned)
    for L in range(1, MAXLEN + 1):
        limit[L] = (int(first[L]) + int(count[L])) << (32 - L)
    return {"first": first[:MAXLEN + 1].astype(np.uint32), "offset": offset[:MAXLEN + 1].astype(np.uint32),
            "limit": limit, "syms": syms.astype(np.uint16)}


def peek32(words, p):
    wi, s = p >> 5, p & 31
    hi = int(words[wi])
    return hi if s == 0 else ((hi << s) & 0xFFFFFFFF) | (int(words[wi + 1]) >> (32 - s))


def slow_decode(w, st):
    """Symbol and length of the code at the top of the 32-bit window w."""
    for L in range(1, MAXLEN + 1):
        if w < int(st["limit"][L]):
            code = w >> (32 - L)
            return int(st["syms"][int(st["offset"][L]) + code - int(st["first"][L])]), L
    raise ValueError("no code")


def block_start(m, b):
    first = b - b % SUPER
    p = int(m["superblocks"][b // SUPER])
    for i in range(first, b):
        code = int(m["lengths"][i])
        if code == ESCAPE:
            k = np.searchsorted(m["esc_blocks"], i)
            p += int(m["esc_lengths"][k])
        else:
            p += code + m["minlen"]
    return p


def decode_block(m, b, fast, st):
    """Block b's 64 weights as BF16 bits, the way the kernel decodes them."""
    p = block_start(m, b)
    out = []
    while len(out) < BLOCK:
        w = peek32(m["words"], p)
        e = int(fast[w >> (32 - FAST_BITS)])
        k = e >> 26
        if k:
            out.append(e & 0x7FF)
            if k == 2:
                out.append((e >> 11) & 0x7FF)
            p += (e >> 22) & 15
        else:
            s, L = slow_decode(w, st)
            out.append(s)
            p += L
    sym = np.array(out[:BLOCK], np.int64)
    g = np.arange(b * BLOCK, (b + 1) * BLOCK)
    sign = (m["signs"][g >> 3] >> (7 - (g & 7))) & 1
    nib = m["nibbles"][g >> 1]
    low = np.where(g & 1, nib & 0xF, nib >> 4)
    return ((sign.astype(np.int64) << 15) | (sym << 4) | low).astype(np.uint16)


# ------------------------------------------------------------------ sizes of a model

def main():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from units import Dir, IDX8_FIELDS, load_unit
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="source model directory (safetensors)")
    ap.add_argument("--idx8", help="df11pack --index idx8 output of the same model, for its sizes")
    ap.add_argument("--df11", help="df11pack default output of the same model")
    ap.add_argument("--units", type=int, default=0)
    ap.add_argument("--check-blocks", type=int, default=200, help="blocks per unit decoded and compared")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    src = Dir(a.model)
    ref = Dir(a.idx8) if a.idx8 else None
    d11 = Dir(a.df11) if a.df11 else None
    units = ref.units() if ref else None
    assert units, "--idx8 names the units and their tensors"
    if a.units:
        units = units[: a.units]
    ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    rng = np.random.default_rng(0)
    rows = []
    for u in units:
        t0 = time.time()
        names = [f"{u}.{x}.weight" for x in ATTRS] if u.startswith("model.layers.") else [f"{u}.weight"]
        w = np.concatenate([src.read(n).view("<u2") for n in names])
        m = encode(w)
        fast, st = fast_table(m["code_len"]), slow_tables(m["code_len"])
        nb = m["lengths"].size
        picks = sorted({0, nb - 1, *m["esc_blocks"][:10].tolist(), *rng.integers(0, nb, a.check_blocks).tolist()})
        ok = all(np.array_equal(decode_block(m, int(b), fast, st), w[b * BLOCK:(b + 1) * BLOCK]) for b in picks)
        sz = size_bytes(m)
        row = {"unit": u, "weights": int(w.size), "m3_bytes": sz, "m3_total": sum(sz.values()),
               "max_code_len": int(m["code_len"].max()), "escapes": int(m["esc_blocks"].size),
               "blocks_checked": len(picks), "decode_ok": bool(ok),
               "fast_table_coverage": float((fast >> 26 > 0).mean()), "seconds": round(time.time() - t0, 1)}
        t = load_unit(ref, u, IDX8_FIELDS)
        row["idx8_bytes"] = int(sum(t[k].size for k in IDX8_FIELDS))
        if d11:
            from units import DF11_FIELDS
            t = load_unit(d11, u, DF11_FIELDS)
            row["df11_bytes"] = int(sum(t[k].size for k in DF11_FIELDS))
        rows.append(row)
        print(f"{u:24s} m3 {row['m3_total']:>13,}  idx8 {row['idx8_bytes']:>13,}  "
              f"{(row['m3_total'] / row['idx8_bytes'] - 1) * 100:+.2f}%  maxlen {row['max_code_len']}  "
              f"esc {row['escapes']}  ok={ok}", flush=True)
    tot = {k: sum(r[k] for r in rows if k in r) for k in ("weights", "m3_total", "idx8_bytes", "df11_bytes")}
    summary = {"model": a.model, "units": len(rows), **tot, "all_decode_ok": all(r["decode_ok"] for r in rows),
               "m3_vs_idx8_pct": (tot["m3_total"] / tot["idx8_bytes"] - 1) * 100,
               "bits_per_weight": {"m3": tot["m3_total"] * 8 / tot["weights"],
                                   "idx8": tot["idx8_bytes"] * 8 / tot["weights"]}}
    if d11:
        summary["m3_vs_df11_pct"] = (tot["m3_total"] / tot["df11_bytes"] - 1) * 100
        summary["idx8_vs_df11_pct"] = (tot["idx8_bytes"] / tot["df11_bytes"] - 1) * 100
        summary["bits_per_weight"]["df11"] = tot["df11_bytes"] * 8 / tot["weights"]
    print(json.dumps(summary, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"summary": summary, "units": rows}, indent=1))


if __name__ == "__main__":
    main()
