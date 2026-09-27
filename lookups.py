"""How much a decoder's table resolves per lookup, counted on the CPU: symbols per
12-bit lookup and the share of lookups that fall back to the slow path, for kernel v4's
multi-symbol table on idx8 units (units.multi_lut, 3 and 4 symbols per entry) and for
m3 (m3.fast_table); also the mean code length of each format's codes.

    python lookups.py --idx8 DIR [--units ...]                    # v4, a df11pack idx8 output
    python lookups.py --m3-source DIR --m3-unit model.layers.0      # m3, from a source model
"""
import argparse

import numpy as np

import m3
from units import FAST_BITS, IDX8_FIELDS, Dir, block_lengths_for_warp, decode_block, idx8_index, load_unit, \
    multi_lut, peek32, words_be, SUPERBLOCK

ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def count_v4(t, ix, words, mlut, syms, blocks):
    """Lookups and slow-path lookups over these blocks, as kernel v4 decodes them."""
    L = t["luts"].reshape(-1, 256)
    lens = L[-1]
    look = slow = n = 0
    lsh = 8 * syms
    for b in blocks:
        ls = block_lengths_for_warp(ix, b)
        p = int(ix["superblocks"][b // SUPERBLOCK]) + sum(ls[:-1])
        i = 0
        while i < 64:
            w = peek32(words, p)
            e = int(mlut[w >> (32 - FAST_BITS)])
            k = e >> (lsh + 4)
            look += 1
            if k:
                i += k
                p += (e >> lsh) & 15
                continue
            slow += 1
            table, shift = 0, 24
            while True:
                v = int(L[table, (w >> shift) & 0xFF])
                if v >= 240:
                    table, shift = 256 - v, shift - 8
                    continue
                break
            i += 1
            p += int(lens[v])
        n += 64
    return look, slow, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idx8")
    ap.add_argument("--units", nargs="*", help="default: every sixth unit")
    ap.add_argument("--blocks", type=int, default=40, help="random blocks per unit")
    ap.add_argument("--m3-source")
    ap.add_argument("--m3-unit", default="model.layers.0")
    ap.add_argument("--m3-blocks", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    if a.idx8:
        d = Dir(a.idx8)
        units = a.units or d.units()[::6]
        bits = weights = 0
        for syms in (3, 4):
            look = slow = n = 0
            for u in units:
                t = load_unit(d, u, IDX8_FIELDS)
                ix, words = idx8_index(t), words_be(t["encoded_exponent"])
                if syms == 3:
                    bits += ix["total_bits"]
                    weights += t["sign_mantissa"].size
                nb = ix["lengths"].size
                blocks = rng.integers(0, nb, a.blocks)
                lk, sl, nn = count_v4(t, ix, words, multi_lut(t["luts"], syms), syms, blocks)
                look, slow, n = look + lk, slow + sl, n + nn
            print(f"v4, {syms} symbols per entry: {n / look:.3f} symbols per lookup, slow path "
                  f"{slow / look:.5f} of lookups ({len(units)} units, {a.blocks} random blocks each)")
        print(f"exponent codes (DF11 Huffman): {bits / weights:.3f} bits per weight, {len(units)} units")
    if a.m3_source:
        src = Dir(a.m3_source)
        names = [f"{a.m3_unit}.{x}.weight" for x in ATTRS]
        w = np.concatenate([src.read(n).view("<u2") for n in names])
        enc = m3.encode(w)
        fast, st = m3.fast_table(enc["code_len"]), m3.slow_tables(enc["code_len"])
        sym = (w.astype(np.int64) >> 4) & 0x7FF
        L = enc["code_len"].astype(np.int64)
        look = slow = n = 0
        for b in rng.integers(0, w.size // 64, a.m3_blocks):
            p, i = m3.block_start(enc, int(b)), 0
            while i < 64:
                x = m3.peek32(enc["words"], p)
                e = int(fast[x >> 20])
                k = e >> 26
                look += 1
                if k:
                    i += k
                    p += (e >> 22) & 15
                else:
                    _, l = m3.slow_decode(x, st)
                    i += 1
                    p += l
                    slow += 1
            n += 64
        print(f"m3 ({a.m3_unit}): mean code length {L[sym].mean():.3f} bits, codes > 12 bits "
              f"{(L[sym] > 12).mean():.5f} of symbols; {n / look:.3f} symbols per lookup, slow path "
              f"{slow / look:.4f} of lookups ({a.m3_blocks} random blocks)")


if __name__ == "__main__":
    main()
