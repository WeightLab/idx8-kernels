"""The decode loop of fused_matvec5_idx8_v4 with H5_PAIR=0 and H5_PAIR=1, re-written in Python from the kernel's own
statements (64-bit bit buffer, refill of 32 bits when fewer than 32 are valid, 12-bit multi-symbol lookups, slow path),
run on real idx8 units and compared with units.decode_block_multi (the CPU reference the GPU decoders are checked
against). Checks the loop logic only, not the CUDA code (that is bench_fused.py --kernel 6 on a GPU, bit for bit against
variant 4). Mutants that must fail: more lookups per refill check ("triple": 3, "quad": 4): with too few valid bits the 12-bit
window reads zero bits. (A second lookup allowed to take the slow path without a refill was tried as a mutant on
2026-10-19 and decoded all 2,800 blocks right: the slow codes met there fit in the >= 20 valid bits. The kernel keeps
the guard anyway, since nothing bounds slow code lengths to 20 bits.)
    python test_h5_pair.py --idx8 DIR [--blocks 300]
"""
import argparse
import sys

import numpy as np

from units import IDX8_FIELDS, SUPERBLOCK, Dir, block_lengths_for_warp, decode_block_multi, idx8_index, \
    load_unit, multi_lut, words_be

M64 = (1 << 64) - 1


def kernel_loop(words, L, mlut, p, mode):
    """Exponents of one block as the kernel loop decodes them. mode: v4, pair, triple, quad."""
    w = lambda j: int(words[j]) if j < len(words) else 0
    wi, sh = p >> 5, p & 31
    buf = (((w(wi) << 32) | w(wi + 1)) << sh) & M64
    nb, wi = 64 - sh, wi + 2
    row = [0] * 72
    i = 0
    extra = {"v4": 0, "pair": 1, "triple": 2, "quad": 3}[mode]

    def fast(buf, nb, i):
        m = int(mlut[buf >> 52]); k = m >> 28
        if not k:
            return None
        for j in range(3):
            row[i + j] = (m >> (8 * j)) & 0xFF
        l = (m >> 24) & 15
        return (buf << l) & M64, nb - l, i + k

    def slow(buf, nb, i):
        x = buf >> 32
        table, shift = 0, 24
        v = int(L[0, (x >> 24) & 0xFF])
        while v >= 240 and shift > 0:
            table = 256 - v; shift -= 8
            v = int(L[table, (x >> shift) & 0xFF])
        row[i] = v
        l = int(L[-1][v])
        return (buf << l) & M64, nb - l, i + 1

    while i < 64:
        if nb < 32:
            buf |= (w(wi) << (32 - nb)) & M64; wi += 1; nb += 32
        r = fast(buf, nb, i)
        if r:
            buf, nb, i = r
            for _ in range(extra):
                if i >= 64:
                    break
                r = fast(buf, nb, i)
                if not r:
                    break
                buf, nb, i = r
            continue
        buf, nb, i = slow(buf, nb, i)
    return row[:64]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--blocks", type=int, default=300)
    a = ap.parse_args()
    d = Dir(a.idx8)
    rng = np.random.default_rng(1)
    bad = {m: 0 for m in ("v4", "pair", "triple", "quad")}
    n = 0
    for u in d.units()[::4]:
        t = load_unit(d, u, IDX8_FIELDS)
        ix, words = idx8_index(t), words_be(t["encoded_exponent"])
        L = t["luts"].reshape(-1, 256)
        mlut = multi_lut(t["luts"], 3)
        nw = t["sign_mantissa"].size
        nblk = ix["lengths"].size - (1 if nw % 64 else 0)        # whole blocks only
        for b in rng.integers(0, nblk, a.blocks):
            b = int(b)
            ref = list((decode_block_multi(t, ix, words, b, nw, mlut, 3).astype(np.int64) >> 7) & 0xFF)
            ls = block_lengths_for_warp(ix, b)
            p = int(ix["superblocks"][b // SUPERBLOCK]) + sum(ls[:-1])
            for m in bad:
                bad[m] += kernel_loop(words, L, mlut, p, m) != ref
            n += 1
    print(f"{n} blocks: " + ", ".join(f"{m} {bad[m]} wrong" for m in bad))
    ok = bad["v4"] == 0 and bad["pair"] == 0 and min(bad["triple"], bad["quad"]) > 0
    print("PASS" if ok else "FAIL", "(v4 and pair must decode every block exactly; each mutant must fail on at least one block)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
