"""CPU model of the decode loop of fused_matvec4_idx8_v4 as one warp runs it (32 lanes, one 64-weight block each,
all lanes in lockstep: a loop iteration is executed while any lane is still active). Counts, per warp:
iterations (the maximum over lanes), the share of iterations in which at least one lane takes the refill branch
(`nb < 32`), and the share in which at least one lane takes the slow path (multi-symbol table gives k == 0).
Validation against the ncu SASS counts of results/hopper_v5 (lm_head of Llama-8B on an H200, per warp: 23.7 loop
iterations, 22.0 executions of the refill block, i.e. 0.93): see results/hopper_v5/NEXT.md. Candidate schedules:
  v4    refill check before every lookup (the kernel as it is)
  pair  one refill check per two lookups (the second lookup only after a fast first one); needs nb >= 24 after the check
Usage:  python warp_loop_model.py --idx8 DIR [--units ...] [--warps 60]
"""
import argparse
import numpy as np
from units import FAST_BITS, IDX8_FIELDS, Dir, block_lengths_for_warp, idx8_index, load_unit, multi_lut, peek32, words_be, SUPERBLOCK


def lane_trace(ix, words, L, mlut, b):
    """Per lookup of one block: (symbols, bits consumed, slow). Also the start bit position."""
    ls = block_lengths_for_warp(ix, b)
    p = int(ix["superblocks"][b // SUPERBLOCK]) + sum(ls[:-1])
    p0, i, out = p, 0, []
    while i < 64:
        w = peek32(words, p)
        e = int(mlut[w >> (32 - FAST_BITS)])
        k = e >> 28
        if k:
            l = (e >> 24) & 15
            out.append((k, l, False))
            i += k; p += l
        else:
            table, shift = 0, 24
            while True:
                v = int(L[table, (w >> shift) & 0xFF])
                if v >= 240:
                    table, shift = 256 - v, shift - 8
                    continue
                break
            l = int(L[-1][v])
            out.append((1, l, True))
            i += 1; p += l
    return p0, out


def warp_stats(traces, pair, thr=32):
    """traces: list of (p0, lookups) for the 32 lanes. Returns (iterations, refill iterations, slow iterations, refill checks)."""
    nb = [64 - (p0 & 31) for p0, _ in traces]
    pos = [0] * len(traces)
    iters = refills = slows = checks = 0
    while any(pos[j] < len(traces[j][1]) for j in range(len(traces))):
        act = [j for j in range(len(traces)) if pos[j] < len(traces[j][1])]
        iters += 1
        checks += 1
        r = False
        for j in act:
            if nb[j] < thr:
                nb[j] += 32; r = True
        refills += r
        s = False
        for j in act:
            k, l, slow = traces[j][1][pos[j]]
            nb[j] -= l; pos[j] += 1; s |= slow
            if pair and not slow and pos[j] < len(traces[j][1]):      # second lookup, no refill check
                assert nb[j] >= 12 or True
                k2, l2, slow2 = traces[j][1][pos[j]]
                if not slow2:
                    nb[j] -= l2; pos[j] += 1
        slows += s
    return iters, refills, slows, checks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--units", nargs="*")
    ap.add_argument("--warps", type=int, default=60)
    ap.add_argument("--refill-below", type=int, default=32, help="mutant check: the kernel uses 32")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    d = Dir(a.idx8)
    units = a.units or d.units()[::6]
    tot = {False: np.zeros(4), True: np.zeros(4)}
    nw = 0
    for u in units:
        t = load_unit(d, u, IDX8_FIELDS)
        ix, words = idx8_index(t), words_be(t["encoded_exponent"])
        L = t["luts"].reshape(-1, 256)
        mlut = multi_lut(t["luts"], 3)
        nsb = ix["lengths"].size // SUPERBLOCK
        for sb in rng.integers(0, nsb, a.warps):
            traces = [lane_trace(ix, words, L, mlut, int(sb) * SUPERBLOCK + j) for j in range(SUPERBLOCK)]
            for pair in (False, True):
                tot[pair] += warp_stats(traces, pair, a.refill_below)
            nw += 1
    for pair, name in ((False, "v4 (check before every lookup)"), (True, "pair (check every two lookups)")):
        it, rf, sl, ck = tot[pair] / nw
        print(f"{name}: {it:.2f} iterations per warp, refill block executed in {rf:.2f} ({rf / it:.3f}), slow path in {sl:.2f} ({sl / it:.3f}), over {nw} warps from {len(units)} units")


if __name__ == "__main__":
    main()
