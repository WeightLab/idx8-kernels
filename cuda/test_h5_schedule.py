"""The tile schedule of fused_matvec5_idx8_v4, re-written in Python from the kernel's own formulas (CPU only):
every 64-weight block of a matrix is handled once, every output row is written once, and the "next tile" values
a thread carries (valid2, lb2) are the ones it uses at its next iteration. This checks the schedule logic only,
not the CUDA code; the CUDA code is checked on a GPU by bench_fused.py --kernel 6 (bit for bit against variant 4).
    python3 test_h5_schedule.py
"""
import math, sys
import unittest


def schedule(out_features, in_features, grid, first_block=0):
    spr = in_features // 2048
    T = 32 * spr * max(1, 16 // spr)
    rows = (T // 32) // spr
    n_tiles = math.ceil(out_features / rows)
    b_count = out_features * in_features // 64
    handled, written, carried_ok = {}, {}, True
    for bid in range(grid):                                   # CUDA blocks
        for tid in range(T):                                  # threads
            tile = bid
            lb = tile * T + tid
            valid = tile < n_tiles and lb < b_count
            it = 0
            while tile < n_tiles:
                tile2 = tile + grid
                lb2 = tile2 * T + tid
                valid2 = tile2 < n_tiles and lb2 < b_count
                if valid:
                    handled[lb] = handled.get(lb, 0) + 1
                r = tile * rows + tid
                if tid < rows and r * in_features < b_count * 64:
                    written[r] = written.get(r, 0) + 1
                tile, lb, valid = tile2, lb2, valid2          # what the kernel carries
                it += 1
                # at the top of the next iteration the kernel recomputes nothing: check the carried values are the true ones
                if tile < n_tiles:
                    carried_ok &= (lb == tile * T + tid) and (valid == (lb < b_count))
    return T, rows, n_tiles, b_count, handled, written, carried_ok


fails = 0
def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name); fails += not cond

for out_f, in_f in ((4096, 4096), (14336, 4096), (4096, 14336), (1024, 4096), (128256 // 64, 4096), (100, 4096), (7, 2048)):
    n_tiles = math.ceil(out_f / max(1, 16 // (in_f // 2048)))
    for grid in sorted({1, 3, 7, n_tiles, max(1, n_tiles // 3), 132 * 3}):
        grid = min(grid, n_tiles)
        T, rows, nt, bc, handled, written, ok = schedule(out_f, in_f, grid)
        good = (sorted(handled) == list(range(bc)) and all(v == 1 for v in handled.values())
                and sorted(written) == list(range(out_f)) and all(v == 1 for v in written.values()) and ok)
        check(f"out {out_f} in {in_f} T {T} rows {rows} tiles {nt} grid {grid}: every block once, every row once, carried values right", good)

# a schedule that skips (grid stride of the wrong size) must be caught
def broken(out_features, in_features, grid):
    spr = in_features // 2048; T = 32 * spr * max(1, 16 // spr); rows = (T // 32) // spr
    n_tiles = math.ceil(out_features / rows); b_count = out_features * in_features // 64
    handled = {}
    for bid in range(grid):
        for tid in range(T):
            tile = bid
            while tile < n_tiles:
                lb = tile * T + tid
                if lb < b_count: handled[lb] = handled.get(lb, 0) + 1
                tile += grid + 1                                   # MUTANT: wrong stride
    return handled, b_count
h, bc = broken(4096, 4096, 3)
check("MUTANT: a wrong grid stride is detected (blocks missed or repeated)", not (sorted(h) == list(range(bc)) and all(v == 1 for v in h.values())))


class AllChecks(unittest.TestCase):
    """The checks above run at import; under `python -m unittest` this fails when any of them failed."""

    def test_all_checks_pass(self):
        self.assertEqual(fails, 0)


if __name__ == "__main__":
    sys.exit(1 if fails else 0)
