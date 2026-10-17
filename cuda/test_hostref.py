"""hostref against a brute-force rounding: every finite BF16 value, sorted, nearest one
chosen in float64, ties to the even bit pattern. CPU only.

    python -m unittest test_hostref
"""
import unittest

import numpy as np

from hostref import bf16_to_f64, f64_to_bf16

ALL = np.arange(1 << 16, dtype=np.uint32).astype(np.uint16)
FINITE = ALL[np.isfinite(bf16_to_f64(ALL))]
VALS = bf16_to_f64(FINITE)
ORDER = np.argsort(VALS, kind="stable")
SV, SB = VALS[ORDER], FINITE[ORDER]


def brute(x):
    """Nearest finite BF16 by search; ties to even; -0.0 and +0.0 kept by sign."""
    out = np.empty(len(x), np.uint16)
    for i, v in enumerate(x):
        j = np.searchsorted(SV, v)
        cand = [k for k in (j - 1, j, j + 1) if 0 <= k < len(SV)]
        d = [abs(SV[k] - v) for k in cand]
        best = [cand[n] for n in range(len(cand)) if d[n] == min(d)]
        bits = sorted({int(SB[k]) for k in best if not (SV[k] == 0 and np.signbit(SV[k]) != np.signbit(v))} or
                      {int(SB[k]) for k in best})
        out[i] = next((b for b in bits if b % 2 == 0), bits[0])
    return out


def two_step(x):
    """A wrong version, for the mutant check: float64 -> float32 to nearest, then BF16."""
    b = np.asarray(x, np.float64).astype(np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def cases():
    rng = np.random.default_rng(1)
    pos = VALS[(VALS > 0) & (VALS < 1e30)]
    a = rng.choice(pos, 2000)
    nxt = bf16_to_f64(f64_to_bf16(a * (1 + 2 ** -7)))          # the BF16 value above a (or near)
    mid = (a + nxt) / 2                                          # exact ties in float64
    trap = np.nextafter(mid, 0)                                 # just below a tie: float32 would round onto it
    x = np.concatenate([rng.standard_normal(3000), rng.standard_normal(1000) * 1e-30,
                        mid, -mid, trap, -trap, np.nextafter(mid, np.inf), [0.0, -0.0, 1.0, -1.0]])
    return x, trap


class TestHostref(unittest.TestCase):
    def test_roundtrip_exact(self):
        self.assertTrue(np.array_equal(f64_to_bf16(VALS), FINITE))

    def test_against_brute_force(self):
        x, _ = cases()
        self.assertTrue(np.array_equal(f64_to_bf16(x), brute(x)))

    def test_mutant_two_step_rounding_caught(self):
        _, trap = cases()
        self.assertFalse(np.array_equal(two_step(trap), brute(trap)))


if __name__ == "__main__":
    unittest.main()
