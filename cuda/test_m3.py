"""m3 (m3.py): encode, then decode block by block as the kernel does, bit for bit.

    python -m unittest test_m3      (numpy only; IDX8_SOURCE for the real-weights test)
"""
import os, unittest

import numpy as np

import m3


def roundtrip(test, w, n_check=None):
    m = m3.encode(w)
    fast, st = m3.fast_table(m["code_len"]), m3.slow_tables(m["code_len"])
    nb = w.size // m3.BLOCK
    blocks = range(nb) if n_check is None else sorted({0, nb - 1, *np.random.default_rng(1).integers(0, nb, n_check)})
    for b in blocks:
        got = m3.decode_block(m, int(b), fast, st)
        test.assertTrue(np.array_equal(got, w[b * m3.BLOCK:(b + 1) * m3.BLOCK]), f"block {b}")
    return m, fast


class Synthetic(unittest.TestCase):
    def test_long_codes_and_escapes(self):
        """A skewed alphabet: some codes longer than the 12-bit fast table, so the
        slow path runs; the very rare symbols give long blocks, so escapes occur."""
        rng = np.random.default_rng(0)
        p = 0.5 ** np.arange(1, 25)
        p /= p.sum()
        sym = rng.choice(np.arange(24) * 80 + 7, size=64 * 4096, p=p)   # 24 symbols, 2^-1 .. 2^-24
        sym[64 * 100:64 * 101] = 1847                                    # a block of the rarest one
        w = ((rng.integers(0, 2, sym.size) << 15) | (sym << 4) | rng.integers(0, 16, sym.size)).astype(np.uint16)
        m, fast = roundtrip(self, w)
        self.assertGreater(int(m["code_len"].max()), m3.FAST_BITS)
        self.assertGreater(m["esc_blocks"].size, 0)
        self.assertTrue((fast >> 26 == 2).any())                         # two symbols per lookup happen

    def test_every_code_at_its_boundary(self):
        """Each code alone at the top of the window, zeros after it: the first code of
        each length sits exactly on the previous length's limit."""
        rng = np.random.default_rng(2)
        counts = np.zeros(m3.NSYM, np.int64)
        counts[rng.choice(m3.NSYM, 300, replace=False)] = (2.0 ** rng.uniform(0, 22, 300)).astype(np.int64) + 1
        L = m3.huffman_lengths(counts)
        codes, *_ = m3.canonical(L)
        st = m3.slow_tables(L)
        for s in np.flatnonzero(L):
            w = int(codes[s]) << (32 - int(L[s]))
            self.assertEqual(m3.slow_decode(w, st), (int(s), int(L[s])), f"symbol {s}")

    def test_length_limit(self):
        counts = (2.0 ** np.arange(40)).astype(np.int64)                # powers of two: plain Huffman is 39 deep
        L = m3.huffman_lengths(np.concatenate([counts, np.zeros(2008, np.int64)]))
        self.assertLessEqual(int(L.max()), m3.MAXLEN)
        self.assertLessEqual(sum(2.0 ** -l for l in L if l), 1.0)       # Kraft: a valid prefix code


@unittest.skipUnless(os.environ.get("IDX8_SOURCE") or os.environ.get("SOURCE_DIR"),
                     "set SOURCE_DIR or IDX8_SOURCE (a Qwen3 model directory)")
class RealWeights(unittest.TestCase):
    def test_layer0(self):
        from units import Dir
        src = Dir(os.environ.get("IDX8_SOURCE") or os.environ["SOURCE_DIR"])
        w = src.read("model.layers.0.mlp.down_proj.weight").view("<u2")[: 64 * 32 * 2000]
        roundtrip(self, w, n_check=400)


if __name__ == "__main__":
    unittest.main()
