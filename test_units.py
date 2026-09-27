"""The CPU reference must decode real df11pack idx8 units back to their source,
bit for bit. It is the algorithm the kernel implements, checked without a GPU.

    python -m unittest -v      (needs IDX8_DIR and SOURCE_DIR, see README)
"""
import os, unittest

import numpy as np

from units import Dir, decode_block, decode_block_fast, decode_block_multi, fast_lut, multi_lut, idx8_index, load_unit, source_bf16, words_be, IDX8_FIELDS

ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


@unittest.skipUnless(os.environ.get("IDX8_DIR") and os.environ.get("SOURCE_DIR"), "set IDX8_DIR, SOURCE_DIR")
class ReferenceDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out, cls.src = Dir(os.environ["IDX8_DIR"]), Dir(os.environ["SOURCE_DIR"])

    def check_unit(self, unit, tensors, n_random=300):
        t = load_unit(self.out, unit, IDX8_FIELDS)
        ix, words = idx8_index(t), words_be(t["encoded_exponent"])
        want = source_bf16(self.src, unit, tensors)
        n = want.size
        nb = ix["lengths"].size
        rng = np.random.default_rng(0)
        esc = [int(b) for b in ix["esc_blocks"]]
        # First, last, every escaped block and the block after each, whole
        # superblocks' edges, and a random sample.
        picks = {0, 1, 31, 32, nb - 1, *esc, *[b + 1 for b in esc if b + 1 < nb],
                 *rng.integers(0, nb, n_random).tolist()}
        for b in sorted(picks):
            got = decode_block(t, ix, words, b, n)
            s, e = b * ix["block"], min((b + 1) * ix["block"], n)
            self.assertTrue(np.array_equal(got, want[s:e]), f"{unit} block {b}")
        return len(picks), len(esc)

    def test_layers(self):
        units = [u for u in self.out.units() if u.startswith("model.layers.")]
        self.assertGreater(len(units), 0)
        total_esc = 0
        for u in units[:4]:
            n, e = self.check_unit(u, [f"{a}" for a in ATTRS])
            total_esc += e
        # At least one real escape must have been exercised.
        self.assertGreater(total_esc, 0, "no escaped block in the units checked")


@unittest.skipUnless(os.environ.get("IDX8_DIR"), "set IDX8_DIR")
class FastTable(unittest.TestCase):
    """Kernel v3's one-lookup table must decode exactly what DF11's tables decode
    (decode_block, checked against the source above), escapes included."""

    def test_same_as_reference(self):
        d = Dir(os.environ["IDX8_DIR"])
        rng = np.random.default_rng(1)
        fast = total = 0
        for u in d.units()[:6]:
            t = load_unit(d, u, IDX8_FIELDS)
            ix, words, flut = idx8_index(t), words_be(t["encoded_exponent"]), fast_lut(t["luts"])
            n, nb = t["sign_mantissa"].size, ix["lengths"].size
            esc = [int(b) for b in ix["esc_blocks"]]
            for b in sorted({0, nb - 1, *esc[:20], *rng.integers(0, nb, 100).tolist()}):
                self.assertTrue(np.array_equal(decode_block_fast(t, ix, words, b, n, flut),
                                               decode_block(t, ix, words, b, n)), f"{u} block {b}")
            fast += int((flut != 0).sum()); total += flut.size
        # Share of 12-bit prefixes resolved in one lookup. An estimate of the share
        # of symbols on the fast path, exact only if each code of length l had
        # probability 2^-l (measured: 0.026% slow on 0.6B vs 0.024% estimated).
        print(f"\n  fast path covers {fast / total:.4%} of the stream")
        self.assertGreater(fast / total, 0.99)


@unittest.skipUnless(os.environ.get("IDX8_DIR"), "set IDX8_DIR")
class MultiTable(unittest.TestCase):
    """Kernel v4's multi-symbol table, 3 and 4 symbols per lookup, must decode
    exactly what DF11's tables decode: the first and last block, up to 20 escaped
    blocks where a unit has them, and a random sample. (Qwen3 units are whole
    blocks, so no short last block occurs here.)"""

    def test_same_as_reference(self):
        d = Dir(os.environ["IDX8_DIR"])
        rng = np.random.default_rng(2)
        for u in d.units()[:4] + d.units()[-1:]:
            t = load_unit(d, u, IDX8_FIELDS)
            ix, words = idx8_index(t), words_be(t["encoded_exponent"])
            n, nb = t["sign_mantissa"].size, ix["lengths"].size
            esc = [int(b) for b in ix["esc_blocks"]]
            picks = sorted({0, nb - 1, *esc[:20], *rng.integers(0, nb, 60).tolist()})
            for s in (3, 4):
                mlut = multi_lut(t["luts"], s)
                for b in picks:
                    self.assertTrue(np.array_equal(decode_block_multi(t, ix, words, b, n, mlut, s),
                                                   decode_block(t, ix, words, b, n)), f"{u} block {b} s={s}")

    def test_entries(self):
        """Hand-checkable property: every entry's symbols re-encode to its prefix."""
        d = Dir(os.environ["IDX8_DIR"])
        t = load_unit(d, d.units()[0], IDX8_FIELDS)
        flut = fast_lut(t["luts"]).astype(np.int64)
        for s in (3, 4):
            m = multi_lut(t["luts"], s).astype(np.int64)
            cnt = m >> (8 * s + 4)
            self.assertTrue((cnt >= 1).mean() > 0.99)
            self.assertEqual(int(cnt.max()), s)
            for x in (0, 1, 1234, 4095, *range(0, 4096, 97)):
                rest, used = x, 0
                for k in range(int(cnt[x])):
                    e = int(flut[rest])
                    self.assertEqual(e & 0xFF, (int(m[x]) >> (8 * k)) & 0xFF)
                    used += e >> 8
                    rest = (rest << (e >> 8)) & 4095
                self.assertEqual(used, (int(m[x]) >> (8 * s)) & 15)


if __name__ == "__main__":
    unittest.main()
