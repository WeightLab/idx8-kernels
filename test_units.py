"""The CPU reference must decode real df11pack idx8 units back to their source,
bit for bit. It is the algorithm the kernel implements, checked without a GPU.

    python -m unittest -v      (needs IDX8_DIR and SOURCE_DIR, see README)
"""
import os, unittest

import numpy as np

from units import Dir, decode_block, idx8_index, load_unit, source_bf16, words_be, IDX8_FIELDS, ESCAPE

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


if __name__ == "__main__":
    unittest.main()
