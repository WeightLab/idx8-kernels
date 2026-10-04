"""The idx8 + 4-bit mantissa reference: exponents from an idx8 unit of a rounded
model, raw part from its m4 files, must decode to the rounded model bit for bit.

    M4_IDX8=... M4_RAW=... M4_SOURCE=... python -m unittest test_m4 -v
"""
import os, unittest

import numpy as np

from m4 import unpack_m4
from units import IDX8_FIELDS, Dir, decode_block, idx8_index, load_unit, source_bf16, words_be

ATTRS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


@unittest.skipUnless(all(os.environ.get(k) for k in ("M4_IDX8", "M4_RAW", "M4_SOURCE")), "set M4_*")
class M4Reference(unittest.TestCase):
    def test_units_decode_to_the_rounded_model(self):
        idx8, raw, src = Dir(os.environ["M4_IDX8"]), Dir(os.environ["M4_RAW"]), Dir(os.environ["M4_SOURCE"])
        rng = np.random.default_rng(1)
        for u in [x for x in idx8.units() if x.startswith("model.layers.")][:3]:
            t = load_unit(idx8, u, IDX8_FIELDS)
            n = t["sign_mantissa"].size
            # Replace the raw part with what the kernel will read.
            t["sign_mantissa"] = unpack_m4(raw.read(f"{u}.m4_signs"), raw.read(f"{u}.m4_nibbles"), n)
            ix, words = idx8_index(t), words_be(t["encoded_exponent"])
            want = source_bf16(src, u, [f"{a}" for a in ATTRS])
            self.assertFalse(np.any(want & 0x7), "source must be the rounded model")
            nb = ix["lengths"].size
            for b in {0, nb - 1, *[int(x) for x in ix["esc_blocks"]], *rng.integers(0, nb, 200).tolist()}:
                s, e = b * ix["block"], min((b + 1) * ix["block"], n)
                self.assertTrue(np.array_equal(decode_block(t, ix, words, b, n), want[s:e]), f"{u} {b}")


if __name__ == "__main__":
    unittest.main()
