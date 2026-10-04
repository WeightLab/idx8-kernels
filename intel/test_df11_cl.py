"""Tests of the OpenCL DF11 decoder on whatever OpenCL device is available: python -m
unittest test_df11_cl. Needs work/qwen3-0.6b-df11 (results/compress_qwen3-0.6b_df11.log)
and the source model; a missing input is a failure. Every test runs each variant.
IDX8_DF11_SRC can point at another kernel source (mutants)."""

import os
import unittest
from pathlib import Path

import numpy as np
import pyopencl as cl

import df11_cl
import df11_format as fmt
import idx8_cl

HERE = Path(__file__).resolve().parent
DF11 = HERE / "work/qwen3-0.6b-df11"
SOURCE = Path(os.environ.get("IDX8_SOURCE", HERE.parents[1] / "bf16-exponent-compression/real_model"))
PLATFORM = os.environ.get("OPENCL_PLATFORM")
SRC = Path(os.environ["IDX8_DF11_SRC"]).read_text() if os.environ.get("IDX8_DF11_SRC") else None


def unit(ddir, sdir):
    if not (Path(ddir) / "config.json").exists() or not Path(sdir).exists():
        raise AssertionError(f"missing input: {ddir} or {sdir} (see results/compress_qwen3-0.6b_df11.log)")
    d, src = fmt.Dir(ddir), fmt.Dir(sdir)
    u = d.units()[0]
    return fmt.load_unit(d, u, fmt.DF11_FIELDS), df11_cl.source_weights(src, ddir, u)


class TestDf11Decoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = idx8_cl.device(PLATFORM)

    def check(self, t, ref, sizes):
        for v in df11_cl.VARIANTS:
            for T in sizes:
                with self.subTest(variant=v, threads=T):
                    np.testing.assert_array_equal(df11_cl.Df11Decoder(self.dev, T, v, source=SRC).decode(t), ref)

    def test_real_unit_equals_source(self):
        self.check(*unit(DF11, SOURCE), (64, 128, 256))

    def test_synthetic_large_exponents(self):
        self.check(*unit(HERE / "testdata/df11", HERE / "testdata/source"), (64, 256))

    def test_dominant_one_bit_code(self):
        # testdata/dominant: one exponent has a 1-bit code, so a code can start at bit 63 and end at 64
        self.check(*unit(HERE / "testdata/dominant/df11", HERE / "testdata/dominant/source"), (64, 256))

    def test_repeated_decodes(self):
        # A missing barrier is a race: it shows on some runs only. Decode the same unit
        # several times at every size; every run must equal the source.
        t, ref = unit(DF11, SOURCE)
        for T in (64, 128, 256):
            dec = df11_cl.Df11Decoder(self.dev, T, "df11m11", source=SRC)
            u = dec.upload(t)
            for r in range(8):
                dec.run(u).wait()
                out = np.empty(u["n"], np.uint16)
                cl.enqueue_copy(dec.q, out, u["out"]).wait()
                with self.subTest(threads=T, run=r):
                    np.testing.assert_array_equal(out, ref)

    def test_threads_must_divide_512(self):
        with self.assertRaises(ValueError):
            df11_cl.Df11Decoder(self.dev, 96)


if __name__ == "__main__":
    unittest.main()
