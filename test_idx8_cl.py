"""Tests of the OpenCL decoder on whatever OpenCL device is available (pocl on the CPU, or
the Intel GPU): python -m unittest test_idx8_cl. Needs work/qwen3-0.6b-idx8 (made by the
df11pack command in results/compress_qwen3-0.6b.log) and the source model; a missing input
is a failure, not a skip. IDX8_KERNEL_SRC can point at another kernel source (mutants)."""

import os
import unittest
from pathlib import Path

import numpy as np

import idx8_cl
import idx8_format as fmt

HERE = Path(__file__).resolve().parent
IDX8 = HERE / "work/qwen3-0.6b-idx8"
SOURCE = Path(os.environ.get("IDX8_SOURCE", HERE.parent / "bf16-exponent-compression/real_model"))
PLATFORM = os.environ.get("OPENCL_PLATFORM")
SRC = Path(os.environ["IDX8_KERNEL_SRC"]).read_text() if os.environ.get("IDX8_KERNEL_SRC") else idx8_cl.KERNEL_SRC


def unit0():
    if not (IDX8 / "config.json").exists() or not SOURCE.exists():
        raise AssertionError(f"missing input: {IDX8} or {SOURCE} (see results/compress_qwen3-0.6b.log)")
    d, src = fmt.Dir(IDX8), fmt.Dir(SOURCE)
    unit = d.units()[0]
    t = fmt.load_unit(d, unit, fmt.IDX8_FIELDS)
    ref = np.concatenate([src.read(n).view("<u2") for n in fmt.unit_weight_names(IDX8, unit)])
    return t, ref


class TestDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dec = idx8_cl.Decoder(idx8_cl.device(PLATFORM), 64, SRC)
        cls.t, cls.ref = unit0()

    def test_unit_equals_source(self):
        np.testing.assert_array_equal(self.dec.decode(self.t, self.ref.size), self.ref)

    def test_other_work_group_size(self):
        dec = idx8_cl.Decoder(self.dec.dev, 128, SRC)
        np.testing.assert_array_equal(dec.decode(self.t, self.ref.size), self.ref)

    def test_escape_path(self):
        # Mark more blocks as escaped (code 255) with their true lengths added to the escape
        # table (kept sorted): the output must not change. Blocks in different superblocks
        # and lanes; the unit's own escapes stay.
        t = dict(self.t)
        ix = fmt.idx8_index(t)
        lengths = ix["lengths"].copy()
        old_b, old_l = ix["esc_blocks"].astype(np.int64), ix["esc_lengths"].astype(np.int64)
        chosen = np.array([b for b in (0, 5, 31, 32, 77, len(lengths) - 1) if lengths[b] != 255], dtype=np.int64)
        self.assertGreater(len(chosen), 3)
        new_l = lengths[chosen].astype(np.int64) + ix["minlen"]
        lengths[chosen] = 255
        blocks = np.concatenate([old_b, chosen])
        lens = np.concatenate([old_l, new_l])
        order = np.argsort(blocks)
        t["idx8_lengths"] = lengths
        t["idx8_escape_blocks"] = blocks[order].astype("<u4").view(np.uint8)
        t["idx8_escape_lengths"] = lens[order].astype("<u4").view(np.uint8)
        np.testing.assert_array_equal(self.dec.decode(t, self.ref.size), self.ref)

    def test_partial_last_block(self):
        # A unit whose weight count is not a multiple of the block: decode the first
        # n - 17 weights only (the index covers them); they must match.
        n = self.ref.size - 17
        np.testing.assert_array_equal(self.dec.decode(self.t, n), self.ref[:n])

    def test_threads_must_be_multiple_of_32(self):
        with self.assertRaises(ValueError):
            idx8_cl.Decoder(self.dec.dev, 48, SRC)


if __name__ == "__main__":
    unittest.main()
