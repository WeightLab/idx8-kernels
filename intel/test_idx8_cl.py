"""Tests of the OpenCL decoder on whatever OpenCL device is available (pocl on the CPU, or
the Intel GPU): python -m unittest test_idx8_cl. Needs work/qwen3-0.6b-idx8 (made by the
df11pack command in results/compress_qwen3-0.6b.log) and the source model; a missing input
is a failure, not a skip. The decoding tests run each kernel variant that writes weights; the
NOWRITE variants (decode only) are checked against per-block exponent sums of the source.
TestFastTable and the work-group-size check test the tables and the host code, not each variant.
IDX8_KERNEL_SRC / IDX8_FAST_SRC can point at another v1 / v3-v4 source (mutants)."""

import os
import unittest
from pathlib import Path

import numpy as np

import idx8_cl
import idx8_format as fmt

HERE = Path(__file__).resolve().parent
IDX8 = HERE / "work/qwen3-0.6b-idx8"
SOURCE = Path(os.environ.get("IDX8_SOURCE", HERE.parents[1] / "bf16-exponent-compression/real_model"))
PLATFORM = os.environ.get("OPENCL_PLATFORM")
SRC_V1 = Path(os.environ["IDX8_KERNEL_SRC"]).read_text() if os.environ.get("IDX8_KERNEL_SRC") else None
SRC_FAST = Path(os.environ["IDX8_FAST_SRC"]).read_text() if os.environ.get("IDX8_FAST_SRC") else None


def decoder(dev, threads, variant):
    src = SRC_V1 if variant == "v1" else SRC_FAST
    return idx8_cl.Decoder(dev, threads, variant, tiles=3, source=src)


def unit0():
    if not (IDX8 / "config.json").exists() or not SOURCE.exists():
        raise AssertionError(f"missing input: {IDX8} or {SOURCE} (see results/compress_qwen3-0.6b.log)")
    d, src = fmt.Dir(IDX8), fmt.Dir(SOURCE)
    unit = d.units()[0]
    t = fmt.load_unit(d, unit, fmt.IDX8_FIELDS)
    ref = np.concatenate([src.read(n).view("<u2") for n in fmt.unit_weight_names(IDX8, unit)])
    return t, ref


class TestFastTable(unittest.TestCase):
    """fast_lut against a full walk of DF11's tables: every code position of the synthetic unit, and the first
    200,000 positions (about 1.3%) of 2 of the 28 real units."""

    def check(self, idx8_dir, max_units):
        d = fmt.Dir(idx8_dir)
        for unit in d.units()[:max_units]:
            t = fmt.load_unit(d, unit, fmt.IDX8_FIELDS)
            L = t["luts"].reshape(-1, 256)
            lens = L[-1].astype(np.int64)
            flut = fmt.fast_lut(t["luts"]).astype(np.int64)
            words = fmt.words_be(t["encoded_exponent"])
            # every bit position where a code starts: walk the whole stream once
            ix = fmt.idx8_index(t)
            p, starts = 0, []
            total = ix["total_bits"]
            while p < total:
                w = fmt.peek32(words, p)
                table, shift = 0, 24
                v = int(L[0, w >> 24])
                while v >= 240 and shift > 0:
                    table, shift = 256 - v, shift - 8
                    v = int(L[table, (w >> shift) & 0xFF])
                starts.append((w, v))
                p += int(lens[v])
                if len(starts) >= 200_000:  # enough positions per unit
                    break
            w = np.array([s[0] for s in starts], np.int64)
            sym = np.array([s[1] for s in starts], np.int64)
            e = flut[w >> 20]
            kept = e != 0
            with self.subTest(unit=unit):
                self.assertGreater(int(kept.sum()), 0)
                np.testing.assert_array_equal(e[kept] & 0xFF, sym[kept])
                np.testing.assert_array_equal(e[kept] >> 8, lens[sym[kept]])

    def test_synthetic_large_exponents(self):
        self.check(HERE / "testdata/idx8", 1)

    def test_real_model(self):
        self.check(IDX8, 2)


class TestDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = idx8_cl.device(PLATFORM)
        cls.full = [v for v, (_, _, nw) in idx8_cl.VARIANTS.items() if not nw]
        cls.nowrite = [v for v, (_, _, nw) in idx8_cl.VARIANTS.items() if nw]
        cls.decs = {v: decoder(cls.dev, 64, v) for v in cls.full}
        cls.t, cls.ref = unit0()

    def check_all(self, t, n, decs=None):
        for v, dec in (decs or self.decs).items():
            with self.subTest(variant=v):
                np.testing.assert_array_equal(dec.decode(t, n), self.ref[:n])

    def test_unit_equals_source(self):
        self.check_all(self.t, self.ref.size)

    def test_other_work_group_size(self):
        self.check_all(self.t, self.ref.size, {v: decoder(self.dev, 128, v) for v in self.full})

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
        self.check_all(t, self.ref.size)

    def test_partial_last_block(self):
        # The first n - 17 weights only (not a multiple of 4 or of the block): they must match.
        self.check_all(self.t, self.ref.size - 17)

    def test_nowrite_exponent_sums(self):
        want = idx8_cl.exponent_sums(self.ref)
        for v in self.nowrite:
            for T in (64, 128):
                with self.subTest(variant=v, threads=T):
                    np.testing.assert_array_equal(decoder(self.dev, T, v).decode(self.t, self.ref.size), want)
        n = self.ref.size - 17  # a partial last block
        for v in self.nowrite:
            with self.subTest(variant=v, partial=True):
                got = decoder(self.dev, 64, v).decode(self.t, n)
                np.testing.assert_array_equal(got, idx8_cl.exponent_sums(self.ref[:n]))

    def test_large_exponents(self):
        # testdata/: a synthetic unit whose common exponents are >= 128 (make_testdata.py), so
        # multi-symbol lookups carry symbols with the top bit set, which real weights never do.
        d, src = fmt.Dir(HERE / "testdata/idx8"), fmt.Dir(HERE / "testdata/source")
        unit = d.units()[0]
        t = fmt.load_unit(d, unit, fmt.IDX8_FIELDS)
        ref = np.concatenate([src.read(n).view("<u2") for n in fmt.unit_weight_names(HERE / "testdata/idx8", unit)])
        self.assertGreater(float((((ref >> 7) & 0xFF) >= 128).mean()), 0.5)
        for v, (_, _, nw) in idx8_cl.VARIANTS.items():
            with self.subTest(variant=v):
                want = idx8_cl.exponent_sums(ref) if nw else ref
                np.testing.assert_array_equal(decoder(self.dev, 64, v).decode(t, ref.size), want)

    def test_dominant_one_bit_code(self):
        # testdata/dominant: one exponent has a 1-bit code (make_testdata.py --dominant)
        d, src = fmt.Dir(HERE / "testdata/dominant/idx8"), fmt.Dir(HERE / "testdata/dominant/source")
        unit = d.units()[0]
        t = fmt.load_unit(d, unit, fmt.IDX8_FIELDS)
        ref = np.concatenate(
            [src.read(n).view("<u2") for n in fmt.unit_weight_names(HERE / "testdata/dominant/idx8", unit)]
        )
        for v, (_, _, nw) in idx8_cl.VARIANTS.items():
            with self.subTest(variant=v):
                want = idx8_cl.exponent_sums(ref) if nw else ref
                np.testing.assert_array_equal(decoder(self.dev, 64, v).decode(t, ref.size), want)

    def test_threads_must_be_multiple_of_32(self):
        with self.assertRaises(ValueError):
            idx8_cl.Decoder(self.dev, 48)


if __name__ == "__main__":
    unittest.main()
