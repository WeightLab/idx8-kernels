# Synthetic test unit with large exponents

Copied from `../idx8-intel/testdata/` (made by `../idx8-intel/make_testdata.py`, seed 2026,
commit 1abf961): one unit, two 256 x 256 BF16 matrices of N(0, 8^2) weights (80% of the
exponents >= 128), compressed by df11pack 0.1.1 `--index idx8 --safe`. Real weights never
make the multi-symbol lookups carry symbols >= 128, and on this unit the old fast_lut
returned a wrong symbol (units.py fast_lut docstring). Used by test_units.py
`LargeExponents`.
