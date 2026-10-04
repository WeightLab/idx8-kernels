# Synthetic test unit with large exponents

Made by `../make_testdata.py` (seed 2026): one unit, two 256 x 256 BF16 matrices of
N(0, 8^2) weights, 80% of the exponents >= 128, so the decoders' multi-symbol lookups carry
symbols with the top bit set, which real weights never do. `source/` is the BF16 file;
`idx8/` its df11pack 0.1.1 `--index idx8 --safe` compression; `df11/` its default (DF11)
compression with `--safe` (made in ../../df11-kernels/cuda, commit 8fcf9be). On this unit the
old fast table was wrong (RESULTS.md section 5).

`dominant/` (made by `../make_testdata.py --dominant`, seed 2027): 70% of the weights share
exponent 126, which gets a 1-bit code, so a code can start at a window's last bit; in idx8
(`dominant/idx8`) and DF11 (`dominant/df11`) form, from the same `dominant/source`. Added
after a DF11 mutant (the window-end cut one bit late) survived on every other input.
