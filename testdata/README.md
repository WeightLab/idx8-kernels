# Synthetic test unit with large exponents

Made by `../make_testdata.py` (seed 2026): one unit, two 256 x 256 BF16 matrices of
N(0, 8^2) weights, 80% of the exponents >= 128, so the decoders' multi-symbol lookups carry
symbols with the top bit set, which real weights never do. `source/` is the BF16 file;
`idx8/` its df11pack 0.1.1 `--index idx8 --safe` compression; `df11/` its default (DF11)
compression with `--safe` (made in ../df11-new-decoders, commit 8fcf9be). On this unit the
old fast table was wrong (RESULTS.md section 5).
