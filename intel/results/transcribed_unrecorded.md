# Numbers transcribed from terminal output (weaker evidence)

Written 2026-10-28 (review `../REVIEW_2026-10-28.md`, M3). These numbers are quoted in `RESULTS.md`, `PREDICTIONS.md`
or `METHODOLOGY.md` but were seen only on screen; no data file holds them. They are copied here from the text where
they were first written, with that text's date. They are weaker evidence than a data file (NORMS 1.2) and nothing
depends on them except the context sentences that cite them.

| number | what | first written in | date |
|---|---|---|---|
| 8.4 GB/s | setup check: a float copy of 16 M floats (2 reads + 1 write) on the HD 500 | `PREDICTIONS.md` line 9 | 2026-10-03 |
| about 168 ms | one Qwen3-0.6B unit decoded by the v1 kernel on the dev box CPU through pocl (smoke test) | `RESULTS.md` section 1 | 2026-10-03 |
| 27,136 bytes | local memory of v3 at 256 work-items on pocl (CPU driver) | `PREDICTIONS.md` (fourth GPU run) | 2026-10-04 |
| about 58% | v4s3g decode-only time as a share of the full kernel's, pocl CPU smoke test | `PREDICTIONS.md` (fifth GPU run) | 2026-10-04 |

The pocl version of the CPU runs was not recorded either.
