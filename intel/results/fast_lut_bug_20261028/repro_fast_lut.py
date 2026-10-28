"""Reproduce RESULTS.md section 5 on the CPU (no OpenCL): the fast-table bug and its fix.

    git show f0a16e9^:idx8_format.py > /tmp/idx8_format_old.py      # fast_lut before the fix (commit 1abf961, now f0a16e9)
    python results/fast_lut_bug_20261028/repro_fast_lut.py /tmp/idx8_format_old.py

Run from intel/. Needs testdata/ and work/qwen3-0.6b-idx8 (the 28 Qwen3-0.6B units of results/compress_qwen3-0.6b.log).
Prints, for the old and the current fast_lut: the v3 CPU reference decoder's wrong weights on the synthetic unit and the
first one; the property check (fast-table entry against a full walk) over the first 200,000 code positions of the
synthetic unit's stream and of the first real unit; and how many of the 4,096 entries differ in each real unit.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R))
import idx8_format as new

spec = importlib.util.spec_from_file_location("old", sys.argv[1])
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def walk(t, limit):
    L = t["luts"].reshape(-1, 256)
    lens = L[-1].astype(np.int64)
    words = new.words_be(t["encoded_exponent"])
    total = new.idx8_index(t)["total_bits"]
    p, ws, syms = 0, [], []
    while p < total and len(ws) < limit:
        w = new.peek32(words, p)
        table, shift = 0, 24
        v = int(L[0, w >> 24])
        while v >= 240 and shift > 0:
            table, shift = 256 - v, shift - 8
            v = int(L[table, (w >> shift) & 0xFF])
        ws.append(w)
        syms.append(v)
        p += int(lens[v])
    return np.array(ws), np.array(syms), p >= total


synth = new.Dir(R / "testdata/idx8")
u = synth.units()[0]
t = new.load_unit(synth, u, new.IDX8_FIELDS)
src = new.Dir(R / "testdata/source")
ref = np.concatenate([src.read(n).view("<u2") for n in new.unit_weight_names(R / "testdata/idx8", u)])
ix = new.idx8_index(t)
words = new.words_be(t["encoded_exponent"])
n = ref.size
for name, mod in (("old", old), ("new", new)):
    fl = mod.fast_lut(t["luts"])
    out = np.concatenate([new.decode_block_fast(t, ix, words, b, n, fl) for b in range(-(-n // 64))])
    bad = np.flatnonzero(out != ref)
    first = int(bad[0]) if bad.size else None
    print(f"synthetic unit, {name} fast_lut: v3 CPU reference wrong {bad.size} of {n}, first wrong weight {first}")

real = new.Dir(R / "work/qwen3-0.6b-idx8")
for label, d, unit in (("synthetic", synth, u), ("qwen3-0.6b first unit", real, real.units()[0])):
    tt = new.load_unit(d, unit, new.IDX8_FIELDS)
    ws, syms, reached_end = walk(tt, 200_000)
    for name, mod in (("old", old), ("new", new)):
        e = mod.fast_lut(tt["luts"]).astype(np.int64)[ws >> 20]
        k = e != 0
        wrong = int(((e[k] & 0xFF) != syms[k]).sum())
        print(
            f"property check, {label}, {name} fast_lut: {len(ws)} positions (whole stream: {reached_end}), wrong {wrong}"
        )

diffs = []
for unit in real.units():
    tt = new.load_unit(real, unit, ("luts",))
    diffs.append(int((old.fast_lut(tt["luts"]) != new.fast_lut(tt["luts"])).sum()))
print(
    f"qwen3-0.6b: {len(diffs)} units, entries differing between old and new fast_lut (of 4,096 each): max {max(diffs)}"
)
