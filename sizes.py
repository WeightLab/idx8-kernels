"""Size of each variant of a model, in bits per compressed weight.

    python sizes.py --df11 D --idx8 D [--m4-df11 D --m4-idx8 D --m4-raw D] [--out F]

For the m4 variants the raw part counted is the repacked 5-bit form, not the
`sign_mantissa` bytes df11pack wrote.
"""
import argparse, json
from pathlib import Path

from units import Dir


UNIT_KINDS = ("luts", "encoded_exponent", "sign_mantissa", "output_positions", "gaps",
              "split_positions")


def measure(d, raw=None):
    """Bytes of the compressed units (and bits per compressed weight). With `raw`,
    the units' sign_mantissa bytes are replaced by the repacked 5-bit raw part."""
    out = Dir(d)
    weights = unit_bytes = other_bytes = 0
    for name in out.names():
        n = out.index[name][2]
        kind = name.rsplit(".", 1)[-1]
        if kind == "sign_mantissa":
            weights += n
            if raw is not None:
                continue
        if kind in UNIT_KINDS or kind.startswith("idx8"):
            unit_bytes += n
        else:
            other_bytes += n
    if raw is not None:
        r = Dir(raw)
        unit_bytes += sum(r.index[n][2] for n in r.names())
    return {"compressed_weights": weights, "unit_bytes": unit_bytes,
            "bits_per_weight": 8 * unit_bytes / weights, "uncompressed_other_bytes": other_bytes}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--df11", required=True)
    ap.add_argument("--idx8", required=True)
    ap.add_argument("--m4-df11")
    ap.add_argument("--m4-idx8")
    ap.add_argument("--m4-raw")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = {"df11": measure(a.df11), "idx8": measure(a.idx8)}
    if a.m4_df11:
        res["m4+df11"] = measure(a.m4_df11, a.m4_raw)
    if a.m4_idx8:
        res["m4+idx8"] = measure(a.m4_idx8, a.m4_raw)
    base = res["df11"]["unit_bytes"]
    for v in res.values():
        v["vs_df11_pct"] = 100 * (v["unit_bytes"] - base) / base
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
