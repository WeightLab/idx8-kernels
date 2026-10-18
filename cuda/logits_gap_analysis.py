"""Analysis of per-step logit records, no torch or numpy (so it is tested on any machine).

A record is the comparison of two models' logits at one decode step, teacher-forced on the same prefix:
  step, a1 (reference argmax), a1v (reference logit of a1), a_at_b1 (reference logit of the other model's argmax b1),
  b1, dmax (max over the vocabulary of |reference - other| logit).
The question: when the greedy token differs, is the reference's margin (a1v - a_at_b1) within a couple of
BF16 steps of the logit's size? The model emits BF16 logits, so a margin of one or two BF16 steps is a tie at the
output's resolution, and any change in summation order can flip it. A mismatch with a larger margin is not
explained by rounding and would point at an error in the compressed path.
"""
import math


def ulp_bf16(x):
    """Spacing of BF16 values at |x| (8 significant bits): 2**(floor(log2|x|) - 7); 0 for x == 0."""
    x = abs(x)
    return 0.0 if x == 0 else 2.0 ** (math.floor(math.log2(x)) - 7)


def analyse(records, ulps=2.0):
    mism = [r for r in records if r["a1"] != r["b1"]]
    out = {"steps": len(records), "mismatches": len(mism), "max_dmax": max((r["dmax"] for r in records), default=0.0),
           "ulps_allowed": ulps, "mismatch_steps": []}
    for r in mism:
        margin, u = r["a1v"] - r["a_at_b1"], ulp_bf16(r["a1v"])
        out["mismatch_steps"].append({"step": r["step"], "margin": margin, "bf16_step_at_top_logit": u,
                                      "margin_in_bf16_steps": (margin / u if u else float("inf")),
                                      "dmax": r["dmax"], "explained_by_rounding": margin <= ulps * u})
    out["all_explained"] = all(m["explained_by_rounding"] for m in out["mismatch_steps"])
    return out
