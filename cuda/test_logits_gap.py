"""Tests of logits_gap_analysis, including cases that must be reported as NOT explained (norm 5.1).
Run: python3 test_logits_gap.py"""
import sys
import unittest
from logits_gap_analysis import analyse, ulp_bf16

def rec(step, a1, a1v, a_at_b1, b1, dmax=0.1): return dict(step=step, a1=a1, a1v=a1v, a_at_b1=a_at_b1, b1=b1, dmax=dmax)

fails = 0
def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name); fails += not cond

check("ulp of 20.0 is 0.125 (BF16: 8 bits, [16,32) steps of 2**-3)", ulp_bf16(20.0) == 0.125)
check("ulp of 1.0 is 2**-7", ulp_bf16(1.0) == 2 ** -7)
r = analyse([rec(0, 5, 20.0, 20.0, 5), rec(1, 7, 18.5, 18.5, 7)])
check("no mismatch: nothing to explain", r["mismatches"] == 0 and r["all_explained"])
r = analyse([rec(81, 11, 20.0, 19.875, 12, 0.25)])               # one BF16 step apart: a rounding tie
check("margin of one BF16 step is explained", r["mismatches"] == 1 and r["all_explained"])
r = analyse([rec(81, 11, 20.0, 19.0, 12, 0.25)])                  # eight BF16 steps apart: not a tie
check("MUTANT: margin of eight BF16 steps is NOT explained", r["mismatches"] == 1 and not r["all_explained"])
r = analyse([rec(3, 1, 20.0, 19.875, 2), rec(81, 11, 20.0, 19.0, 12)])
check("one unexplained mismatch among explained ones makes all_explained False", not r["all_explained"] and r["mismatches"] == 2)
check("exact tie (margin 0) is explained", analyse([rec(0, 1, 20.0, 20.0, 2)])["all_explained"])
check("logit 0 does not divide by zero", analyse([rec(0, 1, 0.0, 0.0, 2)])["mismatches"] == 1)


class AllChecks(unittest.TestCase):
    """The checks above run at import; under `python -m unittest` this fails when any of them failed."""

    def test_all_checks_pass(self):
        self.assertEqual(fails, 0)


if __name__ == "__main__":
    sys.exit(1 if fails else 0)
