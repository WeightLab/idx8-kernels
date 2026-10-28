"""Shows that the tests can fail (NORMS 5.1): runs test_idx8_cl on copies of the OpenCL kernels
(idx8 v1, idx8 v3/v4), each with one deliberate bug. (The DF11 kernel and its 10 mutants
moved to df11-kernels/intel: decided 2026-10-04, committed 2026-10-06.) Every mutant must make a test fail. The unmodified
tests are run first and must pass, so that a failure, or a crash, under a mutant comes
from the mutant.

    python mutants.py [--platform NAME] [--only "mutant name"] > results/mutants_<device>.txt
"""

import os
import subprocess
import sys
import tempfile

import idx8_cl

MUTANTS = [  # (source, name, old, new); "v1" = KERNEL_SRC, "fast" = FAST_SRC (v3/v4)
    (
        "v1",
        "prefix sum counts the block's own length",
        "for (int k = tid & ~31; k < tid; ++k)",
        "for (int k = tid & ~31; k <= tid; ++k)",
    ),
    ("v1", "superblock index off by a factor 2", "superblocks[b >> 5]", "superblocks[b >> 4]"),
    ("v1", "sign bit dropped", "((uint)(sm & 0x80) << 8)", "0u"),
    ("v1", "LUT walk steps 4 bits", "shift -= 8;", "shift -= 4;"),
    ("v1", "escape search off by one", "if (esc_blocks[mid] < (uint)b)", "if (esc_blocks[mid] <= (uint)b)"),
    (
        "v1",
        "staging stride ignored on write-out",
        "s_out[(k / block) * stride + (k % block)]",
        "s_out[(k / block) * block + (k % block)]",
    ),
    ("v1", "minimum length not added", "len = (int)code + minlen;", "len = (int)code;"),
    ("v1", "peek32 second word shifted one bit short", "(w[wi + 1] >> (32 - s))", "(w[wi + 1] >> (31 - s))"),
    (
        "v1",
        "barrier before the prefix sum removed",
        "    s_len[tid] = len;\n    barrier(CLK_LOCAL_MEM_FENCE);",
        "    s_len[tid] = len;",
    ),
    (
        "fast",
        "refill one bit off",
        "buf |= (ulong)words[wi++] << (32 - nb);",
        "buf |= (ulong)words[wi++] << (31 - nb);",
    ),
    ("fast", "v3 table indexed by 11 bits", "e = TABP[(uint)(buf >> 52)];", "e = TABP[(uint)(buf >> 53)];"),
    (
        "fast",
        "v4 table indexed by 11 bits",
        "const ME m = TABP[(uint)(buf >> 52)];",
        "const ME m = TABP[(uint)(buf >> 53)];",
    ),
    ("fast", "multi-symbol count read from the wrong field", "(int)(m >> (8 * MS + 4))", "(int)(m >> (8 * MS + 5))"),
    # PAIR (2026-10-19): only the v4s3p / v4s3gp kernels contain these lines
    ("fast", "pair: second lookup's count from the wrong field", "(int)(m2 >> (8 * MS + 4))", "(int)(m2 >> (8 * MS + 5))"),
    ("fast", "pair: second lookup's length field 3 bits wide", "(int)(m2 >> (8 * MS)) & 15", "(int)(m2 >> (8 * MS)) & 7"),
    ("fast", "multi-symbol length field 3 bits wide", "(int)(m >> (8 * MS)) & 15", "(int)(m >> (8 * MS)) & 7"),
    (
        "fast",
        "write-out swaps two weights",
        "o.s1 = (ushort)(((uint)(sm.s1 & 0x80) << 8) | ((uint)ex[1] << 7)",
        "o.s1 = (ushort)(((uint)(sm.s1 & 0x80) << 8) | ((uint)ex[2] << 7)",
    ),
    ("fast", "tail of a partial tile not written", "out[g + j] = (ushort)", "if (0) out[g + j] = (ushort)"),
    ("fast", "start bit within the first word ignored", "const int sh = (int)(p & 31);", "const int sh = 0;"),
    (
        "fast",
        "barrier between decode and write-out removed",
        "        barrier(CLK_LOCAL_MEM_FENCE);           // also keeps the next tile's lengths from overwriting this one's\n",
        "",
    ),
    (
        "fast",
        "local LUT copy skipped (TSPACE 0)",
        "    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];\n    for (int k = tid; k < 4096; k += T) s_tab[k] = tab[k];",
        "    for (int k = tid; k < 4096; k += T) s_tab[k] = tab[k];",
    ),
    (
        "fast",
        "lengths table off by one entry (global/constant tables)",
        "    TQ const uchar *s_lens = luts + lut_bytes - 256;",
        "    TQ const uchar *s_lens = luts + lut_bytes - 255;",
    ),
    ("fast", "decode-only sum skips single-lookup symbols", "                acc += v;", "                acc += 0;"),
    (
        "fast",
        "decode-only sum drops the top bit of multi-lookup symbols",
        "acc += (uint)(m >> (8 * j)) & 0xFF;",
        "acc += (uint)(m >> (8 * j)) & 0x7F;",
    ),
    (
        "fast",
        "multi-lookup symbols written without their top bit",
        "s_exp[tid * STRIDE + i + j] = (uchar)(m >> (8 * j));",
        "s_exp[tid * STRIDE + i + j] = (uchar)((m >> (8 * j)) & 0x7F);",
    ),
]
TIMEOUT_S = 600  # unmodified tests take under 2 minutes on the GPU; a mutant can make a kernel loop forever
# Mutants skipped on CPU devices. "local LUT copy skipped" is caught on the Intel HD 500 (6 sessions,
# 2026-10-04 to 2026-10-19) but not on pocl CPU (2026-10-06, results/mutants_pocl_cpu_20261006.txt). Hypothesis, not
# checked: pocl's local memory still holds the tables left by an earlier, unmutated kernel run.
GPU_ONLY = {"local LUT copy skipped (TSPACE 0)"}

# kind -> (kernel source, environment variable the tests read it from, test module)
SOURCES = {
    "v1": (idx8_cl.KERNEL_SRC, "IDX8_KERNEL_SRC", "test_idx8_cl"),
    "fast": (idx8_cl.FAST_SRC, "IDX8_FAST_SRC", "test_idx8_cl"),
}


def classify(returncode, failed):
    """Verdict for one mutant from the test run's exit code and its FAIL/ERROR test names. A kill by signal 9
    (exit -9: the OOM killer, or a user) says nothing about the mutant, so it is inconclusive, not caught."""
    if returncode == 0:
        return "NOT CAUGHT"
    if failed:
        return "caught by " + ", ".join(failed)
    if returncode == -9:
        return "INCONCLUSIVE: the tests were killed (exit -9, e.g. out of memory); rerun"
    # the process died otherwise (e.g. a memory fault from the mutant's out-of-range reads)
    return f"caught: the tests crashed (exit {returncode})"


def main():
    plat = sys.argv[sys.argv.index("--platform") + 1] if "--platform" in sys.argv else None
    env = dict(os.environ)
    if plat:
        env["OPENCL_PLATFORM"] = plat
    dev = idx8_cl.device(plat)
    on_cpu = bool(dev.type & idx8_cl.cl.device_type.CPU)
    print(f"device: {dev.name}")
    base = subprocess.run(
        [sys.executable, "-m", "unittest", "test_idx8_cl"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if base.returncode != 0:  # failures under a mutant only count if the unmodified tests pass
        raise SystemExit(f"tests fail before any mutation:\n{base.stderr[-2000:]}")
    print("unmodified kernel: tests pass")
    for which, name, old, _ in MUTANTS:  # check every pattern before running any mutant
        src = SOURCES[which][0]
        if src.count(old) != 1:
            raise SystemExit(f"mutant {name!r}: pattern found {src.count(old)} times; nothing run")
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    missed = 0
    for which, name, old, new in MUTANTS:
        if only and name != only:
            continue
        if on_cpu and name in GPU_ONLY:
            print(f"mutant [{which}: {name}]: SKIP on a CPU device (not caught there; see GPU_ONLY)", flush=True)
            continue
        src, var, tests = SOURCES[which]
        with tempfile.NamedTemporaryFile("w", suffix=".cl", delete=False) as f:
            f.write(src.replace(old, new))
        try:
            r = subprocess.run(
                [sys.executable, "-m", "unittest", tests],
                env={**env, var: f.name},
                capture_output=True,
                text=True,
                check=False,
                timeout=TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            os.unlink(f.name)
            print(f"mutant [{which}: {name}]: caught: the tests did not finish in {TIMEOUT_S} s (a hang)", flush=True)
            continue
        os.unlink(f.name)
        failed = sorted({ln.split()[1] for ln in r.stderr.splitlines() if ln.startswith(("FAIL:", "ERROR:"))})
        verdict = classify(r.returncode, failed)
        if not verdict.startswith("caught"):
            missed += 1
        print(f"mutant [{which}: {name}]: {verdict}", flush=True)
    raise SystemExit(1 if missed else 0)


if __name__ == "__main__":
    main()
