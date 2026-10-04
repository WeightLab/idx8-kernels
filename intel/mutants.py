"""Shows that the tests can fail (NORMS 5.1): runs the tests (test_idx8_cl, test_df11_cl) on
copies of the OpenCL kernels (idx8 v1, idx8 v3/v4, DF11), each with one deliberate bug. Every mutant must make a test fail. The unmodified
tests are run first and must pass, so that a failure, or a crash, under a mutant comes
from the mutant.

    python mutants.py [--platform NAME] [--only "mutant name"] > results/mutants_<device>.txt
"""

import os
import subprocess
import sys
import tempfile

import df11_cl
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
    ("df11", "gap read one bit off", "(two >> (11 - (int)(t * 5 % 8)))", "(two >> (10 - (int)(t * 5 % 8)))"),
    ("df11", "prefix sum inclusive instead of exclusive", "    int ex = s_cnt[tid] - cnt;", "    int ex = s_cnt[tid];"),
    (
        "df11",
        "windows interleaved instead of consecutive",
        "const long t0 = grp * WPG + (long)tid * W;",
        "const long t0 = grp * WPG + (long)tid;",
    ),
    ("df11", "window-end cut one bit late", "if (pos + l > 64) {", "if (pos + l > 65) {"),
    (
        "df11",
        "cut keeps a second code that starts at bit 64",
        "if (k >= 2 && pos + l1 < 64)",
        "if (k >= 2 && pos + l1 <= 64)",
    ),
    ("df11", "margin refill one bit off", "buf |= (ulong)margin << (32 - nb);", "buf |= (ulong)margin << (31 - nb);"),
    ("df11", "multi-code count from the wrong field", "int k = (int)(m >> 28);", "int k = (int)(m >> 29);"),
    (
        "df11",
        "lengths table off by one",
        "__global const uchar *lens = luts + n_luts * 256 - 256;",
        "__global const uchar *lens = luts + n_luts * 256 - 255;",
    ),
    (
        "df11",
        "scan barrier between read and add removed",
        "        barrier(CLK_LOCAL_MEM_FENCE);\n        s_cnt[tid] += v;",
        "        s_cnt[tid] += v;",
    ),
    (
        "df11",
        "head writes the wrong sign/mantissa byte",
        "const uint sm = sign_mantissa[first + tid];",
        "const uint sm = sign_mantissa[first + tid + 1];",
    ),
]
TIMEOUT_S = 600  # unmodified tests take under 2 minutes on the GPU; a mutant can make a kernel loop forever

# kind -> (kernel source, environment variable the tests read it from, test module)
SOURCES = {
    "v1": (idx8_cl.KERNEL_SRC, "IDX8_KERNEL_SRC", "test_idx8_cl"),
    "fast": (idx8_cl.FAST_SRC, "IDX8_FAST_SRC", "test_idx8_cl"),
    "df11": (df11_cl.DF11_SRC, "IDX8_DF11_SRC", "test_df11_cl"),
}


def main():
    plat = sys.argv[sys.argv.index("--platform") + 1] if "--platform" in sys.argv else None
    env = dict(os.environ)
    if plat:
        env["OPENCL_PLATFORM"] = plat
    print(f"device: {idx8_cl.device(plat).name}")
    base = subprocess.run(
        [sys.executable, "-m", "unittest", "test_idx8_cl", "test_df11_cl"],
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
        if r.returncode == 0:
            verdict = "NOT CAUGHT"
            missed += 1
        elif failed:
            verdict = "caught by " + ", ".join(failed)
        else:  # the process died (e.g. a memory fault from the mutant's out-of-range reads)
            verdict = f"caught: the tests crashed (exit {r.returncode})"
        print(f"mutant [{which}: {name}]: {verdict}", flush=True)
    raise SystemExit(1 if missed else 0)


if __name__ == "__main__":
    main()
