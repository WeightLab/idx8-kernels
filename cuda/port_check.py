"""Compile a kernel source string for NVIDIA (NVRTC -> PTX) and for AMD (hiprtc ->
code object) without a GPU, to catch portability errors before renting one.

    python port_check.py FILE VAR [--nvrtc LIB] [--hiprtc LIB] [--arch gfx942,...]
                                  [--sm 80] [--ptx-out FILE]

FILE.VAR is read with ast, so the module (and cupy) is not imported. Libraries
default to $NVRTC_LIB and $HIPRTC_LIB; a compiler with no library prints SKIP. With
--ptx-out the PTX is written there, to compare two versions of the source (an
unchanged PTX means unchanged NVIDIA code). Exit status 1 if any compile failed.
"""
import argparse
import ast
import ctypes
import os
import sys


def read_source(path, var):
    tree = ast.parse(open(path).read())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == var for t in n.targets):
            return ast.literal_eval(n.value)
    raise SystemExit(f"{var} not found in {path}")


def compile_rtc(lib, prefix, src, opts, want_ptx=False):
    """(ok, log, ptx or None) for one compile through NVRTC (prefix 'nvrtc') or hiprtc."""
    f = lambda name: getattr(lib, prefix + name)
    prog = ctypes.c_void_p()
    assert f("CreateProgram")(ctypes.byref(prog), src.encode(), b"k.cu", 0, None, None) == 0
    arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    rc = f("CompileProgram")(prog, len(opts), arr)
    n = ctypes.c_size_t()
    f("GetProgramLogSize")(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value + 1)
    f("GetProgramLog")(prog, log)
    ptx = None
    if rc == 0 and want_ptx:
        f("GetPTXSize")(prog, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value)
        f("GetPTX")(prog, buf)
        ptx = buf.value.decode()
    return rc == 0, log.value.decode(errors="replace"), ptx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("var")
    ap.add_argument("--nvrtc", default=os.environ.get("NVRTC_LIB"))
    ap.add_argument("--hiprtc", default=os.environ.get("HIPRTC_LIB"))
    ap.add_argument("--arch", default="gfx942")
    ap.add_argument("--sm", default="80")
    ap.add_argument("--ptx-out")
    ap.add_argument("--define", action="append", default=[], help="-D macro for the compile, e.g. H5_MINB=4 (repeatable)")
    ap.add_argument("--ptxas-info", action="store_true",
                    help="NVIDIA: compile to a real sm_XX target with ptxas -v, so the log lists registers and shared memory per kernel")
    a = ap.parse_args()
    src = read_source(a.file, a.var)
    failed = False
    if a.nvrtc:
        opts = ([f"--gpu-architecture=sm_{a.sm}", "--ptxas-options=--verbose"] if a.ptxas_info
                else [f"--gpu-architecture=compute_{a.sm}"]) + ["-std=c++14"] + [f"-D{d}" for d in a.define]
        ok, log, ptx = compile_rtc(ctypes.CDLL(a.nvrtc), "nvrtc", src, opts, not a.ptxas_info)
        print(f"nvrtc {'sm' if a.ptxas_info else 'compute'}_{a.sm} {' '.join(a.define)}: {'OK' if ok else 'FAIL'}")
        if not ok or log.strip():
            print(log)
        if ok and a.ptx_out:
            open(a.ptx_out, "w").write(ptx)
        failed |= not ok
    else:
        print("SKIP nvrtc: no library (--nvrtc or $NVRTC_LIB)")
    if a.hiprtc:
        lib = ctypes.CDLL(a.hiprtc)
        for arch in a.arch.split(","):
            ok, log, _ = compile_rtc(lib, "hiprtc", src, [f"--offload-arch={arch}", "-std=c++14"])
            print(f"hiprtc {arch}: {'OK' if ok else 'FAIL'}")
            if not ok or "warning" in log:
                print(log)
            failed |= not ok
    else:
        print("SKIP hiprtc: no library (--hiprtc or $HIPRTC_LIB)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
