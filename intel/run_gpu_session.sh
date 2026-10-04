#!/usr/bin/env bash
# One GPU session on the Intel HD Graphics 500 machine. Run from the code directory, with
# ../work/qwen3-0.6b-idx8 and ../source/model.safetensors next to it (see METHODOLOGY.md).
# Writes everything to results/hd500_<date>/ (fetched back afterwards). VARIANTS and CONFIGS
# (variant:work-group size[:tiles], comma-separated) choose what is checked and timed;
# VARIANTS="" skips the checks, SKIP_MUTANTS=1 the mutants (only when the kernels did not change);
# KINFO_CONFIGS asks the driver what it compiled for those configurations (kinfo.py);
# MUTANT_ONLY runs one mutant (by name), MUTANT_REPEAT times; SKIP_BENCH=1 skips the idx8 timing; DF11_VARIANTS checks those DF11 variants, DF11_CONFIGS
# (variant:work-group size) times them.
set -u
PY=${PY:-$HOME/venvs/opencl/bin/python}
OUT=results/hd500_$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
ln -sfn ../work work  # idx8 and DF11 inputs side by side in ../work
export IDX8_SOURCE=$PWD/../source
cond() {  # machine state, recorded before and after
  { date -u +%FT%TZ; uptime; free -m; } >> "$OUT/conditions_$1.txt"
}
{
  echo "commit $(cat COMMIT)"; uname -a; grep -m1 "model name" /proc/cpuinfo
  "$PY" -c "import sys, numpy, pyopencl; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'pyopencl', pyopencl.VERSION_TEXT)"
  RUSTICL_ENABLE=iris clinfo -l
} > "$OUT/env.txt" 2>&1
cond before
step() {  # name, command...: run, log, keep going
  local name=$1; shift
  echo "== $name: $*" | tee -a "$OUT/session.log"
  ( "$@" ) > "$OUT/$name.txt" 2>&1
  echo "   exit $?" | tee -a "$OUT/session.log"
}
step tests_intel env OPENCL_PLATFORM="Intel(R) OpenCL" "$PY" -m unittest -v test_idx8_cl
[ -z "${KINFO_CONFIGS:-}" ] || step kinfo_intel "$PY" kinfo.py work/qwen3-0.6b-idx8 --platform "Intel(R) OpenCL" --configs "$KINFO_CONFIGS" --out "$OUT/kinfo_intel.json"
[ -n "${SKIP_MUTANTS:-}" ] || step mutants_intel "$PY" mutants.py --platform "Intel(R) OpenCL" ${MUTANT_ONLY:+--only "$MUTANT_ONLY"}
for r in $(seq 2 "${MUTANT_REPEAT:-1}"); do
  step mutants_intel_repeat$r "$PY" mutants.py --platform "Intel(R) OpenCL" ${MUTANT_ONLY:+--only "$MUTANT_ONLY"}
done
for v in ${VARIANTS-v1 v3 v4s3 v4s4}; do
  step check_intel_$v "$PY" check.py work/qwen3-0.6b-idx8 ../source --platform "Intel(R) OpenCL" --variant $v --out "$OUT/check_intel_$v.json"
  step check_rusticl_$v env RUSTICL_ENABLE=iris "$PY" check.py work/qwen3-0.6b-idx8 ../source --platform rusticl --variant $v --out "$OUT/check_rusticl_$v.json"
done
for v in ${DF11_VARIANTS-}; do
  step check_df11_intel_$v "$PY" check_df11.py work/qwen3-0.6b-df11 ../source --platform "Intel(R) OpenCL" --variant $v --out "$OUT/check_df11_intel_$v.json"
  step check_df11_rusticl_$v env RUSTICL_ENABLE=iris "$PY" check_df11.py work/qwen3-0.6b-df11 ../source --platform rusticl --variant $v --out "$OUT/check_df11_rusticl_$v.json"
done
[ -z "${DF11_CONFIGS:-}" ] || step bench_df11_intel "$PY" bench_df11.py work/qwen3-0.6b-df11 ../source --platform "Intel(R) OpenCL" --configs "$DF11_CONFIGS" --out "$OUT/bench_df11_intel.json"
[ -n "${SKIP_BENCH:-}" ] || step bench_intel "$PY" bench.py work/qwen3-0.6b-idx8 ../source --platform "Intel(R) OpenCL" --configs "${CONFIGS:-v1:64}" --out "$OUT/bench_intel.json"
cond after
echo "ALL DONE $OUT" | tee -a "$OUT/session.log"
