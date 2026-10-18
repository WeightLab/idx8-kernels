#!/usr/bin/env bash
# Session for fused kernel variant 5 (persistent, prefetch) on an H200 with open counters (Lium "GPU Profiling" filter).
# Predictions: results/hopper_v5/PREDICTIONS.md (committed before this script ran). Same set-up as pod/run_ncu.sh
# (ncu install, checked download, P1 on a tiny model), then:
#   A. bench_fused.py: variant 4 (--kernel 5) and variant 5 (--kernel 6) over a knob sweep, Llama-8B, bit-identity vs variant 4
#   B. the same on Qwen3-8B with the defaults (identity only)
#   C. ncu: variant 5 default knobs with --set full and unlocked clocks; variant 4 re-measured the same way
#   D. tokens per second, Qwen3-8B: bf16+graph, idx8+v4+fused+graph, idx8+v4+fused5+graph
# Output: $W/results/$RUN (default hopper_v5). Each step logs its exit status and the next one runs anyway.
set -uo pipefail
W=${W:-/workspace}
X=${X:-$W}
RUN=${RUN:-hopper_v5}   # results folder name; set RUN=ncu_<gpu> so each GPU keeps its own predictions
R=$W/results/$RUN   # on the pod; watch_pod.sh fetches this folder
mkdir -p $W $X $R
LOG=$R/run.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; touch $W/FAILED; exit 1; }
log "start $(date -u +%Y-%m-%dT%H:%M:%SZ), commit $(cat COMMIT 2>/dev/null || echo unknown)"
log "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader), disk $(df -h $W | awk 'NR==2{print $4}') free"
nvidia-smi -q > $R/nvidia_smi_q.txt 2>&1
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv -l 2 > $R/gpu_monitor.csv 2>&1 &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT
NCU=$(command -v ncu || ls /usr/local/cuda*/bin/ncu 2>/dev/null | head -1)
if [ -z "$NCU" ]; then   # the Lium image for the H200 (2026-10-18) had no ncu
    REL=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1-\2/p' | head -1)
    log "no ncu in the image; installing cuda-nsight-compute-$REL"
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq "cuda-nsight-compute-$REL" 2>&1 | tail -1 | tee -a "$LOG"
    NCU=$(command -v ncu || ls /usr/local/cuda*/bin/ncu 2>/dev/null | head -1)
fi
[ -n "$NCU" ] || die "no ncu in the image and the install failed"
log "ncu: $($NCU --version | tail -1)"

[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
# CuPy wheel must match the image's CUDA major (the Lium image offered for the H200 is CUDA 13.0)
CUDAMAJ=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\)\..*/\1/p' | head -1)
case "$CUDAMAJ" in 12|13) ;; *) die "unsupported CUDA major '$CUDAMAJ'";; esac
log "CUDA major (driver): $CUDAMAJ, using cupy-cuda${CUDAMAJ}x"
$X/venv/bin/pip install -q numpy "cupy-cuda${CUDAMAJ}x" huggingface_hub accelerate 'transformers==5.17.0' 2>&1 | tail -1
PY=$X/venv/bin/python
$PY -c "import cupy, torch; cupy.zeros(1); assert torch.cuda.is_available(); print('torch', torch.__version__, 'cupy', cupy.__version__)" \
    | tee -a "$LOG" || die "cupy/torch"
$X/venv/bin/pip freeze > $R/pip_freeze.txt
BIN=$X/bin/df11pack
[ -x $BIN ] || { mkdir -p $X/bin && tar -C $X/bin -xzf <(curl -sSfL https://github.com/WeightLab/df11pack/releases/download/v0.1.0/df11pack-v0.1.0-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $X/bin -name df11pack -type f | head -1)
[ -x "$BIN" ] || die "df11pack binary"
log "df11pack: $($BIN --version)"

# e2e.py reads its prompt text from <W>/mantissa_compression/data/wikitext2_test.txt (ship it from the author's copy, sha256 in SESSION.md);
# checked now so that a missing file does not cost a download first.
[ -f $W/mantissa_compression/data/wikitext2_test.txt ] || die "missing $W/mantissa_compression/data/wikitext2_test.txt (needed by e2e.py)"
# 1. P1 on a tiny model: needs a tokenizer source only for tiny_model.py, so use the small config of Llama-8B.
SRC=$W/src_llama8b
fetch() {   # repo revision dir [include patterns...]: parallel exact-size ranges, every file checked (pod/hf_fetch.py)
    local repo=$1 rev=$2 dir=$3; shift 3
    $PY pod/hf_fetch.py "$repo" "$rev" "$dir" ${@:+--include "$@"} 2>&1 | tee -a "$R/fetch_$(basename "$dir").log" | tail -2
}
LL=deepseek-ai/DeepSeek-R1-Distill-Llama-8B
REV=6a6f4aa4197940add57724a7707d069478df56b1
if [ -z "${SKIP_NCU:-}" ]; then   # SKIP_NCU=1: only the tokens-per-second test (node without open counters)
log "P1: tiny model"
[ -f $W/tiny/config.json ] || { mkdir -p $SRC && fetch $LL $REV $SRC '*.json'
    $PY tiny_model.py $W/tiny --tokenizer-from $SRC 2>&1 | grep -v -i warn | tail -1; }
[ -d $W/tiny_idx8 ] || $BIN compress $W/tiny --arch qwen3-8b -o $W/tiny_idx8 --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
bash pod/ncu_check.sh $R/ncu_p1_tiny.log timeout 300 $NCU --kernel-name regex:fused_matvec4 --launch-count 1 \
    --set basic $PY bench_fused.py --idx8 $W/tiny_idx8 --source $W/tiny --kernel 5 --units 1 --repeat 1 \
    || { if [ -n "${P1_CONTINUE:-}" ]; then log "P1 FAILED (counters closed); P1_CONTINUE set: skipping profiling, continuing"; SKIP_NCU=1
         else die "P1: the counters are closed on this node; stop and destroy the pod"; fi; }
[ -n "${SKIP_NCU:-}" ] || log "P1 OK"
fi                                   # (end of the P1 block; the models below are fetched whether or not P1 passed)

# Smoke test of variant 5 on the tiny model, before the big downloads: it must run and give variant 4's bits.
log "variant 5 on the tiny model (bit identity against variant 4)"
timeout 300 $PY bench_fused.py --idx8 $W/tiny_idx8 --source $W/tiny --kernel 6 --units 1 --repeat 1 > $R/tiny_v5.log 2>&1
grep -q "identical to variant 4: True" $R/tiny_v5.log && [ "$(grep -c "caught=True" $R/tiny_v5.log)" -ge 2 ] \
    || die "variant 5 is not identical to variant 4 on the tiny model, or the check did not run (tiny_v5.log); stop and destroy the pod"
log "variant 5 tiny: identical to variant 4, identity check can fail"

# 2. The model.
log "download $LL@$REV"
fetch $LL $REV $SRC "*.json" "model*.safetensors"
[ -f $SRC/config.json ] || die "download"
[ -d $W/idx8_llama8b ] || $BIN compress $SRC --arch llama-3.3-70b -o $W/idx8_llama8b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"

# Qwen3-8B (identity check and tokens per second)
Q=Qwen/Qwen3-8B; QREV=b968826d9c46dd6066d109eabc6255188de91218
log "download $Q@$QREV"
fetch $Q $QREV $W/src8 "*.json" "model*.safetensors"
[ -f $W/src8/config.json ] || die "download $Q"
[ -d $W/idx8_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/idx8_8b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
filt() { grep --line-buffered -v -E "Warning|Loading|generation flags|Setting"; }

log "A0. variant 4 (bench_fused --kernel 5), Llama-8B, 8 units"
timeout 900 $PY bench_fused.py --idx8 $W/idx8_llama8b --source $SRC --units 8 --kernel 5 --out $R/bench_v4.json 2>&1 | filt > $R/bench_v4.log; log "exit ${PIPESTATUS[0]}"
for k in "1 3 persistent" "0 3 persistent" "1 3 tiles" "1 4 persistent" "1 2 persistent" "0 3 tiles"; do
    set -- $k
    n=p$1_m$2_$3
    log "A. variant 5 (--kernel 6) prefetch $1 minb $2 grid $3, Llama-8B, 8 units"
    timeout 900 $PY bench_fused.py --idx8 $W/idx8_llama8b --source $SRC --units 8 --kernel 6 --h5-prefetch $1 --h5-minb $2 --h5-grid $3 \
        --out $R/bench_v5_$n.json 2>&1 | filt > $R/bench_v5_$n.log; log "exit ${PIPESTATUS[0]}"
done
log "B. variant 5 defaults on Qwen3-8B (bit identity against variant 4), 8 units"
timeout 900 $PY bench_fused.py --idx8 $W/idx8_8b --source $W/src8 --units 8 --kernel 6 --out $R/bench_v5_qwen3-8b.json 2>&1 | filt > $R/bench_v5_qwen3-8b.log; log "exit ${PIPESTATUS[0]}"

if [ -z "${SKIP_NCU:-}" ]; then
    COMMON="$PY bench_fused.py --idx8 $W/idx8_llama8b --source $SRC --units 8 --repeat 1"
    log "C. ncu variant 5 (defaults), --set full, 40 launches"
    timeout 1800 $NCU --kernel-name regex:fused_matvec5 --launch-count 40 --set full -o $R/ncu_v5 $COMMON --kernel 6 > $R/ncu_v5.log 2>&1; log "exit $?"
    log "C. ncu variant 5 and variant 4, unlocked clocks, --set basic, 16 launches each"
    timeout 600 $NCU --clock-control none --kernel-name regex:fused_matvec5 --launch-count 16 --set basic -o $R/ncu_v5_clocknone $COMMON --kernel 6 > $R/ncu_v5_clocknone.log 2>&1; log "exit $?"
    timeout 600 $NCU --clock-control none --kernel-name regex:fused_matvec4 --launch-count 16 --set basic -o $R/ncu_v4_clocknone $COMMON --kernel 5 > $R/ncu_v4_clocknone.log 2>&1; log "exit $?"
    timeout 900 $NCU --kernel-name regex:fused_matvec4 --launch-count 40 --set full -o $R/ncu_v4 $COMMON --kernel 5 > $R/ncu_v4.log 2>&1; log "exit $?"
    for f in ncu_v5 ncu_v5_clocknone ncu_v4_clocknone ncu_v4; do
        if [ -f $R/$f.ncu-rep ]; then
            $NCU --import $R/$f.ncu-rep --csv --page raw > $R/$f.raw.csv 2>$R/$f.raw.csv.err
            $NCU --import $R/$f.ncu-rep --csv --page details > $R/$f.csv 2>$R/$f.csv.err
        else log "WARNING: $f.ncu-rep was not written; see $f.log"; fi
    done
else log "SKIP_NCU set: no counters, no ncu"; fi

log "D. tokens per second, Qwen3-8B, 512 prompt tokens, 128 new, 3 repeats"
timeout 3000 $PY e2e.py --source $W/src8 --idx8 $W/idx8_8b --prompt 512 --new 128 --repeat 3 \
    --configs bf16+graph idx8+v4+fused+graph idx8+v4+fused5+graph --out $R/e2e_Qwen3-8B_${GPU}.json 2>&1 | filt > $R/e2e.log; log "exit ${PIPESTATUS[0]}"
ls -la $R | tee -a "$LOG"
log "ALL DONE"; touch $W/DONE
