#!/usr/bin/env bash
# Nsight Compute on the fused idx8 kernel (variant 4, `fused_matvec4_idx8_v4`, bench_fused --kernel 5)
# and on the cuBLAS BF16 matvec of the same shapes, on a pod whose host allows the counters
# (Lium "GPU Profiling (ncu)" filter). Predictions: results/$RUN/PREDICTIONS.md, committed first.
# Output: $W/results/$RUN/ on the pod (default RUN=ncu_l40s; fetched by pod/watch_pod.sh, which reads the same RUN, into results/$RUN/). Run from the cuda/ directory, as pod/run_fused.sh.
#
# Order is chosen to spend little before knowing whether the counters work:
#   1. a tiny random model, ncu on one launch (P1). If it fails, the script stops here.
#   2. DeepSeek-R1-Distill-Llama-8B (same revision as Result 10), compressed with --index idx8.
#   3. ncu --set full on 40 launches of the fused kernel and on the BF16 cuBLAS matvec alone
#      (pod/cublas_bf16.py), then both again with --clock-control none (comparable durations).
#   4. tokens per second, BF16 against idx8, on Qwen3-8B (e2e.py).
# P1_CONTINUE=1: if the counters are closed, go on with steps 4 and 5 instead of stopping.
# Step 5 (logits_gap.py) follows step 4.
# SKIP_NCU=1 runs only step 4 (the node of 2026-10-18 on an RTX 6000 Ada had closed counters).
# Run on an H200 on 2026-10-18 (results/ncu_h200), then changed: ncu install, checked parallel download,
# the BF16 cuBLAS matvec profiled by itself, 40 fused launches, and the tokens-per-second test.
set -uo pipefail
W=${W:-/workspace}
X=${X:-$W}
RUN=${RUN:-ncu_l40s}   # results folder name; set RUN=ncu_<gpu> so each GPU keeps its own predictions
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
if [ -z "${SKIP_NCU:-}" ]; then   # P1_CONTINUE may have set it just above

# 2. The model.
log "download $LL@$REV"
fetch $LL $REV $SRC "*.json" "model*.safetensors"
[ -f $SRC/config.json ] || die "download"
[ -d $W/idx8_llama8b ] || $BIN compress $SRC --arch llama-3.3-70b -o $W/idx8_llama8b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"

# 3. Profiling. Same bench_fused command as the speed runs, so the shapes are Result 10's.
COMMON="$PY bench_fused.py --idx8 $W/idx8_llama8b --source $SRC --units 8 --repeat 1"
log "ncu: fused kernel 4, --set full, 40 launches (lm_head repeated, then the layer matrices)"
timeout 1800 $NCU --kernel-name regex:fused_matvec4 --launch-count 40 --set full -o $R/ncu_fused4 \
    $COMMON --kernel 5 > $R/ncu_fused4.log 2>&1; log "exit $?"
log "ncu: BF16 cuBLAS matvec alone (pod/cublas_bf16.py), --set full"
timeout 900 $NCU --profile-from-start off --set full -o $R/ncu_cublas_bf16 \
    $PY pod/cublas_bf16.py --json $R/cublas_bf16_under_ncu.json > $R/ncu_cublas_bf16.log 2>&1; log "exit $?"
log "ncu: unlocked clocks (--clock-control none), fused 16 launches and the cuBLAS BF16 matvec"
timeout 600 $NCU --clock-control none --kernel-name regex:fused_matvec4 --launch-count 16 --set basic -o $R/ncu_fused4_clocknone \
    $COMMON --kernel 5 > $R/ncu_fused4_clocknone.log 2>&1; log "exit $?"
timeout 600 $NCU --clock-control none --profile-from-start off --set basic -o $R/ncu_cublas_bf16_clocknone \
    $PY pod/cublas_bf16.py > $R/ncu_cublas_bf16_clocknone.log 2>&1; log "exit $?"
$PY pod/cublas_bf16.py --json $R/cublas_bf16_timing.json > $R/cublas_bf16_timing.log 2>&1   # no profiler attached
for f in ncu_fused4 ncu_cublas_bf16 ncu_fused4_clocknone ncu_cublas_bf16_clocknone; do
    if [ -f $R/$f.ncu-rep ]; then
        $NCU --import $R/$f.ncu-rep --csv --page details > $R/$f.csv 2>$R/$f.csv.err
        $NCU --import $R/$f.ncu-rep --csv --page raw > $R/$f.raw.csv 2>$R/$f.raw.csv.err
    else log "WARNING: $f.ncu-rep was not written; see $f.log"; fi
done
log "profiling done"
fi
else log "SKIP_NCU set: no counters, no profiling"; fi

# 4. Tokens per second, BF16 against idx8 (Qwen3-8B, as Result 7 and the A40/A100/L40S runs).
Q=Qwen/Qwen3-8B; QREV=b968826d9c46dd6066d109eabc6255188de91218
log "inference: download $Q@$QREV"
fetch $Q $QREV $W/src8 "*.json" "model*.safetensors"
[ -f $W/src8/config.json ] || die "download $Q"
[ -d $W/idx8_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/idx8_8b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
log "inference: BF16 (eager control and CUDA graph) against idx8 (default runtime, fused variant 4, with and without graph)"
timeout 3000 $PY e2e.py --source $W/src8 --idx8 $W/idx8_8b --prompt 512 --new 128 --repeat 3 \
    --configs idx8 bf16+graph idx8+v4+fused idx8+v4+fused+graph --out $R/e2e_Qwen3-8B_${GPU}.json 2>&1 \
    | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" | tee $R/e2e.log | tail -12; rc=${PIPESTATUS[0]}; log "exit $rc"
[ "$rc" -eq 0 ] || die "e2e.py failed (exit $rc), see e2e.log"

# 5. Why do the fused tokens diverge: teacher-forced logit comparison (results/logits_gap/PREDICTIONS.md).
log "logits: teacher-forced BF16 against idx8 fused, same prefix at every step (logits_gap.py)"
rm -f $R/logits_gap.json
timeout 1800 $PY logits_gap.py --source $W/src8 --idx8 $W/idx8_8b --out $R/logits_gap.json 2>&1 \
    | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" | tee $R/logits_gap.log | tail -30
[ -f $R/logits_gap.json ] || die "logits_gap.py did not write its json, see logits_gap.log"
log "logits_gap done (its RESULT line says whether the prediction held; a refuted prediction is a result, not an error)"
ls -la $R | tee -a "$LOG"
log "ALL DONE"; touch $W/DONE
