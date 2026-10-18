#!/usr/bin/env bash
# Nsight Compute on the fused idx8 kernel (variant 4, `fused_matvec4_idx8_v4`, bench_fused --kernel 5)
# and on the cuBLAS BF16 matvec of the same shapes, on a pod whose host allows the counters
# (Lium "GPU Profiling (ncu)" filter). Predictions: results/ncu_l40s/PREDICTIONS.md, committed first.
# Output: $W/results/$RUN/ on the pod (default RUN=ncu_l40s; fetched by pod/watch_pod.sh, which reads the same RUN, into results/$RUN/). Run from the cuda/ directory, as pod/run_fused.sh.
#
# Order is chosen to spend little before knowing whether the counters work:
#   1. a tiny random model, ncu on one launch (P1). If it fails, the script stops here.
#   2. DeepSeek-R1-Distill-Llama-8B (same revision as Result 10), compressed with --index idx8.
#   3. ncu --set full on 8 launches of the fused kernel, and on the first 6 launches of any kernel
#      that is not ours (the cuBLAS matvec), then one launch with --clock-control none.
# Not run yet (written 2026-10-17, no GPU available when it was written).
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
[ -n "$NCU" ] || die "no ncu in the image"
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

# 1. P1 on a tiny model: needs a tokenizer source only for tiny_model.py, so use the small config of Llama-8B.
SRC=$W/src_llama8b
fetch() {   # repo revision dir
    $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', allow_patterns=['*.json','model*.safetensors'], max_workers=16)" 2>&1 | tail -1
}
LL=deepseek-ai/DeepSeek-R1-Distill-Llama-8B
REV=6a6f4aa4197940add57724a7707d069478df56b1
log "P1: tiny model"
[ -f $W/tiny/config.json ] || { mkdir -p $SRC && $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$LL', revision='$REV', local_dir='$SRC', allow_patterns=['*.json'])" 2>&1 | tail -1
    $PY tiny_model.py $W/tiny --tokenizer-from $SRC 2>&1 | grep -v -i warn | tail -1; }
[ -d $W/tiny_idx8 ] || $BIN compress $W/tiny --arch qwen3-8b -o $W/tiny_idx8 --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
bash pod/ncu_check.sh $R/ncu_p1_tiny.log timeout 300 $NCU --kernel-name regex:fused_matvec4 --launch-count 1 \
    --set basic $PY bench_fused.py --idx8 $W/tiny_idx8 --source $W/tiny --kernel 5 --units 1 --repeat 1 \
    || die "P1: the counters are closed on this node; stop and destroy the pod"
log "P1 OK"

# 2. The model.
log "download $LL@$REV"
fetch $LL $REV $SRC
[ -f $SRC/config.json ] || die "download"
[ -d $W/idx8_llama8b ] || $BIN compress $SRC --arch llama-3.3-70b -o $W/idx8_llama8b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"

# 3. Profiling. Same bench_fused command as the speed runs, so the shapes are Result 10's.
COMMON="$PY bench_fused.py --idx8 $W/idx8_llama8b --source $SRC --units 8 --repeat 1"
log "ncu: fused kernel 4, --set full, 8 launches"
timeout 1500 $NCU --kernel-name regex:fused_matvec4 --launch-count 8 --set full -o $R/ncu_fused4 \
    $COMMON --kernel 5 > $R/ncu_fused4.log 2>&1; log "exit $?"
log "ncu: cuBLAS and any non-idx8 kernel, 6 launches"
timeout 1500 $NCU --kernel-name 'regex:^(?!fused_matvec|decode_idx8)' --launch-count 6 --set full -o $R/ncu_cublas \
    $COMMON --kernel 5 > $R/ncu_cublas.log 2>&1; log "exit $?"
log "ncu: one fused launch with --clock-control none (comparable durations)"
timeout 600 $NCU --clock-control none --kernel-name regex:fused_matvec4 --launch-count 1 --set basic -o $R/ncu_fused4_clocknone \
    $COMMON --kernel 5 > $R/ncu_fused4_clocknone.log 2>&1; log "exit $?"
for f in ncu_fused4 ncu_cublas ncu_fused4_clocknone; do
    [ -f $R/$f.ncu-rep ] && $NCU --import $R/$f.ncu-rep --csv --page details > $R/$f.csv 2>$R/$f.csv.err
    [ -f $R/$f.ncu-rep ] || log "WARNING: $f.ncu-rep was not written; see $f.log"
done
ls -la $R | tee -a "$LOG"
log "ALL DONE"; touch $W/DONE
