#!/usr/bin/env bash
# 2026-09-29: e2e.py's "+fused" became variant 4; the results this script produced used variant 2,
# now pinned as "+fused2" (their JSON keys say "+fused"). Variant 4 gave exactly variant 2's outputs on Llama-8B.
# The fused decode + matvec in the runtime (README Result 8), on one small pod (an
# A40 on 2026-09-27: the A100 had to wait for funds). Output: results/fused/.
#
# 1. A tiny random Qwen3 (tiny_model.py) as a smoke test: bench_fused.py both
#    kernels, then e2e.py with and without the fused path.
# 2. Qwen3-8B: bench_fused.py (kernels 1 and 2) and e2e.py: BF16 and idx8 v4
#    through the CUDA-graph loop, pipelined against fused.
# 3. One try of Nsight Compute on the fused kernel (RunPod may deny its counters).
set -uo pipefail
W=${W:-/workspace}   # models
X=${X:-$W}           # venv and df11pack binary
mkdir -p $W $X
R=results/fused
mkdir -p $R
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
G=$(echo $GPU | sed 's/^NVIDIA_//; s/GeForce_//')
LOG=$R/run.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }
log "start $(date -u +%Y-%m-%dT%H:%M:%SZ), commit $(cat COMMIT 2>/dev/null || echo unknown)"
log "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader), disk $(df -h $W | awk 'NR==2{print $4}') free"
nvidia-smi -q > $R/nvidia_smi_q.txt 2>&1
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv -l 2 > $R/gpu_monitor.csv 2>&1 &
[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
$X/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub accelerate 'transformers==5.17.0' 2>&1 | tail -1
PY=$X/venv/bin/python
$PY -c "import cupy, torch; cupy.zeros(1); assert torch.cuda.is_available(); print('torch', torch.__version__, 'cupy', cupy.__version__)" \
    | tee -a "$LOG" || die "cupy/torch"
$X/venv/bin/pip freeze > $R/pip_freeze.txt
BIN=$X/bin/df11pack
[ -x $BIN ] || { mkdir -p $X/bin && tar -C $X/bin -xzf <(curl -sSfL https://github.com/ArnauFerma/df11pack/releases/download/v0.1.0/df11pack-v0.1.0-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $X/bin -name df11pack -type f | head -1)
[ -x "$BIN" ] || die "df11pack binary"
log "df11pack: $($BIN --version)"

log "Qwen3-8B download"
[ -f $W/src8/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218', local_dir='$W/src8', max_workers=16)" 2>&1 | tail -1
[ -f $W/src8/config.json ] || die "download"

log "tiny model"
[ -f $W/tiny/config.json ] || $PY tiny_model.py $W/tiny --tokenizer-from $W/src8 2>&1 | grep -v -i warn | tail -1
[ -d $W/tiny_idx8 ] || $BIN compress $W/tiny --arch qwen3-8b -o $W/tiny_idx8 --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
for k in 1 2; do
    $PY bench_fused.py --idx8 $W/tiny_idx8 --source $W/tiny --kernel $k --threads 512 --repeat 5 \
        --out $R/fused_tiny_k$k.json 2>&1 | grep -v -i warn | tee -a "$LOG" | tail -4
done
$PY e2e.py --source $W/tiny --idx8 $W/tiny_idx8 --new 32 --repeat 1 --out $R/e2e_tiny.json \
    --configs bf16+graph idx8+v4+graph idx8+v4+fused2+graph idx8+v4+fused2 2>&1 \
    | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" | tee -a "$LOG" | grep -E "^(bf16|idx8)"

log "Qwen3-8B"
[ -d $W/idx8_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/idx8_8b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
for k in 2 1; do
    log "bench_fused kernel $k"
    $PY bench_fused.py --idx8 $W/idx8_8b --source $W/src8 --kernel $k --threads 512 \
        --out $R/fused_qwen3-8b_${G}_k$k.json 2>&1 | grep -v -i warn | tee -a "$LOG" | sed -n '/^{/,/^}/p'
done
log "e2e"
$PY e2e.py --source $W/src8 --idx8 $W/idx8_8b --control $R/control_Qwen3-8B.json --out $R/e2e_Qwen3-8B_${GPU}.json \
    --configs bf16+graph idx8+v4+pipelined+graph idx8+v4+fused2+graph idx8+v4+fused2 2>&1 \
    | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" | tee -a "$LOG"

log "Nsight Compute"
NCU=$(command -v ncu || ls /usr/local/cuda*/bin/ncu 2>/dev/null | head -1)
if [ -n "$NCU" ]; then
    timeout 600 $NCU --kernel-name regex:fused_matvec2 --launch-count 3 --set full -o $R/ncu_fused \
        $PY bench_fused.py --idx8 $W/idx8_8b --source $W/src8 --kernel 2 --units 2 --repeat 1 > $R/ncu.log 2>&1
    tail -5 $R/ncu.log | tee -a "$LOG"
else
    log "SKIP: no ncu in the image"
fi
log "ALL DONE"; touch $W/DONE
