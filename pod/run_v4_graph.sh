#!/usr/bin/env bash
# Second part of pod/run_v4.sh, same pod, after the capture fix of commit fe36818:
# the first part's idx8 graph configs failed (cudaErrorStreamCaptureInvalidated).
# The 30B end to end (from the files the first part left in W), then the 8B graph
# configs; both reuse the first part's saved BF16 controls. Output: results/v4/*_graph.json.
set -uo pipefail
W=${W:-/workspace}   # models; W=/dev/shm/w when /workspace is a network volume
X=${X:-$W}           # venv and df11pack binary (not /dev/shm: mounted noexec on RunPod)
mkdir -p $W $X
R=results/v4
mkdir -p $R
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
LOG=$R/run.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }
# (the first part's two-hour auto-stop is still running)
log "start $(date -u +%Y-%m-%dT%H:%M:%SZ), commit $(cat COMMIT 2>/dev/null || echo unknown)"
log "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader), disk $(df -h $W | awk 'NR==2{print $4}') free"
nvidia-smi -q > $R/nvidia_smi_q_part2.txt 2>&1
# Clocks, temperature and power during the whole run, every 2 s (norm 1.4).
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv -l 2 > $R/gpu_monitor_part2.csv 2>&1 &
[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
$X/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub accelerate 'transformers==5.17.0' 2>&1 | tail -1
$X/venv/bin/pip install -q "dfloat11==0.5.0" --no-deps 2>&1 | tail -1   # decode.ptx for bench.py
PY=$X/venv/bin/python
$PY -c "import cupy, torch; cupy.zeros(1); assert torch.cuda.is_available(); print('torch', torch.__version__, 'cupy', cupy.__version__)" \
    | tee -a "$LOG" || die "cupy/torch"
$X/venv/bin/pip freeze > $R/pip_freeze_part2.txt
# The released binary, as in run_speed.sh.
BIN=$X/bin/df11pack
[ -x $BIN ] || { mkdir -p $X/bin && curl -sSfL https://github.com/ArnauFerma/df11pack/releases/download/v0.1.0/df11pack-v0.1.0-x86_64-unknown-linux-musl.tar.gz \
    | tar xz -C $X/bin --strip-components=1 --wildcards '*/df11pack' 2>/dev/null || tar -C $X/bin -xzf <(curl -sSfL https://github.com/ArnauFerma/df11pack/releases/download/v0.1.0/df11pack-v0.1.0-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $X/bin -name df11pack -type f | head -1)
[ -x "$BIN" ] || die "df11pack binary"
log "df11pack: $($BIN --version)"

fetch() {  # repo revision dir
    [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', max_workers=16)" 2>&1 | tail -1
    [ -f $3/config.json ] || die "download $1"
}
run() {  # name, then e2e.py arguments
    local n=$1; shift
    $PY e2e.py "$@" --out $R/e2e_${n}_${GPU}_graph.json 2>&1 \
        | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" | tee -a "$LOG"
}

log "Qwen3-30B-A3B (part 2)"
fetch Qwen/Qwen3-30B-A3B ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 $W/src30
[ -d $W/out/idx8_30b ] || $BIN compress $W/src30 --arch arch/qwen3-moe.toml -o $W/out/idx8_30b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
run Qwen3-30B-A3B --source $W/src30 --idx8 $W/out/idx8_30b --control $R/control_Qwen3-30B-A3B.json \
    --configs idx8+pipelined idx8+v4+pipelined bf16+graph idx8+v4+graph idx8+v4+pipelined+graph
rm -rf $W/src30 $W/out/idx8_30b

log "Qwen3-8B (part 2)"
fetch Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 $W/src8
[ -d $W/out/idx8_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/out/idx8_8b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
run Qwen3-8B --source $W/src8 --idx8 $W/out/idx8_8b --control $R/control_Qwen3-8B.json \
    --configs bf16+graph idx8+v4+graph idx8+v4+pipelined+graph idx8+pipelined+graph
log "ALL DONE (part 2)"; touch $W/DONE2
