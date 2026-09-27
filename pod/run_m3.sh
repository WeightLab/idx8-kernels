#!/usr/bin/env bash
# m3 on the GPU (README, "m3"): Qwen3-8B layers 0-7 encoded in m3 on the pod,
# against the df11pack idx8 units of the same layers (bench_m3.py). Output: results/m3/.
set -uo pipefail
W=${W:-/workspace}; X=${X:-$W}
R=results/m3; mkdir -p $R $W $X
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/ /_/g')
LOG=$R/run_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "start, commit $(cat COMMIT 2>/dev/null || echo unknown); $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv -l 2 > $R/gpu_monitor_$G.csv 2>&1 &
[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
$X/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub accelerate 'transformers==5.17.0' 2>&1 | tail -1
PY=$X/venv/bin/python
$X/venv/bin/pip freeze > $R/pip_freeze_$G.txt
BIN=$X/bin/df11pack
[ -x $BIN ] || { mkdir -p $X/bin && tar -C $X/bin -xzf <(curl -sSfL https://github.com/ArnauFerma/df11pack/releases/download/v0.1.0/df11pack-v0.1.0-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $X/bin -name df11pack -type f | head -1)
[ -f $W/src8/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218', local_dir='$W/src8', max_workers=16)" 2>&1 | tail -1
[ -d $W/idx8_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/idx8_8b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
$PY bench_m3.py --idx8 $W/idx8_8b --source $W/src8 --layers 0 1 2 3 4 5 6 7 --out $R/bench_qwen3-8b_$G.json 2>&1 \
    | grep -v -i warn | tee -a "$LOG"
log "ALL DONE"
