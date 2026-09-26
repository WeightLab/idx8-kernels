#!/usr/bin/env bash
# Kernel-tuning step, on one A100 80 GB pod:
#  1. Qwen3-8B: embedding rows decoded on demand, against the whole embedding.
#  2. Qwen3-30B-A3B: routed experts decoded by one launch per layer, read from the
#     router on the GPU, feeding transformers' grouped_mm (the default, fast path).
set -uo pipefail
W=/workspace
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
LOG=$W/run.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }
[ -n "${RUNPOD_POD_ID:-}" ] && ( sleep 10800; runpodctl stop pod "$RUNPOD_POD_ID" ) &
log "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader), disk $(df -h $W | awk 'NR==2{print $4}') free"
[ -x $W/venv/bin/python ] || python3 -m venv --system-site-packages $W/venv
$W/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub 'transformers==5.17.0' 2>&1 | tail -1
PY=$W/venv/bin/python
$PY -c "import cupy, torch; cupy.zeros(1); assert torch.cuda.is_available(); print('torch', torch.__version__)" \
    | tee -a "$LOG" || die "cupy/torch"
[ -x "$HOME/.cargo/bin/cargo" ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null
[ -d $W/df11pack ] || git clone -q https://github.com/ArnauFerma/df11pack $W/df11pack
(cd $W/df11pack && "$HOME/.cargo/bin/cargo" build -q --release -p df11pack) || die "build"
BIN=$W/df11pack/target/release/df11pack

fetch() {  # repo revision dir
    [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', max_workers=16)" 2>&1 | tail -1
    [ -f $3/config.json ] || die "download $1"
}
run() {  # name, then e2e.py arguments
    local n=$1; shift
    $PY e2e.py "$@" --out results/e2e_${n}_${GPU}_tuned.json 2>&1 \
        | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" | tee -a "$LOG"
}

log "Qwen3-8B"
fetch Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 $W/src8
[ -d $W/out/idx8_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/out/idx8_8b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
run Qwen3-8B --source $W/src8 --idx8 $W/out/idx8_8b --configs idx8+fullembed idx8 idx8+pipelined

log "Qwen3-30B-A3B"
fetch Qwen/Qwen3-30B-A3B ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 $W/src30
[ -d $W/out/idx8_30b ] || $BIN compress $W/src30 --arch arch/qwen3-moe.toml -o $W/out/idx8_30b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
run Qwen3-30B-A3B --source $W/src30 --idx8 $W/out/idx8_30b --configs idx8 idx8+pipelined
log "ALL DONE"; touch $W/DONE
