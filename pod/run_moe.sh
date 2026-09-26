#!/usr/bin/env bash
# Mixture of experts on one GPU pod: Qwen3-30B-A3B compressed with one unit per
# expert (arch/qwen3-moe.toml), BF16 control vs the runtime decompressing only the
# routed experts (synchronous, pipelined, LRU expert cache).
#
# The configs are those of README Result 4: transformers' eager expert loop
# ("loop"), kernel v2, whole embedding decoded, LRU caches of 10% and 25% of the
# BF16 size. That run used the code of commit 7113f4e. The grouped path of Results
# 5 and 6 is in pod/run_speed.sh.
set -uo pipefail
W=/workspace
MODEL=Qwen/Qwen3-30B-A3B
REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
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
log "download"
[ -f $W/src/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$MODEL', revision='$REV', local_dir='$W/src', max_workers=16)" 2>&1 | tail -1
[ -f $W/src/config.json ] || die "download"
log "source $(du -sh $W/src | cut -f1); compress idx8, one unit per expert"
mkdir -p $W/out
[ -d $W/out/idx8 ] || $BIN compress $W/src --arch arch/qwen3-moe.toml -o $W/out/idx8 --index idx8 2>&1 \
    | grep -v -i warn | tail -3 | tee -a "$LOG"
[ -d $W/out/idx8 ] || die "compress"
log "compressed $(du -sh $W/out/idx8 | cut -f1); e2e"
$PY e2e.py --source $W/src --idx8 $W/out/idx8 --experts-impl eager --also-default \
    --configs idx8+loop+fullembed+v2 idx8+loop+pipelined+fullembed+v2 \
    idx8+loop+pipelined+cache0.1+fullembed+v2 idx8+loop+pipelined+cache0.25+fullembed+v2 \
    --out results/e2e_$(basename $MODEL)_${GPU}.json 2>&1 \
    | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" | tee -a "$LOG"
log "ALL DONE"; touch $W/DONE
