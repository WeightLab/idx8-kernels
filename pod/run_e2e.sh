#!/usr/bin/env bash
# End-to-end generation on one GPU pod: BF16 control vs the compressed runtime
# (DF11, idx8; synchronous, pipelined, cached). Qwen3-8B by default.
#
# The default CONFIGS are those of README Result 3 (A40): kernel v2, whole
# embedding decoded, caches of 25% and 50% of the BF16 size. That run used the code
# of commit feaab63 (its first file, results/e2e_Qwen3-8B_NVIDIA_A40.json, e11ca3e:
# no stream priorities yet); the runtime has changed since (working buffers only for
# uncached units), so memory with a cache will differ. CONFIGS="..." overrides.
set -uo pipefail
W=/workspace
MODEL=${MODEL:-Qwen/Qwen3-8B}
REV=${REV:-b968826d9c46dd6066d109eabc6255188de91218}
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
LOG=$W/run.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }
[ -n "${RUNPOD_POD_ID:-}" ] && ( sleep 14400; runpodctl stop pod "$RUNPOD_POD_ID" ) &
log "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
[ -x $W/venv/bin/python ] || python3 -m venv --system-site-packages $W/venv
$W/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub 'transformers==5.17.0' 2>&1 | tail -1
$W/venv/bin/pip install -q 'dfloat11==0.5.0' --no-deps 2>&1 | tail -1
PY=$W/venv/bin/python
$PY -c "import cupy, torch; cupy.zeros(1); assert torch.cuda.is_available()" || die "cupy/torch"
[ -x "$HOME/.cargo/bin/cargo" ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null
[ -d $W/df11pack ] || git clone -q https://github.com/ArnauFerma/df11pack $W/df11pack
(cd $W/df11pack && "$HOME/.cargo/bin/cargo" build -q --release -p df11pack) || die "build"
BIN=$W/df11pack/target/release/df11pack
[ -f $W/src/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$MODEL', revision='$REV', local_dir='$W/src')" 2>&1 | tail -1
[ -f $W/src/config.json ] || die "download"
mkdir -p $W/out
[ -d $W/out/df11 ] || $BIN compress $W/src --arch qwen3-8b -o $W/out/df11 2>&1 | tail -2 | tee -a "$LOG"
[ -d $W/out/idx8 ] || $BIN compress $W/src --arch qwen3-8b -o $W/out/idx8 --index idx8 2>&1 | grep -v -i warn | tail -2 | tee -a "$LOG"
CONFIGS=${CONFIGS:-"df11 idx8+fullembed+v2 df11+pipelined idx8+pipelined+fullembed+v2 idx8+pipelined+cache0.25+fullembed+v2 idx8+pipelined+cache0.5+fullembed+v2"}
log "e2e: $CONFIGS"
$PY e2e.py --source $W/src --df11 $W/out/df11 --idx8 $W/out/idx8 --configs $CONFIGS \
    --out results/e2e_$(basename $MODEL)_${GPU}.json 2>&1 | grep -v -E "Warning|Loading|generation flags|Setting" | tee -a "$LOG"
log "ALL DONE"; touch $W/DONE
