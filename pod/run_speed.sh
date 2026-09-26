#!/usr/bin/env bash
# Kernel-tuning step, on one A100 80 GB pod. STEP=rows (default): embedding rows
# and routed-expert launches. STEP=v3: kernel v3 against v2, in isolation
# (bench.py, bit for bit against the source) and end to end, 8B and 30B-A3B.
#
# STEP=rows is README Result 5 (code of commit 74159af, results/*_tuned.json).
# STEP=v3 is Result 6 (code of commit 43f1054): the kernel sweep below writes the
# files in results/kernel_v3/, and the e2e runs results/*_v3.json. The committed
# v3 run read the models and units from copies in /dev/shm/m (the JSON "source"
# field shows it); the paths do not change the results. The kernel runs from before
# the write-out change (Result 6's 59.6 and 66.9 ms rows) used code that was never
# committed; their output is in results/SESSION_OUTPUTS.md.
set -uo pipefail
W=/workspace
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
LOG=$W/run.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }
[ -n "${RUNPOD_POD_ID:-}" ] && ( sleep 10800; runpodctl stop pod "$RUNPOD_POD_ID" ) &
log "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader), disk $(df -h $W | awk 'NR==2{print $4}') free"
[ -x $W/venv/bin/python ] || python3 -m venv --system-site-packages $W/venv
$W/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub accelerate 'transformers==5.17.0' 2>&1 | tail -1
$W/venv/bin/pip install -q "dfloat11==0.5.0" --no-deps 2>&1 | tail -1   # decode.ptx for bench.py
PY=$W/venv/bin/python
$PY -c "import cupy, torch; cupy.zeros(1); assert torch.cuda.is_available(); print('torch', torch.__version__)" \
    | tee -a "$LOG" || die "cupy/torch"
# The released binary: building from source was killed on one pod.
BIN=$W/bin/df11pack
[ -x $BIN ] || { mkdir -p $W/bin && curl -sSfL https://github.com/ArnauFerma/df11pack/releases/download/v0.1.0/df11pack-v0.1.0-x86_64-unknown-linux-musl.tar.gz \
    | tar xz -C $W/bin --strip-components=1 --wildcards '*/df11pack' 2>/dev/null || tar -C $W/bin -xzf <(curl -sSfL https://github.com/ArnauFerma/df11pack/releases/download/v0.1.0/df11pack-v0.1.0-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $W/bin -name df11pack -type f | head -1)
[ -x "$BIN" ] || die "df11pack binary"
log "df11pack: $($BIN --version)"

fetch() {  # repo revision dir
    [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', max_workers=16)" 2>&1 | tail -1
    [ -f $3/config.json ] || die "download $1"
}

STEP=${STEP:-rows}
TAG=$([ $STEP = v3 ] && echo v3 || echo tuned)
run() {  # name, then e2e.py arguments
    local n=$1; shift
    $PY e2e.py "$@" --out results/e2e_${n}_${GPU}_${TAG}.json 2>&1 \
        | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" | tee -a "$LOG"
}

log "Qwen3-8B"
fetch Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 $W/src8
[ -d $W/out/idx8_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/out/idx8_8b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
if [ $STEP = v3 ]; then
    [ -d $W/out/df11_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/out/df11_8b 2>&1 | tail -1 | tee -a "$LOG"
    G=$(echo $GPU | sed 's/^NVIDIA_//; s/-[0-9]*GB$//')        # NVIDIA_A100-SXM4-80GB -> A100-SXM4
    for v in "2 256 1" "2 256 2" "2 256 4" "2 512 2" "3 256 4" "3 512 1" "3 512 2" "3 512 4" "3 768 1" "3 1024 1"; do
        set -- $v
        log "bench: kernel v$1, $2 threads, $3 tiles"
        $PY bench.py --df11 $W/out/df11_8b --idx8 $W/out/idx8_8b --source $W/src8 --version $1 --threads $2 --tiles $3 \
            --out results/kernel_v3/bench_qwen3-8b_${G}_v$1_t$2_x$3.json 2>&1 | sed -n "/^{/,/^}/p;/Error/p;/assert/p" | tee -a "$LOG"
    done
    run Qwen3-8B --source $W/src8 --idx8 $W/out/idx8_8b --configs idx8+v2 idx8 idx8+v2+pipelined idx8+pipelined
else
    run Qwen3-8B --source $W/src8 --idx8 $W/out/idx8_8b --configs idx8+fullembed+v2 idx8+v2 idx8+pipelined+v2
fi

log "Qwen3-30B-A3B"
fetch Qwen/Qwen3-30B-A3B ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 $W/src30
[ -d $W/out/idx8_30b ] || $BIN compress $W/src30 --arch arch/qwen3-moe.toml -o $W/out/idx8_30b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
if [ $STEP = v3 ]; then
    run Qwen3-30B-A3B --source $W/src30 --idx8 $W/out/idx8_30b --configs idx8+v2+pipelined idx8 idx8+pipelined
else
    run Qwen3-30B-A3B --source $W/src30 --idx8 $W/out/idx8_30b --configs idx8+v2 idx8+pipelined+v2
fi
log "ALL DONE"; touch $W/DONE
