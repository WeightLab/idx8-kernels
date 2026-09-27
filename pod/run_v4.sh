#!/usr/bin/env bash
# Kernel v4 (several symbols per lookup) and CUDA-graph generation, on one A100
# SXM 80 GB pod: README Result 7. Everything is written under results/v4/.
#
# 1. bench.py on the whole Qwen3-8B: DF11 against idx8 v3 (the baseline, re-run in
#    this session) and v4 (3 or 4 symbols per lookup, several thread counts), each
#    checked bit for bit against the source.
# 2. e2e.py, Qwen3-8B and Qwen3-30B-A3B: the eager runtime with v3 and v4, then the
#    CUDA-graph loop (measure_graph) for BF16 and idx8, tokens checked.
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
# Safety stop after two hours. A stopped pod keeps its volume (/workspace, where
# results/ is) but loses its container disk: keep results/ on the volume.
[ -n "${RUNPOD_POD_ID:-}" ] && ( sleep 7200; runpodctl stop pod "$RUNPOD_POD_ID" ) &
log "start $(date -u +%Y-%m-%dT%H:%M:%SZ), commit $(cat COMMIT 2>/dev/null || echo unknown)"
log "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader), disk $(df -h $W | awk 'NR==2{print $4}') free"
nvidia-smi -q > $R/nvidia_smi_q.txt 2>&1
# Clocks, temperature and power during the whole run, every 2 s (norm 1.4).
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv -l 2 > $R/gpu_monitor.csv 2>&1 &
[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
$X/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub accelerate 'transformers==5.17.0' 2>&1 | tail -1
$X/venv/bin/pip install -q "dfloat11==0.5.0" --no-deps 2>&1 | tail -1   # decode.ptx for bench.py
PY=$X/venv/bin/python
$PY -c "import cupy, torch; cupy.zeros(1); assert torch.cuda.is_available(); print('torch', torch.__version__, 'cupy', cupy.__version__)" \
    | tee -a "$LOG" || die "cupy/torch"
$X/venv/bin/pip freeze > $R/pip_freeze.txt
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
    $PY e2e.py "$@" --out $R/e2e_${n}_${GPU}.json 2>&1 \
        | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" | tee -a "$LOG"
}

log "Qwen3-8B"
fetch Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 $W/src8
[ -d $W/out/idx8_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/out/idx8_8b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
[ -d $W/out/df11_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/out/df11_8b 2>&1 | tail -1 | tee -a "$LOG"
G=$(echo $GPU | sed 's/^NVIDIA_//; s/-[0-9]*GB$//')        # NVIDIA_A100-SXM4-80GB -> A100-SXM4
# version threads tiles syms; v3 first and last, to see drift within the session
for v in "3 512 1 3" "4 512 1 3" "4 512 1 4" "4 256 1 3" "4 768 1 3" "4 1024 1 3" "4 256 1 4" "3 512 1 3"; do
    set -- $v
    tag=v$1_t$2_x$3$([ $1 = 4 ] && echo _s$4)
    [ -f $R/bench_qwen3-8b_${G}_${tag}.json ] && tag=${tag}_again
    log "bench: kernel v$1, $2 threads, $3 tiles, $4 syms"
    $PY bench.py --df11 $W/out/df11_8b --idx8 $W/out/idx8_8b --source $W/src8 --version $1 --threads $2 --tiles $3 --syms $4 \
        --out $R/bench_qwen3-8b_${G}_${tag}.json 2>&1 | sed -n "/^{/,/^}/p;/Error/p;/assert/p" | tee -a "$LOG"
done
run Qwen3-8B --source $W/src8 --idx8 $W/out/idx8_8b --control $R/control_Qwen3-8B.json \
    --configs idx8+pipelined idx8+v4+pipelined idx8+v4s4+pipelined bf16+graph idx8+v4+graph idx8+v4+pipelined+graph idx8+pipelined+graph

rm -rf $W/src8 $W/out/idx8_8b $W/out/df11_8b     # room for the 30B in /dev/shm

log "Qwen3-30B-A3B"
fetch Qwen/Qwen3-30B-A3B ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 $W/src30
[ -d $W/out/idx8_30b ] || $BIN compress $W/src30 --arch arch/qwen3-moe.toml -o $W/out/idx8_30b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
run Qwen3-30B-A3B --source $W/src30 --idx8 $W/out/idx8_30b --control $R/control_Qwen3-30B-A3B.json \
    --configs idx8+pipelined idx8+v4+pipelined bf16+graph idx8+v4+graph idx8+v4+pipelined+graph
log "ALL DONE"; touch $W/DONE
