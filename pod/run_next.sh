#!/usr/bin/env bash
# 2026-09-29: e2e.py's "+fused" became variant 4; the results this script produced used variant 2,
# now pinned as "+fused2" (their JSON keys say "+fused"). Variant 4 gave exactly variant 2's outputs on Llama-8B.
# The fused runtime on mixture-of-experts steps, and the A100 measurements that had
# to wait for funds (README Result 9). Output: results/next/.
#
# PART=tiny (any GPU, a few minutes): random 2-layer models from tiny_model.py.
#   Dense: fused, eager and graph. MoE: the fused experts (checked against the
#   decoded weights when the runtime loads), eager and graph.
# PART=full (A100 SXM 80 GB): Qwen3-8B, the fused kernel and the fused runtime
#   with graphs; then Qwen3-30B-A3B, fused experts eager and graph.
set -uo pipefail
PART=${PART:-tiny}
W=${W:-/workspace}   # models
X=${X:-$W}           # venv and df11pack binary (not /dev/shm: noexec on RunPod)
mkdir -p $W $X
R=results/next
mkdir -p $R
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
G=$(echo $GPU | sed 's/^NVIDIA_//; s/GeForce_//; s/-[0-9]*GB$//')
LOG=$R/run_${PART}_${G}.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }
log "start $(date -u +%Y-%m-%dT%H:%M:%SZ), PART=$PART, commit $(cat COMMIT 2>/dev/null || echo unknown)"
log "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader), disk $(df -h $W | awk 'NR==2{print $4}') free"
nvidia-smi -q > $R/nvidia_smi_q_${PART}_${G}.txt 2>&1
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv -l 2 > $R/gpu_monitor_${PART}_${G}.csv 2>&1 &
[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
$X/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub pyarrow accelerate 'transformers==5.17.0' 2>&1 | tail -1
$X/venv/bin/python make_prompt_text.py 2>&1 | tail -1 | tee -a "$LOG"   # the prompt text e2e.py reads
PY=$X/venv/bin/python
$PY -c "import cupy, torch; cupy.zeros(1); assert torch.cuda.is_available(); print('torch', torch.__version__, 'cupy', cupy.__version__)" \
    | tee -a "$LOG" || die "cupy/torch"
$X/venv/bin/pip freeze > $R/pip_freeze_${PART}_${G}.txt
BIN=$X/bin/df11pack
[ -x $BIN ] || { mkdir -p $X/bin && tar -C $X/bin -xzf <(curl -sSfL https://github.com/ArnauFerma/df11pack/releases/download/v0.1.0/df11pack-v0.1.0-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $X/bin -name df11pack -type f | head -1)
[ -x "$BIN" ] || die "df11pack binary"
fetch() {  # repo revision dir [files...]: the tokenizer is enough for the tiny models
    local repo=$1 rev=$2 dir=$3; shift 3
    local pat=""; [ $# -gt 0 ] && pat="allow_patterns=[$(printf "'%s'," "$@")],"
    [ -f $dir/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$repo', revision='$rev', local_dir='$dir', ${pat} max_workers=16)" 2>&1 | tail -1
    [ -f $dir/config.json ] || die "download $repo"
}
e2e() {  # output name, then e2e.py arguments
    local n=$1; shift
    $PY e2e.py "$@" --out $R/e2e_${n}_${G}.json 2>&1 \
        | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" | tee -a "$LOG"
}

if [ $PART = tiny ]; then
    fetch Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 $W/tok config.json 'tokenizer*' vocab.json merges.txt
    for m in dense moe; do
        flag=$([ $m = moe ] && echo --moe)
        arch=$([ $m = moe ] && echo arch/qwen3-moe.toml || echo qwen3-8b)
        [ -f $W/tiny_$m/config.json ] || $PY tiny_model.py $W/tiny_$m --tokenizer-from $W/tok $flag 2>&1 | grep -v -i -E "warn|Writing"
        [ -d $W/tiny_${m}_idx8 ] || $BIN compress $W/tiny_$m --arch $arch -o $W/tiny_${m}_idx8 --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
    done
    log "tiny dense"
    e2e tiny_dense --source $W/tiny_dense --idx8 $W/tiny_dense_idx8 --new 32 --repeat 1 \
        --configs bf16+graph idx8+v4+fused2+graph idx8+v4+fused2
    log "tiny MoE"
    e2e tiny_moe --source $W/tiny_moe --idx8 $W/tiny_moe_idx8 --new 32 --repeat 1 \
        --configs idx8+v4 idx8+v4+fused2 idx8+v4+fused2+graph
fi

if [ $PART = full ]; then
    log "Qwen3-8B"
    fetch Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 $W/src8
    [ -d $W/idx8_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/idx8_8b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
    $PY bench_fused.py --idx8 $W/idx8_8b --source $W/src8 --kernel 2 --out $R/fused_qwen3-8b_${G}_k2.json 2>&1 \
        | grep -v -i warn | tee -a "$LOG" | sed -n '/^{/,/^}/p'
    e2e Qwen3-8B --source $W/src8 --idx8 $W/idx8_8b --control $R/control_Qwen3-8B_${G}.json \
        --configs bf16+graph idx8+v4+pipelined+graph idx8+v4+fused2+graph idx8+v4+fused2
    rm -rf $W/src8 $W/idx8_8b
    log "Qwen3-30B-A3B"
    fetch Qwen/Qwen3-30B-A3B ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 $W/src30
    [ -d $W/idx8_30b ] || $BIN compress $W/src30 --arch arch/qwen3-moe.toml -o $W/idx8_30b --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
    # the 61 GB BF16 control in its own process: run in the same process as the idx8 configs,
    # its memory was not released and they ran out of GPU memory (2026-09-28, results/next/SESSION.md)
    [ -f $R/control_Qwen3-30B-A3B_${G}.json ] || $PY e2e.py --source $W/src30 --idx8 $W/idx8_30b \
        --control $R/control_Qwen3-30B-A3B_${G}.json --control-only --configs idx8+v4 2>&1 | grep -E "^bf16" | tee -a "$LOG"
    e2e Qwen3-30B-A3B --source $W/src30 --idx8 $W/idx8_30b --control $R/control_Qwen3-30B-A3B_${G}.json \
        --configs idx8+v4+pipelined idx8+v4+fused2 idx8+v4+fused2+graph
fi
log "ALL DONE ($PART)"
