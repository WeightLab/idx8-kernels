#!/usr/bin/env bash
# 2026-09-29: e2e.py's "+fused" became variant 4; the results this script produced used variant 2,
# now pinned as "+fused2" (their JSON keys say "+fused"). Variant 4 gave exactly variant 2's outputs on Llama-8B.
# Three more model families, one GPU (2026-09-28): DeepSeek-R1-Distill-Llama-8B (Llama),
# Mistral-Nemo-Instruct-2407 (Mistral), Phi-4-reasoning-plus (Phi-3 layout, fused qkv and
# gate_up). One model at a time, deleted before the next. Per model:
#   df11-new-decoders ($DN): bench.py (v2 decoder and the official kernel on the official DF11
#     release, every unit bit for bit against the source); e2e_dfloat11.py (the dfloat11 package
#     with the transformers-compat fix at $FIX, transformers 5.17: official kernel against ours).
#   idx8-decode (here): df11pack --index idx8; bench.py (idx8 decode bit for bit, against DF11);
#     for shapes the fused kernel supports (in_features a multiple of 2048: Llama only),
#     bench_fused.py and the runtime end to end; the idx8 runtime needs Qwen/Llama module names
#     (not Phi). Then the fused kernel's phase probe (time_fused_phases.py) on the Llama model.
# Output: results/families/ here and in $DN.
set -uo pipefail
W=${W:-/workspace}; X=${X:-$W}; DN=${DN:-/root/df11-new-decoders}; FIX=${FIX:-/root/DFloat11}
R=results/families; mkdir -p $R $DN/$R $W $X
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/GeForce //; s/ /_/g')
LOG=$PWD/$R/run_$G.log                       # absolute: some steps run in $DN
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "start, idx8-decode $(cat COMMIT 2>/dev/null), df11-new-decoders $(cat $DN/COMMIT 2>/dev/null), DFloat11 fix $(cat $FIX/COMMIT 2>/dev/null); $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used \
    --format=csv -l 5 > $R/gpu_monitor_$G.csv 2>&1 &
[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
$X/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub pyarrow accelerate 'transformers==5.17.0' \
    'dahuffman==0.4.2' safetensors tqdm 2>&1 | tail -1
$X/venv/bin/pip install -q --no-deps 'dfloat11==0.5.0' 2>&1 | tail -1     # decode.ptx for the official kernel
PY=$X/venv/bin/python
$X/venv/bin/pip freeze > $R/pip_freeze_$G.txt
$PY make_prompt_text.py 2>&1 | tail -1 | tee -a "$LOG"
BIN=$X/bin/df11pack
[ -x $BIN ] || { mkdir -p $X/bin && tar -C $X/bin -xzf <(curl -sSfL https://github.com/ArnauFerma/df11pack/releases/download/v0.1.0/df11pack-v0.1.0-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $X/bin -name df11pack -type f | head -1)
fetch() {   # repo revision dir
    [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', max_workers=16)" 2>&1 | tail -1
    [ -f $3/config.json ] || log "FAILED download $1"
}
run() { log "$1"; shift; "$@" < /dev/null 2>&1 | grep --line-buffered -v -i -E "warn|Loading|generation flags|Setting|it/s\]" | tee -a "$LOG"; }

# name | source repo@revision | official DF11 repo@revision | df11pack arch | fused+runtime (y/n) | runtime at all (y/n)
MODELS="llama8b|deepseek-ai/DeepSeek-R1-Distill-Llama-8B@6a6f4aa4197940add57724a7707d069478df56b1|DFloat11/DeepSeek-R1-Distill-Llama-8B-DF11@18d799c502da7aa075c29ba0a9705b2d643c249d|llama-3.3-70b|y|y
nemo12b|mistralai/Mistral-Nemo-Instruct-2407@04d8a90549d23fc6bd7f642064003592df51e9b3|DFloat11/Mistral-Nemo-Instruct-2407-DF11@53f2587180a70468d11966d1fd79f23d53620c4b|llama-3.3-70b|n|y
phi4|microsoft/Phi-4-reasoning-plus@69baf8528e1bcf05f475034d9e5dd32875ed125f|DFloat11/Phi-4-reasoning-plus-DF11@3124e501bed4242733d256623c8b644f02a8e0e4|phi-4|n|n"
IFS=$'\n'
for line in $MODELS; do
    IFS='|' read -r n src df arch fused rt <<< "$line"
    unset IFS
    s=$W/src_$n; d=$W/df11_$n; i=$W/idx8_$n
    fetch ${src%@*} ${src#*@} $s
    fetch ${df%@*} ${df#*@} $d
    [ -d $i ] || $BIN compress $s --arch $arch -o $i --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
    (cd $DN && run "$n: DF11 v2 decoder vs official kernel, bit for bit" $PY bench.py --df11 $d --source $s --out $R/bench_${n}_$G.json)
    (cd $DN && run "$n: dfloat11 (fix) + our decoder, transformers 5.17" env PYTHONPATH=$FIX:$DN $PY -P e2e_dfloat11.py --df11 $d --tokenizer $s --out $R/e2e_dfloat11_${n}_$G.json)
    run "$n: idx8 decode vs DF11, bit for bit" $PY bench.py --df11 $d --idx8 $i --source $s --out $R/bench_${n}_$G.json
    if [ $fused = y ]; then
        run "$n: fused kernel 2" $PY bench_fused.py --idx8 $i --source $s --kernel 2 --out $R/fused_${n}_${G}_k2.json
        run "$n: fused kernel phases (probe)" $PY time_fused_phases.py --idx8 $i --source $s --out $R/phases_${n}_$G.json
    fi
    if [ $rt = y ]; then
        cfgs="bf16+graph idx8+v4+pipelined+graph"
        [ $fused = y ] && cfgs="$cfgs idx8+v4+fused2+graph"
        run "$n: control" $PY e2e.py --source $s --idx8 $i --control $R/control_${n}_$G.json --control-only --configs idx8+v4
        run "$n: end to end" $PY e2e.py --source $s --idx8 $i --control $R/control_${n}_$G.json --configs $cfgs --out $R/e2e_${n}_$G.json
    fi
    rm -rf $s $d $i
done
log "ALL DONE"
