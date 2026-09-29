#!/usr/bin/env bash
# One GPU session (2026-09-29; predictions: results/phi4/PREDICTIONS.md, committed before):
#   A Llama-8B: FusedMatvecAny before (7b7a14d, copied to $OLD) and after the multi-pass
#     change, outputs bit for bit; end to end, fused variant 4 (now "+fused") against
#     variant 2 ("+fused2"), tokens compared.
#   B Phi-4-reasoning-plus: bench_fused --kernel 4 on every unit (down_proj: 5 passes);
#     a mutant of the multi-pass code (partial sums of every pass written to the first
#     pass's slots) on layer 0; the runtime end to end, decode first and fused.
# $OLD holds kernels.py, bench_fused.py and units.py as in 7b7a14d (git show 7b7a14d:FILE).
set -uo pipefail
W=${W:-/root/w}; X=${X:-/root/x}; OLD=${OLD:-/root/idx8_old}
R=results/phi4; mkdir -p $R $W $X
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/GeForce //; s/ /_/g')
LOG=$PWD/$R/run_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "start; idx8-decode $(cat COMMIT 2>/dev/null); $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader); $(lscpu | sed -n 's/^Model name: *//p' | head -1)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used \
    --format=csv -l 5 > $R/gpu_monitor_$G.csv 2>&1 &
MON=$!
[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
$X/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub pyarrow accelerate 'transformers==5.17.0' \
    safetensors tqdm 2>&1 | tail -1
PY=$X/venv/bin/python
$X/venv/bin/pip freeze > $R/pip_freeze_$G.txt
$PY make_prompt_text.py 2>&1 | tail -1 | tee -a "$LOG"
BIN=$X/bin/df11pack
[ -x $BIN ] || { mkdir -p $X/bin && tar -C $X/bin -xzf <(curl -sSfL https://github.com/ArnauFerma/df11pack/releases/download/v0.1.1/df11pack-v0.1.1-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $X/bin -name df11pack -type f | head -1)
log "df11pack: $($BIN --version)"
fetch() {   # repo revision dir
    [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*'], max_workers=16)" 2>&1 | tail -1
    [ -f $3/config.json ] || log "FAILED download $1"
}
run() { log "$1"; shift; "$@" < /dev/null 2>&1 | grep --line-buffered -v -i -E "warn|Loading|generation flags|Setting|it/s\]" | tee -a "$LOG"; }
same_y() {   # a.npy b.npy
    $PY -c "
import numpy as np
a, b = np.load('$1'), np.load('$2')
print('outputs:', a.size, 'differ:', int((a != b).sum()) if a.shape == b.shape else 'shapes differ')
c = a.copy(); c[len(c) // 2] ^= 1
print('check of the comparison: one changed bit found:', int((a != c).sum()) == 1)" 2>&1 | tee -a "$LOG"
}

# A: Llama-8B
s=$W/src_llama8b; i=$W/idx8_llama8b
fetch deepseek-ai/DeepSeek-R1-Distill-Llama-8B 6a6f4aa4197940add57724a7707d069478df56b1 $s
[ -d $i ] || $BIN compress $s --arch llama-3.3-70b -o $i --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
run "A: Llama-8B FusedMatvecAny, this commit" $PY bench_fused.py --idx8 $i --source $s --kernel 4 \
    --out $R/fused_llama8b_${G}_k4.json --save-y $W/y_new.npy
run "A: Llama-8B FusedMatvecAny, as in 7b7a14d" env PYTHONPATH=$OLD $PY $OLD/bench_fused.py --idx8 $i --source $s --kernel 4 \
    --out $R/fused_llama8b_${G}_k4_7b7a14d.json --save-y $W/y_old.npy
log "A: outputs before and after the multi-pass change, bit for bit"; same_y $W/y_old.npy $W/y_new.npy
run "A: Llama-8B end to end, fused variant 2 and 4" $PY e2e.py --source $s --idx8 $i --control $R/control_llama8b_$G.json \
    --configs bf16+graph idx8+v4+fused2+graph idx8+v4+fused+graph --out $R/e2e_llama8b_$G.json
run "A: tokens of variant 4 against variant 2" $PY -c "
import json; t = json.load(open('$R/e2e_llama8b_$G.json'))['tokens']
a, b = t['idx8+v4+fused2+graph'], t['idx8+v4+fused+graph']
print('tokens:', len(a), 'differ:', sum(x != y for x, y in zip(a, b)))"
rm -rf $s $i

# B: Phi-4-reasoning-plus
s=$W/src_phi4; i=$W/idx8_phi4
fetch microsoft/Phi-4-reasoning-plus 69baf8528e1bcf05f475034d9e5dd32875ed125f $s
[ -d $i ] || $BIN compress $s --arch phi-4 -o $i --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
run "B: Phi-4 FusedMatvecAny on every unit" $PY bench_fused.py --idx8 $i --source $s --kernel 4 \
    --out $R/fused_phi4_${G}_k4.json
M=$W/mutant; rm -rf $M; mkdir -p $M; cp *.py $M/
sed -i 's/    s_part\[pass \* T + tid\] = acc;/    s_part[tid] = acc;/' $M/kernels.py
if cmp -s kernels.py $M/kernels.py; then log "B: MUTANT NOT APPLIED (pattern not found)"; else
    run "B: mutant (every pass's sums in the first pass's slots), lm_head and layer 0" \
        $PY $M/bench_fused.py --idx8 $i --source $s --kernel 4 --units 2 --out $W/mutant.json
    $PY -c "
import json; r = json.load(open('$W/mutant.json'))
print('mutant caught (not all_ok):', not r['summary']['all_ok'])" 2>&1 | tee -a "$LOG"
fi
run "B: Phi-4 end to end, decode first and fused" $PY e2e.py --source $s --idx8 $i --control $R/control_phi4_$G.json \
    --configs bf16+graph idx8+v4+graph idx8+v4+fused+graph --out $R/e2e_phi4_$G.json
rm -rf $s $i
kill $MON
log "ALL DONE"
