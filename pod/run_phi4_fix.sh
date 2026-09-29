#!/usr/bin/env bash
# After pod/run_phi4.sh (2026-09-29): the runtime decoded a unit in a hook on its first
# linear, and Phi-4's layer units start with o_proj, which runs after qkv_proj, so both
# Phi-4 runtime configurations failed ("'Linear' object has no attribute 'weight'").
# The hook is now on the unit's own module. Phi-4 end to end again; then Llama-8B again,
# whose fused tokens must equal run_phi4.sh's (only the hook moved).
set -uo pipefail
W=${W:-/root/w}; X=${X:-/root/x}; R=results/phi4; PY=$X/venv/bin/python
BIN=$(find $X/bin -name df11pack -type f | head -1)
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/GeForce //; s/ /_/g')
LOG=$PWD/$R/run_fix_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "start; idx8-decode $(cat COMMIT 2>/dev/null)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used \
    --format=csv -l 5 > $R/gpu_monitor_fix_$G.csv 2>&1 &
MON=$!
fetch() {
    [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*'], max_workers=16)" 2>&1 | tail -1
    [ -f $3/config.json ] || log "FAILED download $1"
}
run() { log "$1"; shift; "$@" < /dev/null 2>&1 | grep --line-buffered -v -i -E "warn|Loading|generation flags|Setting|it/s\]" | tee -a "$LOG"; }

s=$W/src_phi4; i=$W/idx8_phi4
fetch microsoft/Phi-4-reasoning-plus 69baf8528e1bcf05f475034d9e5dd32875ed125f $s
[ -d $i ] || $BIN compress $s --arch phi-4 -o $i --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
run "Phi-4 end to end, decode first and fused" $PY e2e.py --source $s --idx8 $i --control $R/control_phi4_$G.json \
    --configs bf16+graph idx8+v4+graph idx8+v4+fused+graph --out $R/e2e_phi4_${G}_fix.json
rm -rf $s $i

s=$W/src_llama8b; i=$W/idx8_llama8b
fetch deepseek-ai/DeepSeek-R1-Distill-Llama-8B 6a6f4aa4197940add57724a7707d069478df56b1 $s
[ -d $i ] || $BIN compress $s --arch llama-3.3-70b -o $i --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
run "Llama-8B end to end again, decode first and fused" $PY e2e.py --source $s --idx8 $i --control $R/control_llama8b_$G.json \
    --configs bf16+graph idx8+v4+graph idx8+v4+fused+graph --out $R/e2e_llama8b_${G}_fix.json
run "Llama-8B fused tokens against run_phi4.sh's" $PY -c "
import json
a = json.load(open('$R/e2e_llama8b_$G.json'))['tokens']['idx8+v4+fused+graph']
b = json.load(open('$R/e2e_llama8b_${G}_fix.json'))['tokens']['idx8+v4+fused+graph']
print('tokens:', len(a), 'differ:', sum(x != y for x, y in zip(a, b)))"
rm -rf $s $i
kill $MON
log "ALL DONE"
