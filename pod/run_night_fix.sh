#!/usr/bin/env bash
# Rerun after pod/run_night.sh (2026-09-28): its FusedMatvecAny mutant read x 2 bytes late,
# which broke the kernel's 16-byte loads (CUDA "misaligned address"), so bench_fused --kernel 4
# wrote no result. The mutant now reads x 8 elements (16 bytes) late. Also kernel 4 on
# Llama-8B, whose widths kernel 2 handles, to compare the two kernels on the same matrices.
set -uo pipefail
W=${W:-/root/w}; X=${X:-/root/x}; R=results/night; PY=$X/venv/bin/python
BIN=$(find $X/bin -name df11pack -type f | head -1)
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/GeForce //; s/ /_/g')
LOG=$PWD/$R/run_fix_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "start; idx8-decode $(cat COMMIT 2>/dev/null) + this fix"
fetch() {
    [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', allow_patterns=['*.json','model*.safetensors'], max_workers=16)" 2>&1 | tail -1
}
bench() {   # name repo rev
    local s=$W/src_$1 i=$W/idx8_$1
    fetch $2 $3 $s
    [ -d $i ] || $BIN compress $s --arch llama-3.3-70b -o $i --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
    log "$1: FusedMatvecAny (bench_fused --kernel 4)"
    $PY bench_fused.py --idx8 $i --source $s --kernel 4 --out $R/fused_$1_${G}_any.json < /dev/null 2>&1 | tee -a "$LOG"
    rm -rf $s $i
}
bench nemo12b mistralai/Mistral-Nemo-Instruct-2407 04d8a90549d23fc6bd7f642064003592df51e9b3
bench llama8b deepseek-ai/DeepSeek-R1-Distill-Llama-8B 6a6f4aa4197940add57724a7707d069478df56b1
log "ALL DONE"
