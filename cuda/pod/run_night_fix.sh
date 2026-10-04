#!/usr/bin/env bash
# Rerun after pod/run_night.sh (2026-09-28): its FusedMatvecAny mutant read x 2 bytes late,
# which broke the kernel's 16-byte loads (CUDA "misaligned address"), so bench_fused --kernel 4
# wrote no result. The mutant now reads x 8 elements (16 bytes) late. On Llama-8B, whose
# widths kernel 2 handles, kernels 2, 5 (variant 4) and 4 on the same matrices and inputs,
# their outputs compared bit for bit (run_night.sh compared only summary numbers).
set -uo pipefail
W=${W:-/root/w}; X=${X:-/root/x}; R=results/night; PY=$X/venv/bin/python
BIN=$(find $X/bin -name df11pack -type f | head -1)
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/GeForce //; s/ /_/g')
LOG=$PWD/$R/run_fix_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "start; idx8-decode $(cat COMMIT 2>/dev/null), with kernels.py, bench_fused.py and this script from $(cat COMMIT_FIX 2>/dev/null)"
fetch() {
    [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', allow_patterns=['*.json','model*.safetensors'], max_workers=16)" 2>&1 | tail -1
}
bench() {   # name repo rev
    local s=$W/src_$1 i=$W/idx8_$1
    fetch $2 $3 $s
    [ -d $i ] || $BIN compress $s --arch llama-3.3-70b -o $i --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
    for k in $KERNELS; do
        log "$1: bench_fused --kernel $k"
        $PY bench_fused.py --idx8 $i --source $s --kernel $k --out $R/fused_$1_${G}_fix_k$k.json \
            --save-y $W/y_$1_k$k.npy < /dev/null 2>&1 | tee -a "$LOG"
    done
    log "$1: outputs of each kernel against the first, bit for bit"
    $PY -c "
import numpy as np, sys
ks = '$KERNELS'.split(); ys = {k: np.load('$W/y_$1_k%s.npy' % k) for k in ks}
for k in ks[1:]:
    a, b = ys[ks[0]], ys[k]
    print('kernel', ks[0], 'against', k, ':', a.size, 'outputs,', int((a != b).sum()), 'differ')
c = ys[ks[0]].copy(); c[len(c) // 2] ^= 1
print('check of the comparison: one changed bit found:', int((ys[ks[0]] != c).sum()) == 1)" 2>&1 | tee -a "$LOG"
    rm -rf $s $i
}
KERNELS=4 bench nemo12b mistralai/Mistral-Nemo-Instruct-2407 04d8a90549d23fc6bd7f642064003592df51e9b3
KERNELS="2 5 4" bench llama8b deepseek-ai/DeepSeek-R1-Distill-Llama-8B 6a6f4aa4197940add57724a7707d069478df56b1
log "ALL DONE"
