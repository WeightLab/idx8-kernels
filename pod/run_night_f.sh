#!/usr/bin/env bash
# Part F of pod/run_night.sh again, 2026-09-28: that run was stopped during F because the
# torch SeedLM search (about 1e-5 s per weight on the A40) would have taken over 10 hours.
# mantissa_compression b5686d4 searches seeds in one CUDA kernel (seedlm_fast). Then
# pod/run_night_fix.sh (FusedMatvecAny and the kernel comparison).
set -uo pipefail
W=${W:-/root/w}; X=${X:-/root/x}; C=/root; R=results/night; PY=$X/venv/bin/python
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/GeForce //; s/ /_/g')
LOG=$PWD/$R/run_f_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "start; mantissa_compression $(cat $C/mantissa_compression/COMMIT 2>/dev/null)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used \
    --format=csv -l 5 > $R/gpu_monitor_f_$G.csv 2>&1 &
MON=$!
fetch() {
    [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', max_workers=16)" 2>&1 | tail -1
    [ -f $3/config.json ] || log "FAILED download $1"
}
SQ=$C/mantissa_compression/side_quests/seed_hunt
s=$W/src_qwen3_06; s2=$W/src_smollm2
fetch Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca $s
fetch HuggingFaceTB/SmolLM2-1.7B effd688a12921b4cc83e3312b6feb579f70f9c71 $s2
log "F: quantizer mutants"
(cd $SQ && $PY -B run_quant_mutants.py 2>&1 | tee -a "$LOG")
log "F: Qwen3-0.6B perplexity per method"
(cd $SQ && $PY -B seedlm_vs_quant.py --model $s --out results/seedlm_vs_quant_qwen3-0.6b_$G.json < /dev/null 2>&1 \
    | grep --line-buffered -v -i -E "warn|Loading|sequence length" | tee -a "$LOG")
log "F: SmolLM2-1.7B perplexity per method"
(cd $SQ && $PY -B seedlm_vs_quant.py --model $s2 --out results/seedlm_vs_quant_smollm2-1.7b_$G.json < /dev/null 2>&1 \
    | grep --line-buffered -v -i -E "warn|Loading|sequence length" | tee -a "$LOG")
log "F done"
bash pod/run_night_fix.sh
kill $MON
