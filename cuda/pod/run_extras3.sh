#!/usr/bin/env bash
# Fourth block on the same pod (models on disk, nothing downloaded): other fused-kernel variants and another model family.
#   1. Qwen3-8B, tokens per second: fused variants 2 and 3 with graph, next to bf16+graph
#   2. Llama-8B (DeepSeek-R1-Distill-Llama-8B), tokens per second: bf16+graph against idx8+v4+fused+graph
# Same variables as run_ncu.sh (W, RUN). Each step logs its exit and the next runs anyway.
set -uo pipefail
W=${W:-/workspace}; X=${X:-$W}; RUN=${RUN:-ncu_h200_run2}; R=$W/results/$RUN
LOG=$R/extras3.log; PY=$X/venv/bin/python
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
rm -f $W/DONE $W/FAILED
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
log "extras3 start $(date -u +%Y-%m-%dT%H:%M:%SZ), commit $(cat COMMIT 2>/dev/null || echo unknown)"
for d in src8 idx8_8b src_llama8b idx8_llama8b; do [ -e $W/$d ] || { log "FATAL: $W/$d missing"; touch $W/FAILED; exit 1; }; done
filt() { grep --line-buffered -v -E "Warning|Loading|generation flags|Setting"; }
log "1. Qwen3-8B: fused variants 2 and 3 with graph"
timeout 1500 $PY e2e.py --source $W/src8 --idx8 $W/idx8_8b --prompt 512 --new 128 --repeat 3 \
    --configs bf16+graph idx8+v4+fused2+graph idx8+v4+fused3+graph --out $R/e2e_Qwen3-8B_${G}_fused23.json 2>&1 | filt > $R/e2e_fused23.log; log "exit ${PIPESTATUS[0]}"
log "2. Llama-8B: bf16+graph against idx8+v4+fused+graph"
timeout 1500 $PY e2e.py --source $W/src_llama8b --idx8 $W/idx8_llama8b --prompt 512 --new 128 --repeat 3 \
    --configs bf16+graph idx8+v4+fused+graph --out $R/e2e_Llama8B_${G}.json 2>&1 | filt > $R/e2e_llama8b.log; log "exit ${PIPESTATUS[0]}"
ls -la $R | tail -5 | tee -a "$LOG"
log "EXTRAS3 DONE"; touch $W/DONE
