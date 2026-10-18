#!/usr/bin/env bash
# Second block for the same pod, after pod/run_ncu.sh has finished (its models are on disk, nothing is downloaded):
#   1. where the fused kernel's time goes on this GPU (time_fused_phases.py, Llama-8B; compare results/families/phases_llama8b_L40S.json)
#   2. tokens per second with a 4096-token prompt (e2e.py, Qwen3-8B)
#   3. teacher-forced logit comparison over 8 prompts (logits_gap.py; predictions in results/logits_gap/PREDICTIONS.md)
#   4. if the counters were open: ncu on the plain idx8 decode kernel (v4, 3 symbols; why it is 0.41x BF16 end to end)
# Same environment variables as run_ncu.sh (W, RUN). Every step logs its exit and the next one runs anyway.
set -uo pipefail
W=${W:-/workspace}; X=${X:-$W}; RUN=${RUN:-ncu_h200_run2}; R=$W/results/$RUN
LOG=$R/extras.log; PY=$X/venv/bin/python
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
rm -f $W/DONE $W/FAILED
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
log "extras start $(date -u +%Y-%m-%dT%H:%M:%SZ), commit $(cat COMMIT 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu \
    --format=csv -l 2 > $R/gpu_monitor_extras.csv 2>&1 &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
for d in src_llama8b idx8_llama8b src8 idx8_8b; do [ -e $W/$d ] || { log "FATAL: $W/$d missing (run pod/run_ncu.sh first)"; touch $W/FAILED; exit 1; }; done

log "1. fused kernel phases (probe), Llama-8B"
timeout 900 $PY time_fused_phases.py --idx8 $W/idx8_llama8b --source $W/src_llama8b --out $R/phases_llama8b_$GPU.json > $R/phases.log 2>&1; log "exit $?"

log "2. tokens per second, Qwen3-8B, 4096-token prompt, 128 new"
timeout 1800 $PY e2e.py --source $W/src8 --idx8 $W/idx8_8b --prompt 4096 --new 128 --repeat 3 \
    --configs bf16+graph idx8+v4+fused+graph --out $R/e2e_Qwen3-8B_${GPU}_ctx4096.json 2>&1 \
    | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" > $R/e2e_ctx4096.log; log "exit ${PIPESTATUS[0]}"

log "3. logits_gap over 8 prompts"
timeout 2400 $PY logits_gap.py --source $W/src8 --idx8 $W/idx8_8b --prompt 512 --new 128 \
    --offsets 0 150000 300000 450000 600000 750000 900000 1050000 --out $R/logits_gap_8prompts.json 2>&1 \
    | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" > $R/logits_gap_8prompts.log; log "exit ${PIPESTATUS[0]} (1 can mean the prediction was refuted; the json says which)"
[ -f $R/logits_gap_8prompts.json ] || log "WARNING: logits_gap_8prompts.json missing"

if [ -f $R/ncu_fused4.ncu-rep ]; then
    NCU=$(command -v ncu || ls /usr/local/cuda*/bin/ncu 2>/dev/null | head -1)
    log "4. ncu on the plain idx8 decode kernel (v4, 3 symbols)"
    timeout 900 $NCU --kernel-name regex:decode_idx8_v4s --launch-count 6 --set full -o $R/ncu_decode_v4 \
        $PY bench.py --idx8 $W/idx8_8b --source $W/src8 --units 1 --repeat 3 --version 4 --syms 3 > $R/ncu_decode_v4.log 2>&1; log "exit $?"
    [ -f $R/ncu_decode_v4.ncu-rep ] && { $NCU --import $R/ncu_decode_v4.ncu-rep --csv --page raw > $R/ncu_decode_v4.raw.csv 2>/dev/null
                                          $NCU --import $R/ncu_decode_v4.ncu-rep --csv --page details > $R/ncu_decode_v4.csv 2>/dev/null; }
else log "4. skipped: no ncu_fused4.ncu-rep (counters were closed)"; fi
ls -la $R | tee -a "$LOG"
log "EXTRAS DONE"; touch $W/DONE
