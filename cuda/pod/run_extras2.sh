#!/usr/bin/env bash
# Third block on the same pod, after pod/run_extras.sh (models on disk, only DF11 files are made here):
#   A0. the 8-prompt logit comparison again with the corrected BF16 control (a teacher-forced rerun)
#   A. the logit comparison again with CUBLAS_WORKSPACE_CONFIG=:4096:8 (the first H200 run found two identical BF16 runs
#      differing by up to 0.75 in a logit; this tests whether cuBLAS workspace settings make BF16 repeatable)
#   B. decode throughput on this GPU: the official DF11 kernel against idx8 (bench.py; both outputs checked bit for bit)
# Same variables as run_ncu.sh (W, RUN). Each step logs its exit and the next one runs anyway.
set -uo pipefail
W=${W:-/workspace}; X=${X:-$W}; RUN=${RUN:-ncu_h200_run2}; R=$W/results/$RUN
LOG=$R/extras2.log; PY=$X/venv/bin/python; BIN=$X/bin/df11pack
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
rm -f $W/DONE $W/FAILED
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
log "extras2 start $(date -u +%Y-%m-%dT%H:%M:%SZ), commit $(cat COMMIT 2>/dev/null || echo unknown)"
for d in src8 idx8_8b; do [ -e $W/$d ] || { log "FATAL: $W/$d missing"; touch $W/FAILED; exit 1; }; done
[ -x "$BIN" ] || BIN=$(find $X/bin -name df11pack -type f | head -1)

log "A0. logits_gap, 8 prompts, BF16 control = teacher-forced rerun"
timeout 2400 $PY logits_gap.py --source $W/src8 --idx8 $W/idx8_8b --prompt 512 --new 128 \
    --offsets 0 150000 300000 450000 600000 750000 900000 1050000 --out $R/logits_gap_8prompts_v2.json 2>&1 \
    | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" > $R/logits_gap_8prompts_v2.log; log "exit ${PIPESTATUS[0]}"

log "A. logits_gap with CUBLAS_WORKSPACE_CONFIG=:4096:8, 4 prompts"
CUBLAS_WORKSPACE_CONFIG=:4096:8 timeout 1800 $PY logits_gap.py --source $W/src8 --idx8 $W/idx8_8b --prompt 512 --new 128 \
    --offsets 0 150000 300000 600000 --out $R/logits_gap_cublas_ws.json 2>&1 \
    | grep --line-buffered -v -E "Warning|Loading|generation flags|Setting" > $R/logits_gap_cublas_ws.log; log "exit ${PIPESTATUS[0]}"

log "B. DF11 files, then bench.py (official DF11 kernel against idx8)"
$X/venv/bin/pip install -q "dfloat11==0.5.0" --no-deps 2>&1 | tail -1
[ -d $W/df11_8b ] || $BIN compress $W/src8 --arch qwen3-8b -o $W/df11_8b 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
for v in "3 256 4" "3 512 2" "4 256 1"; do
    set -- $v
    log "bench: kernel v$1, $2 threads, $3 tiles"
    timeout 900 $PY bench.py --df11 $W/df11_8b --idx8 $W/idx8_8b --source $W/src8 --version $1 --threads $2 --tiles $3 --syms 3 \
        --out $R/bench_qwen3-8b_${G}_v$1_t$2_x$3.json > $R/bench_v$1_t$2_x$3.log 2>&1; log "exit $?"
done
ls -la $R | tee -a "$LOG"
log "EXTRAS2 DONE"; touch $W/DONE
