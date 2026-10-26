#!/usr/bin/env bash
# idx8 on the author's desktop (GTX 1050 Ti, WSL2), 2026-10-26. Predictions: results/gtx1050ti/PREDICTIONS.md.
# The first run (30ef94d) failed: no dfloat11 package for decode.ptx; now PYTHONPATH=$D. Reuses the Qwen3-0.6B source, DF11 files and df11pack binary of df11-kernels' run in $W. Output: results/gtx1050ti/.
set -uo pipefail
C=${C:?}; V=${V:?}; W=${W:?}; D=${D:?}   # D: a dfloat11 package directory, for decode.ptx
export PATH=$HOME/cuda-12.6/bin:$PATH CUDA_PATH=$HOME/cuda-12.6
cd $C; R=results/gtx1050ti; mkdir -p $R; PY=$V/bin/python
LOG=$R/run.log
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
log "start; idx8-kernels $(cat COMMIT)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,memory.used \
    --format=csv -l 1 > $R/gpu_monitor.csv 2>&1 &
MON=$!
BIN=$(find $W/bin -name df11pack -type f | head -1)
[ -d $W/idx8_06 ] || $BIN compress $W/src06 --arch qwen3-4b -o $W/idx8_06 --index idx8 --idx8-block 64 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
(cd $W/idx8_06 && sha256sum *) > $R/idx8_sha256.txt
for v in "4 256 3" "3 256 3"; do
    set -- $v
    log "bench idx8 v$1, $2 threads, $3 syms"
    PYTHONPATH=$D $PY bench.py --df11 $W/df11_06 --idx8 $W/idx8_06 --source $W/src06 --version $1 --threads $2 --syms $3 \
        --out $R/bench_qwen3-0.6b_v$1.json 2>&1 | grep -v -i warn | tee $R/bench_v$1.log | tail -12 | tee -a "$LOG"
    log "exit ${PIPESTATUS[0]}"
done
kill $MON
log "ALL DONE"
