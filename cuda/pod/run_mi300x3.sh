#!/usr/bin/env bash
# Third MI300X session for idx8-kernels (2026-11-26): the half-stage v4 kernels (v4x h, gh: 32 + MS bytes of stage per
# thread, so g at 768 threads fits twice per CU), and a DF11 table-size sweep. Predictions: results/mi300x3/PREDICTIONS.md.
# Run in tmux from idx8-kernels/cuda (git archive), df11-kernels/cuda beside it as in run_mi300x.sh. VENV: a venv whose
# torch matches the system ROCm (session 1). Writes results/mi300x3/ (and df11-kernels' results/mi300x3/). Ends with ALL DONE.
set -uo pipefail
W=${W:-/root/w}; X=${X:-/root/x}; DF11=${DF11:-$(cd ../../df11-kernels/cuda 2>/dev/null && pwd)}
R=results/mi300x3; RD=$DF11/results/mi300x3; mkdir -p $R $RD $W
LOG=$PWD/$R/run.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
run() { local l=$1; shift; log "$l"; "$@" < /dev/null >> "$LOG" 2>&1; local rc=$?; log "exit $rc: $l"; return $rc; }
field() { $PY -c "import json; d = json.load(open('$1')); print($2)" 2>/dev/null || echo MISSING; }
PY=${VENV:?VENV}/bin/python
log "start; idx8-kernels $(cat COMMIT 2>/dev/null), df11-kernels $(cat $DF11/COMMIT 2>/dev/null)"
{ date -u; amd-smi version; amd-smi static -g 0 | head -40; } > $R/env.txt 2>&1
$(dirname $PY)/pip freeze > $R/pip_freeze.txt
(while true; do echo "=== $(date -u +%T)"; amd-smi metric -g 0 -u -p -c 2>&1 | grep -E "GFX_ACTIVITY|SOCKET_POWER|GFX_0:|^ +CLK:" | head -4; sleep 2; done) > $R/gpu_monitor.txt 2>&1 &
MON=$!
BIN=$(find $X/bin -name df11pack -type f | head -1)
s06=$W/src06; i06=$W/idx8_06; s8=$W/src8; i8=$W/idx8_8b; d8=$W/df11_8b; d06=$W/df11_06
for m in "Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca $s06" "Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 $s8"; do
  set -- $m; [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*', 'vocab.json', 'merges.txt'], max_workers=16)" >> $LOG 2>&1
done
[ -d $i06 ] || $BIN compress $s06 --arch qwen3-4b -o $i06 --index idx8 2>&1 | tail -1 >> $LOG
[ -d $d06 ] || $BIN compress $s06 --arch qwen3-4b -o $d06 2>&1 | tail -1 >> $LOG
[ -d $i8 ] || $BIN compress $s8 --arch qwen3-8b -o $i8 --index idx8 2>&1 | tail -1 >> $LOG
[ -d $d8 ] || $BIN compress $s8 --arch qwen3-8b -o $d8 2>&1 | tail -1 >> $LOG
log "models ready"

# 1. correctness of h and gh, Qwen3-0.6B
rm -f $R/bench_qwen3-0.6b_*.json; OK=1
for cfg in "h 3 256" "h 3 768" "gh 3 512" "gh 3 768" "gh 3 1024" "h 4 256" "gh 4 512" "gh 4 768"; do
  set -- $cfg; tag=v4s$2_$1_t$3; F=$R/bench_qwen3-0.6b_$tag.json
  run "1: $tag bit for bit" $PY bench.py --idx8 $i06 --source $s06 --version 4 --syms $2 --v4x $1 --threads $3 --repeat 3 --out $F
  v=$(field $F "d['summary']['all_bit_identical']"); log "CHECK $tag bit for bit: $v"; [ "$v" = "True" ] || OK=0
done
log "1: all h/gh bit for bit: $OK"

# 2. decode speed, Qwen3-8B (controls: v4 512 and g 768, session 2's best)
rm -f $R/bench_qwen3-8b_*.json
if [ $OK = 1 ]; then
for cfg in ". 512" "g 768" "h 256" "h 512" "h 768" "h 1024" "gh 512" "gh 768" "gh 1024" ". 512" "g 768" "gh 768"; do
  set -- $cfg; x=${1/./}; n=$(ls $R/bench_qwen3-8b_v4s3_${x:-base}_t$2_r*.json 2>/dev/null | wc -l); tag=v4s3_${x:-base}_t$2_r$((n + 1))
  F=$R/bench_qwen3-8b_$tag.json
  run "2: $tag" $PY bench.py --idx8 $i8 --source $s8 --version 4 --syms 3 --v4x "$x" --threads $2 --out $F
  log "TIME $tag: idx8 $(field $F "round(d['summary']['total_ms']['idx8'], 3)") ms, copy $(field $F "round(d['summary']['total_ms']['bf16_copy'], 3)") ms, bit $(field $F "d['summary']['all_bit_identical']")"
done
# occupancy of gh 768 against g 768
P=$R/rocprof; mkdir -p $P
for x in g gh; do
  run "2: MeanOccupancyPerCU $x 768" rocprofv3 --pmc MeanOccupancyPerCU --output-format csv -d $P/occ_$x -o occ -- \
      $PY bench.py --idx8 $i8 --source $s8 --version 4 --syms 3 --v4x $x --threads 768 --units 4 --repeat 3
done
# 3. end to end, Qwen3-8B
run "3: prompt text" $PY make_prompt_text.py
run "3: Qwen3-8B end to end" $PY e2e.py --source $s8 --idx8 $i8 --control $R/control_qwen3-8b.json \
    --configs bf16+graph idx8+v4+graph idx8+v4+x_g+t768+graph idx8+v4+x_gh+t768+graph idx8+v4+x_gh+t1024+graph idx8+v4+fused5+graph \
    --out $R/e2e_qwen3-8b.json
grep -E "^(bf16|idx8)" $LOG | tail -7 | cut -c1-200 | while read -r l; do log "E2E $l"; done
fi

# 4. DF11 table bits, Qwen3-0.6B (bit for bit) and Qwen3-8B (speed); df11_decode_fast2 at 8-12 bits
(cd $DF11 && run "4: DF11 v2 8-12 bits, Qwen3-0.6B" $PY bench.py --df11 $d06 --source $s06 --variants 2:8 2:9 2:10 2:11 2:12 1:12 \
     --repeat 3 --out $RD/bench_qwen3-0.6b.json)
log "CHECK DF11 0.6B bit for bit: $(field $RD/bench_qwen3-0.6b.json "d['summary']['all_bit_identical']")"
for r in 1 2; do
  (cd $DF11 && run "4: DF11 v2 8-12 bits, Qwen3-8B, round $r" $PY bench.py --df11 $d8 --source $s8 --variants 2:8 2:9 2:10 2:11 2:12 \
       --out $RD/bench_qwen3-8b_r$r.json)
  log "TIME DF11 8B r$r: $(field $RD/bench_qwen3-8b_r$r.json "{k: round(v, 3) for k, v in d['summary']['total_ms'].items()}")"
done
kill $MON 2>/dev/null; log "ALL DONE"
