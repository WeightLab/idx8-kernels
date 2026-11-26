#!/usr/bin/env bash
# Second MI300X session (2026-11-26): is the idx8 decode on the MI300X limited by shared memory (64 KiB of LDS per
# CU, so one thread block of the v4 kernel per CU)? Predictions, committed before the run:
# results/mi300x2/PREDICTIONS.md. Run inside tmux from this folder (idx8-kernels/cuda, shipped with git archive);
# writes results/mi300x2/. Ends with "ALL DONE" in every case.
#   0 setup: torch for the image's ROCm (nightly rocm10.2, as in session 1) + cupy; amd-smi monitor during everything
#   1 kernel attributes and resident blocks per CU (kattr.py)
#   2 correctness, Qwen3-0.6B: the six new v4 kernels (g, d, gd; 3 and 4 symbols) bit for bit at several thread counts
#   3 speed, Qwen3-8B: decode sweep (v4 and the new kernels), fused kernels 2, 3, variant 4 and variant 5 (minb 2-4)
#   4 rocprofv3: kernel trace (registers, LDS per work-group) and counters, baseline and fastest decode
#   5 end to end, Qwen3-8B: BF16 graph, v4 graph (baseline again), the fastest decode, fused variants 4 and 3
set -uo pipefail
W=${W:-/root/w}; X=${X:-/root/x}; R=results/mi300x2; mkdir -p $R $W $X
LOG=$PWD/$R/run.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
run() { local l=$1; shift; log "$l"; "$@" < /dev/null >> "$LOG" 2>&1; local rc=$?; log "exit $rc: $l"; return $rc; }
field() { $PY -c "import json; d = json.load(open('$1')); print($2)" 2>/dev/null || echo MISSING; }
finish() { kill $MON 2>/dev/null; log "ALL DONE"; exit 0; }

log "start; idx8-kernels $(cat COMMIT 2>/dev/null)"
{ date -u; uname -a; head -2 /etc/os-release; lscpu | sed -n 's/^Model name: *//p' | head -1; free -g; df -h /
  ls -d /opt/rocm/core-*; amd-smi version 2>&1; amd-smi static -g 0 2>&1 | head -80; } > $R/env.txt 2>&1
# GPU monitor: amd-smi metric every 2 s (session 1's rocm-smi --csv printed nothing on ROCm 10.2).
(while true; do echo "=== $(date -u +%T)"; amd-smi metric -g 0 -u -p -c -t 2>&1 | grep -v -E "^\s*$"; sleep 2; done) \
    > $R/gpu_monitor.txt 2>&1 &
MON=$!

# ---------------------------------------------------------------- 0: Python
V=$X/venv; PY=$V/bin/python
if [ ! -x $PY ]; then
    python3 -c "import ensurepip" 2>/dev/null || apt-get install -y -qq python3-venv >> $LOG 2>&1   # not in the ROCm 10.2 image
    python3 -m venv --system-site-packages $V
    $V/bin/pip install -q -U pip
    $V/bin/pip install -q --pre "torch==${TORCH_VER:-2.16.0.dev20261125+rocm10.2}" \
        --index-url https://download.pytorch.org/whl/nightly/rocm10.2 --extra-index-url https://pypi.org/simple 2>&1 | tail -2 >> $LOG \
      || $V/bin/pip install -q --pre torch --index-url https://download.pytorch.org/whl/nightly/rocm10.2 \
        --extra-index-url https://pypi.org/simple 2>&1 | tail -2 >> $LOG
    $V/bin/pip install -q numpy cupy-rocm-7-0 huggingface_hub safetensors pyarrow accelerate 'transformers==5.17.0' tqdm 2>&1 | tail -1 >> $LOG
fi
$V/bin/pip freeze > $R/pip_freeze.txt
$PY -c "import torch, cupy as cp; print('torch', torch.__version__, 'hip', torch.version.hip, torch.cuda.get_device_name(), 'cupy', cp.__version__, 'runtime', cp.cuda.runtime.runtimeGetVersion())" >> $LOG 2>&1 \
    || { log "FAILED: torch/cupy"; finish; }
tail -1 $LOG

BIN=$(find $X/bin -name df11pack -type f 2>/dev/null | head -1)
if [ -z "$BIN" ]; then
    mkdir -p $X/bin && tar -C $X/bin -xzf <(curl -sSfL https://github.com/WeightLab/df11pack/releases/download/v0.1.1/df11pack-v0.1.1-x86_64-unknown-linux-musl.tar.gz)
    BIN=$(find $X/bin -name df11pack -type f | head -1)
fi
fetch() {   # repo revision dir
    [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*', 'vocab.json', 'merges.txt'], max_workers=16)" >> $LOG 2>&1
    [ -f $3/config.json ] || log "FAILED download $1"
}
pack() { [ -d $3 ] || $BIN compress $1 --arch $2 -o $3 "${@:4}" 2>&1 | grep -v -i warn | tail -1 >> $LOG; }
s06=$W/src06; i06=$W/idx8_06; s8=$W/src8; i8=$W/idx8_8b
fetch Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca $s06
fetch Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 $s8
pack $s06 qwen3-4b $i06 --index idx8
pack $s8 qwen3-8b $i8 --index idx8
log "models ready"

# ---------------------------------------------------------------- 1: attributes and occupancy
run "1: kernel attributes, Qwen3-8B layer 0" $PY kattr.py --idx8 $i8 --unit model.layers.0 --out $R/kattr_qwen3-8b.json

# ---------------------------------------------------------------- 2: correctness of the new kernels
rm -f $R/bench_qwen3-0.6b_*.json
OK=1
for cfg in "g 3 256" "g 3 512" "d 3 128" "d 3 512" "d 3 1024" "gd 3 256" "gd 3 1024" "g 4 256" "d 4 256" "gd 4 512"; do
    set -- $cfg; tag=v4s$2_$1_t$3; F=$R/bench_qwen3-0.6b_$tag.json
    run "2: $tag bit for bit, Qwen3-0.6B" $PY bench.py --idx8 $i06 --source $s06 --version 4 --syms $2 --v4x $1 \
        --threads $3 --repeat 3 --out $F
    v=$(field $F "d['summary']['all_bit_identical']"); log "CHECK $tag bit for bit: $v"; [ "$v" = "True" ] || OK=0
done
log "2: all new kernels bit for bit: $OK"
[ $OK = 1 ] || { log "2 failed: speed parts skipped"; finish; }

# ---------------------------------------------------------------- 3: speed, Qwen3-8B
rm -f $R/bench_qwen3-8b_*.json $R/fused_qwen3-8b_*.json
for cfg in ". 3 256 1" ". 3 512 1" ". 3 640 1" "g 3 256 1" "g 3 384 1" "g 3 512 1" "g 3 768 1" \
           "d 3 128 1" "d 3 256 1" "d 3 512 1" "d 3 1024 1" "gd 3 128 1" "gd 3 256 1" "gd 3 512 1" "gd 3 1024 1" \
           "d 3 256 2" "gd 3 256 2" "gd 4 256 1"; do
    set -- $cfg; x=${1/./}; tag=v4s$2_${x:-base}_t$3_x$4; F=$R/bench_qwen3-8b_$tag.json
    run "3: decode $tag, Qwen3-8B" $PY bench.py --idx8 $i8 --source $s8 --version 4 --syms $2 --v4x "$x" \
        --threads $3 --tiles $4 --out $F
    log "TIME $tag: idx8 $(field $F "round(d['summary']['total_ms']['idx8'], 3)") ms, copy $(field $F "round(d['summary']['total_ms']['bf16_copy'], 3)") ms, bit $(field $F "d['summary']['all_bit_identical']")"
done
# The fastest bit-identical decode (3 symbols; the runtime's decode path), for parts 4 and 5.
BEST=$($PY - <<EOF
import glob, json
best = None
for f in glob.glob("$R/bench_qwen3-8b_v4s3_*.json"):
    s = json.load(open(f))["summary"]
    if s["all_bit_identical"] and (best is None or s["total_ms"]["idx8"] < best[0]):
        best = (s["total_ms"]["idx8"], s.get("idx8_v4x") or ".", s["idx8_threads"], s["idx8_tiles"])
print(*best[1:]) if best else print(". 512 1")
EOF
)
[ -n "$BEST" ] || BEST=". 512 1"
log "BEST decode (v4x threads tiles; . = plain v4): $BEST"
for k in 2 3 5; do
    F=$R/fused_qwen3-8b_k$k.json
    run "3: fused kernel $k, Qwen3-8B" $PY bench_fused.py --idx8 $i8 --source $s8 --kernel $k --decode-threads 512 --out $F
    log "TIME fused k$k: $(field $F "round(d['summary']['fused_ms'], 3)") ms, torch matvec $(field $F "round(d['summary']['cublas_matvec_ms'], 3)") ms, ok $(field $F "d['summary']['all_ok']")"
done
for m in 2 3 4; do
    F=$R/fused_qwen3-8b_k6_minb$m.json
    run "3: fused variant 5, minb $m, Qwen3-8B" $PY bench_fused.py --idx8 $i8 --source $s8 --kernel 6 --decode-threads 512 \
        --h5-minb $m --h5-carveout default --out $F
    log "TIME fused v5 minb $m: $(field $F "round(d['summary']['fused_ms'], 3)") ms, ok $(field $F "d['summary']['all_ok']"), same as v4 $(field $F "d['summary'].get('all_identical_to_variant4')")"
done

# ---------------------------------------------------------------- 4: rocprofv3
P=$R/rocprof; mkdir -p $P
rocprofv3 --version > $P/version.txt 2>&1
rocprofv3 --list-avail > $P/list_avail.txt 2>&1
set -- $BEST
for cfg in ". 512 1" "$1 $2 $3"; do
    set -- $cfg; x=${1/./}; tag=${x:-base}_t$2_x$3
    run "4: kernel trace $tag" rocprofv3 --kernel-trace --stats --output-format csv -d $P/trace_$tag -o trace -- \
        $PY bench.py --idx8 $i8 --source $s8 --version 4 --syms 3 --v4x "$x" --threads $2 --tiles $3 --units 4 --repeat 3
    for pmc in "SQ_WAVES SQ_BUSY_CYCLES GRBM_GUI_ACTIVE" "SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_LDS" \
               "SQ_WAVE_CYCLES SQ_WAIT_INST_ANY SQ_ACTIVE_INST_VALU" "MeanOccupancyPerCU" "VALUUtilization" "LDSBankConflict"; do
        n=$(tr ' ' '_' <<< "$pmc")
        run "4: counters $tag $pmc" rocprofv3 --pmc $pmc --output-format csv -d $P/pmc_${tag}_$n -o pmc -- \
            $PY bench.py --idx8 $i8 --source $s8 --version 4 --syms 3 --v4x "$x" --threads $2 --tiles $3 --units 4 --repeat 3
    done
done

# ---------------------------------------------------------------- 5: end to end, Qwen3-8B
set -- $BEST
xo=""; [ "$1" != "." ] && xo="+x_$1"
cfgs="bf16+graph idx8+v4+graph idx8+v4+fused+graph idx8+v4+fused3+graph"
[ "$3" = 1 ] && [ "$1 $2" != ". 512" ] && cfgs="$cfgs idx8+v4${xo}+t$2+graph"
log "5: configs $cfgs"
run "5: Qwen3-8B end to end" $PY e2e.py --source $s8 --idx8 $i8 --control $R/control_qwen3-8b.json \
    --configs $cfgs --out $R/e2e_qwen3-8b.json
grep -E "^(bf16|idx8)" $LOG | tail -6 | cut -c1-200 | while read -r l; do log "E2E $l"; done
finish
