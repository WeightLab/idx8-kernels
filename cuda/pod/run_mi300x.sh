#!/usr/bin/env bash
# First AMD session: one MI300X (AMD Developer Cloud, a DigitalOcean GPU droplet).
# Predictions, committed before the run: results/mi300x/PREDICTIONS.md.
# Runs from this folder (idx8-kernels/cuda, shipped with `git archive HEAD:cuda`), with
# df11-kernels/cuda shipped the same way beside it (../../df11-kernels/cuda, or $DF11). Writes results/$RES/ (default mi300x) here and in $DF11.
#   A correctness (Qwen3-0.6B): every idx8 and DF11 kernel bit for bit against the source,
#     the fused kernels against float64, and two wave64 mutants that must be caught.
#     If any unmutated check fails, B and C are skipped.
#   B speed (Qwen3-8B; 0.6B units are too small to time): decode kernels against a BF16 copy,
#     fused kernels against torch's matvec (rocBLAS/hipBLASLt), a short sweep.
#   C end to end (Qwen3-0.6B, then Qwen3-1.7B): BF16 graph, idx8 v4 graph, idx8 fused graph.
# PART=a|ab|abc (default abc), or PART=h: only the variant 5 identity check (section H). Ends with "ALL DONE" in every case, so a watcher can stop.
# Elsewhere (e.g. PART=a on another AMD GPU): RES=<results folder>, ROCM_FAMILY=<repo.amd.com/rocm/whl
# family, default gfx94X> and ROCM_WHL=<version> pick the fallback ROCm wheels.
set -uo pipefail
W=${W:-/root/w}; X=${X:-/root/x}; DF11=${DF11:-$(cd ../../df11-kernels/cuda 2>/dev/null && pwd)}; PART=${PART:-abc}
RES=${RES:-mi300x}; R=results/$RES; RD=$DF11/results/$RES; mkdir -p $R $RD $W $X
G=$(rocminfo 2>/dev/null | awk -F: '/Marketing Name/ {gsub(/^ +| +$/, "", $2); n = $2} /Device Type: *GPU/ {print n; exit}' \
    | sed 's/^AMD //; s/Instinct //; s/ /_/g')
G=${G:-unknown_gpu}
LOG=$PWD/$R/run_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
run() { log "$1"; shift; "$@" < /dev/null 2>&1 | grep --line-buffered -v -i -E "warn|Loading|generation flags|Setting|it/s\]" | tee -a "$LOG"; }
finish() { kill $MON 2>/dev/null; log "ALL DONE"; exit 0; }

log "start; idx8-kernels $(cat COMMIT 2>/dev/null), df11-kernels $(cat $DF11/COMMIT 2>/dev/null); PART=$PART"
{ date -u; uname -a; cat /etc/os-release | head -2; lscpu | sed -n 's/^Model name: *//p' | head -1
  free -g; df -h / $W; cat /opt/rocm/.info/version 2>/dev/null; rocm-smi --showproductname --showdriverversion 2>&1
  rocminfo 2>&1 | grep -E "Marketing Name|gfx|Wavefront|Workgroup Max Size|LDS|Compute Unit" | head -40
  python3 -c "import torch; print('torch', torch.__version__, 'hip', torch.version.hip)" 2>&1; } > $R/env_$G.txt 2>&1
log "environment in $R/env_$G.txt"
(while sleep 5; do echo "$(date -u +%T) $(rocm-smi --showuse --showpower --showtemp --showclocks --showmemuse --csv 2>/dev/null | tail -n +2 | tr '\n' ' ')"; done) \
    > $R/gpu_monitor_$G.txt 2>&1 &
MON=$!

# Python: the image's torch (ROCm build) plus cupy for ROCm 7. If cupy cannot load the
# system's ROCm, AMD's ROCm 7 wheels are tried (recorded in the log).
# VENV: a venv whose torch matches the system ROCm (2026-11-25: torch 2.13+rocm7.1 next to a ROCm 10.2 image loaded two
# HIP runtimes in one process and hiprtc mixed 7.1 and 10.2 headers; a torch nightly for rocm10.2 fixed it). See SESSION.md.
V=${VENV:-$X/venv}
[ -x $V/bin/python ] || python3 -m venv --system-site-packages $V
PY=$V/bin/python
$V/bin/pip install -q numpy cupy-rocm-7-0 huggingface_hub safetensors pyarrow accelerate 'transformers==5.17.0' tqdm 2>&1 | tail -1
probe() { $PY - <<'EOF'
import cupy as cp, numpy as np
k = cp.RawKernel(r'extern "C" __global__ void f(int* x) { x[threadIdx.x] = 2 * threadIdx.x; }', "f")
x = cp.zeros(64, cp.int32)
k((1,), (64,), (x,))
assert (cp.asnumpy(x) == 2 * np.arange(64)).all()
p = cp.cuda.runtime.getDeviceProperties(0)
print("cupy", cp.__version__, "is_hip", cp.cuda.runtime.is_hip, "arch", p.get("gcnArchName"), "warpSize", p["warpSize"],
      "sharedMemPerBlock", p["sharedMemPerBlock"], "runtime", cp.cuda.runtime.runtimeGetVersion())
EOF
}
probed() { local out; out=$(probe 2>&1); echo "$out" >> "$LOG"; echo "$out" | tail -3; grep -q "^cupy" <<< "$out"; }
if ! probed; then
    log "cupy probe failed with the system ROCm; trying AMD's ROCm 7 wheels"
    F=${ROCM_FAMILY:-gfx94X}; f=$(tr X x <<< $F)
    $V/bin/pip install -q --index-url https://repo.amd.com/rocm/whl/$F-dcgpu/ \
        "rocm-sdk-core==${ROCM_WHL:-7.13.0}" "rocm-sdk-libraries-$f-dcgpu==${ROCM_WHL:-7.13.0}" 2>&1 | tail -1
    SP=$($PY -c "import site; print(site.getsitepackages()[0])")
    export LD_LIBRARY_PATH=$SP/_rocm_sdk_core/lib:$SP/_rocm_sdk_libraries_${F}_dcgpu/lib:${LD_LIBRARY_PATH:-}
    export ROCM_HOME=$SP/_rocm_sdk_core PATH=$SP/_rocm_sdk_core/bin:$PATH   # cupy runs hipcc for include dirs
    probed || { log "FAILED: cupy cannot run here"; finish; }
fi
$PY -c "import torch; print('torch', torch.__version__, 'hip', torch.version.hip, torch.cuda.get_device_name())" 2>&1 | tee -a "$LOG"
$V/bin/pip freeze > $R/pip_freeze_$G.txt

BIN=$X/bin/df11pack
[ -x $BIN ] || { mkdir -p $X/bin && tar -C $X/bin -xzf <(curl -sSfL https://github.com/WeightLab/df11pack/releases/download/v0.1.1/df11pack-v0.1.1-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $X/bin -name df11pack -type f | head -1)
log "df11pack: $($BIN --version)"
fetch() {   # repo revision dir
    [ -f $3/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$1', revision='$2', local_dir='$3', allow_patterns=['*.json', 'model*.safetensors', 'tokenizer*', 'vocab.json', 'merges.txt'], max_workers=16)" 2>&1 | tail -1
    [ -f $3/config.json ] || log "FAILED download $1"
}
pack() {    # source arch out [--index idx8]
    [ -d $3 ] || $BIN compress $1 --arch $2 -o $3 "${@:4}" 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
}
field() {   # file.json python-expression-on-d: prints the value, or MISSING
    $PY -c "import json; d = json.load(open('$1')); print($2)" 2>/dev/null || echo MISSING
}

# ---------------------------------------------------------------- H: variant 5 bit identity (PART=h only)
# Added 2026-10-19: fused_matvec5 (H5_PAIR 0 and 1, driver's carveout) against fused_matvec4, without torch, on
# Qwen3-1.7B (in_features 2,048 and 6,144: whole superblocks per row, which kernels 5 and 6 need), and DF11 fused
# variant 4 against variant 3 on Qwen3-0.6B. Correctness only.
if [[ $PART == h ]]; then
    s17=$W/src17; i17=$W/idx8_17
    fetch Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e $s17
    pack $s17 qwen3-4b $i17 --index idx8
    rm -f $R/fused5_qwen3-1.7b_${G}_*.json $RD/fused4_qwen3-0.6b_${G}.json   # a stale file from an earlier run must not pass a check
    OK=1
    for q in 0 1; do
        for g in persistent tiles; do
            F=$R/fused5_qwen3-1.7b_${G}_pair${q}_$g.json
            run "H: variant 5 pair $q grid $g against variant 4, Qwen3-1.7B, 8 units" $PY bench_fused.py --idx8 $i17 --source $s17 \
                --kernel 6 --no-torch --units 8 --repeat 3 --decode-threads 512 --h5-pair $q --h5-carveout default --h5-grid $g --out $F
            for c in all_ok all_identical_to_variant4 identity_mutant_caught mutant_caught; do
                v=$(field $F "d['summary']['$c']"); log "CHECK pair $q $g $c: $v"; [ "$v" = "True" ] || OK=0
            done
        done
    done
    # DF11 fused variant 4 (one decode pass, 2026-10-19) against variant 3, Qwen3-0.6B (df11-kernels results/fused4)
    s06=$W/src06; d06=$W/df11_06
    fetch Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca $s06
    pack $s06 qwen3-4b $d06
    F=$RD/fused4_qwen3-0.6b_${G}.json
    (cd $DF11 || exit
     run "H: DF11 fused variant 4 against variant 3, Qwen3-0.6B" $PY bench_fused.py --df11 $d06 --source $s06 --variant 4 \
         --no-torch --repeat 3 --out $F)
    for c in all_ok all_identical_to_variant3 identity_mutant_caught mutant_caught; do
        v=$(field $F "d['summary']['$c']"); log "CHECK DF11 fused v4 $c: $v"; [ "$v" = "True" ] || OK=0
    done
    log "H: all checks True: $OK"
    finish
fi

# ---------------------------------------------------------------- A: correctness
s06=$W/src06; i06=$W/idx8_06; d06=$W/df11_06
fetch Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca $s06
pack $s06 qwen3-4b $i06 --index idx8
pack $s06 qwen3-4b $d06
rm -f $R/bench_qwen3-0.6b_${G}_*.json $R/fused_qwen3-0.6b_${G}_*.json $RD/bench_qwen3-0.6b_$G.json $RD/fused_qwen3-0.6b_${G}_*.json \
      $W/mutant_idx8.json $W/mutant_df11.json   # a stale file from an earlier run must not pass a check (2026-11-25)
OK=1
check() {   # label value: a value other than True fails part A
    log "CHECK $1: $2"; [ "$2" = "True" ] || OK=0
}
for cfg in "1 256 1 3" "2 512 1 3" "3 512 1 3" "4 512 1 3" "4 512 4 3" "4 256 1 4"; do
    set -- $cfg; tag=v$1_t$2_x$3_s$4
    run "A: idx8 decode $tag, Qwen3-0.6B" $PY bench.py --idx8 $i06 --source $s06 --version $1 --threads $2 \
        --tiles $3 --syms $4 --out $R/bench_qwen3-0.6b_${G}_$tag.json
    check "idx8 $tag bit for bit" "$(field $R/bench_qwen3-0.6b_${G}_$tag.json "d['summary']['all_bit_identical']")"
done
run "A: idx8 v4 at 768 threads (needs ~69 KB of shared memory; must fail cleanly)" \
    $PY bench.py --idx8 $i06 --source $s06 --version 4 --threads 768 --units 1
run "A: idx8 fused, FusedMatvecAny (kernel 4), Qwen3-0.6B" $PY bench_fused.py --idx8 $i06 --source $s06 --kernel 4 \
    --decode-threads 512 --out $R/fused_qwen3-0.6b_${G}_k4.json
F=$R/fused_qwen3-0.6b_${G}_k4.json
check "idx8 fused k4 within tolerance" "$(field $F "d['summary']['all_ok']")"
check "idx8 fused k4 same on rerun" "$(field $F "d['summary']['all_same_on_rerun']")"
check "idx8 fused k4 sign-flip mutant caught" "$(field $F "d['summary']['mutant_caught']")"
(cd $DF11 || exit
 run "A: DF11 decoders (v2 11 bits, v1 12 bits, v2 12 and 10 bits), Qwen3-0.6B" $PY bench.py --df11 $d06 --source $s06 \
     --variants 2:11 1:12 2:12 2:10 --out $RD/bench_qwen3-0.6b_$G.json
 run "A: DF11 row split, CPU (test_fused)" env DF11_DIR=$d06 SOURCE_DIR=$s06 $PY -B -m unittest test_fused
 for v in 1 2 3; do
     run "A: DF11 fused variant $v, Qwen3-0.6B" $PY bench_fused.py --df11 $d06 --source $s06 --variant $v \
         --out $RD/fused_qwen3-0.6b_${G}_v$v.json
 done)
check "DF11 decoders bit for bit" "$(field $RD/bench_qwen3-0.6b_$G.json "d['summary']['all_bit_identical']")"
for v in 1 2 3; do
    F=$RD/fused_qwen3-0.6b_${G}_v$v.json
    check "DF11 fused v$v within tolerance" "$(field $F "d['summary']['all_ok']")"
    check "DF11 fused v$v same on rerun" "$(field $F "d['summary']['all_same_on_rerun']")"
    check "DF11 fused v$v sign-flip mutant caught" "$(field $F "d['summary']['mutant_caught']")"
done

# Wave64 mutants: "warp" taken as the whole 64-lane wave (lane = tid & 63, shuffles 64 wide),
# the mistake a direct port could make. The prefix sum then spans two superblocks (idx8) or
# two groups' counts (DF11), so outputs must differ from the source.
M=$W/mutant; rm -rf $M; mkdir -p $M/idx8 $M/df11; cp *.py $M/idx8/; cp $DF11/*.py $M/df11/
for f in $M/idx8/kernels.py $M/df11/df11_kernels.py; do
    sed -i 's/lane = tid & 31/lane = tid \& 63/g; s/__shfl_up((v), (o), 32)/__shfl_up((v), (o), 64)/; s/__shfl_down((v), (o), 32)/__shfl_down((v), (o), 64)/' $f
done
if cmp -s kernels.py $M/idx8/kernels.py || cmp -s $DF11/df11_kernels.py $M/df11/df11_kernels.py; then
    log "A: MUTANT NOT APPLIED (pattern not found)"; OK=0
else
    run "A: wave64 mutant, idx8 v4" $PY $M/idx8/bench.py --idx8 $i06 --source $s06 --version 4 --threads 512 --units 3 \
        --out $W/mutant_idx8.json
    v=$(field $W/mutant_idx8.json "d['summary']['all_bit_identical']")
    log "CHECK wave64 mutant idx8 caught (bit_identical False): $v"; [ "$v" = "False" ] || OK=0
    (cd $M/df11 && run "A: wave64 mutant, DF11 v2" $PY bench.py --df11 $d06 --source $s06 --units 3 --out $W/mutant_df11.json)
    v=$(field $W/mutant_df11.json "d['summary']['all_bit_identical']")
    log "CHECK wave64 mutant DF11 caught (bit_identical False): $v"; [ "$v" = "False" ] || OK=0
fi
log "A: all checks passed: $OK"
[ $OK = 1 ] || { log "A failed: B and C skipped"; finish; }
[[ $PART == *b* || $PART == *c* ]] || finish

# ---------------------------------------------------------------- B: speed, Qwen3-8B
if [[ $PART == *b* ]]; then
s8=$W/src8; i8=$W/idx8_8b; d8=$W/df11_8b
fetch Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 $s8
pack $s8 qwen3-8b $i8 --index idx8
pack $s8 qwen3-8b $d8
for cfg in "3 512 1 3" "4 256 1 3" "4 512 1 3" "4 512 2 3" "4 256 1 4"; do
    set -- $cfg; tag=v$1_t$2_x$3_s$4
    run "B: idx8 decode $tag, Qwen3-8B" $PY bench.py --idx8 $i8 --source $s8 --version $1 --threads $2 \
        --tiles $3 --syms $4 --out $R/bench_qwen3-8b_${G}_$tag.json
done
for k in 2 5 4; do
    run "B: idx8 fused kernel $k, Qwen3-8B" $PY bench_fused.py --idx8 $i8 --source $s8 --kernel $k \
        --decode-threads 512 --out $R/fused_qwen3-8b_${G}_k$k.json
done
(cd $DF11 || exit
 run "B: DF11 decoders, Qwen3-8B" $PY bench.py --df11 $d8 --source $s8 --variants 2:11 2:12 1:12 \
     --out $RD/bench_qwen3-8b_$G.json
 run "B: DF11 fused variant 3, Qwen3-8B" $PY bench_fused.py --df11 $d8 --source $s8 --variant 3 \
     --out $RD/fused_qwen3-8b_${G}_v3.json)
rm -rf $s8 $i8 $d8
fi

# ---------------------------------------------------------------- C: end to end
if [[ $PART == *c* ]]; then
run "C: prompt text" $PY make_prompt_text.py
run "C: Qwen3-0.6B end to end" $PY e2e.py --source $s06 --idx8 $i06 --control $R/control_qwen3-0.6b_$G.json \
    --configs bf16+graph idx8+v4+graph idx8+v4+fused+graph --out $R/e2e_qwen3-0.6b_$G.json
s17=$W/src17; i17=$W/idx8_17
fetch Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e $s17
pack $s17 qwen3-4b $i17 --index idx8
run "C: Qwen3-1.7B end to end" $PY e2e.py --source $s17 --idx8 $i17 --control $R/control_qwen3-1.7b_$G.json \
    --configs bf16+graph idx8+v4+graph idx8+v4+fused+graph --out $R/e2e_qwen3-1.7b_$G.json
fi
finish
