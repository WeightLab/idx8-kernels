#!/usr/bin/env bash
# Follow-up to pod/run_families.sh (2026-09-28), same pod, for three things the first run
# got wrong or could not finish (results/families/SESSION.md):
#   a) idx8 decode was benchmarked with bench.py's default kernel (v1), not the v4 kernel the
#      runtime uses: rerun with --version 4 --threads 768 --syms 3, all three models.
#   b) Mistral-Nemo's source repository also holds consolidated.safetensors (Mistral's own
#      names); it was compressed along and the idx8 runtime refused the unknown tensors.
#      Download only the transformers files, recompress, rerun the end to end.
#   c) Mistral-Nemo through dfloat11 + our decoder hit "illegal memory access": rerun under
#      compute-sanitizer (no performance counters needed), with CUDA_LAUNCH_BLOCKING=1.
set -uo pipefail
W=${W:-/workspace}; X=${X:-$W}; DN=${DN:-/root/df11-new-decoders}; FIX=${FIX:-/root/DFloat11}
R=results/families; mkdir -p $R $DN/$R
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/GeForce //; s/ /_/g')
LOG=$PWD/$R/run_fix_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
PY=$X/venv/bin/python
BIN=$(find $X/bin -name df11pack -type f | head -1)
log "start, idx8-decode $(cat COMMIT 2>/dev/null), df11-new-decoders $(cat $DN/COMMIT 2>/dev/null)"
fetch() {   # repo revision dir [allow patterns...]
    local repo=$1 rev=$2 dir=$3; shift 3
    local pat=""; [ $# -gt 0 ] && pat="allow_patterns=[$(printf "'%s'," "$@")],"
    [ -f $dir/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$repo', revision='$rev', local_dir='$dir', ${pat} max_workers=16)" 2>&1 | tail -1
}
run() { log "$1"; shift; "$@" < /dev/null 2>&1 | grep --line-buffered -v -i -E "warn|Loading|generation flags|Setting|it/s\]" | tee -a "$LOG"; }
HF='*.json' ; ST='model*.safetensors'; TK='tokenizer*'

MODELS="llama8b|deepseek-ai/DeepSeek-R1-Distill-Llama-8B@6a6f4aa4197940add57724a7707d069478df56b1|DFloat11/DeepSeek-R1-Distill-Llama-8B-DF11@18d799c502da7aa075c29ba0a9705b2d643c249d|llama-3.3-70b|n
nemo12b|mistralai/Mistral-Nemo-Instruct-2407@04d8a90549d23fc6bd7f642064003592df51e9b3|DFloat11/Mistral-Nemo-Instruct-2407-DF11@53f2587180a70468d11966d1fd79f23d53620c4b|llama-3.3-70b|y
phi4|microsoft/Phi-4-reasoning-plus@69baf8528e1bcf05f475034d9e5dd32875ed125f|DFloat11/Phi-4-reasoning-plus-DF11@3124e501bed4242733d256623c8b644f02a8e0e4|phi-4|n"
IFS=$'\n'
for line in $MODELS; do
    IFS='|' read -r n src df arch e2e <<< "$line"
    unset IFS
    s=$W/src_$n; d=$W/df11_$n; i=$W/idx8_$n
    fetch ${src%@*} ${src#*@} $s "$HF" "$ST" "$TK"
    fetch ${df%@*} ${df#*@} $d
    [ -d $i ] || $BIN compress $s --arch $arch -o $i --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
    run "$n: idx8 v4 decode (768 threads, 3 symbols) vs DF11, bit for bit" \
        $PY bench.py --df11 $d --idx8 $i --source $s --version 4 --threads 768 --syms 3 --out $R/bench_${n}_${G}_v4.json
    if [ $e2e = y ]; then
        run "$n: control" $PY e2e.py --source $s --idx8 $i --control $R/control_${n}_$G.json --control-only --configs idx8+v4
        run "$n: end to end (transformers files only)" $PY e2e.py --source $s --idx8 $i --control $R/control_${n}_$G.json \
            --configs bf16+graph idx8+v4+pipelined+graph --out $R/e2e_${n}_$G.json
        SAN=$(command -v compute-sanitizer || ls /usr/local/cuda/bin/compute-sanitizer 2>/dev/null)
        log "$n: compute-sanitizer: ${SAN:-not found}"
        (cd $DN && run "$n: dfloat11 (fix) + our decoder under compute-sanitizer" env CUDA_LAUNCH_BLOCKING=1 \
            PYTHONPATH=$FIX:$DN ${SAN:+$SAN --tool memcheck --print-limit 20} $PY -P e2e_dfloat11.py --df11 $d --tokenizer $s \
            --new 8 --repeat 1 --out $R/e2e_dfloat11_${n}_${G}_sanitizer.json)
    fi
    rm -rf $s $d $i
done
log "ALL DONE"
