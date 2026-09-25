#!/usr/bin/env bash
# Qwen3-14B on one GPU pod: DF11 vs idx8 (lossless) decode speed, idx8 + 4-bit
# mantissa (lossy) decode speed, sizes of all four variants, and perplexity of the
# mantissa-rounded model against INT8 and FP8.
#
# On the pod, from /workspace/idx8-decode:  bash pod/run14b.sh
# Needs ../mantissa_compression uploaded next to it for the perplexity step.
set -uo pipefail
W=/workspace
REV=40c069824f4251a91eefaf281ebe4c544efd3e18       # Qwen/Qwen3-14B
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
LOG=$W/run.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }
if [ -n "${RUNPOD_POD_ID:-}" ]; then
    ( sleep 14400; echo "watchdog: stopping pod" >> "$LOG"; runpodctl stop pod "$RUNPOD_POD_ID" ) &
fi
log "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
log "disk: $(df -h $W | awk 'NR==2{print $4}') free, ram: $(free -g | awk '/Mem:/{print $2}') GB"

# Environment: the image's CUDA torch, plus cupy; dfloat11 only for decode.ptx.
[ -x $W/venv/bin/python ] || python3 -m venv --system-site-packages $W/venv
$W/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub 'transformers==5.17.0' 2>&1 | tail -1
$W/venv/bin/pip install -q 'dfloat11==0.5.0' --no-deps 2>&1 | tail -1
PY=$W/venv/bin/python
$PY -c "import cupy, torch; cupy.zeros(1); assert torch.cuda.is_available(); print('cupy', cupy.__version__, 'torch', torch.__version__)" \
    | tee -a "$LOG" || die "cupy/torch not working"

[ -x "$HOME/.cargo/bin/cargo" ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null
[ -d $W/df11pack ] || git clone -q https://github.com/ArnauFerma/df11pack $W/df11pack
(cd $W/df11pack && "$HOME/.cargo/bin/cargo" build -q --release -p df11pack) || die "df11pack build"
BIN=$W/df11pack/target/release/df11pack

[ -f $W/src/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-14B', revision='$REV', local_dir='$W/src')" 2>&1 | tail -1
[ -f $W/src/config.json ] || die "model download"
log "source: $(du -sh $W/src | cut -f1)"

log "compress: lossless DF11 and idx8"
mkdir -p $W/out
[ -d $W/out/df11 ] || $BIN compress $W/src --arch qwen3-8b -o $W/out/df11 2>&1 | tee -a "$LOG"
[ -d $W/out/idx8 ] || $BIN compress $W/src --arch qwen3-8b -o $W/out/idx8 --index idx8 2>&1 | grep -v -i warn | tee -a "$LOG"

log "m4: round, compress (DF11 and idx8), repack"
[ -f $W/src_m4/config.json ] || $PY m4.py round $W/src $W/src_m4 --keep 4 2>&1 | tail -1 | tee -a "$LOG"
[ -d $W/out/m4df11 ] || $BIN compress $W/src_m4 --arch qwen3-8b -o $W/out/m4df11 2>&1 | tail -3 | tee -a "$LOG"
[ -d $W/out/m4idx8 ] || $BIN compress $W/src_m4 --arch qwen3-8b -o $W/out/m4idx8 --index idx8 2>&1 | grep -v -i warn | tee -a "$LOG"
[ -d $W/out/m4raw ] || $PY m4.py repack $W/out/m4idx8 $W/out/m4raw 2>&1 | tee -a "$LOG"
for d in df11 idx8 m4df11 m4idx8 m4raw; do [ -d $W/out/$d ] || die "missing $d"; done

log "sizes"
$PY sizes.py --df11 $W/out/df11 --idx8 $W/out/idx8 --m4-df11 $W/out/m4df11 \
    --m4-idx8 $W/out/m4idx8 --m4-raw $W/out/m4raw --out results/qwen3-14b_sizes.json | tee -a "$LOG"

log "benchmark (kernel v2 + m4)"
$PY bench.py --df11 $W/out/df11 --idx8 $W/out/idx8 --source $W/src --version 2 \
    --m4-idx8 $W/out/m4idx8 --m4-raw $W/out/m4raw --m4-source $W/src_m4 \
    --out results/qwen3-14b_${GPU}_v2_m4.json 2>&1 | tee -a "$LOG"

if [ -d $W/mantissa_compression ]; then
    log "perplexity, Qwen3-14B"
    (cd $W/mantissa_compression && $PY side_quests/eight_bits_twelve_bits_of_precision/ppl.py \
        --windows 64 --ctx 512 --model $W/src --tokenizer $W/src --dtype fp32 \
        --out $W/idx8-decode/results/qwen3-14b_perplexity.json 2>&1 \
        | grep -v -E "Warning|Loading|Token indices" | tee -a "$LOG")
fi
log "ALL DONE"
touch $W/DONE
