#!/usr/bin/env bash
# One GPU pod session: compress Qwen3-8B with df11pack both ways, benchmark the
# official DF11 kernel against the idx8 kernel, and (if the mantissa study is
# uploaded next to this repo) run its perplexity side quest.
#
# On the pod, from /workspace/idx8-decode:  bash pod/run.sh
set -uo pipefail
W=/workspace
MODEL_REV=b968826d9c46dd6066d109eabc6255188de91218      # Qwen/Qwen3-8B, as in df11pack's run
LOG=$W/run.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
if [ -n "${RUNPOD_POD_ID:-}" ]; then
    ( sleep 21600; echo "watchdog: stopping pod" >> "$LOG"; runpodctl stop pod "$RUNPOD_POD_ID" ) &
fi
log "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"

# System site packages: the image already has CUDA torch (for the side quest).
python3 -m venv --system-site-packages $W/venv
$W/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub 2>&1 | tail -1
# Only for its decode.ptx: without deps, so it pulls in no second torch.
$W/venv/bin/pip install -q 'dfloat11==0.5.0' --no-deps 2>&1 | tail -1
$W/venv/bin/python -c "import cupy; cupy.zeros(1); print('cupy', cupy.__version__, 'ok')" | tee -a "$LOG" \
    || { log "FATAL: cupy does not work"; exit 1; }

[ -x "$HOME/.cargo/bin/cargo" ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal > /dev/null
[ -d $W/df11pack ] || git clone -q https://github.com/ArnauFerma/df11pack $W/df11pack
(cd $W/df11pack && "$HOME/.cargo/bin/cargo" build -q --release -p df11pack)
BIN=$W/df11pack/target/release/df11pack

[ -f $W/src/config.json ] || $W/venv/bin/hf download Qwen/Qwen3-8B --revision $MODEL_REV --local-dir $W/src 2>&1 | tail -2
[ -f $W/src/config.json ] || { log "FATAL: model download failed"; exit 1; }
log "compress"
rm -rf $W/out
$BIN compress $W/src --arch qwen3-8b -o $W/out/df11 2>&1 | tee -a "$LOG"
$BIN compress $W/src --arch qwen3-8b -o $W/out/idx8 --index idx8 --idx8-block 64 2>&1 | grep -v -i warning | tee -a "$LOG"
[ -d $W/out/df11 ] && [ -d $W/out/idx8 ] || { log "FATAL: compression failed"; exit 1; }

log "benchmark"
$W/venv/bin/python bench.py --df11 $W/out/df11 --idx8 $W/out/idx8 --source $W/src \
    --out results/qwen3-8b_$(nvidia-smi --query-gpu=name --format=csv,noheader | tr ' ' '_').json 2>&1 | tee -a "$LOG"

if [ -d $W/mantissa_compression ]; then
    log "perplexity side quest"
    $W/venv/bin/pip install -q 'transformers==5.17.0' 2>&1 | tail -1
    [ -f $W/qwen3-0.6b/config.json ] || $W/venv/bin/hf download Qwen/Qwen3-0.6B --local-dir $W/qwen3-0.6b > /dev/null
    (cd $W/mantissa_compression && $W/venv/bin/python \
        side_quests/eight_bits_twelve_bits_of_precision/ppl.py --windows 64 --ctx 512 \
        --model $W/qwen3-0.6b --tokenizer $W/qwen3-0.6b 2>&1 | grep -v -E "Warning|Loading" | tee -a "$LOG")
fi
log "ALL DONE"
touch $W/DONE
