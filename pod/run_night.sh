#!/usr/bin/env bash
# 2026-09-29: e2e.py's "+fused" became variant 4; the results this script produced used variant 2,
# now pinned as "+fused2" (their JSON keys say "+fused"). Variant 4 gave exactly variant 2's outputs on Llama-8B.
# One GPU session for items 2-7 of 2026-09-28's list (predictions: results/night/PREDICTIONS.md,
# ../df11-new-decoders/results/adapter/PREDICTIONS.md, ../mantissa_compression/side_quests/
# seed_hunt/PREDICTIONS.md). Repositories next to each other under /root: idx8-decode (here),
# df11-new-decoders, mantissa_compression, df11pack; the DFloat11 fix branch in /root/DFloat11.
#   A (background, CPU): df11pack against mingyi456's Chroma1-HD ComfyUI release, byte for byte.
#   B Llama-8B: 12-bit coverage; fused kernel 2 against variant 4 (sign/mantissa loaded first).
#   C Mistral-Nemo: coverage; FusedMatvecAny (bench_fused --kernel 4); the fused runtime end to end.
#   D Qwen3-8B: coverage.
#   E Qwen3-0.6B through dfloat11: host time per launch; per token with and without the cache.
#   F SeedLM against standard quantization: quantizer mutants; perplexity on Qwen3-0.6B, SmolLM2-1.7B.
set -uo pipefail
W=${W:-/root/w}; X=${X:-/root/x}; C=/root; FIX=/root/DFloat11
R=results/night; mkdir -p $R $W $X
G=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/^NVIDIA //; s/GeForce //; s/ /_/g')
LOG=$PWD/$R/run_$G.log
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "start; commits: idx8-decode $(cat COMMIT 2>/dev/null), df11-new-decoders $(cat $C/df11-new-decoders/COMMIT 2>/dev/null), mantissa_compression $(cat $C/mantissa_compression/COMMIT 2>/dev/null), df11pack $(cat $C/df11pack/COMMIT 2>/dev/null), DFloat11 $(cat $FIX/COMMIT 2>/dev/null); $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader); $(lscpu | sed -n 's/^Model name: *//p' | head -1)"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used \
    --format=csv -l 5 > $R/gpu_monitor_$G.csv 2>&1 &
[ -x $X/venv/bin/python ] || python3 -m venv --system-site-packages $X/venv
$X/venv/bin/pip install -q numpy cupy-cuda12x huggingface_hub pyarrow accelerate 'transformers==5.17.0' \
    'dahuffman==0.4.2' safetensors tqdm 2>&1 | tail -1
$X/venv/bin/pip install -q --no-deps 'dfloat11==0.5.0' 2>&1 | tail -1
PY=$X/venv/bin/python
$X/venv/bin/pip freeze > $R/pip_freeze_$G.txt
$PY make_prompt_text.py 2>&1 | tail -1 | tee -a "$LOG"
BIN=$X/bin/df11pack
[ -x $BIN ] || { mkdir -p $X/bin && tar -C $X/bin -xzf <(curl -sSfL https://github.com/ArnauFerma/df11pack/releases/download/v0.1.1/df11pack-v0.1.1-x86_64-unknown-linux-musl.tar.gz); }
[ -x $BIN ] || BIN=$(find $X/bin -name df11pack -type f | head -1)
log "df11pack: $($BIN --version)"
fetch() {   # repo revision dir [allow patterns...]
    local repo=$1 rev=$2 dir=$3; shift 3
    local pat=""; [ $# -gt 0 ] && pat="allow_patterns=[$(printf "'%s'," "$@")],"
    [ -f $dir/config.json ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('$repo', revision='$rev', local_dir='$dir', ${pat} max_workers=16)" 2>&1 | tail -1
    [ -f $dir/config.json ] || log "FAILED download $repo"
}
run() { log "$1"; shift; "$@" < /dev/null 2>&1 | grep --line-buffered -v -i -E "warn|Loading|generation flags|Setting|it/s\]" | tee -a "$LOG"; }
COV=$C/mantissa_compression/side_quests/twelve_bit_format
TF='*.json'; ST='model*.safetensors'; TK='tokenizer*'

# A: Chroma byte comparison, CPU, in the background (its own log in df11pack/phase0/results/comfyui/)
(cd $C/df11pack && PY=$PY BIN=$BIN RAM=16G bash phase0/check_comfyui_release.sh chroma1-hd \
    lodestones/Chroma1-HD 0e0c60ece1e82b17cb7f77342d765ba5024c40c0 Chroma1-HD.safetensors \
    mingyi456/Chroma1-HD-DF11-ComfyUI 6d4fc04654fc3b9e1be22c82b68c99f5fcb38842 Chroma1-HD-DF11.safetensors \
    chroma-comfyui $W/chroma < /dev/null > $W/chroma_console.log 2>&1; echo "[$(date -u +%H:%M:%S)] A: Chroma byte comparison finished" >> "$LOG") &
CHROMA=$!

# B: Llama-8B
s=$W/src_llama8b; i=$W/idx8_llama8b
fetch deepseek-ai/DeepSeek-R1-Distill-Llama-8B 6a6f4aa4197940add57724a7707d069478df56b1 $s "$TF" "$ST" "$TK"
run "B: Llama-8B 12-bit coverage" $PY $COV/coverage.py $s --out $COV/results/coverage_llama8b.json
[ -d $i ] || $BIN compress $s --arch llama-3.3-70b -o $i --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
run "B: Llama-8B fused kernel 2" $PY bench_fused.py --idx8 $i --source $s --kernel 2 --out $R/fused_llama8b_${G}_k2.json
run "B: Llama-8B fused variant 4 (bench_fused --kernel 5)" $PY bench_fused.py --idx8 $i --source $s --kernel 5 --out $R/fused_llama8b_${G}_k5.json
run "B: variant 4 against variant 2, bit for bit" $PY -c "
import json; a=json.load(open('$R/fused_llama8b_${G}_k2.json')); b=json.load(open('$R/fused_llama8b_${G}_k5.json'))
print('fused_ms k2', a['summary']['fused_ms'], 'k5', b['summary']['fused_ms'], 'k2/k5', a['summary']['fused_ms']/b['summary']['fused_ms'])
print('frac equal to rounded ref, min: k2', a['summary']['min_frac_equal_to_rounded_ref'], 'k5', b['summary']['min_frac_equal_to_rounded_ref'])"
rm -rf $s $i

# C: Mistral-Nemo
s=$W/src_nemo12b; i=$W/idx8_nemo12b
fetch mistralai/Mistral-Nemo-Instruct-2407 04d8a90549d23fc6bd7f642064003592df51e9b3 $s "$TF" "$ST" "$TK"
run "C: Mistral-Nemo 12-bit coverage" $PY $COV/coverage.py $s --out $COV/results/coverage_nemo12b.json
[ -d $i ] || $BIN compress $s --arch llama-3.3-70b -o $i --index idx8 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
run "C: Mistral-Nemo FusedMatvecAny (bench_fused --kernel 4)" $PY bench_fused.py --idx8 $i --source $s --kernel 4 --out $R/fused_nemo12b_${G}_any.json
run "C: Mistral-Nemo control" $PY e2e.py --source $s --idx8 $i --control $R/control_nemo12b_$G.json --control-only --configs idx8+v4
run "C: Mistral-Nemo end to end, fused" $PY e2e.py --source $s --idx8 $i --control $R/control_nemo12b_$G.json \
    --configs bf16+graph idx8+v4+fused2+graph --out $R/e2e_nemo12b_$G.json
rm -rf $s $i

# D: Qwen3-8B coverage
s=$W/src_qwen3_8b
fetch Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 $s "$TF" "$ST" "$TK"
run "D: Qwen3-8B 12-bit coverage" $PY $COV/coverage.py $s --out $COV/results/coverage_qwen3-8b.json
rm -rf $s

# E: Qwen3-0.6B through dfloat11 (DF11 by df11pack, default mode)
s=$W/src_qwen3_06; d=$W/df11_qwen3_06
fetch Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca $s
[ -d $d ] || $BIN compress $s --arch qwen3-4b -o $d 2>&1 | grep -v -i warn | tail -1 | tee -a "$LOG"
AD=$C/df11-new-decoders/results/adapter; mkdir -p $AD
(cd $C/df11-new-decoders && run "E: host time per launch" env PYTHONPATH=$FIX:$C/df11-new-decoders $PY -P time_adapter.py --df11 $d --out $AD/time_adapter_$G.json)
(cd $C/df11-new-decoders && run "E: per token, with the cache" env PYTHONPATH=$FIX:$C/df11-new-decoders $PY -P e2e_dfloat11.py --df11 $d --tokenizer $s --out $AD/e2e_cached_$G.json)
(cd $C/df11-new-decoders && run "E: per token, without the cache" env PYTHONPATH=$FIX:$C/df11-new-decoders $PY -P e2e_dfloat11.py --df11 $d --tokenizer $s --no-cache --out $AD/e2e_uncached_$G.json)
rm -rf $d

# F: SeedLM against standard quantization
SQ=$C/mantissa_compression/side_quests/seed_hunt
log "F: quantizer mutants"
(cd $SQ && $PY run_quant_mutants.py > quant_methods_mutants_$G.txt 2>&1; cat quant_methods_mutants_$G.txt | tee -a "$LOG")
(cd $SQ && run "F: Qwen3-0.6B perplexity per method" $PY seedlm_vs_quant.py --model $s --out results/seedlm_vs_quant_qwen3-0.6b_$G.json)
s2=$W/src_smollm2
fetch HuggingFaceTB/SmolLM2-1.7B effd688a12921b4cc83e3312b6feb579f70f9c71 $s2
(cd $SQ && run "F: SmolLM2-1.7B perplexity per method" $PY seedlm_vs_quant.py --model $s2 --out results/seedlm_vs_quant_smollm2-1.7b_$G.json)

log "waiting for the Chroma comparison (A)"
wait $CHROMA
log "ALL DONE"
