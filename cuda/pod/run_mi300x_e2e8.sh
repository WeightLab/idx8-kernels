#!/bin/bash
cd /root/idx8-kernels/cuda; R=results/mi300x; G=MI300X_VF; PY=/root/x/venv2/bin/python
{
echo "[$(date -u +%T)] C extra (relaunch; first launch died with its ssh session after the download): pack Qwen3-8B"
[ -d /root/w/idx8_8b ] || /root/x/bin/df11pack-v0.1.1-x86_64-unknown-linux-musl/df11pack compress /root/w/src8 --arch qwen3-8b -o /root/w/idx8_8b --index idx8 2>&1 | grep -v -i warn | tail -1
echo "[$(date -u +%T)] C extra: Qwen3-8B end to end"
$PY e2e.py --source /root/w/src8 --idx8 /root/w/idx8_8b --control $R/control_qwen3-8b_$G.json --configs bf16+graph idx8+v4+graph idx8+v4+fused+graph --out $R/e2e_qwen3-8b_$G.json 2>&1 | grep -v -i -E "warn|Loading"
rc=${PIPESTATUS[0]}; echo "[$(date -u +%T)] e2e rc=$rc"; echo E2E8 END
} 2>&1 | tee -a $R/run_$G.log > /root/e2e8.out
