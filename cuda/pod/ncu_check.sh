#!/usr/bin/env bash
# P1 of results/ncu_l40s/PREDICTIONS.md: can this pod read the GPU performance counters?
# Usage: ncu_check.sh LOGFILE COMMAND...   (COMMAND is run under `ncu` by the caller; here it is the
# whole ncu command line.) Exit 0 only if the command succeeded AND its output holds no counter-permission
# error. Anything else exits 1, so the session script stops before it downloads a model.
log=$1; shift
"$@" > "$log" 2>&1
rc=$?
if grep -q 'ERR_NVGPUCTRPERM' "$log"; then
    echo "P1 FAILED: ERR_NVGPUCTRPERM (counters closed on this node)" | tee -a "$log"; exit 1
fi
if [ $rc -ne 0 ]; then
    echo "P1 FAILED: command exited $rc, see $log" | tee -a "$log"; exit 1
fi
if ! grep -q '==PROF==' "$log"; then
    echo "P1 FAILED: no ==PROF== lines, ncu did not profile anything (see $log)" | tee -a "$log"; exit 1
fi
echo "P1 OK: counters readable"
