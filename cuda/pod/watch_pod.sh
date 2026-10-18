#!/usr/bin/env bash
# Local end-watcher for a rented pod (the "pod idle lesson", 2026-09-30). Run it the moment the pod
# starts the session. It polls the pod for the DONE (or FAILED) flag, fetches the results (NORMS 8.3),
# and prints a loud DESTROY THE POD line. It also stops at a time limit so a stuck session cannot
# bill silently.
# Usage: watch_pod.sh SSH_TARGET [MAX_MINUTES=120] [REMOTE_DIR=/workspace] [LOCAL_RESULTS=results/$RUN]; set RUN=ncu_<gpu> as for run_ncu.sh (default ncu_l40s)
# SSH_TARGET is whatever `ssh` accepts (an alias or user@host -p ...: quote it as one word via an alias).
run=${RUN:-ncu_l40s}
target=$1; max=${2:-120}; rdir=${3:-/workspace}; local_dst=${4:-results/$run}
[ -n "$target" ] || { echo "usage: $0 SSH_TARGET [MAX_MINUTES] [REMOTE_DIR] [LOCAL_RESULTS]"; exit 64; }
start=$(date +%s); fails=0; still=0
# A run that only waits for DONE cannot see a stalled download (2026-10-18: ~60 min and ~4 USD lost). Each poll
# also reads the age of the newest file under $rdir, the 1-minute load and the GPU utilisation; no file for
# STALL_AGE seconds with load < 0.5 and GPU < 5% on STALL_POLLS polls in a row is reported (the watcher goes on).
STALL_AGE=${STALL_AGE:-300}; STALL_POLLS=${STALL_POLLS:-3}
probe='test -f '$rdir'/DONE && echo DONE; test -f '$rdir'/FAILED && echo FAILED;
echo LOAD $(cut -d" " -f1 /proc/loadavg); echo GPU $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1);
echo AGE $(( $(date +%s) - $(find '$rdir' -maxdepth 4 -type f -printf "%T@\n" 2>/dev/null | sort -n | tail -1 | cut -d. -f1) )); true'
fetch() { mkdir -p "$local_dst" && rsync -az "$target:$rdir/results/$run/" "$local_dst/" 2>&1 | tail -2; }
while :; do
    if out=$(ssh -o ConnectTimeout=15 -o BatchMode=yes "$target" "$probe"); then
        fails=0
        case $out in
            *DONE*)   fetch; printf '\a\n>>> ALL DONE. RESULTS FETCHED TO %s. DESTROY THE POD NOW. <<<\n' "$local_dst"; exit 0;;
            *FAILED*) fetch; printf '\a\n>>> SESSION FAILED (see run.log). DESTROY THE POD NOW. <<<\n'; exit 1;;
        esac
        load=$(echo "$out" | sed -n 's/^LOAD //p'); gpu=$(echo "$out" | sed -n 's/^GPU //p'); age=$(echo "$out" | sed -n 's/^AGE //p')
        echo "$(date -u +%H:%M:%S) alive? newest file ${age:-?} s ago, load ${load:-?}, GPU ${gpu:-?}%"
        if [ "${age:-0}" -ge "$STALL_AGE" ] && awk -v l="${load:-9}" 'BEGIN{exit !(l<0.5)}' && [ "${gpu:-100}" -lt 5 ] 2>/dev/null; then
            still=$((still+1))
            [ $still -ge $STALL_POLLS ] && printf '\a\n>>> POSSIBLE STALL: no file written for %s s, load %s, GPU %s%%. LOOK AT THE POD. <<<\n' "$age" "$load" "$gpu"
        else still=0; fi
    else
        fails=$((fails+1))
        [ $fails -ge 5 ] && { printf '\a\n>>> POD UNREACHABLE 5 TIMES IN A ROW: check it in the provider console and destroy it. <<<\n'; exit 3; }
    fi
    if [ $(( $(date +%s) - start )) -ge $((max*60)) ]; then
        printf '\a\n>>> TIME LIMIT (%s min) REACHED, NO DONE FLAG. DESTROY THE POD NOW. <<<\n' "$max"; exit 2
    fi
    sleep ${POLL:-60}
done
