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
start=$(date +%s); fails=0
fetch() { mkdir -p "$local_dst" && rsync -az "$target:$rdir/results/$run/" "$local_dst/" 2>&1 | tail -2; }
while :; do
    if out=$(ssh -o ConnectTimeout=15 -o BatchMode=yes "$target" "test -f $rdir/DONE && echo DONE; test -f $rdir/FAILED && echo FAILED; true"); then
        fails=0
        case $out in
            *DONE*)   fetch; printf '\a\n>>> ALL DONE. RESULTS FETCHED TO %s. DESTROY THE POD NOW. <<<\n' "$local_dst"; exit 0;;
            *FAILED*) fetch; printf '\a\n>>> SESSION FAILED (see run.log). DESTROY THE POD NOW. <<<\n'; exit 1;;
        esac
    else
        fails=$((fails+1))
        [ $fails -ge 5 ] && { printf '\a\n>>> POD UNREACHABLE 5 TIMES IN A ROW: check it in the provider console and destroy it. <<<\n'; exit 3; }
    fi
    if [ $(( $(date +%s) - start )) -ge $((max*60)) ]; then
        printf '\a\n>>> TIME LIMIT (%s min) REACHED, NO DONE FLAG. DESTROY THE POD NOW. <<<\n' "$max"; exit 2
    fi
    sleep ${POLL:-60}
done
