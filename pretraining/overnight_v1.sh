#!/bin/bash
# Unattended v1 pipeline, run detached on the front end (only polls oarstat every 2 min):
#   nohup setsid bash pretraining/overnight_v1.sh > /dev/null 2>&1 &
# 1. waits for the data-build arrays, 2. rebuilds missing shards (default queue, not on chimay31,
# whose second GPU is invisible to jobs), 3. trains on all shards, resubmitting the training job
# (which resumes from its checkpoint) if it stops before the last step. Log: logs/overnight_v1.log
# BUILD_ARRAYS, RUN and LOG can be overridden from the environment, e.g. to fill in missing shards
# and train into a new directory without waiting for any build array:
#   BUILD_ARRAYS= RUN=/nfs/data/unprotected/lisic/bschafer/tabicl_fs_runs/v1_full LOG=logs/v1_full.log \
#       nohup setsid bash pretraining/overnight_v1.sh > /dev/null 2>&1 &
set -u
REPO=/nfs/home/lisic/bschafer/3_tfm-fs/prior_for_tabfs
D=/nfs/data/unprotected/lisic/bschafer/tabicl_fs_data/v1
RUN=${RUN:-/nfs/data/unprotected/lisic/bschafer/tabicl_fs_runs/v1}
NSHARDS=50; NTAB=2000; BUILD_ARRAYS=${BUILD_ARRAYS-"37094 37150"}
PROP="gpumodel='A100' AND host<>'chimay31'"
LOG=${LOG:-$REPO/logs/overnight_v1.log}; case $LOG in /*) ;; *) LOG=$REPO/$LOG ;; esac
cd "$REPO"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
active() {  # number of unfinished jobs among the given job or array ids
    oarstat -J -u "$USER" 2>/dev/null | python3 -c "
import json, sys
ids = set(map(int, sys.argv[1:]))
d = json.load(sys.stdin)
print(sum(1 for k, v in d.items() if (v.get('array_id') in ids or int(k) in ids) and v['state'] not in ('Terminated', 'Error')))" "$@"
}
wait_for() { while [ "$(active "$@")" != "0" ]; do sleep 120; done; }
missing() { python3 -c "
import os
have = {int(f[6:11]) for f in os.listdir('$D') if f.endswith('.h5')}
print(' '.join(map(str, sorted(set(range($NSHARDS)) - have))))"; }

log "driver started (pid $$), waiting for build arrays $BUILD_ARRAYS"
wait_for $BUILD_ARRAYS
for round in 1 2 3; do
    M=$(missing)
    [ -z "$M" ] && break
    log "rebuild round $round, missing shards: $M"
    printf '%s\n' $M > "logs/rebuild_$(basename "$RUN")_round$round.txt"
    # 24 cores per task: at most two tasks per A100 on chimay32 (with 12 cores four shared one GPU
    # and a shard took > 2 h); 4 h walltime because a shard took ~2.3 h with two tasks per GPU.
    OUT=$(oarsub -S -p "$PROP" -l /gpu=1/core=24,walltime=4:00:00 \
          --array-param-file "logs/rebuild_$(basename "$RUN")_round$round.txt" \
          "./pretraining/build_tabicl_fs_data_array.oar $D $NTAB" 2>&1)
    AID=$(echo "$OUT" | sed -n 's/^OAR_ARRAY_ID=//p')
    [ -z "$AID" ] && { log "rebuild submission failed: $OUT"; break; }
    log "rebuild array $AID submitted"
    sleep 30; wait_for "$AID"
done
M=$(missing)
log "data done: $(ls "$D" | grep -c 'h5$') shards$( [ -n "$M" ] && echo ", still missing: $M")"

for attempt in 1 2 3; do
    OUT=$(oarsub -S -p "$PROP" "./pretraining/train_tabicl_fs.oar $D $RUN --steps 20000" 2>&1)
    JID=$(echo "$OUT" | sed -n 's/^OAR_JOB_ID=//p')
    [ -z "$JID" ] && { log "training submission failed: $OUT"; exit 1; }
    log "training attempt $attempt: job $JID (out dir $RUN)"
    sleep 30; wait_for "$JID"
    if grep -q "(done)" "logs/tabicl_fs_train.$JID.out" 2>/dev/null; then
        log "training finished: $(grep -h 'val_spearman' "logs/tabicl_fs_train.$JID.out" | tail -1)"
        exit 0
    fi
    log "training job $JID stopped early: $(tail -1 "logs/tabicl_fs_train.$JID.out" 2>/dev/null) | $(grep -v -i warn "logs/tabicl_fs_train.$JID.err" 2>/dev/null | tail -1)"
done
log "training did not finish after 3 attempts"
