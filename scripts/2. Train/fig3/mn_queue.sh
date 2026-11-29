#!/bin/bash
# fig3: score MountNet estimators on the SELECTION participants as their training finishes, ONE AT A TIME (mountnet_eval.sh
# writes the corrected files under the same names for every estimator; a lock file keeps several queues apart), then the
# pooled window estimates of several of them.
#   mn_queue.sh "<name>:<gpu> ..." ["<pool name>=<name>,<name>,...:<gpu>"]
# Per estimator: logs/mnteval_<name>_imuposer_sel.log (ends "MNTEVAL DONE"); pooled: logs/mnteval_<pool name>_imuposer_sel.log.
# "MN QUEUE DONE" is appended to logs/mn_queue.log.  Nothing here reads the report participants.
source /mnt/mx500-2/vimal_imuposer/env.sh
L="$B/imuposer_data/logs"; DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; sp=imuposer_sel
for kv in $1; do
  name="${kv%%:*}"; gpu="${kv##*:}"
  until grep -qa "MOUNTNET TRAIN DONE" "$L/$name.log" 2>/dev/null; do sleep 120; done
  flock "$L/mn_eval.lock" bash "$B/tools/mountnet_eval.sh" "$name" "$gpu" "$sp" "part:1 rec:1"; echo "$(date +%m-%d_%H:%M) scored $name" >> "$L/mn_queue.log"
done
if [ -n "$2" ]; then
  pn="${2%%=*}"; rest="${2#*=}"; gpu="${rest##*:}"; ck=""; for n in $(echo "${rest%:*}" | tr ',' ' '); do ck="$ck,$OUT_DIR/$n/mountnet.pt"; done
  out="$L/mnteval_${pn}_$sp.log"; : > "$out"; cd "$REPO" || exit 1; files=""
  for v in part:1 rec:1; do
    pool="${v%%:*}"; rounds="${v##*:}"; on="${sp}_mnpool_${pool}${rounds}"
    echo "===== mountnet apply (pooled ${rest%:*}) | $sp | pool=$pool rounds=$rounds" >> "$out"
    CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" uv run python "scripts/2. Train/mountnet.py" apply --ckpt "${ck#,}" --data "$sp.pt" --pool "$pool" \
      --rounds "$rounds" --out_name "$on" --mount_json "$L/mount_diag_$sp.json" 2>&1 | grep -E "^round|wrote|Error|Traceback" >> "$out"
    files="$files $on"
  done
  bash "$B/tools/eval_h5.sh" "$gpu" "$out" "$files" solo; echo "MNTEVAL DONE $pn $sp" >> "$out"; echo "$(date +%m-%d_%H:%M) scored $pn" >> "$L/mn_queue.log"
fi
echo "MN QUEUE DONE" >> "$L/mn_queue.log"
