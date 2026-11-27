#!/bin/bash
# fig3: apply a trained MountNet to a real split (no ground truth in the method; the GT-fitted offsets are only printed for
# comparison), write the corrected files, and score them with the H5 ensemble (+ its L60 member), then try the ensemble's own
# self-calibration on top.   mountnet_eval.sh <mountnet dir name> <gpu> <split> "<pool:rounds> ..."     log: logs/mnteval_<name>_<split>.log
source /mnt/mx500-2/vimal_imuposer/env.sh
name="${1:?name}"; gpu="${2:?gpu}"; sp="${3:-imuposer_sel}"; VARS="${4:-part:3 rec:3 part:1}"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; LOGS="$B/imuposer_data/logs"; out="$LOGS/mnteval_${name}_$sp.log"; : > "$out"
cd "$REPO" || exit 1
files=""
for v in $VARS; do
  pool="${v%%:*}"; rounds="${v##*:}"; on="${sp}_mn_${pool}${rounds}"
  echo "===== mountnet apply | $sp | pool=$pool rounds=$rounds" >> "$out"
  CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" uv run python "scripts/2. Train/mountnet.py" apply --ckpt "$OUT_DIR/$name/mountnet.pt" --data "$sp.pt" --pool "$pool" \
    --rounds "$rounds" --out_name "$on" --mount_json "$LOGS/mount_diag_$sp.json" 2>&1 | grep -E "^round|wrote|Error|Traceback" >> "$out"
  files="$files $on"
done
bash "$B/tools/eval_h5.sh" "$gpu" "$out" "$files" solo
first="${files# }"; first="${first%% *}"
bash "$B/tools/selfcal_h5.sh" "$gpu" "$out" "$first" "sched part,part"
echo "MNTEVAL DONE $name $sp" >> "$out"
