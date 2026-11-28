#!/bin/bash
# fig3: GT-free self-calibration of ONE screen model with itself (the model both estimates the mounting offsets and is
# scored), so that models trained on different label conventions are compared with offsets fitted to their own convention
# (the stored *_selfcal.pt files were calibrated by the H5 ensemble, i.e. to the old convention blend).
#   selfcal_solo.sh <gpu> "<tags>" "<data names without .pt>" [schedule, default part,part]
# log logs/selfcalsolo_<tag>.log (ends "SOLO SELFCAL DONE"); iter 0 = the recordings as stored.
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; TAGS="$2"; SPLITS="$3"; SCHED="${4:-part,part}"; DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; LG="$IMUPOSER_DATA_DIR/logs"
cd "$REPO" || exit 1
for tag in $TAGS; do
  ck="$(head -1 "$OUT_DIR/base_$tag/best_model.txt")"; out="$LG/selfcalsolo_$tag.log"; : > "$out"
  for sp in $SPLITS; do
    echo "===== $tag | $sp | schedule=$SCHED" >> "$out"
    GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" uv run python "scripts/3. Evaluation/selfcal_eval.py" \
      --data "$sp.pt" --combo lw_rw_rp --members "$ck" --schedule "$SCHED" ${MOUNT_JSON:+--mount_json "$MOUNT_JSON"} --device 0 2>&1 | grep -E "^iter|^== |^  SIP|SELFCAL|Error|Traceback" >> "$out"
  done
  echo "SOLO SELFCAL DONE" >> "$out"
done
