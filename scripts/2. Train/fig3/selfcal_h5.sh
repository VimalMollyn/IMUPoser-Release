#!/bin/bash
# fig3: GT-free self-calibration with the H5 ensemble scoring AND calibrating.   selfcal_h5.sh <gpu> <out log> <data name> "<pool gain iters> ..." [mount json]
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; out="$2"; sp="$3"; SPECS="$4"; mj="${5:-}"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; C="$OUT_DIR/h5"
H5="$C/base_swa_l60snap_early_ctrl/avg.ckpt,$C/base_swa_l120snap_early_ctrl/avg.ckpt,$C/base_swa_xl60_snap20_xl60c3_ctrl/avg.ckpt,$C/base_gen_flow_l60c_tlow_ctrl/epoch=epoch=42-val_loss=validation_step_loss=0.03377.ckpt,$C/base_gen_flow_xl60c_tlow_ctrl/epoch=epoch=39-val_loss=validation_step_loss=0.03477.ckpt"
cd "$REPO" || exit 1
while read -r pool gain iters; do
  [ -n "$pool" ] || continue
  if [ "$pool" = sched ]; then args=(--schedule "$gain" ${iters:+--slots "$iters"}); lab="schedule=$gain slots=${iters:-all}"
  else args=(--iters "$iters" --pool "$pool" --gain "$gain"); lab="pool=$pool gain=$gain iters=$iters"; fi
  echo "===== H5 selfcal | $sp | $lab" >> "$out"
  GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" uv run python "scripts/3. Evaluation/selfcal_eval.py" \
    --data "$sp.pt" --combo lw_rw_rp --members "$H5" "${args[@]}" ${mj:+--mount_json "$mj"} ${SAVE_PT:+--save_pt "$SAVE_PT"} --device 0 2>&1 | grep -E "^iter|^== |^  SIP|wrote|SELFCAL|Error|Traceback" >> "$out"
done <<< "$SPECS"
echo "H5 SELFCAL DONE" >> "$out"
