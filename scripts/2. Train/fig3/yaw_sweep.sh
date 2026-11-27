#!/bin/bash
# fig3: heading sweep of the H5 ensemble.  yaw_sweep.sh <gpu> <data name without .pt> "<deg ...>" ["<subsets for the mean>"]
# Writes <name>_yaw<deg>.pt (yaw_tta.py), saves the ensemble's predictions for each, then prints SIP per heading and of
# the mean over headings.  Log logs/yawsweep_<name>.log ends with "YAW SWEEP DONE".
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; name="$2"; DEGS="$3"; SUB="${4:-}"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; C="$OUT_DIR/h5"; LG="$IMUPOSER_DATA_DIR/logs"; out="$LG/yawsweep_$name.log"
H5="$C/base_swa_l60snap_early_ctrl/avg.ckpt,$C/base_swa_l120snap_early_ctrl/avg.ckpt,$C/base_swa_xl60_snap20_xl60c3_ctrl/avg.ckpt,$C/base_gen_flow_l60c_tlow_ctrl/epoch=epoch=42-val_loss=validation_step_loss=0.03377.ckpt,$C/base_gen_flow_xl60c_tlow_ctrl/epoch=epoch=39-val_loss=validation_step_loss=0.03477.ckpt"
cd "$REPO" || exit 1
: > "$out"
uv run python "scripts/3. Evaluation/yaw_tta.py" write "$DD" "$name" "$DEGS" >> "$out" 2>&1
pk=""
for deg in $DEGS; do
  t="yaw$(python3 -c "import sys; d=float(sys.argv[1]); print(('m' if d < 0 else '') + ('%g' % abs(d)))" "$deg")"; sp="${name}_$t"
  echo "===== H5 | $sp" >> "$out"
  GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
    uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "$H5" --iters 0 --device 0 --save-pkl "$LG/pred_h5_$sp.pkl" 2>&1 \
    | grep -E "SIP|Error|Traceback" | head -n 1 >> "$out"
  pk="$pk $deg=$LG/pred_h5_$sp.pkl"
done
uv run python "scripts/3. Evaluation/yaw_tta.py" avg "$DD/$name.pt" "${pk# }" ${SUB:+"$SUB"} >> "$out" 2>&1
echo "YAW SWEEP DONE" >> "$out"
