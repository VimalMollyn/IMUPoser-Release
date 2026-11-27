#!/bin/bash
# local: H5 at H's eval settings with the predictions saved (pred + GT rotation matrices, recordings concatenated in file
# order) to logs/pred_h5_<data>.pkl.   save_h5_pred.sh <gpu> <out log> "<data names without .pt>"   (ends "PRED SAVE DONE")
source /home/vimal/imuposer_data/tools_local/env_local.sh
gpu="$1"; out="$2"; SPLITS="$3"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; C="$OUT_DIR/h5"; LG="$IMUPOSER_DATA_DIR/logs"
H5="$C/base_swa_l60snap_early_ctrl/avg.ckpt,$C/base_swa_l120snap_early_ctrl/avg.ckpt,$C/base_swa_xl60_snap20_xl60c3_ctrl/avg.ckpt,$C/base_gen_flow_l60c_tlow_ctrl/epoch=epoch=42-val_loss=validation_step_loss=0.03377.ckpt,$C/base_gen_flow_xl60c_tlow_ctrl/epoch=epoch=39-val_loss=validation_step_loss=0.03477.ckpt"
cd "$REPO" || exit 1
for sp in $SPLITS; do
  echo "===== H5 | $sp" >> "$out"
  GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
    uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "$H5" --iters 0 --device 0 --save-pkl "$LG/pred_h5_$sp.pkl" 2>&1 \
    | grep -E "SIP|Error|Traceback" | head -n 1 >> "$out"
done
echo "PRED SAVE DONE" >> "$out"
