#!/bin/bash
# fig3: the H5 headline ensemble (and optionally its L60 member alone) at H's eval settings on any data files in the
# processed dir.   eval_h5.sh <gpu> <out log> "<data names without .pt>" [solo]      (log ends with "H5 EVAL DONE")
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; out="$2"; SPLITS="$3"; solo="${4:-}"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; C="$OUT_DIR/h5"
H5="$C/base_swa_l60snap_early_ctrl/avg.ckpt,$C/base_swa_l120snap_early_ctrl/avg.ckpt,$C/base_swa_xl60_snap20_xl60c3_ctrl/avg.ckpt,$C/base_gen_flow_l60c_tlow_ctrl/epoch=epoch=42-val_loss=validation_step_loss=0.03377.ckpt,$C/base_gen_flow_xl60c_tlow_ctrl/epoch=epoch=39-val_loss=validation_step_loss=0.03477.ckpt"
cd "$REPO" || exit 1
for sp in $SPLITS; do
  for m in "H5|$H5" ${solo:+"L60|$C/base_swa_l60snap_early_ctrl/avg.ckpt"}; do
    echo "===== ${m%%|*} | $sp" >> "$out"
    GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
      uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "${m#*|}" --iters 0 --device 0 2>&1 \
      | grep -E "SIP|Error|Traceback" | head -n 1 >> "$out"
  done
done
echo "H5 EVAL DONE" >> "$out"
