#!/bin/bash
# fig3: fold one extra member X into the H5 ensemble at H's eval settings.
#   fold_h5.sh <gpu> <out log> <label> <X ckpt> "<splits>" ["<weightings>"]
# weightings (order = L60s1, L120, XL, Lflow, XLflow, X): A_H5 B_plus1 C_plus_half D_split_L60 E_replace_L60 F_plus_quarter
# Choose the weighting on imuposer_sel first; only then run the chosen one on imuposer_test8 / imuposer_all.
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; out="$2"; lab="$3"; X="$4"; SPLITS="${5:-imuposer_sel}"; WSET="${6:-A_H5 B_plus1 C_plus_half D_split_L60 E_replace_L60 F_plus_quarter}"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; C="$OUT_DIR/h5"
H5="$C/base_swa_l60snap_early_ctrl/avg.ckpt,$C/base_swa_l120snap_early_ctrl/avg.ckpt,$C/base_swa_xl60_snap20_xl60c3_ctrl/avg.ckpt,$C/base_gen_flow_l60c_tlow_ctrl/epoch=epoch=42-val_loss=validation_step_loss=0.03377.ckpt,$C/base_gen_flow_xl60c_tlow_ctrl/epoch=epoch=39-val_loss=validation_step_loss=0.03477.ckpt"
declare -A W=( [A_H5]="1,1,1,1,1,0" [B_plus1]="1,1,1,1,1,1" [C_plus_half]="1,1,1,1,1,0.5" [D_split_L60]="0.5,1,1,1,1,0.5" [E_replace_L60]="0,1,1,1,1,1" [F_plus_quarter]="1,1,1,1,1,0.25" )
cd "$REPO" || exit 1
for sp in $SPLITS; do
  for k in $WSET; do
    echo "===== $lab | $k | $sp" >> "$out"
    GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
      uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "$H5,$X" --weights "${W[$k]}" --iters 0 --device 0 2>&1 \
      | grep -E "SIP|Error|Traceback" | head -n 1 >> "$out"
  done
done
echo "FOLD DONE $lab" >> "$out"
