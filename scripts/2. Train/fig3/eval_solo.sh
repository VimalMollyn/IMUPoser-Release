#!/bin/bash
# fig3: one checkpoint (default: H5's L60 member) at H's eval settings on any data files in the processed dir.
#   eval_solo.sh <gpu> <out log> "<data names without .pt>" [ckpt]      (log ends with "SOLO EVAL DONE")
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; out="$2"; SPLITS="$3"; ck="${4:-$OUT_DIR/h5/base_swa_l60snap_early_ctrl/avg.ckpt}"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"
cd "$REPO" || exit 1
for sp in $SPLITS; do
  echo "===== $(basename "$(dirname "$ck")") | $sp" >> "$out"
  GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
    uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "$ck" --iters 0 --device 0 2>&1 \
    | grep -E "SIP|Error|Traceback" | head -n 1 >> "$out"
done
echo "SOLO EVAL DONE" >> "$out"
