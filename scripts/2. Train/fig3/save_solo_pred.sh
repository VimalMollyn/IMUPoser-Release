#!/bin/bash
# fig3: one screen model (best checkpoint of $OUT_DIR/base_<tag>) at H's eval settings with its predictions saved to
# logs/pred_<tag>_<data>.pkl, then the breakdown by activity and SIP joint (pred_breakdown.py activity).
#   save_solo_pred.sh <gpu> "<tags>" "<data names without .pt>"     log logs/solopred_<tag>.log (ends "SOLO PRED DONE")
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; TAGS="$2"; SPLITS="$3"; DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; LG="$IMUPOSER_DATA_DIR/logs"
cd "$REPO" || exit 1
for tag in $TAGS; do
  ck="$(head -1 "$OUT_DIR/base_$tag/best_model.txt")"; out="$LG/solopred_$tag.log"; : > "$out"
  for sp in $SPLITS; do
    echo "===== $tag | $sp" >> "$out"
    GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
      uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "$ck" --iters 0 --device 0 --save-pkl "$LG/pred_${tag}_$sp.pkl" 2>&1 \
      | grep -E "SIP|Error|Traceback" | head -n 1 >> "$out"
    uv run python "scripts/3. Evaluation/pred_breakdown.py" activity "$DD/$sp.pt" "$LG/pred_${tag}_$sp.pkl" >> "$out" 2>&1
  done
  echo "SOLO PRED DONE" >> "$out"
done
