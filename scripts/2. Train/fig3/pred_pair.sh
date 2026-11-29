#!/bin/bash
# fig3: save predictions of arbitrary single checkpoints at H eval settings.  pred_pair.sh <gpu> "<label>=<ckpt> ..." "<data names>"
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; PAIRS="$2"; SPLITS="$3"; DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; LG="$IMUPOSER_DATA_DIR/logs/backtest"; out="$LG/pred_pair.log"
cd "$REPO" || exit 1
for pr in $PAIRS; do lab="${pr%%=*}"; ck="${pr#*=}"
  for sp in $SPLITS; do
    r=$(GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
      uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "$ck" --iters 0 --device 0 --save-pkl "$LG/pred_${lab}_$sp.pkl" 2>&1 < /dev/null | grep -E "SIP|Error|Traceback" | head -n 1)
    echo "$lab | $sp | $r" >> "$out"
  done
done
echo "PRED PAIR DONE" >> "$out"
