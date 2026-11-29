#!/bin/bash
# fig3: score many single checkpoints at H's eval settings on several data files (back-test of selection sets:
# does a labelled set that is not the report split order the models the way the report split does?).
#   backtest_sel.sh <gpu> <out log> "<data names without .pt>" <list file: one "<label> <ckpt path>" per line>
# One line per (label, data): "<label> | <data> | SIP ..."; lines already in the log are skipped; ends with "BACKTEST DONE".
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; out="$2"; SPLITS="$3"; list="$4"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"
cd "$REPO" || exit 1
while read -r lab ck; do
  [ -z "$lab" ] && continue
  [ -f "$ck" ] || { echo "$lab | MISSING $ck" >> "$out"; continue; }
  for sp in $SPLITS; do
    grep -q "^$lab | $sp |" "$out" 2>/dev/null && continue
    r=$(GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
      uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "$ck" --iters 0 --device 0 2>&1 < /dev/null \
      | grep -E "SIP|Error|Traceback" | head -n 1)
    echo "$lab | $sp | $r" >> "$out"
  done
done < "$list"
echo "BACKTEST DONE" >> "$out"
