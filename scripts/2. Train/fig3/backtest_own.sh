#!/bin/bash
# fig3: like backtest_sel.sh, but scores each checkpoint with every wearer's own constant offset removed
# (subject_bias.py on saved predictions; the prediction file is deleted afterwards).
#   backtest_own.sh <gpu> <out log> "<data names without .pt>" <list file: "<label> <ckpt>" per line> [prism index json]
# One line per (label, data): "<label> | <data> | ALL (...): SIP raw -> own constants removed ...; ..."; ends "BACKTEST OWN DONE".
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; out="$2"; SPLITS="$3"; list="$4"; pix="$5"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; TMP="$IMUPOSER_DATA_DIR/logs/backtest/tmp_own_$gpu_$$.pkl"
cd "$REPO" || exit 1
while read -r lab ck; do
  [ -z "$lab" ] && continue
  [ -f "$ck" ] || { echo "$lab | MISSING $ck" >> "$out"; continue; }
  for sp in $SPLITS; do
    grep -q "^$lab | $sp |" "$out" 2>/dev/null && continue
    GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
      uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "$ck" --iters 0 --device 0 --save-pkl "$TMP" > /dev/null 2>&1 < /dev/null
    ix=""; case "$sp" in prism*) ix="--index $pix";; esac
    r=$(uv run python "scripts/3. Evaluation/subject_bias.py" "$DD/$sp.pt" "$TMP" $ix 2>&1 < /dev/null | grep -E "^ALL|Error|Traceback" | head -n 1)
    echo "$lab | $sp | $r" >> "$out"; rm -f "$TMP"
  done
done < "$list"
echo "BACKTEST OWN DONE" >> "$out"
