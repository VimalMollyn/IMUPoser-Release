#!/bin/bash
# fig3: score ensembles (H eval settings, equal votes) on the selection participants, as scored and with each
# participant's own constant removed; predictions are kept (logs/backtest/pred_ens_<label>.pkl) for paired comparisons
# with shift_kind.py.   ens_own.sh <gpu> <list file: "<label> <ckpt>,<ckpt>,..." per line> [data name, default imuposer_sel_mnv2]
# log logs/backtest/ens_own.log, one line per ensemble (done labels are skipped), ends "ENS OWN DONE".
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="${1:?gpu}"; list="${2:?list}"; sp="${3:-imuposer_sel_mnv2}"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; LG="$IMUPOSER_DATA_DIR/logs/backtest"; out="$LG/ens_own.log"
cd "$REPO" || exit 1
while read -r lab mem; do
  [ -z "$lab" ] && continue
  grep -q "^$lab | $sp |" "$out" 2>/dev/null && continue
  pk="$LG/pred_ens_${lab}.pkl"
  GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
    uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "$mem" --iters 0 --device 0 --save-pkl "$pk" > "$LG/ens_last.txt" 2>&1 < /dev/null
  r=$(uv run python "scripts/3. Evaluation/subject_bias.py" "$DD/$sp.pt" "$pk" 2>&1 < /dev/null | grep -E "^ALL|Error|Traceback" | head -n 1)
  echo "$lab | $sp | $r | $(grep -E "SIP" "$LG/ens_last.txt" | head -n 1 | sed -E 's/ +/ /g')" >> "$out"
done < "$list"
echo "ENS OWN DONE" >> "$out"
