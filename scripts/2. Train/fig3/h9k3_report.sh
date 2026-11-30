#!/bin/bash
# fig3: the single report-split run of "H9 on MountNet v7 inputs with hierarchical pooling kappa = 3" (fixed on the selection
# participants, protocol in NEWDATA_RESULTS.md).  Applies the estimator to imuposer_test8 and imuposer_all, then runs the
# nine-model ensemble at the H eval settings with predictions saved.
#   h9k3_report.sh <gpu> <list file holding the "H9 <members>" line>      log logs/backtest/h9k3_report.log (ends "H9K3 REPORT DONE")
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="${1:?gpu}"; list="${2:?list}"; L=$IMUPOSER_DATA_DIR/logs; DD=$IMUPOSER_DATA_DIR/processed_imuposer_25fps; out=$L/backtest/h9k3_report.log; : > "$out"
M="$(grep '^H9 ' "$list" | head -n 1 | cut -d' ' -f2-)"; [ -n "$M" ] || { echo "no H9 line" >> "$out"; exit 1; }
cd "$REPO" || exit 1
for sp in imuposer_test8 imuposer_all; do
  on="${sp}_mnx_mountnet_v7_k3"
  CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" uv run python "scripts/2. Train/mountnet.py" apply --ckpt "$OUT_DIR/mountnet_v7/mountnet.pt" --data "$sp.pt" --pool part \
    --rounds 1 --kappa 3 --out_name "$on" --mount_json "$L/mount_diag_$sp.json" 2>&1 < /dev/null | grep -E "kappa|wrote|Error|Traceback" >> "$out"
  echo "===== H9 | $on" >> "$out"
  GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
    uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$on.pt" --combo lw_rw_rp --members "$M" --iters 0 --device 0 --save-pkl "$L/backtest/pred_h9_$on.pkl" 2>&1 < /dev/null \
    | grep -E "SIP|Error|Traceback" | head -n 1 >> "$out"
done
echo "H9K3 REPORT DONE" >> "$out"
