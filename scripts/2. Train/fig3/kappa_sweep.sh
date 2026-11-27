#!/bin/bash
# fig3: hierarchical pooling sweep of a MountNet (each recording's own estimate + kappa x the participant's), one round.
#   kappa_sweep.sh <mountnet dir name> <gpu> <split> "<kappa setting> ..."     setting = one value or lw,rw,rp values
# Writes <split>_<name short>_k<tag>.pt, saves the ensemble's predictions for each (logs/pred_h5_<file>.pkl).
# Log logs/kappa_<name>_<split>.log ends with "PRED SAVE DONE" (from save_h5_pred.sh).
source /mnt/mx500-2/vimal_imuposer/env.sh
name="${1:?name}"; gpu="${2:?gpu}"; sp="${3:-imuposer_sel}"; KS="${4:-0 0.3 1 3 10}"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; LOGS="$B/imuposer_data/logs"; out="$LOGS/kappa_${name}_$sp.log"; : > "$out"
short="${name#mountnet_}"; cd "$REPO" || exit 1
files=""
for k in $KS; do
  on="${sp}_mn${short}_k${k//,/-}"
  echo "===== mountnet apply | $sp | kappa=$k" >> "$out"
  CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" uv run python "scripts/2. Train/mountnet.py" apply --ckpt "$OUT_DIR/$name/mountnet.pt" --data "$sp.pt" --pool part \
    --rounds 1 --kappa "$k" --out_name "$on" --mount_json "$LOGS/mount_diag_$sp.json" 2>&1 | grep -E "^round|kappa|wrote|Error|Traceback" >> "$out"
  files="$files $on"
done
bash "$B/tools/save_h5_pred.sh" "$gpu" "$out" "${files# }"
