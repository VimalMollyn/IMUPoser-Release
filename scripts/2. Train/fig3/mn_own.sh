#!/bin/bash
# fig3: compare offset estimators on the selection participants with each participant's own constant removed.
# For every estimator: mountnet.py apply (pool part, 1 round) into its OWN file (imuposer_sel_mnx_<name>, so nothing a
# running mountnet_eval.sh writes is touched), H5 predictions, subject_bias.py.
#   mn_own.sh <gpu> "<estimator dir names>" ["<pool>" default part] ["<extra apply args>" "<tag>"]     log logs/backtest/mn_own.log (ends "MN OWN DONE")
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="${1:?gpu}"; NAMES="${2:?names}"; pool="${3:-part}"; XA="${4:-}"; TAG="${5:-}"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; LG="$IMUPOSER_DATA_DIR/logs"; out="$LG/backtest/mn_own.log"; C="$OUT_DIR/h5"
H5="$C/base_swa_l60snap_early_ctrl/avg.ckpt,$C/base_swa_l120snap_early_ctrl/avg.ckpt,$C/base_swa_xl60_snap20_xl60c3_ctrl/avg.ckpt,$C/base_gen_flow_l60c_tlow_ctrl/epoch=epoch=42-val_loss=validation_step_loss=0.03377.ckpt,$C/base_gen_flow_xl60c_tlow_ctrl/epoch=epoch=39-val_loss=validation_step_loss=0.03477.ckpt"
cd "$REPO" || exit 1
for name in $NAMES; do
  on="imuposer_sel_mnx_${name}_${pool}1$TAG"; pk="$LG/backtest/tmp_mnown_$name$TAG.pkl"
  CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" uv run python "scripts/2. Train/mountnet.py" apply --ckpt "$OUT_DIR/$name/mountnet.pt" --data imuposer_sel.pt --pool "$pool" \
    --rounds 1 $XA --out_name "$on" --mount_json "$LG/mount_diag_imuposer_sel.json" > /dev/null 2>&1 < /dev/null
  GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
    uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$on.pt" --combo lw_rw_rp --members "$H5" --iters 0 --device 0 --save-pkl "$pk" > /dev/null 2>&1 < /dev/null
  r=$(uv run python "scripts/3. Evaluation/subject_bias.py" "$DD/$on.pt" "$pk" 2>&1 < /dev/null | grep -E "^ALL|^  P[0-9]|Error|Traceback" | sed -E 's/\|.*\| SIP/| SIP/' | tr '\n' ';')
  echo "$name | $pool$TAG | $r" >> "$out"; rm -f "$pk"
done
echo "MN OWN DONE" >> "$out"
