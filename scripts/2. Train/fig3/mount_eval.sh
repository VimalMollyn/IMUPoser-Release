#!/bin/bash
# fig3: score a finished mount-augmentation screen three ways (log: $B/imuposer_data/logs/mounteval_<tag>.log, ends "MOUNTEVAL DONE"):
#   1. the model alone, zero-shot at H's eval settings, on real data (sel / test8 / all) and on clean vs offset-injected synthetic data
#   2. as a calibrator for H5's L60 member (selfcal_eval.py --cal_members), on sel, with the estimate compared to the GT-fitted offsets
#   3. the same on the synthetic file whose injected offsets are known
#   mount_eval.sh <tag> <gpu> [also_ref_tag]
source /mnt/mx500-2/vimal_imuposer/env.sh
tag="${1:?tag}"; gpu="${2:?gpu}"; ref="${3:-}"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; LOGS="$B/imuposer_data/logs"; out="$LOGS/mounteval_$tag.log"; : > "$out"
BEST="$(head -1 "$OUT_DIR/base_$tag/best_model.txt")"; L60="$OUT_DIR/h5/base_swa_l60snap_early_ctrl/avg.ckpt"
cd "$REPO" || exit 1
ev() { GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" "$@"; }
for ck in "$BEST" ${ref:+"$(head -1 "$OUT_DIR/base_$ref/best_model.txt")"}; do
  for sp in imuposer_sel imuposer_test8 imuposer_all prism_virtual_both prism_virtual_both_mountR; do
    echo "===== solo $(basename "$(dirname "$ck")") | $sp" >> "$out"
    ev uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "$ck" --iters 0 --device 0 2>&1 | grep -E "SIP|Error|Traceback" | head -n 1 >> "$out"
  done
done
for spec in "imuposer_sel|$LOGS/mount_diag_imuposer_sel.json|rec" "imuposer_sel|$LOGS/mount_diag_imuposer_sel.json|part" "prism_virtual_both_mountR|$LOGS/prism_virtual_both_mountR_rm.json|rec"; do
  IFS='|' read -r sp mj pool <<< "$spec"
  echo "===== selfcal: L60 scored, $tag calibrates | $sp | pool=$pool" >> "$out"
  ev uv run python "scripts/3. Evaluation/selfcal_eval.py" --data "$sp.pt" --combo lw_rw_rp --members "$L60" --cal_members "$BEST" --iters 3 --pool "$pool" --mount_json "$mj" --device 0 2>&1 | grep -E "^iter|SELFCAL|Error|Traceback" >> "$out"
done
echo "MOUNTEVAL DONE $tag" >> "$out"
