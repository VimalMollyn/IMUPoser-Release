#!/bin/bash
# fig3: solo zero-shot of given checkpoints at the ensemble's eval settings (125-frame windows, stride 31) on
# imuposer_sel / imuposer_test8 / imuposer_all / dip_test.
#   eval_ckpts.sh <gpu> <out log> <ckpt> [<ckpt> ...]        (log ends with "EVAL DONE")
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; out="$2"; shift 2
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"
cd "$REPO" || exit 1
for c in "$@"; do
  for sp in imuposer_sel imuposer_test8 imuposer_all dip_test; do
    echo "===== $(basename "$(dirname "$c")")/$(basename "$c") | $sp" >> "$out"
    GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
      uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "$c" --iters 0 --device 0 2>&1 \
      | grep -E "SIP|Error|Traceback" | head -n 1 >> "$out"
  done
done
echo "EVAL DONE" >> "$out"
