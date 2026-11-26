#!/bin/bash
# fig3: the run's own default zero-shot eval (offline_fit, imuposer_all, default window settings) for given checkpoints, on one GPU.
#   fig3_eval_default.sh <gpu> <out log> <arch env string> <ckpt> [<ckpt> ...]
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; out="$2"; arch="$3"; shift 3
cd "$REPO" || exit 1
for c in "$@"; do
  echo "===== $c" >> "$out"
  env $arch CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$IMUPOSER_DATA_DIR/processed_imuposer_25fps" \
    uv run python "scripts/3. Evaluation/offline_fit.py" --data "$IMUPOSER_DATA_DIR/processed_imuposer_25fps/imuposer_all.pt" --combo lw_rw_rp \
    --members "$c" --iters 0 --device 0 2>&1 | grep -E "SIP|Error|Traceback" | head -n 1 >> "$out"
done
echo "EVAL DONE" >> "$out"
