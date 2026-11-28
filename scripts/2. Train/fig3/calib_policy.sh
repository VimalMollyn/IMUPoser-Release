#!/bin/bash
# fig3: train a calibration policy in front of the frozen lw_rp_h specialist (scripts/2. Train/calib_policy.py).
#   calib_policy.sh <gpu> <name> <calib_policy.py args ...>
# CP_INIT=<checkpoint relative to $OUT_DIR/reward_tune> starts from a trained policy; CP_POSE=<same> swaps the frozen pose model.
# Log logs/rt/<name>.log (ends "CALIB POLICY DONE"); checkpoints $OUT_DIR/reward_tune/<name>/step_<n>.ckpt
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; name="$2"; shift 2
export IMUPOSER_SHARD_DIR="$B/imuposer_data/shards_processed_orig_25fps"     # own shard directory, as rt_run.sh
cd "$REPO" || exit 1
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NUM_WORKERS="${NUM_WORKERS:-4}" CUDA_VISIBLE_DEVICES="$gpu" uv run python "scripts/2. Train/calib_policy.py" --pose_ckpt "$OUT_DIR/reward_tune/${CP_POSE:-spec_lw_rp_h_reg/best.ckpt}" \
  --data_dir "$B/imuposer_data/processed_orig_25fps" --out "$OUT_DIR/reward_tune/$name" ${CP_INIT:+--init "$OUT_DIR/reward_tune/$CP_INIT"} "$@" > "$B/imuposer_data/logs/rt/$name.log" 2>&1
