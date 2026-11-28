#!/bin/bash
# local: IMUPoser regressor for ONE device combination, from scratch, with the original recipe and the 17 original
# AMASS training sets (the single-combination counterpart of baseline_original_only).
#   spec_reg.sh [combo, default lw_rp_h] [epochs, default 300] [seed, default 42]
# An epoch here is one pass over the windows with that one combination (161 steps of 256); 300 epochs give about the
# number of updates the all-combination model had at its best epoch.  Log logs/rt/spec_<combo>_reg.log
source /home/vimal/imuposer_data/tools_local/env_local.sh
export IMUPOSER_SHARD_DIR=/home/vimal/imuposer_data/shards_processed_orig_25fps
combo="${1:-lw_rp_h}"; epochs="${2:-300}"; seed="${3:-42}"; name="spec_${combo}_reg"; [ "$seed" != "42" ] && name="${name}_s$seed"
cd "$REPO/scripts/2. Train" || exit 1
TRAIN_COMBO="$combo" ORIGINAL_ONLY=1 EPOCHS="$epochs" SEED="$seed" WANDB_MODE=offline CHECKPOINT_DIR="$OUT_DIR/reward_tune/$name" \
  IMUPOSER_DATA_DIR=/home/vimal/imuposer_data CUDA_VISIBLE_DEVICES=0 GPUS=0 NUM_WORKERS="${NUM_WORKERS:-6}" \
  uv run python "1. Train Global Model.py" --combo_id global --experiment rt_spec > "/home/vimal/imuposer_data/logs/rt/$name.log" 2>&1
echo "SPEC REG DONE" >> "/home/vimal/imuposer_data/logs/rt/$name.log"
