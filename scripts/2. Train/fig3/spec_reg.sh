#!/bin/bash
# fig3: IMUPoser regressor for ONE device combination, from scratch, original recipe and the 17 original AMASS
# training sets (single-combination counterpart of reward_tune/base.ckpt).
#   spec_reg.sh <gpu> [combo, default lw_rp_h] [epochs, default 300] [seed, default 42]
# SPEC_NAME=<name> overrides the run name; loader options (AUG_MISCALIB=..., MISCALIB_ANCHOR, MISCALIB_VAL) pass through the environment.
# Log logs/rt/spec_<combo>_reg[_s<seed>].log (ends "SPEC REG DONE"); checkpoints $OUT_DIR/reward_tune/<same name>/
source /mnt/mx500-2/vimal_imuposer/env.sh
export IMUPOSER_SHARD_DIR="$B/imuposer_data/shards_processed_orig_25fps"
gpu="${1:?gpu}"; combo="${2:-lw_rp_h}"; epochs="${3:-300}"; seed="${4:-42}"; name="spec_${combo}_reg"; [ "$seed" != "42" ] && name="${name}_s$seed"; name="${SPEC_NAME:-$name}"
cd "$REPO/scripts/2. Train" || exit 1
TRAIN_COMBO="$combo" ORIGINAL_ONLY=1 EPOCHS="$epochs" SEED="$seed" CHECKPOINT_DIR="$OUT_DIR/reward_tune/$name" IMUPOSER_FPS_SUBDIR=processed_orig_25fps \
  CUDA_VISIBLE_DEVICES="$gpu" GPUS=0 NUM_WORKERS="${NUM_WORKERS:-6}" \
  uv run python "1. Train Global Model.py" --combo_id global --experiment rt_spec > "$B/imuposer_data/logs/rt/$name.log" 2>&1
echo "SPEC REG DONE" >> "$B/imuposer_data/logs/rt/$name.log"
