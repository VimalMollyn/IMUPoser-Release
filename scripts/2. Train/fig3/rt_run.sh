#!/bin/bash
# fig3: one reward-tuning run from the original-recipe IMUPoser generalist.   rt_run.sh <gpu> <name> <reward_tune.py args ...>
# Log logs/rt/<name>.log (ends with "REWARD TUNE DONE"); checkpoints in $OUT_DIR/reward_tune/<name>/step_<n>.ckpt
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; name="$2"; shift 2
# own shard directory: the loader packs every .pt it reads, and the campaign shard root must not gain datasets
export IMUPOSER_SHARD_DIR="$B/imuposer_data/shards_processed_orig_25fps"
cd "$REPO" || exit 1
NUM_WORKERS="${NUM_WORKERS:-4}" CUDA_VISIBLE_DEVICES="$gpu" uv run python "scripts/2. Train/reward_tune.py" --ckpt "$OUT_DIR/reward_tune/base.ckpt" \
  --data_dir "$B/imuposer_data/processed_orig_25fps" --out "$OUT_DIR/reward_tune/$name" --save_at 2000,5000 "$@" > "$B/imuposer_data/logs/rt/$name.log" 2>&1
