#!/bin/bash
# fig3: generative pretraining of the mixture-density IMUPoser from the original-recipe regressor.
#   gen_run.sh <gpu> <name> <gen_pretrain.py args ...>     log logs/rt/<name>.log (ends "GEN PRETRAIN DONE"), checkpoints $OUT_DIR/reward_tune/<name>/{best,last}.ckpt
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; name="$2"; shift 2
export IMUPOSER_SHARD_DIR="$B/imuposer_data/shards_processed_orig_25fps"
cd "$REPO" || exit 1
NUM_WORKERS="${NUM_WORKERS:-4}" CUDA_VISIBLE_DEVICES="$gpu" uv run python "scripts/2. Train/gen_pretrain.py" --ckpt "$OUT_DIR/reward_tune/base.ckpt" \
  --data_dir "$B/imuposer_data/processed_orig_25fps" --out "$OUT_DIR/reward_tune/$name" "$@" > "$B/imuposer_data/logs/rt/$name.log" 2>&1
