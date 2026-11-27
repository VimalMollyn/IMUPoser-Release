#!/bin/bash
# fig3: evaluate reward-tuning checkpoints on DIP-IMU test and the IMUPoser recordings, by number of devices.
#   rt_eval.sh <gpu> <tag> "<name=ckpt path relative to $OUT_DIR/reward_tune> ..." ["<files>"]
# Log logs/rt/eval_<tag>.log (ends with "EVAL DONE"), numbers per combination in logs/rt/eval_<tag>.json
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; tag="$2"; CK=""; for kv in $3; do CK="$CK ${kv%%=*}=$OUT_DIR/reward_tune/${kv#*=}"; done
D="$B/imuposer_data"; FILES="${4:-$D/processed_orig_25fps/dip_test.pt $D/processed_imuposer_25fps/imuposer_test8.pt $D/processed_imuposer_25fps/imuposer_sel.pt}"
cd "$REPO" || exit 1
CUDA_VISIBLE_DEVICES="$gpu" uv run python "scripts/3. Evaluation/eval_reward_tune.py" --ckpts "${CK# }" --files "$FILES" --out "$D/logs/rt/eval_$tag.json" > "$D/logs/rt/eval_$tag.log" 2>&1
