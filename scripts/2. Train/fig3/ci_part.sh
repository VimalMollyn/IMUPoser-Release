#!/bin/bash
# fig3: PER-PARTICIPANT label-free adaptation of one campaign checkpoint: for every participant file <data>_P*.pt (made by
# scripts/3. Evaluation/split_participants.py) tune a copy with the IMU-consistency loss on that participant's own
# unlabelled recordings and score every saved checkpoint on the same recordings (tools/ci_run.sh).
#   ci_part.sh <gpu> <tag> <campaign ckpt> <data name without .pt> <reward_tune.py args, e.g. --lr 1e-6 --steps 1600 --save_at 400,800,1200,1600 --bs 64>
# Runs are named <tag>_<participant>; "CI PART DONE <tag>" is appended to logs/rt/ci_chain.log
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; tag="$2"; ck="$3"; data="$4"; shift 4; DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"
for f in "$DD/${data}"_P*.pt; do
  p="$(basename "$f" .pt)"; p="${p##*_}"
  bash "$B/tools/ci_run.sh" "$gpu" "${tag}_$p" "$ck" "${data}_$p" "${data}_$p" "$@" --eval_every 100000
done
echo "CI PART DONE $tag" >> "$B/imuposer_data/logs/rt/ci_chain.log"
