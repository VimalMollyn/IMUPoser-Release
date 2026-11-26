#!/bin/bash
# fig3: uniform weight average of any list of checkpoints (trajectory averages, top-3 only, ...).
#   avg_ckpts.sh <out dir> <ckpt> <ckpt> ...      -> <out dir>/avg.ckpt
source /mnt/mx500-2/vimal_imuposer/env.sh
out="${1:?out dir}"; shift
STAGE="$(mktemp -d "$B/imuposer_data/logs/stage_avg.XXXXXX")"; i=0
for f in "$@"; do
  [ -f "$f" ] || { echo "MISSING $f"; rm -rf "$STAGE"; exit 1; }
  ln -s "$f" "$STAGE/epoch=$i.ckpt"; i=$((i+1))
done
( cd "$REPO/scripts/2. Train" && CUDA_VISIBLE_DEVICES="" uv run python average_checkpoints.py "$STAGE" "$out" ) 2>&1 | tail -n 1
rm -rf "$STAGE"
