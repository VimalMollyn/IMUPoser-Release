#!/bin/bash
# fig3: runs of the 6-IMU scaling study, one after another on one GPU.
#   six_run.sh <gpu> "<name>|<six_imu.py train args>" ["<name>|<args>" ...]
# Per run: log logs/six/<name>.log (ends "SIX TRAIN DONE"), run dir $IMUPOSER_DATA_DIR/ckpt_six/<name>/ (log.jsonl, final.json,
# best.pt, last.pt).  A run whose final.json exists is skipped, so a chain can be restarted.
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="${1:?gpu}"; shift; J="$IMUPOSER_DATA_DIR"; mkdir -p "$J/logs/six" "$J/ckpt_six"
cd "$REPO" || exit 1
for spec in "$@"; do
  name="${spec%%|*}"; args="${spec#*|}"
  [ -f "$J/ckpt_six/$name/final.json" ] && { echo "skip $name (done)"; continue; }
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="$gpu" uv run python "scripts/2. Train/six_imu.py" train --data "$J/six60" --out "$J/ckpt_six/$name" $args > "$J/logs/six/$name.log" 2>&1
  # a run that did not finish (crash, out of memory) must not feed the next stage: its best.pt can be the untrained step-0 weights
  [ -f "$J/ckpt_six/$name/final.json" ] || { echo "SIX CHAIN STOPPED gpu $gpu: $name did not finish" >> "$J/logs/six/chain_gpu$gpu.log"; exit 1; }
done
echo "SIX CHAIN DONE gpu $gpu" >> "$J/logs/six/chain_gpu$gpu.log"
