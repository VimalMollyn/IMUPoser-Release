#!/bin/bash
# fig3: start one detached run_newdata.sh chain on one GPU (specs run in order on that GPU).
#   launch.sh <gpu (nvidia-smi index)> <log name> "<tag>|<arm>|<seed>|ENV..." ["<next spec>" ...]
# Log: $B/imuposer_data/logs/run_<name>.log ; checkpoints: $OUT_DIR/base_<tag>/
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="${1:?gpu}"; name="${2:?log name}"; shift 2
cd "$REPO/scripts/2. Train" || exit 1
nohup setsid bash run_newdata.sh "$gpu" "$@" > "$B/imuposer_data/logs/run_$name.log" 2>&1 < /dev/null &
echo "launched $name on gpu $gpu (pid $!)"
