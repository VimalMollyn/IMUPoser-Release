#!/bin/bash
# fig3: wait until <pattern> appears in <log>, then start a launch.sh chain (so a GPU is reused the moment its run ends).
#   launch_after.sh <log file to watch> <grep -E pattern> <gpu> <log name> "<tag>|<arm>|<seed>|ENV..." ["<next spec>" ...]
# Waiter log: $B/imuposer_data/logs/after_<name>.log
source /mnt/mx500-2/vimal_imuposer/env.sh
log="${1:?log to watch}"; pat="${2:?pattern}"; shift 2
gpu="${1:?gpu}"; name="${2:?log name}"
nohup setsid bash -c 'log="$1"; pat="$2"; shift 2; until grep -qE "$pat" "$log" 2>/dev/null; do sleep 60; done; exec bash /mnt/mx500-2/vimal_imuposer/tools/launch.sh "$@"' _ "$log" "$pat" "$@" > "$B/imuposer_data/logs/after_$name.log" 2>&1 < /dev/null &
echo "armed: after /$pat/ in $(basename "$log") -> launch $name on gpu $gpu (pid $!)"
