#!/bin/bash
# fig3: calibration-policy runs one after another on one GPU.
#   cp_seq.sh <gpu> "<run name>|<calib_policy.py args>" ...      CP_INIT / CP_POSE pass through to calib_policy.sh
# WAIT_PIDS="<pid> ..." waits for those processes to exit first (a waiter on a log line is lost if the log is replaced).
# One line per finished run and "CP SEQ DONE <gpu>" at the end go to logs/rt/cp_seq.log
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; shift; L="$B/imuposer_data/logs/rt"
for p in $WAIT_PIDS; do while kill -0 "$p" 2>/dev/null; do sleep 60; done; done
for spec in "$@"; do
  name="${spec%%|*}"; args="${spec#*|}"
  # shellcheck disable=SC2086
  bash "$B/tools/calib_policy.sh" "$gpu" "$name" $args
  echo "$(date +%H:%M) gpu $gpu: $name finished ($(grep -ac 'CALIB POLICY DONE' "$L/$name.log") done line)" >> "$L/cp_seq.log"
done
echo "CP SEQ DONE $gpu" >> "$L/cp_seq.log"
