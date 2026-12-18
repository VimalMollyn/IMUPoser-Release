#!/bin/bash
# fig3: one tt.py experiment on the CPU (16 threads at most), for work on cached predictions; own lock, so it can run beside a GPU job.
#   jobcpu.sh <log name> <tt.py arguments...>
source /mnt/mx500-2/vimal_imuposer/env.sh
A="$B/agents/testtime"; name="${1:?log name}"; shift; mkdir -p "$A/logs"
exec 8>"$A/lock_cpu"; flock -n 8 || { echo "another testtime CPU job is running"; exit 3; }
cd "$REPO" || exit 1
export PYTHONPATH="$A" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
{
  echo "=== $(date '+%F %T') CPU job $name: tt.py $*"
  CUDA_VISIBLE_DEVICES="" nice -n 5 "$REPO/.venv/bin/python" "$A/tt.py" "$@"
  echo "=== $(date '+%F %T') exit $?"
} >> "$A/logs/$name.log" 2>&1
