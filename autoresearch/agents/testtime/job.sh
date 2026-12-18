#!/bin/bash
# fig3: run one tt.py experiment on GPU 4 (the only card this work may use), one job at a time, capped below what is free.
#   job.sh <log name> <tt.py arguments...>        (CPU=1 job.sh ... forces the CPU with 16 threads)
# Reads the card's memory first; cap = min(free - 600 MiB, 2600 MiB); under 1400 MiB it runs on the CPU instead.
source /mnt/mx500-2/vimal_imuposer/env.sh
A="$B/agents/testtime"; name="${1:?log name}"; shift; mkdir -p "$A/logs"
exec 9>"$A/lock"; flock -n 9 || { echo "another testtime job is running"; exit 3; }
read used total < <(nvidia-smi -i 4 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr -d ',')
cap=$(( total - used - 600 )); [ "$cap" -gt 2600 ] && cap=2600
cd "$REPO" || exit 1
export PYTHONPATH="$A" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
{
  echo "=== $(date '+%F %T') job $name: tt.py $* | GPU 4 used $used / $total MiB, cap $cap MiB"
  if [ -n "$CPU" ] || [ "$cap" -lt 1400 ]; then
    CUDA_VISIBLE_DEVICES="" "$REPO/.venv/bin/python" "$A/tt.py" "$@"
  else
    CUDA_VISIBLE_DEVICES=4 "$REPO/.venv/bin/python" "$A/tt.py" "$@" --mem_mib "$cap"
  fi
  echo "=== $(date '+%F %T') exit $?"
} >> "$A/logs/$name.log" 2>&1
