#!/bin/bash
# Team "errors": run ONE inference job of ours on fig3.  GPU 5 only, capped below (free - 500 MiB); CPU (16 threads) if memory is short
# or if the first argument is "cpu".  One job of ours at a time (lock file inside our own folder).  Nothing outside $B/agents/errors is written.
#   run5.sh [cpu] <script.py> [args...]      (log: the caller redirects)
source /mnt/mx500-2/vimal_imuposer/env.sh
A="$B/agents/errors"; cd "$REPO" || exit 1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16 ERR_DIR="$A"
mode=gpu; if [ "$1" = "cpu" ]; then mode=cpu; shift; fi
exec 9> "$A/.lock"; flock 9
if [ "$mode" = gpu ]; then
  line=$(nvidia-smi -i 5 --query-gpu=memory.used,memory.total --format=csv,noheader,nounits) || line=""
  used=$(echo "$line" | cut -d, -f1 | tr -d ' '); total=$(echo "$line" | cut -d, -f2 | tr -d ' ')
  if [ -z "$used" ] || [ -z "$total" ]; then mode=cpu; else
    cap=$(( total - used - 500 )); [ "$cap" -gt 3000 ] && cap=3000          # never more than 3 GB of the card
    echo "GPU 5: used $used MiB of $total MiB -> cap $cap MiB"
    if [ "$cap" -lt 1200 ]; then echo "memory short: running on the CPU"; mode=cpu; fi
  fi
fi
if [ "$mode" = gpu ]; then
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  CUDA_VISIBLE_DEVICES=5 ERR_MEMFRAC=$(python3 -c "print($cap/$total)") nice -n 5 uv run --no-sync python "$@"
else
  CUDA_VISIBLE_DEVICES="" nice -n 5 uv run --no-sync python "$@"
fi
