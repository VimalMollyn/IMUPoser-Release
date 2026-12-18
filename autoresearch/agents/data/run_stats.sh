#!/bin/bash
# Team DATA: model-free data statistics on CPU (16 threads, niced). Logs under $B/agents/data/logs/
source /mnt/mx500-2/vimal_imuposer/env.sh
A=$B/agents/data; mkdir -p $A/logs; cd "$REPO" || exit 1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH=$A
for s in "$@"; do
  name=${s%% *}
  nice -n 10 uv run python $A/$s > $A/logs/${name%.py}.log 2>&1
done
echo ALL STATS DONE >> $A/logs/run_stats.done
