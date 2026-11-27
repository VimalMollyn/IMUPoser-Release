#!/bin/bash
# fig3: start a reward-tuning run when another one has finished.   rt_chain.sh <wait for run name> <gpu> <name> <args ...>
source /mnt/mx500-2/vimal_imuposer/env.sh
w="$1"; shift
until grep -qa 'REWARD TUNE DONE\|Traceback' "$B/imuposer_data/logs/rt/$w.log" 2>/dev/null; do sleep 60; done
bash "$B/tools/rt_run.sh" "$@"
