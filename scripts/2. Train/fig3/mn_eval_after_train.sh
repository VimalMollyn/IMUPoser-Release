#!/bin/bash
# fig3: when a MountNet training finishes, evaluate it on the SELECTION participants only (apply + H5 + L60 + self-calibration on top).
#   mn_eval_after_train.sh <mountnet dir name> <gpu> [variants, default 'part:1 rec:1']
source /mnt/mx500-2/vimal_imuposer/env.sh
name="${1:?name}"; gpu="${2:?gpu}"; vars="${3:-part:1 rec:1}"
until grep -qE 'MOUNTNET TRAIN DONE|Traceback' $B/imuposer_data/logs/$name.log 2>/dev/null; do sleep 120; done
grep -q 'MOUNTNET TRAIN DONE' $B/imuposer_data/logs/$name.log || exit 1
# one evaluation at a time: the corrected selection files share their names across estimator versions
while pgrep -f '[t]ools/mountnet_eval.sh' > /dev/null; do sleep 60; done
bash $B/tools/mountnet_eval.sh "$name" "$gpu" imuposer_sel "$vars"
