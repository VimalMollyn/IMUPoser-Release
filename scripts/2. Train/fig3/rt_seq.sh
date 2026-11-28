#!/bin/bash
# fig3: run several reward-tuning runs one after another on one GPU, starting when another run has finished, and
# evaluate each on real data when it ends.   rt_seq.sh <gpu> <wait for run ("-" = start now)> "<name>|<args>" ...
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; w="$2"; shift 2; L="$B/imuposer_data/logs/rt"; D="$B/imuposer_data"
[ "$w" != "-" ] && until grep -qa 'REWARD TUNE DONE\|Traceback' "$L/$w.log" 2>/dev/null; do sleep 60; done
for spec in "$@"; do
  name="${spec%%|*}"; args="${spec#*|}"; steps="$(echo "$args" | grep -o -- '--steps [0-9]*' | cut -d' ' -f2)"; steps="${steps:-10000}"
  # shellcheck disable=SC2086
  bash "$B/tools/rt_run.sh" "$gpu" "$name" $args
  [ -f "$OUT_DIR/reward_tune/$name/step_$steps.ckpt" ] && bash "$B/tools/rt_eval.sh" "$gpu" "$name" "$name=$name/step_$steps.ckpt $name@2000=$name/step_2000.ckpt" "$D/processed_orig_25fps/dip_test.pt $D/processed_imuposer_25fps/imuposer_test8.pt"
done
