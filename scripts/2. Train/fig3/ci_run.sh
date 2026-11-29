#!/bin/bash
# fig3: tune a campaign checkpoint with the label-free IMU-consistency loss on unlabelled real recordings (reward_tune.py
# --reward imu --mode loss, lw_rw_rp, 125-frame windows, the model's own dropout), then score every saved checkpoint at
# H's eval settings.
#   ci_run.sh <gpu> <name> <campaign ckpt> "<tuning data names>" "<eval data names>" <reward_tune.py args ...>
# Logs logs/rt/<name>.log (ends "REWARD TUNE DONE"); scores in logs/rt/ci_<name>.log (ends "CI DONE")
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; name="$2"; ck="$3"; TUNE="$4"; EVAL="$5"; shift 5
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; L="$B/imuposer_data/logs/rt"; files=""; for t in $TUNE; do files="$files $DD/$t.pt"; done
bash "$B/tools/rt_run.sh" "$gpu" "$name" --ckpt "$ck" --reward imu --mode loss --dropout -1 --train_combo lw_rw_rp --real_files "${files# }" --real_win 125 "$@"
: > "$L/ci_$name.log"
for c in "$OUT_DIR/reward_tune/$name"/step_*.ckpt; do
  echo "## $(basename "$c")" >> "$L/ci_$name.log"; bash "$B/tools/eval_solo.sh" "$gpu" "$L/ci_$name.log" "$EVAL" "$c"
done
echo "CI DONE" >> "$L/ci_$name.log"
