#!/bin/bash
# fig3: tune a CAMPAIGN checkpoint with the IMU-consistency loss on the SYNTHETIC training set (no real recordings at all;
# tools/ci_run.sh is the version that tunes on unlabelled real recordings), then score every saved checkpoint.
#   ci_syn.sh <gpu> <name> <campaign ckpt> "<eval data names>" <reward_tune.py args, e.g. --lr 1e-6 --steps 3200 --save_at 800,1600,2400,3200 --bs 64>
# Logs logs/rt/<name>.log (ends "REWARD TUNE DONE"); scores in logs/rt/ci_<name>.log (ends "CI DONE")
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; name="$2"; ck="$3"; EVAL="$4"; shift 4; L="$B/imuposer_data/logs/rt"
bash "$B/tools/rt_run.sh" "$gpu" "$name" --ckpt "$ck" --reward imu --mode loss --dropout -1 --train_combo lw_rw_rp "$@"
: > "$L/ci_$name.log"
for c in "$OUT_DIR/reward_tune/$name"/step_*.ckpt; do
  echo "## $(basename "$c")" >> "$L/ci_$name.log"; bash "$B/tools/eval_solo.sh" "$gpu" "$L/ci_$name.log" "$EVAL" "$c"
done
echo "CI DONE" >> "$L/ci_$name.log"
