#!/bin/bash
# fig3: score trained calibration policies on real recordings with the calibration removed, next to "no correction" and
# "true heading" (scripts/3. Evaluation/calib_search.py --methods none,oracle,est,esttrack).
#   cp_eval.sh <gpu> "<name=policy ckpt relative to $OUT_DIR/reward_tune> ..." ["<cond>:<corruption> ..."]
# CP_POSE=<frozen pose model, relative> (default the plain lw_rp_h specialist); CS_FILES="<pt> ..." (default DIP test, IMUPoser
# selection, IMUPoser report).  Logs logs/rt/cs_est_<name>_<cond>.log (end "CALIB SEARCH DONE"), numbers in the .json beside it;
# "CP EVAL DONE <names>" is appended to logs/rt/cp_eval.log
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; CONDS="${3:-head180:head=180 drift1:head=180,drift=1}"; cd "$B" || exit 1
for kv in $2; do
  name="${kv%%=*}"; ck="${kv#*=}"
  for c in $CONDS; do
    bash tools/calib_search.sh "$gpu" "est_${name}_${c%%:*}" "${CP_POSE:-spec_lw_rp_h_reg/best.ckpt}" --corrupt "${c#*:}" --methods none,oracle,est,esttrack --est "$OUT_DIR/reward_tune/$ck" --chunk 4
  done
done
echo "CP EVAL DONE $2" >> "$B/imuposer_data/logs/rt/cp_eval.log"
