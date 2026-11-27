#!/bin/bash
# fig3: when the named reward-tuning runs have finished, evaluate their final checkpoints on real data.
#   rt_eval_when_done.sh <gpu> <tag> "<run> <run> ..." [step, default 10000]
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; tag="$2"; RUNS="$3"; step="${4:-10000}"; L="$B/imuposer_data/logs/rt"; D="$B/imuposer_data"
for r in $RUNS; do until grep -qa 'REWARD TUNE DONE\|Traceback' "$L/$r.log" 2>/dev/null; do sleep 60; done; done
CK=""; for r in $RUNS; do [ -f "$OUT_DIR/reward_tune/$r/step_$step.ckpt" ] && CK="$CK $r=$r/step_$step.ckpt"; done
bash "$B/tools/rt_eval.sh" "$gpu" "$tag" "${CK# }" "$D/processed_orig_25fps/dip_test.pt $D/processed_imuposer_25fps/imuposer_test8.pt"
