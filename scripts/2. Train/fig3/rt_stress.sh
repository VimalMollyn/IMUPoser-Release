#!/bin/bash
# fig3: calibration stress test. Score checkpoints at one device combination on DIP test + the IMUPoser report split with
# the calibration removed in several ways (datasets/miscalib.py).
#   rt_stress.sh <gpu> <tag> "<name=ckpt path relative to $OUT_DIR/reward_tune> ..." ["<cond>:<spec> ..."] [combo]
# Other recordings: RS_FILES="<pt> <pt>" (e.g. the selection participants, for anything that is being tuned).
# Logs logs/rt/stress_<tag>_<cond>.log (end with "EVAL DONE"), numbers in logs/rt/stress_<tag>_<cond>.json; "STRESS DONE" in logs/rt/stress_<tag>.log
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; tag="$2"; CK=""; for kv in $3; do CK="$CK ${kv%%=*}=$OUT_DIR/reward_tune/${kv#*=}"; done
CONDS="${4:-clean: mount30:mount=30 head30:head=30 head180:head=180 drift1:drift=1 all:mount=30,head=180,drift=1}"; combo="${5:-lw_rp_h}"
D="$B/imuposer_data"; L="$D/logs/rt"; cd "$REPO" || exit 1; : > "$L/stress_$tag.log"
for c in $CONDS; do
  name="${c%%:*}"; spec="${c#*:}"
  CUDA_VISIBLE_DEVICES="$gpu" uv run python "scripts/3. Evaluation/eval_reward_tune.py" --ckpts "${CK# }" --combos "$combo" ${spec:+--corrupt "$spec"} \
    --files "${RS_FILES:-$D/processed_orig_25fps/dip_test.pt $D/processed_imuposer_25fps/imuposer_test8.pt}" --out "$L/stress_${tag}_$name.json" > "$L/stress_${tag}_$name.log" 2>&1
  echo "$name $(grep -c 'EVAL DONE' "$L/stress_${tag}_$name.log")" >> "$L/stress_$tag.log"
done
echo "STRESS DONE" >> "$L/stress_$tag.log"
