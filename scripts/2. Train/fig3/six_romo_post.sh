#!/bin/bash
# fig3: what follows the RoMo conversion of the 6-IMU study (six_convert.sh romo): fit RoMo's label alignment with the same
# 25 M AMASS-only model as the other sets (six60/romo/target_fix.json), then build the training caches.  Both on the CPU, so
# nothing is asked of the shared GPUs.  Log logs/six/romo_post.log, ends "SIX ROMO POST DONE".
#   six_romo_post.sh
source /mnt/mx500-2/vimal_imuposer/env.sh
J="$IMUPOSER_DATA_DIR"; L="$J/logs/six"; cd "$REPO" || exit 1
{
  echo "romo files: $(ls "$J/six60/romo" | grep -c '\.pt$')"
  CUDA_VISIBLE_DEVICES="" uv run python "scripts/3. Evaluation/six_probe.py" --ckpt "$J/ckpt_six/s6_d512x8/best.pt" --data "$J/six60" \
    --files "romo/ROMO_*.pt" --max_seqs 800 --save "$J/six60/romo/target_fix.json"
  CUDA_VISIBLE_DEVICES="" uv run python "scripts/2. Train/six_imu.py" cache --data "$J/six60" --train "romo/*.pt" | tail -n 5
  echo "SIX ROMO POST DONE"
} > "$L/romo_post.log" 2>&1
