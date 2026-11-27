#!/bin/bash
# fig3: when the S20 screens on GPUs 3 and 5 have been scored, train two more offset estimators there.
#   mountnet_v6    = larger (d 512, 8 layers, 100k steps), otherwise as v2            -> GPU 3
#   mountnet_v2_s2 = exact v2 configuration with seed 2 (how much does one estimator training vary?) -> GPU 5
source /mnt/mx500-2/vimal_imuposer/env.sh
L=$B/imuposer_data/logs
( until grep -q 'SOLO EVAL DONE' $L/screeneval_ctrl_s20_s2.log 2>/dev/null; do sleep 60; done
  cd $REPO && CUDA_VISIBLE_DEVICES=3 uv run python 'scripts/2. Train/mountnet.py' train --out $OUT_DIR/mountnet_v6 --steps 100000 --d 512 --heads 8 --layers 8 --ff 2048 > $L/mountnet_v6.log 2>&1 ) &
( until grep -q 'SOLO EVAL DONE' $L/screeneval_wtwist_s20_s2.log 2>/dev/null; do sleep 60; done
  cd $REPO && CUDA_VISIBLE_DEVICES=5 uv run python 'scripts/2. Train/mountnet.py' train --out $OUT_DIR/mountnet_v2_s2 --steps 60000 --d 384 --heads 6 --layers 6 --ff 1536 --seed 2 > $L/mountnet_v2_s2.log 2>&1 ) &
wait
