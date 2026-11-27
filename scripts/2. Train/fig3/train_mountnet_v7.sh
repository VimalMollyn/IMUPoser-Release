#!/bin/bash
# fig3: mountnet_v7 = the v2 configuration trained on control + RoMo (video-estimated motion, far more varied activities).
# RoMo windows at a 4x coarser stride so that the mix is about half and half.  Waits for the GPU-4 sweeps, then scores
# the estimator on the selection participants only (mn_eval_after_train.sh).
source /mnt/mx500-2/vimal_imuposer/env.sh
L=$B/imuposer_data/logs
until grep -q 'YAW SWEEP DONE' $L/yawsweep_imuposer_sel_mnv2.log 2>/dev/null && grep -q 'H5 EVAL DONE' $L/accsweep_imuposer_sel_mnv2.log 2>/dev/null; do sleep 30; done
cd $REPO && CUDA_VISIBLE_DEVICES=4 uv run python 'scripts/2. Train/mountnet.py' train --out $OUT_DIR/mountnet_v7 --steps 60000 --d 384 --heads 6 --layers 6 --ff 1536 --extra 'ROMO_train_*' --extra_stride 248 > $L/mountnet_v7.log 2>&1
