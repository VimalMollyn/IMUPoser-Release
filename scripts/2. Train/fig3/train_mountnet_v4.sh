#!/bin/bash
# fig3: mountnet_v4 = the v2 configuration + wrist sensors following a random 0.1-0.6 of the wrist joint's twist. Waits for the v2 report run.
source /mnt/mx500-2/vimal_imuposer/env.sh
L=$B/imuposer_data/logs
until grep -q 'MNREPORT DONE' $L/mnreport_mountnet_v2_part1.log 2>/dev/null; do sleep 30; done
cd $REPO && CUDA_VISIBLE_DEVICES=2 uv run python 'scripts/2. Train/mountnet.py' train --out $OUT_DIR/mountnet_v4 --steps 60000 --d 384 --heads 6 --layers 6 --ff 1536 --wrist_twist 0.1,0.6 > $L/mountnet_v4.log 2>&1
