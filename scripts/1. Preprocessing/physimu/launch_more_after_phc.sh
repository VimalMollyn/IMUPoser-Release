#!/bin/bash
# fig3: when every PHC worker has finished, start on GPUs 3 and 4 (GPUs 1 and 5 go to the physics screens, GPU 2 runs
# mount_s20): the mount-augmentation screen with the world-side calibration noise turned down, and an exact repeat of the
# control S20 reference (17.42) to measure the screen's run-to-run noise.
source /mnt/mx500-2/vimal_imuposer/env.sh
until [ $(ps -eo args | grep -c "[r]omophys_worker.sh") -eq 0 ]; do sleep 120; done
sleep 90
echo "[$(date -Is)] PHC workers finished"
bash /mnt/mx500-2/vimal_imuposer/tools/launch.sh 3 mountonly_s20 "mountonly_s20|control|1|EPOCHS=20 SKIP_FT=1 AUG_MOUNT_RAD=0.25 AUG_MOUNT_RAD_SLOTS=3=0.19 AUG_CALIB_RAD=0.03"
bash /mnt/mx500-2/vimal_imuposer/tools/launch.sh 4 ctrl_s20_rep "ctrl_s20_rep|control|1|EPOCHS=20 SKIP_FT=1"
