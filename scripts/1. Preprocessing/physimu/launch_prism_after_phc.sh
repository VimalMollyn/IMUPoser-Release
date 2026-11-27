#!/bin/bash
# fig3: when every PHC worker has finished, start three more S20 screens on the GPUs the physics screens leave free (2, 3, 4):
#   control + PRISM (real Apple Watch wrists, x5 sampling weight), control + the same takes all-virtual, and an exact
#   repeat of the control S20 reference (17.42) to measure the screen's run-to-run noise.
source /mnt/mx500-2/vimal_imuposer/env.sh
until [ $(ps -eo args | grep -c "[r]omophys_worker.sh") -eq 0 ]; do sleep 120; done
sleep 90
echo "[$(date -Is)] PHC workers finished: starting PRISM screens"
bash /mnt/mx500-2/vimal_imuposer/tools/launch.sh 2 prism_real_s20 "prism_real_s20|control+PRISM_|1|EPOCHS=20 SKIP_FT=1 DATASET_REPEAT=PRISM_=5"
bash /mnt/mx500-2/vimal_imuposer/tools/launch.sh 3 prism_virt_s20 "prism_virt_s20|control+PRISMV_|1|EPOCHS=20 SKIP_FT=1 DATASET_REPEAT=PRISMV_=5"
bash /mnt/mx500-2/vimal_imuposer/tools/launch.sh 4 ctrl_s20_rep "ctrl_s20_rep|control|1|EPOCHS=20 SKIP_FT=1"
