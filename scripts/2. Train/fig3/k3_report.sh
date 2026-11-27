#!/bin/bash
# fig3: the single report-split run of hierarchical pooling kappa = 3 (chosen on the selection participants):
# MountNet v2, one round, on imuposer_test8 and imuposer_all; ensemble predictions saved.  Waits for ceil_pred.sh.
source /mnt/mx500-2/vimal_imuposer/env.sh
L=$B/imuposer_data/logs
until grep -q 'PRED SAVE DONE' $L/ceilpred_imuposer_sel.log 2>/dev/null; do sleep 30; done
bash $B/tools/kappa_sweep.sh mountnet_v2 4 imuposer_test8 "3"
bash $B/tools/kappa_sweep.sh mountnet_v2 4 imuposer_all "3"
echo "K3 REPORT DONE" >> $L/kappa_mountnet_v2_imuposer_all.log
