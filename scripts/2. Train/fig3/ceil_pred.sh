#!/bin/bash
# fig3: after the kappa sweep, save the ensemble's predictions on the ground-truth-corrected selection files (ceilings)
source /mnt/mx500-2/vimal_imuposer/env.sh
L=$B/imuposer_data/logs
until grep -q 'PRED SAVE DONE' $L/kappa_mountnet_v2_imuposer_sel.log 2>/dev/null; do sleep 30; done
: > $L/ceilpred_imuposer_sel.log
bash $B/tools/save_h5_pred.sh 4 $L/ceilpred_imuposer_sel.log "imuposer_sel_mountfix_part imuposer_sel_mountfix imuposer_sel_oracleori imuposer_sel"
