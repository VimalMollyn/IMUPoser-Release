#!/bin/bash
# local -> fig3: the control training set as packed shards (curated-12 AMASS + Nymeria, 26 GB), the DIP
# validation/test shards, and the small real-IMU eval files. Shard-only on fig3 (no .pt for training sets).
set -u
SH=/home/vimal/imuposer_data/shards_processed_imuposer_25fps
DD=/home/vimal/imuposer_data/processed_imuposer_25fps
R=paan@128.2.2.212
B=/mnt/mx500-2/vimal_imuposer/imuposer_data
SSH="ssh -o BatchMode=yes -o ServerAliveInterval=30"
cd "$SH" || exit 1
CUR="CMU BioMotionLab_NTroje BMLmovi KIT EKUT Transitions_mocap HumanEva SFU HUMAN4D SSM_synced MPI_mosh MPI_Limits"
# -L: some shard dirs may be symlinks to the big NVMe; tokens.i16 (TokenHMR ids) is not needed for these runs
rsync -aL --exclude tokens.i16 --exclude '*.lock' --exclude '*.packing' -e "$SSH" $CUR Nymeria_* dip_train dip_test fval ftrain "$R:$B/shards_processed_imuposer_25fps/" || echo "RSYNC SHARDS FAILED"
cd "$DD" || exit 1
rsync -aL -e "$SSH" dip_train.pt dip_test.pt fval.pt ftrain.pt imuposer_all.pt imuposer_sel.pt imuposer_test8.pt "$R:$B/processed_imuposer_25fps/" || echo "RSYNC PT FAILED"
$SSH $R "echo shards: \$(ls $B/shards_processed_imuposer_25fps | wc -l) dirs, \$(du -sh $B/shards_processed_imuposer_25fps | cut -f1); ls -la $B/processed_imuposer_25fps | tail -n +2 | awk '{print \$5, \$9}'"
echo "[$(date -Is)] PUSH DATA DONE"
