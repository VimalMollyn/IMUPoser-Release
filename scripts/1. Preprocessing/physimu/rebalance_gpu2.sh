#!/bin/bash
# fig3: take GPU 2 out of the PHC pool at a shard boundary and give it to the first mount-augmentation screen.
# STOP makes every worker exit before claiming its next shard; it is removed as soon as GPU 2's worker has gone, and any
# other worker that exited meanwhile is restarted (workers skip finished shards). GPU 2's test-pass waiter and the old
# PRISM launcher are cancelled; a new post-PHC launcher covers GPUs 3 and 4.
B=/mnt/mx500-2/vimal_imuposer; P=$B/physimu
n() { ps -eo args | grep -c "[r]omophys_worker.sh $1 train"; }
touch $P/work/STOP; echo "[$(date -Is)] STOP set"
until [ $(n 2) -eq 0 ]; do sleep 5; done
rm -f $P/work/STOP; echo "[$(date -Is)] gpu 2 worker gone, STOP removed"
for g in 1 3 4 5; do
  if [ $(n $g) -eq 0 ]; then
    nohup setsid bash $P/work/romophys_worker.sh $g train 1024 >> $P/work/worker_gpu$g.log 2>&1 < /dev/null &
    echo "[$(date -Is)] restarted worker on gpu $g"
  fi
done
for pat in 'WORKER DONE gpu 2 split train' 'launch_prism_after_phc.sh'; do
  for pid in $(ps -eo pid,args | grep "$pat" | grep -v grep | awk '{print $1}'); do kill -- -$pid 2>/dev/null || kill $pid 2>/dev/null; echo "[$(date -Is)] cancelled $pid ($pat)"; done
done
sleep 20
bash $B/tools/launch.sh 2 mount_s20 "mount_s20|control|1|EPOCHS=20 SKIP_FT=1 AUG_MOUNT_RAD=0.25 AUG_MOUNT_RAD_SLOTS=3=0.19"
nohup setsid bash $P/work/launch_more_after_phc.sh > $P/work/launch_more_after_phc.log 2>&1 < /dev/null &
echo "[$(date -Is)] REBALANCE DONE"
