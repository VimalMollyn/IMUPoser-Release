#!/bin/bash
# fig3: keep real mid-training weights of a RUNNING base run. The trainer's SNAPSHOT_EPOCHS copies the best-so-far
# checkpoint (by val loss), which for a warm-started run is the same early epoch every time; this copies last.ckpt
# (the weights after the latest finished epoch) every <n> epochs to base_<tag>/traj_ep<E>.ckpt until the run ends.
#   keep_last.sh <tag> [<n=10>]      (detaches itself; log: $B/imuposer_data/logs/keep_last_<tag>.log)
source /mnt/mx500-2/vimal_imuposer/env.sh
tag="${1:?tag}"; n="${2:-10}"
if [ -z "${KEEP_LAST_CHILD:-}" ]; then
  KEEP_LAST_CHILD=1 nohup setsid bash "$0" "$tag" "$n" > "$B/imuposer_data/logs/keep_last_$tag.log" 2>&1 < /dev/null &
  echo "keep_last armed for $tag every $n epochs (pid $!)"; exit 0
fi
D="$OUT_DIR/base_$tag"
while [ ! -f "$D/best_model.txt" ]; do
  if [ -f "$D/train.log" ] && [ -f "$D/last.ckpt" ]; then
    # index of the epoch now in progress = number of finished epochs (last.ckpt holds the weights after that many)
    E="$(tr '\r' '\n' < "$D/train.log" | grep -oE '^Epoch [0-9]+:' | tail -n 1 | grep -oE '[0-9]+')"
    if [ -n "$E" ] && [ "$E" -gt 0 ] && [ $((E % n)) -eq 0 ] && [ ! -f "$D/traj_ep$E.ckpt" ]; then
      cp "$D/last.ckpt" "$D/traj_ep$E.ckpt.tmp" && mv "$D/traj_ep$E.ckpt.tmp" "$D/traj_ep$E.ckpt" && echo "[$(date -Is)] kept epoch $E"
    fi
  fi
  sleep 60
done
echo "[$(date -Is)] run finished"
