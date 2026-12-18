#!/bin/bash
# fig3: run the jobs listed in queue/<name>.txt one after another (one line = "<log name> <tt.py arguments>"); each goes through
# job.sh, which re-reads GPU 4's memory and holds the one-job lock.   queue.sh <name>
A=/mnt/mx500-2/vimal_imuposer/agents/testtime
while read -r line; do
  [ -z "$line" ] && continue
  # shellcheck disable=SC2086
  "$A/job.sh" $line
done < "$A/queue/$1.txt"
echo "QUEUE $1 DONE $(date '+%F %T')" >> "$A/logs/queue_$1.log"
