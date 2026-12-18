#!/bin/bash
# Team DATA: a "view" of six60 that adds new sets without writing into six60: $B/agents/data/six60v holds symbolic links to every
# entry of $B/imuposer_data/six60 (folders, dip_train.pt and its caches, the test sets, the validation file) next to the new
# folders (spare2_prism, spare2_prismsyn, ...).  Train with  --data $B/agents/data/six60v .  Safe to re-run.
B=/mnt/mx500-2/vimal_imuposer; D=$B/imuposer_data/six60; V=$B/agents/data/six60v; mkdir -p "$V"
for e in "$D"/*; do
  n=$(basename "$e"); case "$n" in _*) continue;; esac
  [ -e "$V/$n" ] || ln -s "$e" "$V/$n"
done
ls -la "$V" | head -40
