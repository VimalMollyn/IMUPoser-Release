#!/bin/bash
# fig3: convert the Embody 3D motion archives to IMU shards as their downloads complete (two parts in parallel per
# archive).   embody_convert_all.sh <gpu> "<CATEGORY ...>"      logs: logs/embody_convert_<CATEGORY>_<part>.log
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; CATS="${2:-DYADIC LOCOMOTION SCENARIOS CHARADES HANDS MULTIPERSON DAYLIFE}"
R="$B/imuposer_data/raw/embody3d"; L="$B/imuposer_data/logs"
cd "$REPO" || exit 1
for c in $CATS; do
  until grep -q "__${c}_smplx.zip exit 0" "$R/download.log" 2>/dev/null; do sleep 60; done
  for p in 0 1; do
    CUDA_VISIBLE_DEVICES="$gpu" uv run python "scripts/1. Preprocessing/embody_convert.py" convert --zips "$R" --gpu 0 --only "$c" --part "$p/2" > "$L/embody_convert_${c}_$p.log" 2>&1 &
  done
  wait
done
echo "EMBODY CONVERT ALL DONE" >> "$L/embody_convert_all.log"
