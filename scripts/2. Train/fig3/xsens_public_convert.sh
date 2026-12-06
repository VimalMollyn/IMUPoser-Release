#!/bin/bash
# fig3: convert one public Xsens set (a zip or folder of .mvnx files) to six60/xsens_<name> on the CPUs, <parts> processes.
#   xsens_public_convert.sh <name> <zip or folder> [parts]     logs: logs/xsens_public/convert_<name>_<i>.log (each ends with XSENS MVNX CONVERT DONE)
B=/mnt/mx500-2/vimal_imuposer; J=$B/imuposer_data; name=${1:?name}; src=${2:?source}; n=${3:-8}
cd "$B/IMUPoser-Release/scripts/1. Preprocessing" || exit 1
for i in $(seq 0 $((n - 1))); do
  CUDA_VISIBLE_DEVICES= nice -n 5 ../../.venv/bin/python xsens_mvnx_convert.py convert --src "$src" --name "$name" --out "$J/six60" --const "$J/xsens_smpl_const.json" \
    --label_fix "$J/label_fix_v3_all.json" --part "$i/$n" --threads 2 > "$J/logs/xsens_public/convert_${name}_$i.log" 2>&1 &
done
wait
