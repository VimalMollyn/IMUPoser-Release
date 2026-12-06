#!/bin/bash
# fig3: turn the downloaded Nymeria Xsens files into six60 training sets (nymeria_xsens, nymeria_xsyn, nymeria_xdir),
# following the download until its Xsens stage is finished.
#   nymeria_xsens_convert.sh <gpu> <part index> <parts>      log: logs/nymeria/convert_<part index>.log (ends with NYMERIA XSENS CONVERT DONE)
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu=${1:?gpu}; i=${2:?part}; n=${3:?parts}; J="$IMUPOSER_DATA_DIR"; mkdir -p "$J/logs/nymeria"
cd "$REPO/scripts/1. Preprocessing" || exit 1
CUDA_VISIBLE_DEVICES=$gpu exec nice -n 5 ../../.venv/bin/python nymeria_xsens_convert.py --raw "$J/raw/nymeria_real" --out "$J/six60" \
  --label_fix "$J/label_fix_v3_all.json" --follow "$J/logs/nymeria/fetch.log" --part "$i/$n" > "$J/logs/nymeria/convert_$i.log" 2>&1
