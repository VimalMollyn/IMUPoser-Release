#!/bin/bash
# fig3: download Nymeria's measured sensor data for every sequence: the Xsens suit's 17 trackers + the SMPL labels first,
# then the motion recordings of the glasses and the two wristbands.  Resumable; stops below 150 GB of free disk.
#   nymeria_real_fetch.sh [workers] [xsens|devices|both]      log: logs/nymeria/fetch.log (ends with NYMERIA REAL FETCH DONE)
B=/mnt/mx500-2/vimal_imuposer; J=$B/imuposer_data; mkdir -p "$J/logs/nymeria"
cd "$B/IMUPoser-Release" || exit 1
exec nice -n 10 .venv/bin/python "scripts/1. Preprocessing/nymeria_real_fetch.py" --urls "$J/raw/nymeria_plus_urls.json" --out "$J/raw/nymeria_real" \
  --stage "${2:-both}" --workers "${1:-8}" >> "$J/logs/nymeria/fetch.log" 2>&1
