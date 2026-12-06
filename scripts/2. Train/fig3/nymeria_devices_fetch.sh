#!/bin/bash
# fig3: the head / wrist device recordings of Nymeria (motion.vrs) go to a second, empty disk: /mnt/mx500-2 is full.
# Moves what was already downloaded, leaves a link at the old place, then downloads the rest (resumable).
#   nymeria_devices_fetch.sh [workers]      log: logs/nymeria/fetch_devices.log (ends with NYMERIA REAL FETCH DONE)
B=/mnt/mx500-2/vimal_imuposer; J=$B/imuposer_data; N=/mnt/mx500-3/vimal_imuposer/nymeria_real; L=$J/logs/nymeria/fetch_devices.log
mkdir -p "$N" || exit 1
if [ -d "$J/raw/nymeria_real/devices" ] && [ ! -L "$J/raw/nymeria_real/devices" ]; then
  echo "moving the downloaded device recordings to $N" >> "$L"
  mv "$J/raw/nymeria_real/devices" "$N/devices" && ln -s "$N/devices" "$J/raw/nymeria_real/devices" || { echo "MOVE FAILED" >> "$L"; exit 1; }
fi
cd "$B/IMUPoser-Release" || exit 1
exec nice -n 10 .venv/bin/python "scripts/1. Preprocessing/nymeria_real_fetch.py" --urls "$J/raw/nymeria_plus_urls.json" --out "$N" --stage devices --workers "${1:-8}" >> "$L" 2>&1
