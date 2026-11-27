#!/bin/bash
# fig3: run ONE selection-chosen MountNet setting on the report participants and the whole set (apply + H5 + L60), once.
#   mn_report.sh <mountnet dir name> <gpu> <pool> <rounds> [log of a job to wait for] [its done marker]
source /mnt/mx500-2/vimal_imuposer/env.sh
name="${1:?name}"; gpu="${2:?gpu}"; pool="${3:-part}"; rounds="${4:-1}"; waitlog="${5:-}"; marker="${6:-DONE}"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; LOGS="$B/imuposer_data/logs"; out="$LOGS/mnreport_${name}_${pool}${rounds}.log"
[ -n "$waitlog" ] && until grep -q "$marker" "$waitlog" 2>/dev/null; do sleep 30; done
: > "$out"; cd "$REPO" || exit 1; files=""
for sp in imuposer_test8 imuposer_all; do
  on="${sp}_${name}_${pool}${rounds}"
  echo "===== mountnet apply | $sp | pool=$pool rounds=$rounds" >> "$out"
  CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" uv run python "scripts/2. Train/mountnet.py" apply --ckpt "$OUT_DIR/$name/mountnet.pt" --data "$sp.pt" --pool "$pool" \
    --rounds "$rounds" --out_name "$on" --mount_json "$LOGS/mount_diag_$sp.json" 2>&1 | grep -E "^round|wrote|Error|Traceback" >> "$out"
  files="$files $on"
done
bash "$B/tools/eval_h5.sh" "$gpu" "$out" "$files" solo
echo "MNREPORT DONE $name $pool$rounds" >> "$out"
