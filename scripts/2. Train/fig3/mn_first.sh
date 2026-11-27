#!/bin/bash
# fig3: "calibrate once, then use" with a MountNet: offsets from each participant's first K recordings, scored on the rest.
#   mn_first.sh <mountnet dir name> <gpu> "<K ...>" [log of a job to wait for] [its done marker]
source /mnt/mx500-2/vimal_imuposer/env.sh
name="${1:?name}"; gpu="${2:?gpu}"; KS="${3:-3 6}"; waitlog="${4:-}"; marker="${5:-DONE}"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; LOGS="$B/imuposer_data/logs"; out="$LOGS/mnfirst_${name}.log"
[ -n "$waitlog" ] && until grep -q "$marker" "$waitlog" 2>/dev/null; do sleep 30; done
: > "$out"; cd "$REPO" || exit 1; files=""
for K in $KS; do
  on="imuposer_all_${name}_first$K"
  echo "===== mountnet apply | first $K recordings per participant" >> "$out"
  CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" uv run python "scripts/2. Train/mountnet.py" apply --ckpt "$OUT_DIR/$name/mountnet.pt" --data imuposer_all.pt --pool part \
    --rounds 1 --calib_first "$K" --out_name "$on" 2>&1 | grep -E "wrote|Error|Traceback" >> "$out"
  files="$files ${on}_held ${on}_heldraw $on"
done
bash "$B/tools/eval_h5.sh" "$gpu" "$out" "$files"
echo "MNFIRST DONE $name" >> "$out"
