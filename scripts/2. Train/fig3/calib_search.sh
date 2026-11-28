#!/bin/bash
# fig3: label-free heading / drift self-calibration search in front of a frozen pose model (scripts/3. Evaluation/calib_search.py)
# on DIP test, the IMUPoser selection participants and the IMUPoser report participants.
#   calib_search.sh <gpu> <tag> <ckpt path relative to $OUT_DIR/reward_tune> <calib_search.py args ...>
# Log logs/rt/cs_<tag>.log (ends "CALIB SEARCH DONE"), numbers logs/rt/cs_<tag>.json
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; tag="$2"; ck="$3"; shift 3; D="$B/imuposer_data"; cd "$REPO" || exit 1
CUDA_VISIBLE_DEVICES="$gpu" uv run python "scripts/3. Evaluation/calib_search.py" --ckpt "$OUT_DIR/reward_tune/$ck" \
  --files "${CS_FILES:-$D/processed_orig_25fps/dip_test.pt $D/processed_imuposer_25fps/imuposer_sel.pt $D/processed_imuposer_25fps/imuposer_test8.pt}" \
  --out "$D/logs/rt/cs_$tag.json" "$@" > "$D/logs/rt/cs_$tag.log" 2>&1
