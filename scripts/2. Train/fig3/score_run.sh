#!/bin/bash
# fig3: score a finished L60-style run the way the leader is scored:
#   early-SWA average (snap_ep10/20/30 + the top-3 val checkpoints) -> base_<tag>/avg/avg.ckpt, then solo zero-shot at the
#   ensemble's eval settings (125-frame windows, stride 31) on sel / test8 / all, for the average and the single best checkpoint.
#   score_run.sh <tag> <gpu>      -> $B/imuposer_data/logs/score_<tag>.log   (ends with "SCORE DONE <tag>")
source /mnt/mx500-2/vimal_imuposer/env.sh
tag="${1:?tag}"; gpu="${2:?gpu}"
D="$OUT_DIR/base_$tag"; LOG="$B/imuposer_data/logs/score_$tag.log"; DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"
: > "$LOG"
if [ ! -f "$D/avg/avg.ckpt" ]; then
  STAGE="$(mktemp -d "$B/imuposer_data/logs/stage_swa.XXXXXX")"; i=0
  for ep in 10 20 30; do
    [ -f "$D/snap_ep$ep.ckpt" ] || { echo "MISSING snap_ep$ep" >> "$LOG"; exit 1; }
    ln -s "$D/snap_ep$ep.ckpt" "$STAGE/epoch=$i.ckpt"; i=$((i+1))
  done
  for f in "$D"/epoch=epoch=*.ckpt; do
    [ -e "$f" ] || { echo "MISSING top-3" >> "$LOG"; exit 1; }
    ln -s "$f" "$STAGE/epoch=$i.ckpt"; i=$((i+1))
  done
  echo "staged $i members" >> "$LOG"; ls -l "$STAGE" | grep -o 'epoch=[0-9]*.ckpt -> .*' >> "$LOG"
  ( cd "$REPO/scripts/2. Train" && CUDA_VISIBLE_DEVICES="$gpu" uv run python average_checkpoints.py "$STAGE" "$D/avg" ) >> "$LOG" 2>&1
  rm -rf "$STAGE"
fi
[ -f "$D/avg/avg.ckpt" ] || { echo "AVG MISSING" >> "$LOG"; exit 1; }
BEST="$(head -1 "$D/best_model.txt")"
cd "$REPO" || exit 1
for m in "avg|$D/avg/avg.ckpt" "best|$BEST"; do
  for sp in imuposer_sel imuposer_test8 imuposer_all; do
    echo "===== ${m%%|*} | $sp" >> "$LOG"
    GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
      uv run python "scripts/3. Evaluation/offline_fit.py" --data "$DD/$sp.pt" --combo lw_rw_rp --members "${m#*|}" --iters 0 --device 0 2>&1 \
      | grep -E "SIP|Error|Traceback" | head -n 1 >> "$LOG"
  done
done
echo "SCORE DONE $tag" >> "$LOG"
