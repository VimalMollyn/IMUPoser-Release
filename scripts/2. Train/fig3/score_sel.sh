#!/bin/bash
# fig3: score a finished L-size run on the SELECTION participants only (it never touches the report split):
#   early-SWA average (the given snapshots + the top-3 val checkpoints) -> base_<tag>/avg/avg.ckpt, then, for the average
#   and the best single checkpoint, SIP on the MountNet v2-corrected selection file as scored and with each participant's
#   own constant offset removed (backtest_own.sh -> logs/backtest/own_sel.log, lines "<tag>_avg" / "<tag>_best").
#   score_sel.sh <tag> <gpu> "<snapshot epochs, e.g. 10 20 30>"      log logs/scoresel_<tag>.log (ends "SCORE SEL DONE <tag>")
source /mnt/mx500-2/vimal_imuposer/env.sh
tag="${1:?tag}"; gpu="${2:?gpu}"; SNAPS="${3:-10 20 30}"
D="$OUT_DIR/base_$tag"; LG="$IMUPOSER_DATA_DIR/logs"; LOG="$LG/scoresel_$tag.log"; : > "$LOG"
if [ ! -f "$D/avg/avg.ckpt" ]; then
  STAGE="$(mktemp -d "$LG/stage_swa.XXXXXX")"; i=0
  for ep in $SNAPS; do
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
LIST="$LG/backtest/scoresel_$tag.list"; mkdir -p "$LG/backtest"
{ echo "${tag}_avg $D/avg/avg.ckpt"; echo "${tag}_best $(head -1 "$D/best_model.txt")"; } > "$LIST"
bash "$(dirname "$0")/backtest_own.sh" "$gpu" "$LG/backtest/own_sel.log" "imuposer_sel_mnv2" "$LIST" >> "$LOG" 2>&1
grep -E "^${tag}_(avg|best) " "$LG/backtest/own_sel.log" >> "$LOG"
echo "SCORE SEL DONE $tag" >> "$LOG"
