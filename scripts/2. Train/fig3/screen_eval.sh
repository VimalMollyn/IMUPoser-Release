#!/bin/bash
# Wait for a finished S20 screen and score its best checkpoint at the H eval settings on the recordings as stored and on the
# self-calibrated copies (log: logs/screeneval_<tag>.log, ends "SOLO EVAL DONE").   screen_eval.sh <tag> <gpu> <run log>
ENVF="${ENVF:-/mnt/mx500-2/vimal_imuposer/env.sh}"; source "$ENVF"
TOOLS="${TOOLS:-$B/tools}"; tag="${1:?tag}"; gpu="${2:?gpu}"; runlog="${3:?run log}"
until grep -qE "DONE $tag|Traceback" "$runlog" 2>/dev/null; do sleep 60; done
out="$B/imuposer_data/logs/screeneval_$tag.log"; : > "$out"
bash "$TOOLS/eval_solo.sh" "$gpu" "$out" "imuposer_sel_selfcal imuposer_test8_selfcal imuposer_all_selfcal imuposer_sel imuposer_test8 imuposer_all" "$(head -1 "$OUT_DIR/base_$tag/best_model.txt")"
