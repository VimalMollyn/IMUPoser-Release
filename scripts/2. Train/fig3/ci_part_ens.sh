#!/bin/bash
# fig3: PER-PARTICIPANT ensemble of members adapted by tools/ci_part.sh / ci_run.sh (runs named <tag>_<participant>), scored on
# each participant's own file; combine with scripts/3. Evaluation/ci_part_table.py.
#   ci_part_ens.sh <gpu> <ensemble tag> <data name without .pt> "<member run tags ...>" "<steps ...>" ["<extra member ckpt,ckpt,...>"]
# Member list for participant P at step S = <tag>_P/step_S.ckpt for every tag, plus the extra (untuned) members.
# Logs logs/rt/ci_<ensemble tag>_<participant>.log; "CI PART ENS DONE <tag>" is appended to logs/rt/ci_chain.log
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; tag="$2"; data="$3"; TAGS="$4"; STEPS="$5"; EXTRA="$6"
DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; L="$B/imuposer_data/logs/rt"; R="$OUT_DIR/reward_tune"; cd "$REPO" || exit 1
for f in "$DD/${data}"_P*.pt; do
  p="$(basename "$f" .pt)"; p="${p##*_}"; out="$L/ci_${tag}_$p.log"; : > "$out"
  for st in $STEPS; do
    M=""; for t in $TAGS; do M="$M,$R/${t}_$p/step_$st.ckpt"; done; M="${M#,}"; [ -n "$EXTRA" ] && M="${M:+$M,}$EXTRA"
    echo "## step_$st.ckpt" >> "$out"
    GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$DD" \
      uv run python "scripts/3. Evaluation/offline_fit.py" --data "$f" --combo lw_rw_rp --members "$M" --iters 0 --device 0 2>&1 \
      | grep -E "SIP|Error|Traceback" | head -n 1 >> "$out"
  done
  echo "CI DONE" >> "$out"
done
echo "CI PART ENS DONE $tag" >> "$L/ci_chain.log"
