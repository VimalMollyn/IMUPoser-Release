#!/bin/bash
# fig3: wait for the heading sweep, then score the ensemble on acceleration variants of the corrected selection file
source /mnt/mx500-2/vimal_imuposer/env.sh
LG="$IMUPOSER_DATA_DIR/logs"; DD="$IMUPOSER_DATA_DIR/processed_imuposer_25fps"; T="s0 s0.5 s0.75 s1.25 s1.5 g0.5 g1 g2"
until grep -q "YAW SWEEP DONE" "$LG/yawsweep_imuposer_sel_mnv2.log" 2>/dev/null; do sleep 30; done
cd "$REPO" && uv run python "scripts/3. Evaluation/acc_variants.py" "$DD" imuposer_sel_mnv2 "$T" > "$LG/accsweep_gen.log" 2>&1
names=""; for t in $T; do names="$names imuposer_sel_mnv2_acc$t"; done
: > "$LG/accsweep_imuposer_sel_mnv2.log"
bash /mnt/mx500-2/vimal_imuposer/tools/eval_h5.sh 4 "$LG/accsweep_imuposer_sel_mnv2.log" "${names# }"
