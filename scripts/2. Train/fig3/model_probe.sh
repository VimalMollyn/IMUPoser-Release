#!/bin/bash
# fig3: model-based label-convention check (scripts/1. Preprocessing/model_probe.py).
#   model_probe.sh <gpu> <run name> "<model tags>" "<name>=<shard regex>[=<LABEL_FIX json>] ..." [stretches, default 300]
# Samples each dataset into $IMUPOSER_DATA_DIR/probe/<name>.pt, runs every model on it at the H eval settings
# (predictions in logs/probe_<tag>_<name>.pkl) and prints the per-joint constants.  Log logs/modelprobe_<run>.log
# (ends "MODEL PROBE DONE").
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; run="$2"; TAGS="$3"; SETS="$4"; N="${5:-300}"; PD="$IMUPOSER_DATA_DIR/probe"; LG="$IMUPOSER_DATA_DIR/logs"; out="$LG/modelprobe_$run.log"; : > "$out"
mkdir -p "$PD"; cd "$REPO" || exit 1
for s in $SETS; do
  name="${s%%=*}"; rest="${s#*=}"; match="${rest%%=*}"; fix=""; [ "$rest" != "$match" ] && fix="${rest#*=}"
  [ -f "$PD/$name.pt" ] || .venv/bin/python "scripts/1. Preprocessing/model_probe.py" sample --match "$match" --n "$N" --out "$PD/$name.pt" ${fix:+--fix "$fix"} >> "$out" 2>&1
done
for tag in $TAGS; do
  ck="$(head -1 "$OUT_DIR/base_$tag/best_model.txt")"; items=""
  for s in $SETS; do
    name="${s%%=*}"; pk="$LG/probe_${tag}_$name.pkl"
    [ -f "$pk" ] || GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 CUDA_VISIBLE_DEVICES="$gpu" IMUPOSER_25FPS_DIR="$PD" \
      .venv/bin/python "scripts/3. Evaluation/offline_fit.py" --data "$PD/$name.pt" --combo lw_rw_rp --members "$ck" --iters 0 --device 0 --save-pkl "$pk" 2>&1 | grep -E "SIP|Error|Traceback" | head -n 1 | sed "s/^/$tag | $name: /" >> "$out"
    items="$items $name=$pk"
  done
  echo "===== $tag" >> "$out"
  # shellcheck disable=SC2086
  .venv/bin/python "scripts/1. Preprocessing/model_probe.py" cmp $items --out "$LG/proberes_${run}_$tag.json" >> "$out" 2>&1
done
echo "MODEL PROBE DONE" >> "$out"
