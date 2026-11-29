#!/bin/bash
# fig3: one MountNet training run from scratch.   mn_train.sh <gpu> <name> <mountnet.py train args ...>
# Log logs/<name>.log (ends "MOUNTNET TRAIN DONE"); checkpoint $OUT_DIR/<name>/mountnet.pt. An earlier partial log is kept as <name>.stopped.log
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="$1"; name="$2"; shift 2; L="$B/imuposer_data/logs"
[ -f "$L/$name.log" ] && mv "$L/$name.log" "$L/$name.stopped.log"
cd "$REPO" || exit 1
CUDA_VISIBLE_DEVICES="$gpu" uv run python "scripts/2. Train/mountnet.py" train --out "$OUT_DIR/$name" "$@" > "$L/$name.log" 2>&1
