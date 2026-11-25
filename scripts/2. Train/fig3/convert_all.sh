#!/bin/bash
# fig3: wait for the RoMo download, then convert all 399 parquet shards -> ROMO_* training shards with 12 parallel
# workers (2 per GPU; the work is CPU-bound parquet decoding + small GPU kernels). Log: logs/romo_convert.log
set -u
source /mnt/mx500-2/vimal_imuposer/env.sh
LOG="$B/imuposer_data/logs"
until grep -q "ROMO DOWNLOAD DONE" "$LOG/romo_download.log" 2>/dev/null; do sleep 20; done
grep "ROMO DOWNLOAD DONE" "$LOG/romo_download.log" | grep -q " 0 incomplete" || { echo "DOWNLOAD INCOMPLETE - not converting"; grep INCOMPLETE "$LOG/romo_download.log" | head; echo "ROMO CONVERT ABORTED"; exit 1; }
echo "[$(date -Is)] download verified: $(grep 'ROMO DOWNLOAD DONE' "$LOG/romo_download.log")"
cd "$REPO" || exit 1
N=12
for i in $(seq 0 $((N - 1))); do
  uv run --with pyarrow python "scripts/1. Preprocessing/romo_convert.py" --gpu $((i % 6)) --part "$i/$N" > "$LOG/romo_convert_$i.log" 2>&1 &
done
wait
echo "[$(date -Is)] workers finished"
grep -h "^DONE part" "$LOG"/romo_convert_*.log
grep -lE "Traceback|Error|AssertionError" "$LOG"/romo_convert_*.log | sed 's/^/WORKER WITH ERRORS: /'
python3 -I - "$IMUPOSER_SHARD_DIR" <<'PY'
import json, sys, glob, os
dirs = sorted(d for d in glob.glob(os.path.join(sys.argv[1], "ROMO_*")) if os.path.exists(os.path.join(d, "meta.json")))
F = S = W = 0
for d in dirs:
    m = json.load(open(os.path.join(d, "meta.json")))
    F += m["n_frames"]; S += m["n_seqs"]; W += sum(-(-L // 125) for L in m["seq_lens"])
print(f"ROMO shards: {len(dirs)} datasets, {S} clips, {F/25/3600:.1f} h @25fps, {W} training windows (125-frame split) = {W/256:.0f} steps/epoch at batch 256")
PY
echo "disk: $(du -sh "$IMUPOSER_SHARD_DIR" | cut -f1) in the shard root"
echo "[$(date -Is)] ROMO CONVERT DONE"
