#!/bin/bash
# fig3: RoMo -> PHC+ physics rollouts (Isaac Gym) -> ROMOPHYS_<split>_<idx> training shards. One worker per GPU; workers claim
# shards with an atomic mkdir, so workers can be added on other GPUs at any time.
#   romophys_worker.sh <gpu (nvidia-smi index)> [split=train] [num_envs=1024]
# Per shard: romo_to_phc.py (the clips our kinematic converter kept) -> PHC im_eval with the batch recorder -> romophys_convert.py
# (drops clips the tracker lost or tracked worse than 100 mm, 8 Hz low-pass, our virtual-IMU pipeline). Logs: $P/work/logs/.
B=/mnt/mx500-2/vimal_imuposer; P=$B/physimu
gpu="${1:?gpu}"; split="${2:-train}"; NE="${3:-1024}"
LOCK=$P/work/locks; SH=$B/imuposer_data/shards_processed_imuposer_25fps
mkdir -p "$LOCK" "$P/work/logs" "$B/imuposer_data/romophys_raw"
ulimit -c 0
for fp in "$B"/imuposer_data/raw/romo_smpl/data/${split}-*.parquet; do
  idx=$(basename "$fp" .parquet | cut -d- -f2); name=ROMOPHYS_${split}_$idx; src=$SH/ROMO_${split}_$idx
  [ -f "$src/romo_index.json" ] || continue
  [ -f "$SH/$name/meta.json" ] && continue
  [ -f "$P/work/STOP" ] && { echo "[$(date -Is)] STOP file found, worker on gpu $gpu exits"; exit 0; }
  mkdir "$LOCK/$name" 2>/dev/null || continue
  log=$P/work/logs/$name.log; t0=$(date +%s)
  (
    source "$P/env_phys.sh"; cd "$P/PHC" || exit 1
    python "$P/work/romo_to_phc.py" "$fp" "$src/romo_index.json" "$P/work/tmp_$name.pkl" > "$log" 2>&1 || exit 2
    rm -rf "$P/work/dump_$name"
    CUDA_VISIBLE_DEVICES=$gpu PHC_DUMP_DIR="$P/work/dump_$name" PHC_NUM_JOBS=12 timeout 3600 python phc/run_hydra.py learning=im_mcp_big \
      exp_name=phc_comp_3 env=env_im_getup_mcp robot=smpl_humanoid env.zero_out_far=False robot.real_weight_porpotion_boxes=False env.num_prim=3 \
      env.motion_file="$P/work/tmp_$name.pkl" "env.models=['output/HumanoidIm/phc_3/Humanoid.pth']" env.num_envs=$NE headless=True im_eval=True \
      epoch=-1 test=True >> "$log" 2>&1
    [ -f "$P/work/dump_$name/summary.json" ] || exit 3
  )
  rc=$?
  if [ $rc -ne 0 ]; then
    echo "[$(date -Is)] FAIL $name (tracking stage, code $rc)"; rm -rf "$P/work/dump_$name" "$P/work/tmp_$name.pkl"; continue
  fi
  (
    source "$B/env.sh"; cd "$REPO" || exit 1
    uv run python "scripts/1. Preprocessing/romophys_convert.py" --dump_dir "$P/work/dump_$name" --name "$name" --index "$src/romo_index.json" \
      --max_mpjpe 100 --raw_out "$B/imuposer_data/romophys_raw/${split}_$idx.npz" >> "$log" 2>&1
  ) || echo "[$(date -Is)] FAIL $name (convert stage)"
  rm -rf "$P/work/dump_$name" "$P/work/tmp_$name.pkl"
  echo "[$(date -Is)] gpu $gpu $(( $(date +%s) - t0 ))s | $(grep -a "^$name:" "$log" | tail -n 1 | cut -c1-230)"
done
echo "[$(date -Is)] WORKER DONE gpu $gpu split $split"
