#!/bin/bash
# fig3: download RoMo-SMPL (399 parquet shards, ~43 GB) straight from Hugging Face. Resumable, 8 parallel,
# every file checked against the size the tree API reports. Log: $B/imuposer_data/logs/romo_download.log
set -u
source /mnt/mx500-2/vimal_imuposer/env.sh
OUT="$ROMO_DIR"; LIST="$B/imuposer_data/logs/romo_files.tsv"
mkdir -p "$OUT"
curl -sL --max-time 60 "https://huggingface.co/api/datasets/RoMoDataset/RoMo-SMPL/tree/main/data?limit=1000" -o "$B/imuposer_data/logs/romo_tree.json"
python3 -I -c "
import json,sys
t=json.load(open(sys.argv[1]))
for e in sorted(t,key=lambda e:e['path']):
    if e['type']=='file' and e['path'].endswith('.parquet'): print(e['path'].split('/')[-1], e['size'], sep='\t')
" "$B/imuposer_data/logs/romo_tree.json" > "$LIST"
echo "[$(date -Is)] $(wc -l < "$LIST") files listed"
fetch() {
  f="$1"; want="$2"; p="$OUT/$f"
  have=$(stat -c %s "$p" 2>/dev/null || echo 0)
  [ "$have" = "$want" ] && return 0
  curl -sL -C - --retry 5 --retry-delay 10 --max-time 3600 -o "$p" "https://huggingface.co/datasets/RoMoDataset/RoMo-SMPL/resolve/main/data/$f"
}
export -f fetch; export OUT
for pass in 1 2; do
  awk -F'\t' '{print $1" "$2}' "$LIST" | xargs -P 8 -n 2 bash -c 'fetch "$0" "$1"'
done
ok=0; bad=0
while IFS=$'\t' read -r f want; do
  have=$(stat -c %s "$OUT/$f" 2>/dev/null || echo 0)
  if [ "$have" = "$want" ]; then ok=$((ok+1)); else bad=$((bad+1)); echo "INCOMPLETE $f have=$have want=$want"; fi
done < "$LIST"
echo "[$(date -Is)] ROMO DOWNLOAD DONE: $ok complete, $bad incomplete, $(du -sh "$OUT" | cut -f1) on disk"
