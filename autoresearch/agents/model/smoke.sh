#!/bin/bash
# fig3, CPU only: smoke test of autoresearch/agents/model/six_imu.py (copy kept in $B/agents/model/).
# A tiny model (d 64 x 3 layers), 6 optimisation steps, a private data folder of links to two small AMASS files, one Nymeria
# clip with its synthetic twin, DIP-IMU train, and two-sequence cuts of the two test sets.  Writes only under $B/agents/model/.
#   bash smoke.sh            (about 3 minutes, 8 threads, niced)
source /mnt/mx500-2/vimal_imuposer/env.sh
A=$B/agents/model; D=$A/data; O=$A/out; PY=$REPO/.venv/bin/python; NEW=$A/six_imu.py; OLD="$REPO/scripts/2. Train/six_imu.py"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
cd "$REPO" || exit 1
rm -rf "$O"; mkdir -p "$O"
M="--d 64 --layers 3 --heads 2 --mount 10,0,0,10,0,0,0,10,0,0,10,0,0,0,0,0,0,0 --tok 1 --steps 6 --eval_every 3 --bs 16 --T 120 --warmup 2"
TR="amass/*.pt,nymeria_xdir/*.pt"
FT="--train dip_train.pt --steps 4 --lr 1e-4 --warmup 2 --bs 16 --T 120 --eval_every 2 --pick last --tok 1 --token_as amass"
JT="--tok 1 --share dip:0.2 --dip_token dip --steps 4 --lr 1e-4 --warmup 2 --bs 16 --T 120 --eval_every 2 --pick last"
run() { name=$1; script=$2; shift 2; nice -n 19 "$PY" "$script" train --data "$D" --out "$O/$name" "$@" > "$O/$name.log" 2>&1 || { echo "FAILED $name"; tail -5 "$O/$name.log"; exit 1; }
        grep -E "^step|SIX TRAIN DONE" "$O/$name.log" | sed "s/^/  [$name] /"; }
ev() { name=$1; shift; echo "  [eval $name $*] $(nice -n 19 "$PY" "$NEW" eval --data "$D" --ckpt "$O/$name/last.pt" --mesh 0 "$@" 2>&1 | grep -E '^(dip|tc) ' | cut -c1-60 | tr '\n' ' ')"; }

echo "== unit checks"; nice -n 19 "$PY" "$A/checks.py" "$OLD" "$NEW" "$D" || exit 1

echo "== A  default path: original file against the copy, same arguments and seed"
run base_old "$OLD" $M --train "$TR"; run base_new "$NEW" $M --train "$TR"
"$PY" - "$O" <<'EOF'
import json, sys, torch
O = sys.argv[1]; a, b = (torch.load(f"{O}/{n}/last.pt", map_location="cpu")["state_dict"] for n in ("base_old", "base_new"))
la, lb = ([{k: v for k, v in json.loads(l).items() if k != "sec"} for l in open(f"{O}/{n}/log.jsonl")] for n in ("base_old", "base_new"))
fa, fb = ({k: v for k, v in json.load(open(f"{O}/{n}/final.json")).items() if k != "sec"} for n in ("base_old", "base_new"))
ma, mb = (open(f"{O}/{n}/meta.json").read() for n in ("base_old", "base_new"))
print("  weights after 6 steps identical:", list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a), "| log.jsonl identical:", la == lb, "| final.json identical:", fa == fb, "| meta.json identical:", ma == mb)
EOF

echo "== B  --ctx 4 (recording-level context): pretrain, fine-tune, joint, evaluation with and without the recording summary"
run ctx "$NEW" $M --ctx 4 --train "$TR"
run ctx_ft "$NEW" $FT --init "$O/ctx/last.pt"; run ctx_jt "$NEW" $JT --train "$TR,dip_train.pt" --init "$O/ctx/last.pt"
ev ctx --ctx_eval seq; ev ctx --ctx_eval win; ev ctx_jt --token dip

echo "== C  --stok 1 (sensor-kind vector; Nymeria measured + synthetic twin at Nymeria's usual share): pretrain, fine-tune, joint, evaluation asked both ways"
run stok "$NEW" $M --stok 1 --share nymeria:0.278 --train "$TR,nymeria_xdsyn/*.pt"
run stok_ft "$NEW" $FT --init "$O/stok/last.pt"; run stok_jt "$NEW" $JT --train "$TR,nymeria_xdsyn/*.pt,dip_train.pt" --init "$O/stok/last.pt"
ev stok --sensor real; ev stok --sensor syn; ev stok_jt --token dip --sensor real

echo "== D  --loss geo (angle loss): pretrain, fine-tune, joint"
run geo "$NEW" $M --loss geo --train "$TR"
run geo_ft "$NEW" $FT --init "$O/geo/last.pt"; run geo_jt "$NEW" $JT --train "$TR,dip_train.pt" --init "$O/geo/last.pt"
ev geo

echo "== E  all three together"
run all "$NEW" $M --ctx 4 --stok 1 --loss geo --share nymeria:0.278 --train "$TR,nymeria_xdsyn/*.pt"
"$PY" - "$O" <<'EOF'
import json, sys
O = sys.argv[1]
for n in ("ctx", "ctx_ft", "ctx_jt", "stok", "stok_jt", "geo", "geo_ft", "all"):
    f = json.load(open(f"{O}/{n}/final.json")); print(f"  final.json {n:8s} cfg {({k: v for k, v in f['cfg'].items() if k in ('ctx', 'ctx_at', 'stok', 'loss', 'geo_delta')})} params {f['params']} stok {f.get('stok')} ctx {f.get('ctx')} loss {f.get('loss')} measured_files {f.get('measured_files')} dip sip {f['dip']['sip']:.2f} tc sip {f['tc']['sip']:.2f}")
EOF
echo "SMOKE DONE"
