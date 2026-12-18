#!/bin/bash
# Proposal 3 (team DATA): the baseline's joint phase with DIP-IMU train whose per-take upper-arm / upper-leg / collar label offsets have
# been replaced by their mean (dip_denoise.py -> six60v/dip_train_dn.pt, group "dip").  Same start weights and settings as
# jt_d256x6_noTC_AXdirBE_tok_mounttw10_90k (DIP-IMU test 12.13); the joint-phase seed is worth ~0.04 deg, so one run is readable.
#   P3_dip_denoise.sh <gpu>
source /mnt/mx500-2/vimal_imuposer/env.sh
G=${1:?gpu}; A=$B/agents/data; V=$A/six60v; J=$IMUPOSER_DATA_DIR; C=$J/ckpt_six; OUT=${OUTROOT:-$C}; N=d256x6_noTC_AXdirBE_tok_mounttw10_90k
D0='amass/[!T]*.pt,amass/TCD_handMocap.pt,amass/Transitions_mocap.pt,nymeria_xdir/*.pt,bones/*.pt,embody/*.pt'
cd "$REPO" || exit 1
[ -f $V/dip_train_dn.pt ] || CUDA_VISIBLE_DEVICES="" PYTHONPATH=$A uv run python $A/dip_denoise.py > $J/logs/six/dip_denoise.log 2>&1
CUDA_VISIBLE_DEVICES=$G uv run python "scripts/2. Train/six_imu.py" cache --data $V --train dip_train_dn.pt > /dev/null 2>&1
name=jtdn_$N
[ -f $OUT/$name/final.json ] || CUDA_VISIBLE_DEVICES=$G uv run python "scripts/2. Train/six_imu.py" train --data $V --out $OUT/$name --tok 1 --share dip:0.2 --dip_token dip --steps 7500 \
  --lr 1e-4 --warmup 100 --bs 256 --T 120 --eval_every 1500 --pick last --train "$D0,dip_train_dn.pt" --init $C/s6_$N/best.pt > $J/logs/six/$name.log 2>&1
echo "P3 DONE"
