#!/bin/bash
# Diagnostic (team DATA): how DIP-IMU test responds to the NUMBER OF DIP-IMU TRAIN SUBJECTS in the baseline's joint phase (2, 4, 6 of 8;
# 8 = jt_d256x6_noTC_AXdirBE_tok_mounttw10_90k, 12.13).  Three 7,500-step runs.  Flat from 4 to 8 subjects = more DIP-like adaptation data
# will not move DIP-IMU test either.   P4_dip_curve.sh <gpu>
source /mnt/mx500-2/vimal_imuposer/env.sh
G=${1:?gpu}; A=$B/agents/data; V=$A/six60v; J=$IMUPOSER_DATA_DIR; C=$J/ckpt_six; OUT=${OUTROOT:-$C}; N=d256x6_noTC_AXdirBE_tok_mounttw10_90k
D0='amass/[!T]*.pt,amass/TCD_handMocap.pt,amass/Transitions_mocap.pt,nymeria_xdir/*.pt,bones/*.pt,embody/*.pt'
cd "$REPO" || exit 1
for k in s2 s4 s6; do
  name=jtdip${k}_$N; [ -f $OUT/$name/final.json ] && continue
  CUDA_VISIBLE_DEVICES=$G uv run python "scripts/2. Train/six_imu.py" train --data $V --out $OUT/$name --tok 1 --share dip:0.2 --dip_token dip --steps 7500 --lr 1e-4 \
    --warmup 100 --bs 256 --T 120 --eval_every 1500 --pick last --train "$D0,dip_train_$k.pt" --init $C/s6_$N/best.pt > $J/logs/six/$name.log 2>&1
done
echo "P4 DONE"
