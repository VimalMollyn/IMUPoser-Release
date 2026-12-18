#!/bin/bash
# Proposal 1 (team DATA): joint phase of the 4.8 M baseline with PRISM's REAL six sensors (optical-motion-capture labels) as a third
# share next to DIP-IMU train, against the same with PRISM's synthetic twin (same clips, sensors synthesised from the labels).
# Comparable with jt_d256x6_noTC_AXdirBE_tok_mounttw10_90k (DIP-IMU test 12.13, TotalCapture after joint 11.42): same start weights
# (copy whose unused `spare2` vector starts as the AMASS vector), same 7,500 steps / lr / DIP share; only PRISM subjects 1-4 added
# (subjects 5-6 = 0.89 h held out for evaluation).  One GPU, two runs back to back (~2 x the baseline's joint phase), then one evaluation.
#   P1_prism_joint.sh <gpu>          (OUTROOT=<dir> to write the runs somewhere else than ckpt_six)
source /mnt/mx500-2/vimal_imuposer/env.sh
G=${1:?gpu}; A=$B/agents/data; V=$A/six60v; J=$IMUPOSER_DATA_DIR; C=$J/ckpt_six; OUT=${OUTROOT:-$C}; N=d256x6_noTC_AXdirBE_tok_mounttw10_90k
D0='amass/[!T]*.pt,amass/TCD_handMocap.pt,amass/Transitions_mocap.pt,nymeria_xdir/*.pt,bones/*.pt,embody/*.pt'; INIT=$A/ckpt/s6_${N}_spare2init.pt
cd "$REPO" || exit 1; mkdir -p $J/logs/six
for arm in prism prismsyn; do
  name=jtP${arm#prism}_${N}; name=${name/jtP_/jtPreal_}
  [ -f $OUT/$name/final.json ] && continue
  CUDA_VISIBLE_DEVICES=$G uv run python "scripts/2. Train/six_imu.py" train --data $V --out $OUT/$name --tok 1 --share dip:0.2,spare2:0.1 --dip_token dip \
    --steps 7500 --lr 1e-4 --warmup 100 --bs 256 --T 120 --eval_every 1500 --pick last \
    --train "$D0,dip_train.pt,spare2_${arm}/PRISM_subj00[1-4].pt" --init $INIT > $J/logs/six/$name.log 2>&1
  [ -f $OUT/$name/final.json ] || { echo "P1: $name did not finish"; exit 1; }
done
# TotalCapture, held-out PRISM subjects (real sensors) and DIP-IMU test, each asked with the AMASS, the PRISM (spare2) and the Nymeria vector
CUDA_VISIBLE_DEVICES=$G uv run python "scripts/3. Evaluation/six_eval_files.py" --data $V --mesh 1 \
  --ckpt "base=$C/jt_$N/last.pt,real=$OUT/jtPreal_$N/last.pt,syn=$OUT/jtPsyn_$N/last.pt" --token amass,spare2,nymeria,dip \
  --files "totalcapture.pt,dip_test.pt,spare2_prism/PRISM_subj00[56].pt" --out $A/eval_P1.json > $J/logs/six/eval_P1.log 2>&1
echo "P1 DONE"
