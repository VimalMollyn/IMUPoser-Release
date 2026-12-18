#!/bin/bash
# Proposal 2 (team DATA): the 4.8 M baseline recipe, pretraining with PRISM's MEASURED sensor-against-optical-label residuals transplanted
# onto half of the synthetic windows (six_imu_resid.py; bank from PRISM subjects 1-4 only; orientation residual x1, acceleration x0.5:
# at that scale the frozen baseline scores the synthetic AMASS copy of TotalCapture 11.03, as it scores the real TotalCapture 11.09), then the standard fine-tune and joint phase
# with the unchanged trainer.  Everything else identical to s6/ft/jt_d256x6_noTC_AXdirBE_tok_mounttw10_90k (TotalCapture 11.14 over two
# seeds, DIP-IMU test 12.36 fine-tuned / 12.15 joint).  ~ the baseline chain's time on one GPU (the transplant runs on the CPU in batch()).
#   P2_resid_transplant.sh <gpu> [seed, default 1]
source /mnt/mx500-2/vimal_imuposer/env.sh
G=${1:?gpu}; SEED=${2:-1}; A=$B/agents/data; V=$A/six60v; J=$IMUPOSER_DATA_DIR; OUT=${OUTROOT:-$J/ckpt_six}
S=""; [ "$SEED" != 1 ] && S=_s$SEED; N=d256x6_noTC_AXdirBE_tok_mounttw10_residP_90k$S
D0='amass/[!T]*.pt,amass/TCD_handMocap.pt,amass/Transitions_mocap.pt,nymeria_xdir/*.pt,bones/*.pt,embody/*.pt'
cd "$REPO" || exit 1; mkdir -p $J/logs/six
[ -f $OUT/s6_$N/final.json ] || RESID_BANK=$A/resid_bank_prism_s1-4.pt RESID_GROUPS=amass,bones,embody RESID_P=0.5 RESID_K=0.5 CUDA_VISIBLE_DEVICES=$G \
  uv run python $A/six_imu_resid.py train --data $V --out $OUT/s6_$N --seed $SEED --d 256 --layers 6 --mount 10,0,0,10,0,0,0,10,0,0,10,0,0,0,0,0,0,0 \
  --tok 1 --train "$D0" --steps 90000 --bs 256 --T 120 --eval_every 5000 > $J/logs/six/s6_$N.log 2>&1
[ -f $OUT/s6_$N/final.json ] || { echo "P2: pretraining did not finish"; exit 1; }
P=$OUT/s6_$N/best.pt
[ -f $OUT/ft_$N/final.json ] || CUDA_VISIBLE_DEVICES=$G uv run python "scripts/2. Train/six_imu.py" train --data $V --out $OUT/ft_$N --seed $SEED --train dip_train.pt --steps 1500 --lr 1e-4 \
  --warmup 100 --bs 256 --T 120 --eval_every 250 --pick last --tok 1 --token_as amass --init $P > $J/logs/six/ft_$N.log 2>&1
[ -f $OUT/jt_$N/final.json ] || CUDA_VISIBLE_DEVICES=$G uv run python "scripts/2. Train/six_imu.py" train --data $V --out $OUT/jt_$N --seed $SEED --tok 1 --share dip:0.2 --dip_token dip \
  --steps 7500 --lr 1e-4 --warmup 100 --bs 256 --T 120 --eval_every 1500 --pick last --train "$D0,dip_train.pt" --init $P > $J/logs/six/jt_$N.log 2>&1
# held-out PRISM subjects 5-6 (real sensors) and the public Xsens hold-out, pretrained model, against the baseline's two seeds
C=$J/ckpt_six; B0=d256x6_noTC_AXdirBE_tok_mounttw10_90k
CUDA_VISIBLE_DEVICES=$G uv run python "scripts/3. Evaluation/six_eval_files.py" --data $V --ckpt "base=$C/s6_$B0/best.pt,base_s2=$C/s6_${B0}_s2/best.pt,resid=$OUT/s6_$N/best.pt" \
  --token amass --files "spare2_prism/PRISM_subj00[56].pt,totalcapture.pt" --out $A/eval_P2$S.json > $J/logs/six/eval_P2$S.log 2>&1
echo "P2 DONE (also run tools/xsens_heldout_eval.sh <gpu> heldout_eval_residP s6_$N for the public Xsens hold-out)"
