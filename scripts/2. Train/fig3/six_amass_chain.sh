#!/bin/bash
# An AMASS-only chain (no dataset vectors in pretraining, as the AMASS arms of the study): pretraining 90,000 steps, fine-tune, joint training.
#   q_amass.sh <gpu> <name without s6_/ft_/jt_> "<extra train args for the pretraining run, e.g. --mount 8,8,4.5,4.5,2.5,1.5>" [log to wait for]
B=/mnt/mx500-2/vimal_imuposer; J=$B/imuposer_data
gpu=${1:?gpu}; N=${2:?name}; X=$3; wait_log=$4
D='amass/[!T]*.pt,amass/TCD_handMocap.pt,amass/Transitions_mocap.pt'; P=$J/ckpt_six/s6_$N/best.pt
run=(bash $B/tools/six_run.sh $gpu
 "s6_$N|--d 256 --layers 6 $X --train $D --steps 90000 --bs 256 --T 120 --eval_every 5000"
 "ft_$N|--train dip_train.pt --steps 1500 --lr 1e-4 --warmup 100 --bs 256 --T 120 --eval_every 250 --pick last --init $P"
 "jt_$N|--tok 1 --share dip:0.2 --dip_token dip --steps 7500 --lr 1e-4 --warmup 100 --bs 256 --T 120 --eval_every 1500 --pick last --train $D,dip_train.pt --init $P")
cd $B || exit 1
if [ -n "$wait_log" ]; then exec bash $B/tools/after_log.sh "$wait_log" "SIX TRAIN DONE" "${run[@]}"; else exec "${run[@]}"; fi
