#!/bin/bash
# Joint training of a mounting-rotation model WITH the rotations kept on the synthetic part (real DIP-IMU windows untouched).
#   q_jt_mount.sh <gpu> <pretraining run name without s6_> "<mount sizes>" <data: NBE ...> [log to wait for]      -> jt_<name>_m
B=/mnt/mx500-2/vimal_imuposer; J=$B/imuposer_data
gpu=${1:?gpu}; N=${2:?name}; MS=${3:?mount}; set=${4:?data}; wait_log=$5
D='amass/[!T]*.pt,amass/TCD_handMocap.pt,amass/Transitions_mocap.pt'
case "$set" in *N*) D="$D,nymeria/*.pt";; esac; case "$set" in *B*) D="$D,bones/*.pt";; esac
case "$set" in *E*) D="$D,embody/*.pt";; esac; case "$set" in *R*) D="$D,romo/*.pt";; esac
run=(bash $B/tools/six_run.sh $gpu "jt_${N}_m|--tok 1 --share dip:0.2 --dip_token dip --steps 7500 --lr 1e-4 --warmup 100 --bs 256 --T 120 --eval_every 1500 --pick last --mount $MS --train $D,dip_train.pt --init $J/ckpt_six/s6_$N/best.pt")
cd $B || exit 1
if [ -n "$wait_log" ]; then exec bash $B/tools/after_log.sh "$wait_log" "SIX TRAIN DONE" "${run[@]}"; else exec "${run[@]}"; fi
