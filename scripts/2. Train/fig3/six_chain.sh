#!/bin/bash
# A token-model chain of the 6-IMU study on one GPU: pretraining (90,000 steps), standard fine-tune, joint training.
#   q_chain.sh <gpu> <name without s6_/ft_/jt_> "<model args>" <data: N | NB | NBE | NBER (added to AMASS without TotalCapture),
#              or literal globs relative to six60, e.g. 'nymeria/Nymeria_00_*.pt'> <accum> [log to wait for]
# e.g. q_chain.sh 4 d384x6_noTC_ANBE_tok_causal_90k "--d 384 --layers 6 --causal 1" NBE 2
B=/mnt/mx500-2/vimal_imuposer; J=$B/imuposer_data
gpu=${1:?gpu}; N=${2:?name}; M=${3:?model args}; set=${4:?data}; acc=${5:?accum}; wait_log=$6
D='amass/[!T]*.pt,amass/TCD_handMocap.pt,amass/Transitions_mocap.pt'
case "$set" in
  */*) D="$D,$set" ;;                                             # literal globs
  *) case "$set" in *N*) D="$D,nymeria/*.pt";; esac; case "$set" in *B*) D="$D,bones/*.pt";; esac
     case "$set" in *E*) D="$D,embody/*.pt";; esac; case "$set" in *R*) D="$D,romo/*.pt";; esac ;;
esac
P=$J/ckpt_six/s6_$N/best.pt; A=""; [ "$acc" != 1 ] && A="--accum $acc"
run=(bash $B/tools/six_run.sh $gpu
 "s6_$N|$M --tok 1 --train $D --steps 90000 --bs 256 $A --T 120 --eval_every 5000"
 "ft_$N|--train dip_train.pt --steps 1500 --lr 1e-4 --warmup 100 --bs 256 $A --T 120 --eval_every 250 --pick last --tok 1 --token_as amass --init $P"
 "jt_$N|--tok 1 --share dip:0.2 --dip_token dip --steps 7500 --lr 1e-4 --warmup 100 --bs 256 $A --T 120 --eval_every 1500 --pick last --train $D,dip_train.pt --init $P")
cd $B || exit 1
if [ -n "$wait_log" ]; then exec bash $B/tools/after_log.sh "$wait_log" "SIX TRAIN DONE" "${run[@]}"; else exec "${run[@]}"; fi
