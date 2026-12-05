#!/bin/bash
# 5 Dec: the 4.8 M recipe with synthetic forearm sensors that carry the wrist's twist (--wtwist 1), then fine-tune and joint training.
#   q_wtwist.sh <gpu> amass|mix      amass: AMASS without TotalCapture's motions, no tokens (partner: s6_d256x6_noTC_90k)
#                                    mix:   918 h with tokens                         (partner: s6_d256x6_noTC_ANBE_tok_90k)
B=/mnt/mx500-2/vimal_imuposer; J=$B/imuposer_data
D='amass/[!T]*.pt,amass/TCD_handMocap.pt,amass/Transitions_mocap.pt'
case "${2:?amass|mix}" in
  amass) N=d256x6_noTC_wtwist_90k; TOK=""; FT="" ;;
  mix)   N=d256x6_noTC_ANBE_tok_wtwist_90k; TOK="--tok 1"; FT="--tok 1 --token_as amass"; D="$D,nymeria/*.pt,bones/*.pt,embody/*.pt" ;;
esac
P=$J/ckpt_six/s6_$N/best.pt
cd $B && exec bash $B/tools/six_run.sh ${1:?gpu} \
 "s6_$N|--d 256 --layers 6 --wtwist 1 $TOK --train $D --steps 90000 --bs 256 --T 120 --eval_every 5000" \
 "ft_$N|--train dip_train.pt --steps 1500 --lr 1e-4 --warmup 100 --bs 256 --T 120 --eval_every 250 --pick last --wtwist 1 $FT --init $P" \
 "jt_$N|--tok 1 --share dip:0.2 --dip_token dip --steps 7500 --lr 1e-4 --warmup 100 --bs 256 --T 120 --eval_every 1500 --pick last --wtwist 1 --train $D,dip_train.pt --init $P"
