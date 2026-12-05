#!/bin/bash
# 4 Dec: mounting diagnostic on four models, one after another on one GPU (small jobs beside training runs).  usage: mount_oracle_batch.sh <gpu>
source /mnt/mx500-2/vimal_imuposer/env.sh; J=$IMUPOSER_DATA_DIR; O=$J/mount_oracle; mkdir -p $O; cd $REPO || exit 1
run() { name=$1; shift; CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python "scripts/3. Evaluation/six_mount_oracle.py" --data $J/six60 --out $O/$name.json "$@" > $J/logs/six/mount_oracle_$name.out 2>&1; }
GPU=${1:?gpu}
run s6_d256x6_noTC_ANBE_tok_90k --ckpt $J/ckpt_six/s6_d256x6_noTC_ANBE_tok_90k/best.pt --sets tc --across 1
run s6_d256x6_noTC_90k          --ckpt $J/ckpt_six/s6_d256x6_noTC_90k/best.pt          --sets tc --across 1
run jt_d256x6_noTC_ANBE_tok_90k_dip --ckpt $J/ckpt_six/jt_d256x6_noTC_ANBE_tok_90k/last.pt --sets dip --token dip
run jt_d256x6_noTC_ANBE_tok_90k_tc  --ckpt $J/ckpt_six/jt_d256x6_noTC_ANBE_tok_90k/last.pt --sets tc --token amass --across 1
run s6_d768x8_noTC_ANBE_tok_90k --ckpt $J/ckpt_six/s6_d768x8_noTC_ANBE_tok_90k/best.pt --sets tc --across 1 --bs 32 --mem 0.3
echo "MOUNT ORACLE BATCH DONE" >> $J/logs/six/mount_oracle_batch.log
