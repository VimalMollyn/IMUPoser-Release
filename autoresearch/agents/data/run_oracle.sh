#!/bin/bash
# Team DATA: oracle-input ladder of the baseline 4.8 M recipe on CPU (16 threads, niced). Logs: $B/agents/data/logs/oracle.log
source /mnt/mx500-2/vimal_imuposer/env.sh
A=$B/agents/data; C=$B/imuposer_data/ckpt_six; N=d256x6_noTC_AXdirBE_tok_mounttw10_90k; mkdir -p $A/logs
cd "$REPO" || exit 1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH=$A
run() { nice -n 10 uv run python $A/oracle_inputs.py "$@"; }
run --ckpt $C/s6_$N/best.pt --token amass --test tc  --tag tc_pre
run --ckpt $C/jt_$N/last.pt --token dip   --test dip --tag dip_jt
run --ckpt $C/ft_$N/last.pt --token amass --test dip --tag dip_ft --variants real,subjconst,oracle_ori,syn_acc,smooth_acc,zero_acc,oracle_both
run --ckpt $C/jt_$N/last.pt --token amass --test tc  --tag tc_jt --variants real,subjconst,oracle_ori,syn_acc,oracle_both
run --ckpt $C/s6_$N/best.pt --token amass --file amass/TotalCapture.pt --tag amassTC_pre --variants real
run --ckpt $C/s6_$N/best.pt --token nymeria --test dip --tag dip_pre_nym --variants real,oracle_ori,syn_acc,oracle_both
echo ALL ORACLE DONE
