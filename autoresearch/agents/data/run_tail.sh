#!/bin/bash
# Team DATA: last small checks. Per-take output constants on DIP-IMU TRAIN takes with a model that never saw DIP-IMU (pretrained, Nymeria vector).
source /mnt/mx500-2/vimal_imuposer/env.sh
A=$B/agents/data; C=$B/imuposer_data/ckpt_six; N=d256x6_noTC_AXdirBE_tok_mounttw10_90k; cd "$REPO" || exit 1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH=$A
until [ -f $A/logs/run_resid.done ]; do sleep 20; done
nice -n 10 uv run python $A/oracle_inputs.py --ckpt $C/s6_$N/best.pt --token nymeria --file dip_train.pt --tag diptrain_pre_nym --variants real > $A/logs/diptrain.log 2>&1
nice -n 10 uv run python $A/oracle_inputs.py --ckpt $C/s6_$N/best.pt --token nymeria --test dip --tag diptest_pre_nym --variants real >> $A/logs/diptrain.log 2>&1
nice -n 10 uv run python $A/take_consts.py diptrain_pre_nym diptest_pre_nym dip_jt tc_pre > $A/logs/take_consts_all.log 2>&1
nice -n 10 uv run python $A/take_half.py diptrain_pre_nym diptest_pre_nym prism_pre >> $A/logs/take_consts_all.log 2>&1
nice -n 10 uv run python $A/subj_const.py diptrain_pre_nym >> $A/logs/take_consts_all.log 2>&1
echo TAIL DONE >> $A/logs/run_tail.done
