#!/bin/bash
# Team DATA: convert PRISM to the six-sensor layout (CPU), then look at it with the baseline model.
source /mnt/mx500-2/vimal_imuposer/env.sh
A=$B/agents/data; C=$B/imuposer_data/ckpt_six; N=d256x6_noTC_AXdirBE_tok_mounttw10_90k; mkdir -p $A/logs $A/six60v; cd "$REPO" || exit 1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH=$A
nice -n 10 uv run python $A/hinge_noise.py > $A/logs/hinge_noise.log 2>&1
nice -n 10 uv run python $A/subj_const.py dip_jt tc_pre > $A/logs/subj_const2.log 2>&1
nice -n 10 uv run python $A/prism_six_convert.py > $A/logs/prism_convert.log 2>&1
nice -n 10 uv run python $A/oracle_inputs.py --ckpt $C/s6_$N/best.pt --token amass --file "$A/six60v/spare2_prism/*.pt" --tag prism_pre > $A/logs/oracle_prism.log 2>&1
nice -n 10 uv run python $A/oracle_inputs.py --ckpt $C/s6_$N/best.pt --token nymeria --file "$A/six60v/spare2_prism/*.pt" --tag prism_pre_nym --variants real,oracle_both >> $A/logs/oracle_prism.log 2>&1
nice -n 10 uv run python $A/mount_structure.py --only "prism=$A/six60v/spare2_prism/*.pt" > $A/logs/mount_structure_prism.log 2>&1
nice -n 10 uv run python $A/subj_const.py prism_pre > $A/logs/subj_const_prism.log 2>&1
echo PRISM CHAIN DONE >> $A/logs/run_prism.done
