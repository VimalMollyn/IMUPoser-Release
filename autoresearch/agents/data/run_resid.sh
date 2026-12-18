#!/bin/bash
# Team DATA: residual bank from PRISM (subjects 1-4), what the transplant does to a synthetic set, and a 2-step CPU smoke test of the wrapper.
source /mnt/mx500-2/vimal_imuposer/env.sh
A=$B/agents/data; C=$B/imuposer_data/ckpt_six; V=$A/six60v; N=d256x6_noTC_AXdirBE_tok_mounttw10_90k; cd "$REPO" || exit 1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH=$A
until [ -f $A/logs/run_last.done ]; do sleep 20; done
nice -n 10 uv run python $A/resid_bank.py --real "$V/spare2_prism/PRISM_subj00[1-4].pt" --syn "$V/spare2_prismsyn/PRISM_subj00[1-4].pt" --out $A/resid_bank_prism_s1-4.pt > $A/logs/resid_bank.log 2>&1
nice -n 10 uv run python $A/resid_bank.py --real "$V/spare2_prism/PRISM_subj00[1-6].pt" --syn "$V/spare2_prismsyn/PRISM_subj00[1-6].pt" --out $A/resid_bank_prism_all.pt >> $A/logs/resid_bank.log 2>&1
D0='amass/[!T]*.pt,amass/TCD_handMocap.pt,amass/Transitions_mocap.pt,nymeria_xdir/*.pt,bones/*.pt,embody/*.pt'
RESID_BANK=$A/resid_bank_prism_s1-4.pt nice -n 10 uv run python $A/six_imu_resid.py train --data $V --out $A/ckpt/smoke_resid --tok 1 --mount 10,0,0,10,0,0,0,10,0,0,10,0,0,0,0,0,0,0 --steps 2 --bs 32 --T 120 \
   --eval_every 2 --train "$D0" > $A/logs/smoke_resid.log 2>&1
nice -n 10 uv run python $A/resid_check.py > $A/logs/resid_check.log 2>&1
echo RESID DONE >> $A/logs/run_resid.done
