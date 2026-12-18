#!/bin/bash
# Team DATA: per-take analysis of DIP-IMU, PRISM label constants + caches + view directory + start checkpoint, and a 2-step CPU smoke test
# of the proposed training command (not a training run: it only proves that the command line, the view directory and the files load).
source /mnt/mx500-2/vimal_imuposer/env.sh
A=$B/agents/data; C=$B/imuposer_data/ckpt_six; V=$A/six60v; N=d256x6_noTC_AXdirBE_tok_mounttw10_90k; cd "$REPO" || exit 1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH=$A
until [ -f $A/logs/run_more.done ]; do sleep 20; done
nice -n 10 uv run python $A/dip_take.py dip_jt > $A/logs/dip_take.log 2>&1
nice -n 10 uv run python $A/dip_take.py dip_ft >> $A/logs/dip_take.log 2>&1
bash $A/make_view.sh > $A/logs/make_view.log 2>&1
nice -n 10 uv run python "scripts/3. Evaluation/six_probe.py" --ckpt $C/s6_d256x6_noTC_90k/best.pt --data $V --files "spare2_prismsyn/PRISM_subj00[1-4].pt" --max_seqs 200 \
   --save $V/spare2_prismsyn/target_fix.json > $A/logs/prism_probe.log 2>&1
cp $V/spare2_prismsyn/target_fix.json $A/prism_target_fix.json
nice -n 10 uv run python $A/bake_fix.py $A/prism_target_fix.json $V/spare2_prism $V/spare2_prismsyn > $A/logs/prism_bake.log 2>&1
nice -n 10 uv run python "scripts/3. Evaluation/six_probe.py" --ckpt $C/s6_d256x6_noTC_90k/best.pt --data $V --files "spare2_prismsyn/PRISM_subj00[56].pt,spare2_prismsyn/PRISM_subj00[1-4].pt" --max_seqs 200 >> $A/logs/prism_probe.log 2>&1
nice -n 10 uv run python "scripts/2. Train/six_imu.py" cache --data $V --train 'spare2_prism/*.pt,spare2_prismsyn/*.pt' > $A/logs/prism_cache.log 2>&1
nice -n 10 uv run python "scripts/3. Evaluation/six_eval_files.py" --data $V --ckpt base_pre=$C/s6_$N/best.pt,base_jt=$C/jt_$N/last.pt --token amass --files "totalcapture.pt,spare2_prism/PRISM_subj00[56].pt,spare2_prismsyn/PRISM_subj00[56].pt,spare2_prism/PRISM_subj00[1-4].pt" --out $A/eval_prism_base.json > $A/logs/eval_prism_base.log 2>&1
mkdir -p $A/ckpt
nice -n 10 uv run python $A/spare2_init.py $C/s6_$N/best.pt $A/ckpt/s6_${N}_spare2init.pt > $A/logs/spare2_init.log 2>&1
D0='amass/[!T]*.pt,amass/TCD_handMocap.pt,amass/Transitions_mocap.pt,nymeria_xdir/*.pt,bones/*.pt,embody/*.pt'
nice -n 10 uv run python "scripts/2. Train/six_imu.py" train --data $V --out $A/ckpt/smoke_jtP --tok 1 --share dip:0.2,spare2:0.1 --dip_token dip --steps 2 --lr 1e-4 --warmup 100 --bs 32 --T 120 \
   --eval_every 2 --pick last --train "$D0,dip_train.pt,spare2_prism/PRISM_subj00[1-4].pt" --init $A/ckpt/s6_${N}_spare2init.pt > $A/logs/smoke.log 2>&1
echo LAST DONE >> $A/logs/run_last.done
