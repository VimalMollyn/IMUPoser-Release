#!/bin/bash
# Team DATA: token probe (is real-sensor competence tied to the dataset vector?) and nearest-neighbour / classifier analysis. Waits for run_prism.sh.
source /mnt/mx500-2/vimal_imuposer/env.sh
A=$B/agents/data; C=$B/imuposer_data/ckpt_six; cd "$REPO" || exit 1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH=$A
until [ -f $A/logs/run_prism.done ]; do sleep 20; done
for m in AXdir AXdsyn AXdir_s2 AXdsyn_s2; do
  case $m in *_s2) run=s6_d256x6_noTC_${m%_s2}_tok_90k_s2;; *) run=s6_d256x6_noTC_${m}_tok_90k;; esac
  [ -f $C/$run/best.pt ] || { echo "missing $run"; continue; }
  for t in amass nymeria; do
    nice -n 10 uv run python $A/oracle_inputs.py --ckpt $C/$run/best.pt --token $t --test tc --tag tok_${m}_$t --variants real,oracle_both
  done
done > $A/logs/token_probe.log 2>&1
N=d256x6_noTC_AXdirBE_tok_mounttw10_90k
nice -n 10 uv run python $A/oracle_inputs.py --ckpt $C/s6_$N/best.pt --token nymeria --test tc --tag tc_pre_nym --variants real,oracle_ori,syn_acc,oracle_both >> $A/logs/token_probe.log 2>&1
nice -n 10 uv run python $A/subj_const.py tok_AXdir_amass tok_AXdsyn_amass tok_AXdir_nymeria tok_AXdsyn_nymeria tok_AXdir_s2_amass tok_AXdsyn_s2_amass tok_AXdir_s2_nymeria tok_AXdsyn_s2_nymeria tc_pre_nym > $A/logs/token_probe_const.log 2>&1
nice -n 10 uv run python $A/nn_cover.py > $A/logs/nn_cover.log 2>&1
echo MORE DONE >> $A/logs/run_more.done
