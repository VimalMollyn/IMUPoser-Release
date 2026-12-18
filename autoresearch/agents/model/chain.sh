#!/bin/bash
# fig3: one screening chain with the trainer copy of this folder ($B/agents/model/six_imu.py) on one GPU: pretraining, standard
# fine-tune, joint training.  Stages, arguments, names and output places are those of tools/q_chain.sh + tools/six_run.sh
# (run dir $IMUPOSER_DATA_DIR/ckpt_six/{s6,ft,jt}_<name>, log logs/six/<same>.log, a finished stage is skipped), so the three
# numbers compare directly with s6 / ft / jt_d256x6_noTC_AXdirBE_tok_mounttw10_90k.
#
#   chain.sh <gpu> <name> "<pretraining args>" ["<extra training globs>"] ["<pretraining share>"] ["<joint-phase share>"]
#
# Training data: AMASS without TotalCapture + measured Nymeria + BONES-SEED + Embody 3D (the baseline's 950 h), plus the extra
# globs.  Shares (--share) default to none in pretraining and dip:0.2 in the joint phase, as in the baseline.
# A dry run on the CPU inside the team folder: CK=... LG=... DATA=... PRE=2 FTS=2 JTS=2 BS=16 chain.sh "" <name> "<args>"
source /mnt/mx500-2/vimal_imuposer/env.sh                         # the interpreter below is the one "uv run python" starts for the other chains
ulimit -Sn "$(ulimit -Hn)"                                        # uv run raises the open-file limit like this; without it the ~2,500 memory-mapped caches fail at 1,024
gpu=$1; N=${2:?name}; M=${3:?pretraining args}; X=$4; PS=$5; JS=${6:-dip:0.2}
J=$IMUPOSER_DATA_DIR; S=$B/agents/model/six_imu.py; CK=${CK:-$J/ckpt_six}; LG=${LG:-$J/logs/six}; DATA=${DATA:-$J/six60}
PRE=${PRE:-90000}; FTS=${FTS:-1500}; JTS=${JTS:-7500}; BS=${BS:-256}
D='amass/[!T]*.pt,amass/TCD_handMocap.pt,amass/Transitions_mocap.pt,nymeria_xdir/*.pt,bones/*.pt,embody/*.pt'; [ -n "$X" ] && D="$D,$X"
P=$CK/s6_$N/best.pt
cd "$REPO" || exit 1; mkdir -p "$LG" "$CK"; set -f                # the globs go to the trainer as written
run() {
  name=$1; shift
  [ -f "$CK/$name/final.json" ] && { echo "skip $name (done)"; return 0; }
  CUDA_VISIBLE_DEVICES="$gpu" "$REPO/.venv/bin/python" "$S" train --data "$DATA" --out "$CK/$name" "$@" > "$LG/$name.log" 2>&1
  [ -f "$CK/$name/final.json" ] || { echo "SIX CHAIN STOPPED gpu $gpu: $name did not finish" >> "$LG/chain_gpu$gpu.log"; exit 1; }
}
# shellcheck disable=SC2086
run "s6_$N" $M --tok 1 --train "$D" ${PS:+--share $PS} --steps "$PRE" --bs "$BS" --T 120 --eval_every $((PRE < 5000 ? PRE : 5000))
run "ft_$N" --train dip_train.pt --steps "$FTS" --lr 1e-4 --warmup 100 --bs "$BS" --T 120 --eval_every $((FTS < 250 ? FTS : 250)) --pick last --tok 1 --token_as amass --init "$P"
run "jt_$N" --tok 1 --share "$JS" --dip_token dip --steps "$JTS" --lr 1e-4 --warmup 100 --bs "$BS" --T 120 --eval_every $((JTS < 1500 ? JTS : 1500)) --pick last --train "$D,dip_train.pt" --init "$P"
echo "SIX CHAIN DONE gpu $gpu ($N)" >> "$LG/chain_gpu$gpu.log"
