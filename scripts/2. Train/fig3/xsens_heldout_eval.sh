#!/bin/bash
# fig3: score pretrained 6-IMU checkpoints (best.pt, not adapted) on the held-out subjects of the public Xsens sets, which no
# model trained on: AnDy participants 909 / 9266 / 9875 (45 trials), Virginia Tech workers W1-W4 (22 recordings), all of Emokine (63).
#   xsens_heldout_eval.sh <gpu> <out name> "name=run[,name=run...]" [tokens, default nymeria,amass]
# Log logs/xsens_public/eval_<out name>.log (ends "SIX EVAL FILES DONE"); result xsens_eval/<out name>.json, keys "name|token|set".
source /mnt/mx500-2/vimal_imuposer/env.sh
gpu="${1:?gpu}"; out="${2:?out name}"; spec="${3:?name=run,...}"; tok="${4:-nymeria,amass}"; J="$IMUPOSER_DATA_DIR"
ck=""; IFS=, read -ra items <<< "$spec"
for it in "${items[@]}"; do ck="$ck,${it%%=*}=$J/ckpt_six/${it#*=}/best.pt"; done
cd "$REPO" || exit 1; mkdir -p "$J/xsens_eval" "$J/logs/xsens_public"
CUDA_VISIBLE_DEVICES="$gpu" uv run python "scripts/3. Evaluation/six_eval_files.py" --data "$J/six60" --ckpt "${ck#,}" --token "$tok" --mem 0.3 \
  --files 'xsens_andy/Participant_909__*.pt,xsens_andy/Participant_9266__*.pt,xsens_andy/Participant_9875__*.pt,xsens_virginia/mvnx-dataset__W*.pt,xsens_emokine/*.pt' \
  --out "$J/xsens_eval/$out.json" > "$J/logs/xsens_public/eval_$out.log" 2>&1
