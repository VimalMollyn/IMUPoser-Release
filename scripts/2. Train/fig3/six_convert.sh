#!/bin/bash
# fig3: convert the extra datasets of the 6-IMU study to the TransPose sensor layout at 60 fps (six60/<group>/*.pt) through
# their own converters' SIX60_OUT hook, labels brought to the AMASS convention with label_fix_v3_all.json.
#   six_convert.sh embody  <gpu> ["<CATEGORY ...>"]     two parts in parallel per archive; logs logs/six/embody_<CATEGORY>_<part>.log
#   six_convert.sh bones   <gpu>                        whole BONES-SEED archive; log logs/six/bones.log
#   six_convert.sh nymeria <gpu> [fixed|asis]           from the 50 fps copies; log logs/six/nymeria_<variant>.log
#   six_convert.sh romo    <gpu> <parts>                <parts> processes in parallel; logs logs/six/romo_<part>.log
source /mnt/mx500-2/vimal_imuposer/env.sh
what="${1:?what}"; gpu="${2:?gpu}"; J="$IMUPOSER_DATA_DIR"; L="$J/logs/six"; mkdir -p "$L"
export SIX60_OUT="$J/six60"; FIX="$J/label_fix_v3_all.json"
cd "$REPO/scripts/1. Preprocessing" || exit 1
case "$what" in
  embody)
    for c in ${3:-LOCOMOTION DYADIC SCENARIOS DAYLIFE CHARADES HANDS MULTIPERSON}; do
      for p in 0 1; do
        SIX60_FIX="$FIX:embody" CUDA_VISIBLE_DEVICES="$gpu" uv run python embody_convert.py convert --zips "$J/raw/embody3d" --gpu 0 --only "$c" --part "$p/2" > "$L/embody_${c}_$p.log" 2>&1 &
      done
      wait
    done
    echo "SIX EMBODY DONE" >> "$L/convert.log" ;;
  bones)
    IMUPOSER_OUT_DIR="$J/six60/_bones_tmp" SIX60_FIX="$FIX:bonessel" BONES_SEED_TAR="$J/raw/bones_seed/soma_uniform.tar.gz" SOMA_BASE_FIT="$J/raw/bones_seed/soma_shapes/soma_base_fit_mhr_params.npz" \
      CUDA_VISIBLE_DEVICES="$gpu" uv run python bones_seed_convert.py --gpu 0 --workers 8 > "$L/bones.log" 2>&1
    echo "SIX BONES DONE" >> "$L/convert.log" ;;
  nymeria)
    v="${3:-fixed}"
    if [ "$v" = fixed ]; then
      CUDA_VISIBLE_DEVICES="$gpu" uv run python six_imu_preprocess.py nymeria50 --raw "$J/raw/nymeria50" --out "$J/six60" --name nymeria --label_fix "$FIX" --fix_key nymeria > "$L/nymeria_fixed.log" 2>&1
    else
      CUDA_VISIBLE_DEVICES="$gpu" uv run python six_imu_preprocess.py nymeria50 --raw "$J/raw/nymeria50" --out "$J/six60" --name nymeria_asis > "$L/nymeria_asis.log" 2>&1
    fi
    echo "SIX NYMERIA $v DONE" >> "$L/convert.log" ;;
  romo)
    n="${3:-2}"
    for p in $(seq 0 $((n - 1))); do
      SIX60_FIX="" ROMO_DIR="$J/raw/romo_smpl/data" ROMO_SHARD_STORE="$J/six60/_romo_tmp" CUDA_VISIBLE_DEVICES="$gpu" uv run --with pyarrow python romo_convert.py --gpu 0 --part "$p/$n" > "$L/romo_$p.log" 2>&1 &
    done
    wait
    echo "SIX ROMO DONE" >> "$L/convert.log" ;;
esac
