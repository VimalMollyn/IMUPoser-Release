#!/bin/bash
# fig3: fit the label-convention constants (two seeds, to see how stable they are) and write the json files the loader reads
source /mnt/mx500-2/vimal_imuposer/env.sh; cd "$REPO" || exit 1; D="$B/imuposer_data"; P="scripts/1. Preprocessing/convention_probe.py"
rm -f "$D"/label_fix_embody.json "$D"/label_fix_nymeria.json "$D"/label_fix_all.json "$D"/label_fix_seed1.json
export CUDA_VISIBLE_DEVICES=
.venv/bin/python "$P" fit --n 600 --seed 0 --src "embody=EMBODY_" --out "$D/label_fix_embody.json" 2>&1 | grep "constants\|wrote"
.venv/bin/python "$P" fit --n 600 --seed 0 --src "nymeria=Nymeria_" --out "$D/label_fix_nymeria.json" 2>&1 | grep "constants\|wrote"
.venv/bin/python "$P" fit --n 600 --seed 0 --src "embody=EMBODY_" "nymeria=Nymeria_" "romo=ROMO_train_" --out "$D/label_fix_all.json" 2>&1 | grep "constants\|wrote"
.venv/bin/python "$P" fit --n 600 --seed 1 --src "embody=EMBODY_" "nymeria=Nymeria_" "romo=ROMO_train_" --out "$D/label_fix_seed1.json" 2>&1 | grep "wrote"
.venv/bin/python - <<'PY'
import json, numpy as np
D = "/mnt/mx500-2/vimal_imuposer/imuposer_data"; a = json.load(open(f"{D}/label_fix_all.json")); b = json.load(open(f"{D}/label_fix_seed1.json"))
N = "pelvis lhip rhip spine1 lknee rknee spine2 lankle rankle spine3 lfoot rfoot neck lcollar rcollar head lshoulder rshoulder lelbow relbow lwrist rwrist".split()
for k in a:
    Ca, Cb = np.array(a[k]["C"]), np.array(b[k]["C"]); out = []
    for j in range(22):
        if not np.allclose(Ca[j], np.eye(3)) or not np.allclose(Cb[j], np.eye(3)):
            d = np.degrees(np.arccos(np.clip((np.trace(Ca[j].T @ Cb[j]) - 1) / 2, -1, 1))); out.append(f"{N[j]} {a[k]['deg'][j]:.1f}/{b[k]['deg'][j]:.1f} (diff {d:.1f})")
    print(k, "| seed 0 / seed 1 constant, and the angle between the two:", "  ".join(out))
PY
echo FIT DONE
