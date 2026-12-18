"""Team DATA, analysis 5: how DIP-IMU's labels relate to its SEVENTEEN sensors (the raw files hold all of them; the study uses six).

For every raw take: global label-bone orientations (FK of 'gt') against the 17 calibrated sensor orientations ('imu_ori').
  1. which SMPL joint each sensor follows (smallest median angle) and how closely: as recorded, and after one constant per take
  2. for the four SIP bones (upper legs, upper arms): is the label simply the bone's own sensor?
Prints one table per question; writes dip17.json.

  python dip17.py
"""
import json, os, pickle
import numpy as np
import torch
from common import *                                             # noqa: F401,F403
from imuposer import math as M

RAW = B + "/imuposer_data/raw/amass/DIP_IMU"
DIP_SENS = ["head", "sternum", "pelvis", "lshoulder", "rshoulder", "lupperarm", "rupperarm", "llowerarm", "rlowerarm", "lupperleg", "rupperleg", "llowerleg", "rlowerleg",
            "lhand", "rhand", "lfoot", "rfoot"]
JNAME = ["pelvis", "L hip", "R hip", "spine1", "L knee", "R knee", "spine2", "L ankle", "R ankle", "spine3", "L foot", "R foot", "neck", "L collar", "R collar", "head",
         "L shoulder", "R shoulder", "L elbow", "R elbow", "L wrist", "R wrist", "L hand", "R hand"]


def main():
    acc_none = {}; acc_right = {}; n = {}; first = True; per_subj = {}
    for s in sorted(os.listdir(RAW)):
        if not s.startswith("s_"):
            continue
        for fn in sorted(os.listdir(os.path.join(RAW, s))):
            d = pickle.load(open(os.path.join(RAW, s, fn), "rb"), encoding="latin1")
            if first:
                print("raw keys:", {k: getattr(v, "shape", type(v).__name__) for k, v in d.items()}); first = False
            ori = torch.from_numpy(d["imu_ori"]).float(); pose = torch.from_numpy(d["gt"]).float().view(-1, 24, 3)
            ok = ~(torch.isnan(ori).flatten(1).any(1) | torch.isnan(pose).flatten(1).any(1)); ori, pose = ori[ok][::3], pose[ok][::3]
            if len(ori) < 200 or ori.shape[1] != 17:
                continue
            G = S.global_rot(M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(-1, 24, 3, 3))         # (T,24,3,3)
            Mx = G.transpose(-1, -2).unsqueeze(1) @ ori.unsqueeze(2)                                           # (T,17,24,3,3): bone^T sensor
            a0 = ang(Mx).median(0).values; C = proj(Mx.sum(0)); a1 = ang(C.transpose(-1, -2).unsqueeze(0) @ Mx).median(0).values
            w = len(ori); acc_none[s] = acc_none.get(s, 0) + a0 * w; acc_right[s] = acc_right.get(s, 0) + a1 * w; n[s] = n.get(s, 0) + w
    tot0 = sum(acc_none.values()) / sum(n.values()); tot1 = sum(acc_right.values()) / sum(n.values()); out = {"sensors": DIP_SENS, "rows": []}
    print("\nsensor -> closest label bone (median angle, deg): as recorded | after one constant per take | runner-up bone")
    for i, nm in enumerate(DIP_SENS):
        j = int(tot1[i].argmin()); o = tot1[i].argsort()
        print(f"  {nm:11s} -> {JNAME[j]:11s} {float(tot0[i, j]):6.2f} | {float(tot1[i, j]):6.2f} | {JNAME[int(o[1])]} {float(tot1[i, o[1]]):.2f}")
        out["rows"].append({"sensor": nm, "joint": JNAME[j], "as_recorded": float(tot0[i, j]), "after_const": float(tot1[i, j])})
    print("\nper subject, the four SIP bones against their own sensors (as recorded / after a constant per take):")
    for s in sorted(n):
        a0 = acc_none[s] / n[s]; a1 = acc_right[s] / n[s]
        print(f"  {s}: " + "  ".join(f"{DIP_SENS[i]} {float(a0[i, j]):.2f}/{float(a1[i, j]):.2f}" for i, j in ((9, 1), (10, 2), (5, 16), (6, 17))) +
              "   six inputs: " + " ".join(f"{float(a0[i, j]):.2f}" for i, j in ((7, 18), (8, 19), (11, 4), (12, 5), (0, 15), (2, 0))))
        per_subj[s] = {DIP_SENS[i]: [float(a0[i, j]), float(a1[i, j])] for i, j in ((9, 1), (10, 2), (5, 16), (6, 17), (3, 13), (4, 14), (1, 9), (1, 6), (1, 3))}
    out["per_subject"] = per_subj; json.dump(out, open(f"{OUT}/dip17.json", "w"), indent=1)
    print("DIP17 DONE", flush=True)


if __name__ == "__main__":
    main()
