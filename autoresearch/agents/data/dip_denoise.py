"""Team DATA: DIP-IMU train with its PER-TAKE label offsets removed (for proposal 3).

DIP-IMU's labels of the upper arms and upper legs are those bones' own IMUs, calibrated anew in every take; against what six sensors on
other segments can tell, each take carries its own constant offset on those joints (REPORT: 3 deg of DIP-IMU test SIP; on DIP-IMU train
10 deg with a model that never saw DIP-IMU).  This writes a copy of DIP-IMU train in which, per take and joint j of JOINTS, the label's
root-relative rotation G_j is replaced by G_j C_take,j^T C_mean,j: the take's own constant against a reference model (label ~ prediction C)
is swapped for the mean constant over all takes, so DIP-IMU's shared convention stays and only the take-to-take scatter goes.
Reference model: the pretrained baseline (never trained on DIP-IMU), Nymeria vector.  Test data are not touched.

  python dip_denoise.py [--joints 1,2,13,14,16,17] [--out <view>/dip_train_dn.pt]
"""
import argparse
import numpy as np
import torch
from common import *                                             # noqa: F401,F403
from imuposer import math as M

ap = argparse.ArgumentParser(); ap.add_argument("--joints", default="1,2,13,14,16,17"); ap.add_argument("--out", default=OUT + "/six60v/dip_train_dn.pt")
ap.add_argument("--max", type=float, default=25.0, help="a take-joint whose change would exceed this (deg) is left as it is: there the reference model, not the label, is the likelier culprit")
ap.add_argument("--ckpt", default=CK + "/s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k/best.pt"); ap.add_argument("--token", default="nymeria"); a = ap.parse_args()
J = [int(v) for v in a.joints.split(",")]; ck = torch.load(a.ckpt, map_location="cpu"); cfg = ck["cfg"]; model = S.build(cfg, cfg["T"]); model.load_state_dict(ck["state_dict"]); model.eval()
g = S.GROUPS.index(a.token); d = torch.load(SETS["dip_train"][0]); Cs, Ws, Gs = [], [], []
for i in range(len(d["pose"])):
    x = S.normalize_input(d["acc"][i].float(), d["ori"][i].float()); p = S.predict(model, x, cfg["T"], cfg["T"] // 4, torch.device("cpu"), g=g)
    Gp = S.r6d_to_mat(p.view(-1, 15, 6)); Gt = S.r6d_to_mat(S.target_of(d["pose"][i].float()).view(-1, 15, 6)); Gs.append(Gt)
    Cs.append(proj((Gp.transpose(-1, -2) @ Gt).sum(0))); Ws.append(len(p))
C = torch.stack(Cs); W = torch.tensor(Ws, dtype=torch.float32); Cm = proj((C * W.view(-1, 1, 1, 1)).sum(0))          # (15,3,3)
ri = [RED.index(j) for j in J]; moved = []
for i in range(len(d["pose"])):
    Rl = M.axis_angle_to_rotation_matrix(d["pose"][i].float().reshape(-1, 3)).view(-1, 24, 3, 3); G = S.global_rot(Rl); G2 = G.clone()
    for j, r in zip(J, ri):
        Dj = C[i, r].T @ Cm[r]
        if float(ang(Dj)) > a.max:
            Dj = torch.eye(3)
        G2[:, j] = G[:, j] @ Dj; moved.append((i, j, float(ang(Dj))))
    L = Rl.clone()
    for j in range(1, 24):
        L[:, j] = G2[:, S.PAR[j]].transpose(-1, -2) @ G2[:, j]
    d["pose"][i] = M.rotation_matrix_to_axis_angle(L.reshape(-1, 3, 3)).view(-1, 24, 3)
torch.save(d, a.out); mv = np.array([m[2] for m in moved]).reshape(len(d["pose"]), len(J))
print(f"wrote {a.out}: {len(d['pose'])} takes; label change per take (deg), median / max over takes: " + "  ".join(f"joint {j} {np.median(mv[:, k]):.1f}/{mv[:, k].max():.1f}" for k, j in enumerate(J)))
print("DIP DENOISE DONE")
