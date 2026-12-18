"""Team DATA: are the per-take output constants available from the START of a recording?
Constants (label ~ prediction x constant, per joint) fitted on the first n frames of a RECORDING (parts _a, _b, _c of DIP-IMU belong to one
recording; the constant of part _a's start is carried to the other parts) and applied to everything after those frames.
Also prints what the labels are at the start (angle of the root-relative label rotation of the SIP joints from the rest pose).
   python take_start.py dip_jt"""
import re, sys
import numpy as np, torch
from common import *                                             # noqa: F401,F403
SIP = [0, 1, 2, 3]
for tag in sys.argv[1:]:
    z = np.load(f"{OUT}/pred_{tag}.npz", allow_pickle=True); Gp = torch.tensor(z["Gp"].astype(np.float32)); Gt = torch.tensor(z["Gt"].astype(np.float32)); lens = z["lens"]; names = [str(n) for n in z["names"]]; off = np.concatenate([[0], np.cumsum(lens)])
    rec = [re.sub(r"_[a-z]\.pkl$", "", n).replace(".pkl", "") for n in names]; print(f"=== {tag}: recordings {sorted(set(rec))}")
    print("  label rotation of the SIP joints from the rest pose at the first frame of each take (deg): " + " ".join(f"{n.split('/')[-1][:4]}:{float(ang(Gt[off[i], :4]).mean()):.0f}" for i, n in enumerate(names)))
    for nfit in (30, 60, 300, 900):
        tot = {"as is": [0.0, 0], "start-of-recording constants": [0.0, 0], "start-of-take constants": [0.0, 0]}
        for r in sorted(set(rec)):
            ii = [i for i in range(len(names)) if rec[i] == r]; first = ii[0]; C = proj((Gp[off[first]:off[first] + nfit, :4].transpose(-1, -2) @ Gt[off[first]:off[first] + nfit, :4]).sum(0))
            for i in ii:
                s0 = off[i] + (nfit if i == first else 0); gp, gt = Gp[s0:off[i + 1], :4], Gt[s0:off[i + 1], :4]
                tot["as is"][0] += ang(gp.transpose(-1, -2) @ gt).mean(1).sum().item(); tot["as is"][1] += len(gp)
                tot["start-of-recording constants"][0] += ang((gp @ C).transpose(-1, -2) @ gt).mean(1).sum().item(); tot["start-of-recording constants"][1] += len(gp)
        for i in range(len(names)):
            C = proj((Gp[off[i]:off[i] + nfit, :4].transpose(-1, -2) @ Gt[off[i]:off[i] + nfit, :4]).sum(0)); gp, gt = Gp[off[i] + nfit:off[i + 1], :4], Gt[off[i] + nfit:off[i + 1], :4]
            tot["start-of-take constants"][0] += ang((gp @ C).transpose(-1, -2) @ gt).mean(1).sum().item(); tot["start-of-take constants"][1] += len(gp)
        print(f"  constants from the first {nfit:4d} frames: " + " | ".join(f"{k} {v[0] / max(v[1], 1):.2f}" for k, v in tot.items()))
