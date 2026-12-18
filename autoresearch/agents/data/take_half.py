"""Team DATA: per-take output constants, exactly: SIP of the SECOND half of every take as it is, and after applying the constants
(one rotation per joint, label ~ prediction x constant) fitted on the FIRST half of the same take.  Also: fitted on the first 30 s.
  python take_half.py dip_jt tc_pre ..."""
import sys
import numpy as np, torch
from common import *                                             # noqa: F401,F403
SIP = [0, 1, 2, 3]
for tag in sys.argv[1:]:
    z = np.load(f"{OUT}/pred_{tag}.npz", allow_pickle=True); Gp = torch.tensor(z["Gp"].astype(np.float32)); Gt = torch.tensor(z["Gt"].astype(np.float32)); lens = z["lens"]; off = np.concatenate([[0], np.cumsum(lens)])
    tot = {k: [0.0, 0.0, 0] for k in ("second half as is", "second half, constants of the first half", "after 30 s as is", "after 30 s, constants of the first 30 s")}
    def add(k, gp, gt, C=None):
        e = ang((gp @ C if C is not None else gp).transpose(-1, -2) @ gt); tot[k][0] += e[:, SIP].mean(1).sum().item(); tot[k][1] += e.mean(1).sum().item(); tot[k][2] += len(e)
    for i in range(len(lens)):
        gp, gt = Gp[off[i]:off[i + 1]], Gt[off[i]:off[i + 1]]; h = len(gp) // 2
        add("second half as is", gp[h:], gt[h:]); add("second half, constants of the first half", gp[h:], gt[h:], proj((gp[:h].transpose(-1, -2) @ gt[:h]).sum(0)))
        if len(gp) > 3600:
            add("after 30 s as is", gp[1800:], gt[1800:]); add("after 30 s, constants of the first 30 s", gp[1800:], gt[1800:], proj((gp[:1800].transpose(-1, -2) @ gt[:1800]).sum(0)))
    print(tag + ": " + " | ".join(f"{k} {v[0] / max(v[2], 1):.2f} / {v[1] / max(v[2], 1):.2f}" for k, v in tot.items()) + "   (SIP / mean of the 15 saved joints, deg)")
