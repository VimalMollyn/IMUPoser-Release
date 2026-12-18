"""Team DATA: the per-take output constants themselves (label ~ prediction x constant, bone frame, rotation vector in deg), per SIP joint,
for saved predictions; SIP of the take as it is and with its own constants.   python take_consts.py dip_jt"""
import sys
import numpy as np, torch
from common import *                                             # noqa: F401,F403
for tag in sys.argv[1:]:
    z = np.load(f"{OUT}/pred_{tag}.npz", allow_pickle=True); Gp = torch.tensor(z["Gp"].astype(np.float32)); Gt = torch.tensor(z["Gt"].astype(np.float32)); lens = z["lens"]; names = z["names"]; off = np.concatenate([[0], np.cumsum(lens)])
    print(f"=== {tag}: take | frames | SIP as is -> own constants | L hip | R hip | L shoulder | R shoulder  (x, y, z of the constant, deg; arms: x = long axis, legs: y = long axis)"); allc = []
    for i in range(len(lens)):
        gp, gt = Gp[off[i]:off[i + 1], :4], Gt[off[i]:off[i + 1], :4]; C = proj((gp.transpose(-1, -2) @ gt).sum(0)); rv = rotvec(C); allc.append(rv)
        e0 = ang(gp.transpose(-1, -2) @ gt).mean(); e1 = ang((gp @ C).transpose(-1, -2) @ gt).mean()
        print(f"  {str(names[i]):22s} {lens[i]:6d}  {e0:5.2f} -> {e1:5.2f} | " + " | ".join("(" + ", ".join(f"{v:+5.1f}" for v in rv[j].tolist()) + ")" for j in range(4)))
    A = torch.stack(allc); print("  spread over takes (sd per axis, deg): " + " | ".join("(" + ", ".join(f"{v:4.1f}" for v in A[:, j].std(0).tolist()) + ")" for j in range(4)) + "   mean size (deg): " + " ".join(f"{A[:, j].norm(dim=-1).mean():.1f}" for j in range(4)))
