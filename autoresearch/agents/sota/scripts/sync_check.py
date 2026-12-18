"""Is there a time offset between sensors and labels?  For each take: residual sensor-vs-bone angle (after one constant rotation per
take and sensor) as a function of a frame shift between the sensor stream and the label stream."""
import sys, torch
gp, ours, repo = sys.argv[1:4]; sys.path.insert(0, repo + "/src")
from imuposer import math as M
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]; JI = [18, 19, 4, 5, 15, 0]
def grot(pose):
    Rl = M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(-1, 24, 3, 3); out = [Rl[:, 0]]
    for j in range(1, 24): out.append(out[PAR[j]] @ Rl[:, j])
    return torch.stack(out, 1)[:, JI]
def ang(A, B): return torch.rad2deg(torch.acos((((A.transpose(-1, -2) @ B).diagonal(dim1=-2, dim2=-1).sum(-1)) - 1).div(2).clamp(-1, 1)))
def proj(Mx):
    U, _, Vh = torch.linalg.svd(Mx); U = U.clone(); U[..., 2] = U[..., 2] * torch.det(U @ Vh).unsqueeze(-1); return U @ Vh
def load(kind):
    if kind == "tc_dip": d = torch.load(f"{ours}/totalcapture.pt", weights_only=False); return [(n, o.float(), p.float()) for n, o, p in zip(d["names"], d["ori"], d["pose"])]
    if kind == "dip_test": d = torch.load(f"{ours}/dip_test.pt", weights_only=False); return [(n, o.float(), p.float()) for n, o, p in zip(d["names"], d["ori"], d["pose"])]
    d = torch.load(f"{gp}/totalcapture_officalib.pt", weights_only=True)
    return [(d["name"][i], d["RIM"][i].transpose(1, 2).matmul(d["RIS"][i]).matmul(d["RSB"][i]).float(), d["pose"][i].reshape(-1, 24, 3).float()) for i in range(len(d["pose"]))]
shifts = list(range(-12, 13, 1))
for kind in ("dip_test", "tc_dip", "tc_official"):
    seqs = load(kind); tot = torch.zeros(len(shifts)); best = []; N = 0
    for nm, S, p in seqs:
        B = grot(p); n = len(B); r = []
        for k in shifts:                              # sensor frame t against label frame t + k
            s, b = (S[:n - k], B[k:]) if k >= 0 else (S[-k:], B[:n + k]); s, b = s[12:-12], b[12:-12]
            r.append(float(ang(s @ proj((s.transpose(-1, -2) @ b).mean(0)), b).mean()))
        r = torch.tensor(r); tot += r * n; N += n; best.append(shifts[int(r.argmin())])
    tot /= N; i0 = shifts.index(0); ib = int(tot.argmin())
    print(f"== {kind}: residual at shift 0 {tot[i0]:.3f} deg; best common shift {shifts[ib]:+d} frames -> {tot[ib]:.3f} deg; per-take best shifts: {sorted(set(best))} counts {[best.count(v) for v in sorted(set(best))]}")
    print("   curve:", " ".join(f"{shifts[i]:+d}:{tot[i]:.2f}" for i in range(0, len(shifts), 2)))
