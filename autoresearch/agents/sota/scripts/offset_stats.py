"""Real sensor orientation against the labelled bone (deg), per sensor: raw, after removing one constant rotation per take
(right-multiplied: sensor sits rotated on its bone), after one constant per subject, and after a per-take constant on BOTH sides
(global-frame error on the left, mounting on the right).  Files only, no model."""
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
def two_sided(S, B, it=20):                           # L, R minimising |L S R - B| per sensor, alternating
    L = torch.eye(3).repeat(6, 1, 1); R = torch.eye(3).repeat(6, 1, 1)
    for _ in range(it):
        R = proj(((L @ S).transpose(-1, -2) @ B).mean(0)); L = proj((B @ (S @ R).transpose(-1, -2)).mean(0))
    return L @ S @ R
g = torch.tensor([0, -9.8, 0])
def load(kind):
    if kind == "tc_dip": d = torch.load(f"{ours}/totalcapture.pt", weights_only=False); return [(n.split("_")[0], o.float(), p.float()) for n, o, p in zip(d["names"], d["ori"], d["pose"])]
    if kind == "dip_test": d = torch.load(f"{ours}/dip_test.pt", weights_only=False); return [(n.split("/")[0], o.float(), p.float()) for n, o, p in zip(d["names"], d["ori"], d["pose"])]
    d = torch.load(f"{gp}/totalcapture_officalib.pt", weights_only=True)
    return [(d["name"][i].split("_")[0], d["RIM"][i].transpose(1, 2).matmul(d["RIS"][i]).matmul(d["RSB"][i]).float(), d["pose"][i].reshape(-1, 24, 3).float()) for i in range(len(d["pose"]))]
for kind in ("dip_test", "tc_dip", "tc_official"):
    seqs = load(kind); B = [grot(p) for _, _, p in seqs]; S = [o for _, o, _ in seqs]; subs = sorted({s for s, _, _ in seqs}); N = sum(len(b) for b in B)
    raw = sum(ang(s, b).sum(0) for s, b in zip(S, B)) / N
    take = sum(ang(s @ proj((s.transpose(-1, -2) @ b).mean(0)), b).sum(0) for s, b in zip(S, B)) / N
    sub = torch.zeros(6)
    for u in subs:
        idx = [i for i, q in enumerate(seqs) if q[0] == u]; Ss = torch.cat([S[i] for i in idx]); Bs = torch.cat([B[i] for i in idx]); sub += ang(Ss @ proj((Ss.transpose(-1, -2) @ Bs).mean(0)), Bs).sum(0)
    sub /= N; two = sum(ang(two_sided(s, b), b).sum(0) for s, b in zip(S, B)) / N
    f = lambda v: "[" + ", ".join(f"{float(x):5.2f}" for x in v) + f"] mean {float(v.mean()):.2f}"
    print(f"== {kind} ({len(seqs)} takes, {len(subs)} subjects, {N} frames)   order: L forearm, R forearm, L lower leg, R lower leg, head, pelvis")
    print("   raw                              ", f(raw)); print("   minus constant per subject (right)", f(sub)); print("   minus constant per take (right)   ", f(take)); print("   minus per-take left+right         ", f(two))
