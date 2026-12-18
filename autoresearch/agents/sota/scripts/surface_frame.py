"""Do the real sensors follow the labelled BONE (what every published synthesis and ours assumes for orientation) or the skinned
SURFACE at the sensor vertex (rotation part of the linear-blend-skinning transform of TransPose's sensor vertices)?  Files only.
Printed: mean angle (deg) between the real sensor orientation and each candidate, raw and after one constant rotation per take."""
import sys, torch
gp, ours, repo = sys.argv[1:4]; sys.path.insert(0, repo + "/src")
from imuposer import math as M
from imuposer.smpl.parametricModel import ParametricModel
body = ParametricModel(repo + "/src/imuposer/smpl/basicmodel_m_lbs_10_207_0_v1.0.0_np.pkl")
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]; JI = [18, 19, 4, 5, 15, 0]; VI = [1961, 5424, 1176, 4662, 411, 3021]
W = body._skinning_weights[torch.tensor(VI)].float()                                   # (6, 24)
names = ["L_forearm", "R_forearm", "L_lowleg", "R_lowleg", "head", "pelvis"]
for s in range(6):
    top = torch.topk(W[s], 4); print(f"  skinning weights at vertex {VI[s]} ({names[s]}):", ", ".join(f"joint {int(j)}: {float(w):.2f}" for w, j in zip(top.values, top.indices) if w > 0.01))
def grot(pose):
    Rl = M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(-1, 24, 3, 3); out = [Rl[:, 0]]
    for j in range(1, 24): out.append(out[PAR[j]] @ Rl[:, j])
    return torch.stack(out, 1)
def ang(A, B): return torch.rad2deg(torch.acos((((A.transpose(-1, -2) @ B).diagonal(dim1=-2, dim2=-1).sum(-1)) - 1).div(2).clamp(-1, 1)))
def proj(Mx):
    U, _, Vh = torch.linalg.svd(Mx); U = U.clone(); U[..., 2] = U[..., 2] * torch.det(U @ Vh).unsqueeze(-1); return U @ Vh
def load(kind):
    if kind == "tc_dipcalib": d = torch.load(f"{ours}/totalcapture.pt", weights_only=False); return [(o.float(), p.float()) for o, p in zip(d["ori"], d["pose"])]
    if kind == "dip_test": d = torch.load(f"{ours}/dip_test.pt", weights_only=False); return [(o.float(), p.float()) for o, p in zip(d["ori"], d["pose"])]
    d = torch.load(f"{gp}/totalcapture_officalib.pt", weights_only=True)
    return [(d["RIM"][i].transpose(1, 2).matmul(d["RIS"][i]).matmul(d["RSB"][i]).float(), d["pose"][i].reshape(-1, 24, 3).float()) for i in range(len(d["pose"]))]
f = lambda v: "[" + ", ".join(f"{float(x):5.2f}" for x in v) + f"] mean {float(v.mean()):.2f}"
for kind in ("dip_test", "tc_dipcalib", "tc_official"):
    seqs = load(kind); N = sum(len(o) for o, _ in seqs); acc = {k: torch.zeros(6) for k in ("bone raw", "surface raw", "bone, minus per-take constant", "surface, minus per-take constant")}
    for S, p in seqs:
        G = grot(p); B = G[:, JI]; Sf = proj(torch.einsum("sj,tjab->tsab", W, G))
        for nm, C in (("bone", B), ("surface", Sf)):
            acc[f"{nm} raw"] += ang(S, C).sum(0); acc[f"{nm}, minus per-take constant"] += ang(S @ proj((S.transpose(-1, -2) @ C).mean(0)), C).sum(0)
    print(f"== {kind} ({N} frames)   order: " + ", ".join(names))
    for k, v in acc.items(): print(f"   {k:34s}", f(v / N))
