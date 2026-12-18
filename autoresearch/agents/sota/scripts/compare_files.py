import sys, torch, math
gp, ours, repo = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, repo + "/src")
from imuposer import math as M
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
JI = [18, 19, 4, 5, 15, 0]
def grot(pose):
    Rl = M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(-1, 24, 3, 3); out = [Rl[:, 0]]
    for j in range(1, 24): out.append(out[PAR[j]] @ Rl[:, j])
    return torch.stack(out, 1)
def ang(A, B): return torch.rad2deg(torch.acos((((A.transpose(-1, -2) @ B).diagonal(dim1=-2, dim2=-1).sum(-1)) - 1).div(2).clamp(-1, 1)))
g = torch.tensor([0, -9.8, 0])
def theirs(d, i):
    RIM, RIS, RSB = d["RIM"][i], d["RIS"][i], d["RSB"][i]
    RMB = RIM.transpose(1, 2).matmul(RIS).matmul(RSB)
    aM = RIM.transpose(1, 2).matmul(RIS).matmul(d["aS"][i].unsqueeze(-1)).squeeze(-1) + g
    return aM, RMB, d["pose"][i].reshape(-1, 24, 3)
names = ["Lfore", "Rfore", "Lleg", "Rleg", "head", "pelvis"]
# ---------------- TotalCapture
o = torch.load(f"{ours}/totalcapture.pt", map_location="cpu", weights_only=False)
for f in ["totalcapture_dipcalib.pt", "totalcapture_officalib.pt"]:
    d = torch.load(f"{gp}/{f}", map_location="cpu", weights_only=True)
    pd, od, ad, ab, so, st, n_tot = 0., torch.zeros(6), torch.zeros(6), torch.zeros(6), torch.zeros(6), torch.zeros(6), 0
    for i in range(45):
        a, R, p = theirs(d, i); n = min(len(p), len(o["pose"][i]))
        a, R, p = a[:n], R[:n], p[:n]; oa, oR, op = o["acc"][i][:n], o["ori"][i][:n], o["pose"][i][:n]
        G = grot(p); Go = grot(op)
        pd += float(ang(G, Go).mean(1).sum())                      # label difference (global rotations, all joints)
        od += ang(R, oR).sum(0)                                     # sensor orientation: theirs vs ours
        ad += (a - oa).norm(dim=-1).sum(0)                          # acceleration difference m/s^2
        ab += (a.mean(0) - oa.mean(0)).norm(dim=-1) * n             # difference of the per-take mean (bias)
        so += ang(oR, Go[:, JI]).sum(0); st += ang(R, G[:, JI]).sum(0); n_tot += n
    print(f"== {f}: frames {n_tot}")
    print("   label global-rotation difference theirs vs ours (deg, mean over joints):", round(pd / n_tot, 4))
    print("   sensor orientation theirs vs ours (deg):", dict(zip(names, [round(float(v), 2) for v in od / n_tot])), "mean", round(float(od.mean() / n_tot), 2))
    print("   acceleration |theirs - ours| (m/s^2):", dict(zip(names, [round(float(v), 3) for v in ad / n_tot])), " | of the take means:", [round(float(v), 3) for v in ab / n_tot])
    print("   sensor vs label bone, ours (deg):", [round(float(v), 2) for v in so / n_tot], "mean", round(float(so.mean() / n_tot), 2))
    print("   sensor vs label bone, theirs (deg):", [round(float(v), 2) for v in st / n_tot], "mean", round(float(st.mean() / n_tot), 2))
# ---------------- DIP-IMU
o = torch.load(f"{ours}/dip_test.pt", map_location="cpu", weights_only=False); d = torch.load(f"{gp}/dipimu.pt", map_location="cpu", weights_only=True)
key = {n.replace("s_", "s").replace("/", "_").replace(".pkl", ""): i for i, n in enumerate(o["names"])}
pd, od, ad, n_tot = 0., torch.zeros(6), torch.zeros(6), 0
for i, nm in enumerate(d["name"]):
    a, R, p = theirs(d, i)
    if nm not in key:
        print("   only in theirs:", nm, len(p), "frames"); continue
    j = key[nm]; a, R, p = a[6:-6], R[6:-6], p[6:-6]; oa, oR, op = o["acc"][j], o["ori"][j], o["pose"][j]; n = len(op); assert len(p) == n, (len(p), n)
    pd += float(ang(grot(p), grot(op)).mean(1).sum()); od += ang(R, oR).sum(0); ad += (a - oa).norm(dim=-1).sum(0); n_tot += n
print(f"== dipimu.pt (18 shared sequences, their frames 6:-6): frames {n_tot}")
print("   label difference (deg):", round(pd / n_tot, 5), "| sensor orientation diff (deg):", [round(float(v), 3) for v in od / n_tot], "| acceleration diff (m/s^2):", [round(float(v), 3) for v in ad / n_tot])
tot = sum(len(p) for p in d["pose"]); print("   their total frames", tot, "ours", sum(len(p) for p in o["pose"]), "share of s10_05 in theirs", round(len(d["pose"][-1]) / tot, 4))
