"""TotalCapture take s5_freestyle3 in the DIP-calibration file: is the sensor stream shifted in time against the labels?"""
import sys, torch
gp, ours, repo = sys.argv[1:4]; sys.path.insert(0, repo + "/src")
from imuposer import math as M
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]; JI = [18, 19, 4, 5, 15, 0]
def grot(pose):
    Rl = M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(-1, 24, 3, 3); out = [Rl[:, 0]]
    for j in range(1, 24): out.append(out[PAR[j]] @ Rl[:, j])
    return torch.stack(out, 1)
def ang(A, B): return torch.rad2deg(torch.acos((((A.transpose(-1, -2) @ B).diagonal(dim1=-2, dim2=-1).sum(-1)) - 1).div(2).clamp(-1, 1)))
o = torch.load(f"{ours}/totalcapture.pt", weights_only=False); d = torch.load(f"{gp}/totalcapture_officalib.pt", weights_only=True); dd = torch.load(f"{gp}/totalcapture_dipcalib.pt", weights_only=True)
for i in (o["names"].index("s5_freestyle3"), o["names"].index("s5_freestyle1")):
    nm = o["names"][i]; P = o["pose"][i].float(); Po = d["pose"][i].reshape(-1, 24, 3).float(); S = o["ori"][i].float(); So = d["RIM"][i].transpose(1, 2).matmul(d["RIS"][i]).matmul(d["RSB"][i]).float()
    G, Go = grot(P), grot(Po); n = min(len(G), len(Go)); B = G[:, JI]
    print(f"== {nm}: frames ours {len(P)}, official file {len(Po)}; public DIP-calibration file pose equals ours: {float((dd['pose'][i].reshape(-1, 24, 3) - P).abs().max()):.4f}")
    print(f"   labels, ours vs official file (same frame index): {float(ang(G[:n], Go[:n]).mean()):.2f} deg | sensors, ours vs official file: {float(ang(S[:n], So[:n]).mean()):.2f} deg")
    print(f"   official file: its sensors vs its own labels {float(ang(So[:n], Go[:n, JI]).mean()):.2f} deg")
    best = []
    for k in range(-1500, 1501, 5):                                       # our sensor frame t against our label frame t + k
        s, b = (S[:len(S) - k], B[k:]) if k >= 0 else (S[-k:], B[:len(B) + k])
        if len(s) < 600: continue
        best.append((float(ang(s, b).mean()), k))
    best.sort(); print("   ours: sensor-vs-label angle by shift of the label stream (deg, frames):", [(round(a, 1), k) for a, k in best[:4]], "| at 0:", [round(a, 1) for a, k in best if k == 0])
    k0 = best[0][1]; fine = sorted((float(ang(*((S[:len(S) - k], B[k:]) if k >= 0 else (S[-k:], B[:len(B) + k]))).mean()), k) for k in range(k0 - 6, k0 + 7)); print("   refined:", [(round(a, 2), k) for a, k in fine[:3]])
    # the same for labels against the official file's labels
    bl = []
    for k in range(-1500, 1501, 5):
        a, b = (G[:len(G) - k], Go[k:]) if k >= 0 else (G[-k:], Go[:len(Go) + k]); m = min(len(a), len(b))
        if m < 600: continue
        bl.append((float(ang(a[:m], b[:m]).mean()), k))
    bl.sort(); print("   our labels against the official file's labels by shift:", [(round(a, 2), k) for a, k in bl[:3]])
    bs = []
    for k in range(-1500, 1501, 5):
        a, b = (S[:len(S) - k], So[k:]) if k >= 0 else (S[-k:], So[:len(So) + k]); m = min(len(a), len(b))
        if m < 600: continue
        bs.append((float(ang(a[:m], b[:m]).mean()), k))
    bs.sort(); print("   our sensors against the official file's sensors by shift:", [(round(a, 2), k) for a, k in bs[:3]])
