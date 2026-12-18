"""One TotalCapture take (s5_freestyle3) scores 39 deg SIP.  Sensor-vs-labelled-bone angle per sensor for the s5 takes, in both
calibrations, raw and in thirds of the take, to see whether a sensor is broken or the offset appears part-way."""
import sys, json, torch
gp, ours, repo, pj = sys.argv[1:5]; sys.path.insert(0, repo + "/src")
from imuposer import math as M
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]; JI = [18, 19, 4, 5, 15, 0]
def grot(pose):
    Rl = M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(-1, 24, 3, 3); out = [Rl[:, 0]]
    for j in range(1, 24): out.append(out[PAR[j]] @ Rl[:, j])
    return torch.stack(out, 1)[:, JI]
def ang(A, B): return torch.rad2deg(torch.acos((((A.transpose(-1, -2) @ B).diagonal(dim1=-2, dim2=-1).sum(-1)) - 1).div(2).clamp(-1, 1)))
o = torch.load(f"{ours}/totalcapture.pt", weights_only=False); d = torch.load(f"{gp}/totalcapture_officalib.pt", weights_only=True); res = json.load(open(pj))
f = lambda v: " ".join(f"{float(x):6.1f}" for x in v)
print("order: L forearm, R forearm, L lower leg, R lower leg, head, pelvis")
for i, nm in enumerate(o["names"]):
    if not nm.startswith(("s5", "s4_freestyle")): continue
    B = grot(o["pose"][i].float()); S = o["ori"][i].float(); n = len(B); So = d["RIM"][i].transpose(1, 2).matmul(d["RIS"][i]).matmul(d["RSB"][i]).float()[:n]
    sip = {k.split("|")[0] + "/" + k.split("|")[1].split("_")[1]: res[k]["per"][i]["sip"] for k in res if "|tc_" in k and k.startswith(("offline_pretrain", "online_pretrain"))}
    print(f"{nm:15s} {n:5d} fr | DIP-calib sensor-vs-bone: {f(ang(S, B).mean(0))} | thirds, R forearm / head / pelvis: " + " ; ".join(f(ang(S[a:b], B[a:b]).mean(0)[[1, 4, 5]]) for a, b in ((0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n))))
    print(f"{'':27s} official  sensor-vs-bone: {f(ang(So, B[:len(So)]).mean(0))} | SIP " + ", ".join(f"{k} {v:.1f}" for k, v in sip.items()))
