"""Per-wearer constant offsets between predicted and labelled SIP orientations, for ANY labelled file (pred_breakdown.py
bias does this for the IMUPoser recordings only).  Works on saved predictions (offline_fit.py --save-pkl); no model is run.
Diagnostic: every number here uses the labels.

Question it answers: is the constant per-wearer rotation between prediction and label (2-14 deg on the IMUPoser
participants) a property of that dataset, or does it appear for other wearers / label pipelines too, and does a constant
fitted on one set of wearers carry over to another (a model bias) or not (a wearer / label property)?

  python subject_bias.py <data.pt> <pred.pkl> [--index prism_index.json] [--save consts.pt] [--apply consts.pt ...]
Subjects: "P<k>/..." names in the data file, or the 'subject' column of a PRISM index (rows in file order).
  own      each subject's own constants removed (bone side: P ~ G B, corrected P B^T)
  common   one constant for all subjects of this file (fitted on all of them)
  loso     each subject corrected with the constant fitted on the OTHER subjects of this file
  --apply  constants saved from another file (--save writes this file's common constant) applied to every subject
"""
import argparse, json, pickle, numpy as np, torch
from scipy.spatial.transform import Rotation as R
ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("pred"); ap.add_argument("--index", default="")
ap.add_argument("--save", default=""); ap.add_argument("--apply", nargs="*", default=[]); ap.add_argument("--only", default="", help="keep subjects whose label is in this comma list")
a = ap.parse_args()
d = torch.load(a.data); lens = [len(o) for o in d["ori"]]
X = pickle.load(open(a.pred, "rb")); c = list(X["p_m"])[0]
pr = torch.from_numpy(X["p_m"][c]).double().view(-1, 24, 3, 3); gt = torch.from_numpy(X["t_m"][c]).double().view(-1, 24, 3, 3)
assert sum(lens) == len(pr), (sum(lens), len(pr))
if a.index:
    rows = json.load(open(a.index))["rows"]; assert len(rows) == len(lens); subj = [r[0] for r in rows]
else: subj = [n.split("/")[0] for n in d["names"]]
def sipG(Rl):
    sp = Rl[:, 3] @ Rl[:, 6] @ Rl[:, 9]
    return torch.stack([Rl[:, 1], Rl[:, 2], sp @ Rl[:, 13] @ Rl[:, 16], sp @ Rl[:, 14] @ Rl[:, 17]], 1)
def ang(A, B): return torch.rad2deg(torch.acos((((A * B).sum((-1, -2)) - 1) / 2).clamp(-1, 1)))
def proj(M):
    U, _, Vt = torch.linalg.svd(M); s = torch.ones(M.shape[:-2] + (3,), dtype=M.dtype); s[..., 2] = torch.det(U @ Vt)
    return U @ torch.diag_embed(s) @ Vt
def moment(P, G): return (G.transpose(-1, -2) @ P).sum(0)          # 4 x 3 x 3, additive over frames
def sip(P, G): return float(ang(P, G).mean())
P, G = sipG(pr), sipG(gt)
sid = sorted(set(subj), key=lambda s: (len(s), s)); keep = set(a.only.split(",")) if a.only else set(sid); sid = [s for s in sid if s in keep]
fr = torch.cat([torch.full((L,), sid.index(s) if s in sid else -1) for s, L in zip(subj, lens)])
M = [moment(P[fr == i], G[fr == i]) for i in range(len(sid))]; N = [int((fr == i).sum()) for i in range(len(sid))]
Mall = sum(M); Bc = proj(Mall); ext = {p: torch.load(p) for p in a.apply}
tot = {k: 0.0 for k in ["raw", "own", "common", "loso"] + list(ext)}; RV = []
print("subject  frames | own constant as a rotation vector in the bone frame (deg): L hip, R hip, L shoulder, R shoulder | size (deg)")
for i, s in enumerate(sid):
    m = fr == i; B = proj(M[i]); Bl = proj(Mall - M[i]); rv = np.degrees(R.from_matrix(B.numpy()).as_rotvec())
    e = dict(raw=sip(P[m], G[m]), own=sip(P[m] @ B.transpose(-1, -2), G[m]), common=sip(P[m] @ Bc.transpose(-1, -2), G[m]), loso=sip(P[m] @ Bl.transpose(-1, -2), G[m]))
    for p, Be in ext.items(): e[p] = sip(P[m] @ Be.transpose(-1, -2), G[m])
    for k in tot: tot[k] += e[k] * N[i]
    RV.append(rv)
    print(f"  {s:8s} {N[i]:7d} | " + "  ".join("[" + ",".join(f"{x:+4.0f}" for x in rv[j]) + "]" for j in range(4)) + " | " + " ".join(f"{np.linalg.norm(rv[j]):4.1f}" for j in range(4))
          + f" | SIP {e['raw']:5.2f} -> own {e['own']:5.2f}  loso {e['loso']:5.2f}" + "".join(f"  {p.split('/')[-1]} {e[p]:5.2f}" for p in ext))
RV = np.array(RV); mu, sd = RV.mean(0), RV.std(0, ddof=1) if len(RV) > 1 else np.zeros_like(RV[0])
print("across subjects, mean (t = mean / standard error) of each component; |t| > 3 marks a shared offset:")
print("   " + "  ".join("[" + ",".join(f"{mu[j, k]:+4.1f} ({mu[j, k] / (sd[j, k] / np.sqrt(len(RV)) + 1e-9):+4.1f})" for k in range(3)) + "]" for j in range(4)))
n = sum(N); rvc = np.degrees(R.from_matrix(Bc.numpy()).as_rotvec())
print("common constant of this file: " + "  ".join("[" + ",".join(f"{x:+4.1f}" for x in rvc[j]) + "]" for j in range(4)))
print(f"ALL ({len(sid)} subjects, {n} frames): SIP {tot['raw'] / n:.2f} -> own constants removed {tot['own'] / n:.2f}; one constant for all {tot['common'] / n:.2f}; "
      f"constant from the other subjects {tot['loso'] / n:.2f}" + "".join(f"; constants of {p.split('/')[-1]} {tot[p] / n:.2f}" for p in ext))
if a.save: torch.save(Bc, a.save); print("saved", a.save)
