"""Where is the remaining error?  Works on saved ensemble predictions (offline_fit.py --save-pkl); no model is run.
Diagnostic: every number here uses the labels.
  activity   SIP by activity and by SIP joint (L hip, R hip, L shoulder, R shoulder) for the report participants
  bias       constant rotation between predicted and labelled SIP orientations, per participant (bone side: P ~ G B):
             size, twist / swing split, SIP with each participant's own constants removed, with constants fitted on the
             participant's first 3 recordings applied to the later ones, with one constant for everyone, and combined
             with the per-recording label lag of sync_diag.py when its json is given
  python pred_breakdown.py activity|bias <data.pt> <pred.pkl> [sync_diag json]"""
import sys, re, json, pickle, collections, numpy as np, torch
from scipy.spatial.transform import Rotation as R
mode, d = sys.argv[1], torch.load(sys.argv[2]); lens = [len(o) for o in d["ori"]]; names = d["names"]
X = pickle.load(open(sys.argv[3], "rb")); c = list(X["p_m"])[0]
pr = torch.from_numpy(X["p_m"][c]).double().view(-1, 24, 3, 3); gt = torch.from_numpy(X["t_m"][c]).double().view(-1, 24, 3, 3)
assert sum(lens) == len(pr), (sum(lens), len(pr))
def sipG(Rl):
    sp = Rl[:, 3] @ Rl[:, 6] @ Rl[:, 9]
    return torch.stack([Rl[:, 1], Rl[:, 2], sp @ Rl[:, 13] @ Rl[:, 16], sp @ Rl[:, 14] @ Rl[:, 17]], 1)
def ang(A, B): return torch.rad2deg(torch.acos((((A * B).sum((-1, -2)) - 1) / 2).clamp(-1, 1)))
def proj(M):
    U, _, Vt = torch.linalg.svd(M); s = torch.ones(M.shape[:-2] + (3,), dtype=M.dtype); s[..., 2] = torch.det(U @ Vt)
    return U @ torch.diag_embed(s) @ Vt
P, G = sipG(pr), sipG(gt); E = ang(P, G)
pid = [int(n.split("/")[0][1:]) for n in names]
part = torch.cat([torch.full((L,), pid[n]) for n, L in enumerate(lens)]); recno = torch.cat([torch.full((L,), n) for n, L in enumerate(lens)])
if mode == "activity":
    def norm(n):
        a = re.sub(r"^\d+\.\s*", "", n.split("/")[1]).lower().replace(" ", "").replace("_", "")
        a = re.sub(r"(full|ing|s)$", "", a); return a.replace("startclapp", "startclap").replace("wavingandclapp", "wav").replace("clapp", "clap")
    acts = collections.defaultdict(list); s = 0
    for n, L in enumerate(lens):
        if pid[n] >= 3: acts[norm(names[n])].append((s, s + L))
        s += L
    tot = sum(b - a for v in acts.values() for a, b in v); rows = []
    for k, v in acts.items():
        idx = torch.cat([torch.arange(a, b) for a, b in v]); e = E[idx]; rows.append((k, len(v), len(idx) / tot, float(e.mean()), e.mean(0).tolist()))
    print(f"report participants, {tot} frames: activity, recordings, share of frames, SIP, contribution, per joint (L hip, R hip, L shoulder, R shoulder)")
    for k, n, sh, e, j in sorted(rows, key=lambda r: -r[3] * r[2]):
        print(f"  {k:22s} n={n:2d} share {100 * sh:5.1f}%  SIP {e:6.2f}  contribution {e * sh:5.2f}   joints " + " ".join(f"{x:5.1f}" for x in j))
    m = part >= 3; print(f"  all: SIP {float(E[m].mean()):.2f}   joints " + " ".join(f"{x:5.1f}" for x in E[m].mean(0).tolist()))
    sys.exit(0)
order = {}                                               # index of each recording within its participant (numeric prefix)
for p in sorted(set(pid)):
    for i, n in enumerate(sorted([n for n in range(len(lens)) if pid[n] == p], key=lambda n: int(names[n].split("/")[1].split(".")[0]))): order[n] = i
ordv = torch.tensor([order[n] for n in range(len(lens))])[recno]
def fit_right(P, G): return proj((G.transpose(-1, -2) @ P).sum(0))
def sip(P, G): return float(ang(P, G).mean())
AX = [1, 1, 0, 0]                                        # bone long axis: y for the thighs, x for the upper arms
def twist_only(B):
    out = []
    for j in range(4):
        q = R.from_matrix(B[j].numpy()).as_quat(); v = np.zeros(3); v[AX[j]] = 2 * np.arctan2(q[AX[j]], q[3]); out.append(torch.from_numpy(R.from_rotvec(v).as_matrix()))
    return torch.stack(out)
Ps = None
if len(sys.argv) > 4:                                    # predictions shifted by each recording's measured label lag
    sync = {r["name"]: r for r in json.load(open(sys.argv[4]))}
    def lag_of(nm):
        r = sync.get(nm); v = [r[s_][0] for s_ in ("lw", "rw", "rp") if r and r[s_] and abs(r[s_][0]) <= 12]
        return float(np.median(v)) if v else 0.0
    Ps = []; s = 0
    for n, L in enumerate(lens): Ps.append(P[s:s + L][(torch.arange(L) + round(lag_of(names[n]))).clamp(0, L - 1)]); s += L
    Ps = torch.cat(Ps)
rep = part >= 3; Bc = fit_right(P[rep], G[rep]); Bs = fit_right(P[part <= 2], G[part <= 2])
keys = ("raw", "own", "twist", "common", "selfit", "held_raw", "first3", "sync", "both"); acc = {g: {k: 0.0 for k in keys} for g in ("select", "report")}; cnt = {g: [0, 0] for g in acc}
print("participant: own constant as a rotation vector in the bone frame (deg) for L hip, R hip, L shoulder, R shoulder")
for p in sorted(set(pid)):
    m = part == p; B = fit_right(P[m], G[m]); rv = np.degrees(R.from_matrix(B.numpy()).as_rotvec()); mk, mh = m & (ordv < 3), m & (ordv >= 3); B3 = fit_right(P[mk], G[mk])
    e = dict(raw=sip(P[m], G[m]), own=sip(P[m] @ B.transpose(-1, -2), G[m]), twist=sip(P[m] @ twist_only(B).transpose(-1, -2), G[m]), common=sip(P[m] @ Bc.transpose(-1, -2), G[m]),
             selfit=sip(P[m] @ Bs.transpose(-1, -2), G[m]), held_raw=sip(P[mh], G[mh]), first3=sip(P[mh] @ B3.transpose(-1, -2), G[mh]),
             sync=sip(Ps[m], G[m]) if Ps is not None else float("nan"), both=sip(Ps[m] @ fit_right(Ps[m], G[m]).transpose(-1, -2), G[m]) if Ps is not None else float("nan"))
    print(f"  P{p:<2d} " + "  ".join("[" + ",".join(f"{x:+4.0f}" for x in rv[j]) + "]" for j in range(4)) + f"   SIP {e['raw']:5.2f} -> own constants {e['own']:5.2f} (twist part only {e['twist']:5.2f}) | later recordings {e['held_raw']:5.2f} -> constants from the first 3: {e['first3']:5.2f}")
    g = "select" if p <= 2 else "report"; cnt[g][0] += int(m.sum()); cnt[g][1] += int(mh.sum())
    for k in keys: acc[g][k] += e[k] * int((mh if k in ("held_raw", "first3") else m).sum())
for g in acc:
    a = {k: acc[g][k] / cnt[g][1 if k in ("held_raw", "first3") else 0] for k in keys}
    print(f"{g}: SIP {a['raw']:.2f} -> own constants removed {a['own']:.2f} (twist part only {a['twist']:.2f}); one constant fitted on the report participants {a['common']:.2f}; "
          f"constants fitted on the selection participants {a['selfit']:.2f}; later recordings {a['held_raw']:.2f} -> constants from the first 3 recordings {a['first3']:.2f}; "
          f"label lag removed {a['sync']:.2f}; lag and own constants {a['both']:.2f}")
