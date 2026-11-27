"""Heading of the test recordings.  The models are not yaw-equivariant: most training hours face +z at yaw ~0 (BONES,
BMLmovi), a random-yaw augmentation hurt, and the IMUPoser recordings are heading-calibrated so that the wearer faces
+z in the sensor world frame (first-frame facing yaw within about +-30 deg).  So: how much does the score move when the
whole sensor world is turned about the vertical, and does averaging the predictions over a few headings help?
  write  the same recordings with every sensor orientation and acceleration turned about the vertical (y) by <deg>:
         python yaw_tta.py write <processed dir> <name> "<deg> <deg> ..."      -> <name>_yaw<deg>.pt   (labels unchanged:
         every metric is root-relative)
  avg    saved predictions (offline_fit.py --save-pkl) of several headings: SIP of each, and of their chordal mean per
         joint (test-time augmentation), for every subset given:
         python yaw_tta.py avg <data.pt> "<deg>=<pkl> <deg>=<pkl> ..." ["<deg>,<deg>,... ; <deg>,..."]
  The predicted facing direction (root yaw of the prediction, no ground truth) is printed per heading as well."""
import sys, pickle, numpy as np, torch
def Ry(deg):
    t = np.radians(deg); c, s = np.cos(t), np.sin(t); return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float64)
def tag(deg): return f"yaw{'m' if float(deg) < 0 else ''}{abs(float(deg)):g}"
if sys.argv[1] == "write":
    dd, name = sys.argv[2], sys.argv[3]; d = torch.load(f"{dd}/{name}.pt")
    for deg in sys.argv[4].split():
        Rm = Ry(float(deg)); new = dict(d)
        new["ori"] = [(Rm @ o.double()).to(o.dtype) for o in d["ori"]]; new["acc"] = [(a.double() @ Rm.T).to(a.dtype) for a in d["acc"]]
        torch.save(new, f"{dd}/{name}_{tag(deg)}.pt"); print("wrote", f"{name}_{tag(deg)}.pt")
    sys.exit(0)
d = torch.load(sys.argv[2]); lens = [len(o) for o in d["ori"]]; N = sum(lens)
def sipG(Rl):
    sp = Rl[:, 3] @ Rl[:, 6] @ Rl[:, 9]
    return torch.stack([Rl[:, 1], Rl[:, 2], sp @ Rl[:, 13] @ Rl[:, 16], sp @ Rl[:, 14] @ Rl[:, 17]], 1)
def ang(A, B): return torch.rad2deg(torch.acos((((A * B).sum((-1, -2)) - 1) / 2).clamp(-1, 1)))
def proj(M):
    U, _, Vt = torch.linalg.svd(M); s = torch.ones(M.shape[:-2] + (3,), dtype=M.dtype); s[..., 2] = torch.det(U @ Vt)
    return U @ torch.diag_embed(s) @ Vt
P = {}; gt = None
for kv in sys.argv[3].split():
    deg, f = kv.split("=", 1); X = pickle.load(open(f, "rb")); c = list(X["p_m"])[0]
    P[float(deg)] = torch.from_numpy(X["p_m"][c]).double().view(-1, 24, 3, 3); gt = torch.from_numpy(X["t_m"][c]).double().view(-1, 24, 3, 3)
    assert len(P[float(deg)]) == N, (len(P[float(deg)]), N)
G = sipG(gt)
def sip(pr): return float(ang(sipG(pr), G).mean())
def local(pr): return float(ang(pr[:, 1:22], gt[:, 1:22]).mean())
print(f"{sys.argv[2].split('/')[-1]}: {len(lens)} recordings, {N} frames")
for deg in sorted(P):
    f = P[deg][:, 0, :, 2]; yaw = torch.rad2deg(torch.atan2(f[:, 0], f[:, 2])) - deg; yaw = (yaw + 180) % 360 - 180
    print(f"  heading {deg:+6g}: SIP {sip(P[deg]):6.3f}   local-rotation error {local(P[deg]):6.3f}   predicted facing minus the turn: median {float(yaw.median()):+6.1f}, |.| mean {float(yaw.abs().mean()):5.1f}")
subsets = [[float(x) for x in s.split(",")] for s in sys.argv[4].split(";")] if len(sys.argv) > 4 else [sorted(P)]
for ss in subsets:
    m = proj(sum(P[k][:, 1:] for k in ss)); pr = torch.cat([P[ss[0]][:, :1], m], 1)
    print(f"  mean over headings {ss}: SIP {sip(pr):6.3f}   local-rotation error {local(pr):6.3f}")
# paired comparison with heading 0 over recordings (per-recording frame sums, bootstrap over recordings; uses labels)
if 0.0 in P and len(P) > 1:
    rec = torch.cat([torch.full((L,), n) for n, L in enumerate(lens)]); L_ = torch.tensor(lens, dtype=torch.float64)
    def per_rec(pr): return torch.zeros(len(lens), dtype=torch.float64).index_add_(0, rec, ang(sipG(pr), G).mean(1))
    base = per_rec(P[0.0]); g = torch.Generator().manual_seed(0); bi = torch.randint(0, len(lens), (4000, len(lens)), generator=g)
    part = [n.split("/")[0] for n in d["names"]]; plist = sorted(set(part), key=lambda x: int(x[1:]))
    sj = ang(sipG(P[0.0]), G).mean(0)
    print("  paired against heading 0: difference in SIP, recordings better / worse, 95% interval, by participant, by SIP joint (L hip, R hip, L sh, R sh)")
    for k in sorted(P):
        if k == 0.0: continue
        e = per_rec(P[k]); dd_ = e - base; boot = (dd_[bi].sum(1) / L_[bi].sum(1)).sort().values
        byp = " ".join(f"{p} {float(sum(dd_[i] for i in range(len(lens)) if part[i] == p) / sum(lens[i] for i in range(len(lens)) if part[i] == p)):+.2f}" for p in plist)
        dj = ang(sipG(P[k]), G).mean(0) - sj
        print(f"    {k:+6g}: {float(dd_.sum() / N):+.3f}   {int((dd_ < 0).sum())}/{int((dd_ > 0).sum())}   [{float(boot[100]):+.3f}, {float(boot[3899]):+.3f}]   {byp}   joints " + " ".join(f"{float(x):+.2f}" for x in dj))
# per recording: which single heading is best (diagnostic, uses labels), and SIP by recording at heading 0 against the mean
if 0.0 in P:
    s = 0; best = []
    for n, L in enumerate(lens):
        e = {k: float(ang(sipG(P[k][s:s + L]), G[s:s + L]).mean()) for k in P}; best.append((d["names"][n], L, min(e, key=e.get), e[0.0], min(e.values()))); s += L
    print(f"  oracle heading per recording (diagnostic): SIP {sum(b[4] * b[1] for b in best) / N:6.3f}; chosen:", " ".join(f"{b[2]:+g}" for b in best))
