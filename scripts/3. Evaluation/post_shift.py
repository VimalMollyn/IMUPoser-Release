"""Post-hoc tests on saved ensemble predictions (offline_fit.py --save-pkl): what do a time shift of the predictions
against the labels, or a temporal smoothing of the predictions, do to SIP?  No model is re-run.
    pred'[t] = pred[t + k]   (k < 0 delays the predictions; fractional k interpolates)
  global k        one constant for every recording (no ground truth needed once chosen on the selection participants)
  per recording   the lag sync_diag.py measured against the ground truth (diagnostic)
  oracle          the best k per recording by SIP itself (diagnostic upper bound)
SIP is computed as in offline_fit.py (root set to identity; global orientation of hips 1, 2 and shoulders 16, 17).
  python post_shift.py <data.pt> <pred.pkl> [sync_diag json] [--only P3,P4,...]"""
import sys, json, pickle, collections, numpy as np, torch
args = [a for a in sys.argv[1:] if not a.startswith("--")]; only = None; byp_only = "--by_participant" in sys.argv
for i, a in enumerate(sys.argv):
    if a == "--only": only = set(sys.argv[i + 1].split(",")); args.remove(sys.argv[i + 1])
d = torch.load(args[0]); P = pickle.load(open(args[1], "rb")); combo = list(P["p_m"])[0]
sync = {r["name"]: r for r in json.load(open(args[2]))} if len(args) > 2 else {}
pr = torch.from_numpy(P["p_m"][combo]).double().view(-1, 24, 3, 3); gt = torch.from_numpy(P["t_m"][combo]).double().view(-1, 24, 3, 3)
lens = [len(o) for o in d["ori"]]; assert sum(lens) == len(pr), (sum(lens), len(pr))
def sipG(Rl):
    sp = Rl[:, 3] @ Rl[:, 6] @ Rl[:, 9]
    return torch.stack([Rl[:, 1], Rl[:, 2], sp @ Rl[:, 13] @ Rl[:, 16], sp @ Rl[:, 14] @ Rl[:, 17]], 1)
def ang(A, B): return torch.rad2deg(torch.acos((((A * B).sum((-1, -2)) - 1) / 2).clamp(-1, 1)))
def proj(M):
    U, _, Vt = torch.linalg.svd(M); s = torch.ones(M.shape[:-2] + (3,), dtype=M.dtype); s[..., 2] = torch.det(U @ Vt)
    return U @ torch.diag_embed(s) @ Vt
def shift(G, k):
    L = len(G); t = torch.arange(L, dtype=torch.float64) + k; lo = t.floor().long(); f = (t - lo).view(-1, 1, 1, 1)
    a, b = G[lo.clamp(0, L - 1)], G[(lo + 1).clamp(0, L - 1)]
    return a if float(k).is_integer() else proj((1 - f) * a + f * b)
def smooth(G, sig):
    if sig <= 0: return G
    r = int(np.ceil(3 * sig)); w = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float64) / sig) ** 2); w /= w.sum()
    L = len(G); idx = (torch.arange(L).view(-1, 1) + torch.arange(-r, r + 1).view(1, -1)).clamp(0, L - 1)
    return proj((G[idx] * w.view(1, -1, 1, 1, 1)).sum(1))
recs = []; s = 0
for n, L in enumerate(lens):
    nm = d["names"][n]
    if only is None or nm.split("/")[0] in only: recs.append((nm, sipG(pr[s:s + L]), sipG(gt[s:s + L])))
    s += L
N = sum(len(g) for _, g, _ in recs)
def score(fn): return sum(float(ang(fn(nm, p), g).mean(1).sum()) for nm, p, g in recs) / N
print(f"{args[0].split('/')[-1]}: {len(recs)} recordings, {N} frames.  SIP as saved: {score(lambda nm, p: p):.3f}")
def lag_of(nm):
    r = sync.get(nm); v = [r[s_][0] for s_ in ("lw", "rw", "rp") if r and r[s_] and abs(r[s_][0]) <= 12]
    return float(np.median(v)) if v else 0.0
if byp_only:                                   # just the per-participant SIP of the saved predictions (and with the measured label lag removed)
    for p in sorted({nm.split("/")[0] for nm, _, _ in recs}, key=lambda x: int(x[1:])):
        rr = [r for r in recs if r[0].split("/")[0] == p]; n = sum(len(g) for _, g, _ in rr)
        a = sum(float(ang(pp, g).mean(1).sum()) for _, pp, g in rr) / n
        b = sum(float(ang(shift(pp, round(lag_of(nm))), g).mean(1).sum()) for nm, pp, g in rr) / n if sync else float("nan")
        print(f"  {p:4s} {len(rr):3d} recordings  SIP {a:6.2f}   labels aligned {b:6.2f}")
    sys.exit(0)
KS = [-4, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 2]
print("global shift k (frames):  " + "  ".join(f"{k:+g}: {score(lambda nm, p, k=k: shift(p, k)):.2f}" for k in KS))
if sync:
    print(f"per-recording measured lag: {score(lambda nm, p: shift(p, round(lag_of(nm)))):.3f}   (median over sensors, not rounded: {score(lambda nm, p: shift(p, lag_of(nm))):.3f})")
best = {}
for nm, p, g in recs:
    best[nm] = min(((float(ang(shift(p, k), g).mean()), k) for k in np.arange(-12, 6.5, 0.5)))
print(f"oracle shift per recording: {sum(best[nm][0] * len(g) for nm, _, g in recs) / N:.3f}   chosen k: median {np.median([v[1] for v in best.values()]):+.1f}, "
      f"p10 {np.percentile([v[1] for v in best.values()], 10):+.1f}, p90 {np.percentile([v[1] for v in best.values()], 90):+.1f}")
if sync:
    a = np.array([[lag_of(nm), best[nm][1]] for nm, _, _ in recs]); print(f"  correlation of the oracle shift with the measured lag: {np.corrcoef(a[:, 0], a[:, 1])[0, 1]:.2f}")
byp = collections.defaultdict(list)
for nm, _, _ in recs: byp[nm.split("/")[0]].append(best[nm][1])
print("  oracle shift by participant (median):", {p: float(np.median(v)) for p, v in sorted(byp.items(), key=lambda kv: int(kv[0][1:]))})
for k0 in (0, -1, -1.5):
    print(f"smoothing (Gaussian sigma, frames) at global shift {k0:+g}:  " + "  ".join(f"{sg:g}: {score(lambda nm, p, sg=sg: smooth(shift(p, k0), sg)):.2f}" for sg in (0, 0.5, 1, 1.5, 2, 3)))
