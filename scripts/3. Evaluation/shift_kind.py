"""Is the gain of a test-time setting (pred B vs pred A, same recordings) a CONSTANT shift of the predicted SIP
orientations (which would only suit these wearers' label offsets) or motion-dependent?  sel only.
  python shift_kind.py <data.pt> <A.pkl> <B.pkl> [more B ...] [--parts 3-10]"""
import sys, pickle, numpy as np, torch
from scipy.spatial.transform import Rotation as R
# --parts 3-10 keeps only those participants (e.g. the report participants of imuposer_all)
keep = None
if "--parts" in sys.argv:
    i = sys.argv.index("--parts"); lo, hi = (int(x) for x in sys.argv[i + 1].split("-")); keep = (lo, hi); del sys.argv[i:i + 2]
d = torch.load(sys.argv[1]); lens_all = [len(o) for o in d["ori"]]
ok = [keep is None or keep[0] <= int(n.split("/")[0][1:]) <= keep[1] for n in d["names"]]
fmask = torch.cat([torch.full((L,), bool(o)) for L, o in zip(lens_all, ok)])
d = {"names": [n for n, o in zip(d["names"], ok) if o], "ori": [x for x, o in zip(d["ori"], ok) if o]}; lens = [len(o) for o in d["ori"]]
def load(f):
    X = pickle.load(open(f, "rb")); c = list(X["p_m"])[0]
    return torch.from_numpy(X["p_m"][c]).double().view(-1, 24, 3, 3)[fmask], torch.from_numpy(X["t_m"][c]).double().view(-1, 24, 3, 3)[fmask]
def sipG(Rl):
    sp = Rl[:, 3] @ Rl[:, 6] @ Rl[:, 9]
    return torch.stack([Rl[:, 1], Rl[:, 2], sp @ Rl[:, 13] @ Rl[:, 16], sp @ Rl[:, 14] @ Rl[:, 17]], 1)
def ang(A, B): return torch.rad2deg(torch.acos((((A * B).sum((-1, -2)) - 1) / 2).clamp(-1, 1)))
def proj(M):
    U, _, Vt = torch.linalg.svd(M); s = torch.ones(M.shape[:-2] + (3,), dtype=M.dtype); s[..., 2] = torch.det(U @ Vt)
    return U @ torch.diag_embed(s) @ Vt
def fit_right(P, G): return proj((G.transpose(-1, -2) @ P).sum(0))
part = torch.cat([torch.full((L,), int(d["names"][n].split("/")[0][1:])) for n, L in enumerate(lens)]); ps = sorted(set(part.tolist()))
pa, gt = load(sys.argv[2]); A, G = sipG(pa), sipG(gt)
def own_removed(P):
    out = P.clone()
    for p in ps: m = part == p; out[m] = P[m] @ fit_right(P[m], G[m]).transpose(-1, -2)
    return out
rv = lambda M: "[" + ",".join(f"{x:+5.1f}" for x in np.degrees(R.from_matrix(M.numpy()).as_rotvec())) + "]"
print(f"A = {sys.argv[2].split('/')[-1]}: SIP {float(ang(A, G).mean()):.3f}; own constants removed {float(ang(own_removed(A), G).mean()):.3f}")
for f in sys.argv[3:]:
    pb, _ = load(f); B = sipG(pb)
    Mj = fit_right(B, A)                                        # constant shift per joint: B ~ A M
    Ac = A @ Mj                                                  # A with only that constant shift applied
    print(f"B = {f.split('/')[-1]}: SIP {float(ang(B, G).mean()):.3f} ({float(ang(B, G).mean() - ang(A, G).mean()):+.3f});  A with B's constant shift only {float(ang(Ac, G).mean()):.3f} ({float(ang(Ac, G).mean() - ang(A, G).mean()):+.3f});  "
          f"own constants removed {float(ang(own_removed(B), G).mean()):.3f} ({float(ang(own_removed(B), G).mean() - ang(own_removed(A), G).mean()):+.3f})")
    # paired over recordings: raw SIP and SIP with each participant's own constants removed (bootstrap over recordings)
    rec = torch.cat([torch.full((L,), n) for n, L in enumerate(lens)]); Lt = torch.tensor(lens, dtype=torch.float64)
    g = torch.Generator().manual_seed(0); bi = torch.randint(0, len(lens), (4000, len(lens)), generator=g)
    for lab, ea, eb in (("raw", ang(A, G), ang(B, G)), ("own constants removed", ang(own_removed(A), G), ang(own_removed(B), G))):
        dd = torch.zeros(len(lens), dtype=torch.float64).index_add_(0, rec, (eb - ea).mean(1)); boot = (dd[bi].sum(1) / Lt[bi].sum(1)).sort().values
        byp = " ".join(f"P{p} {float(dd[[i for i in range(len(lens)) if d['names'][i].startswith(f'P{p}/')]].sum() / sum(lens[i] for i in range(len(lens)) if d['names'][i].startswith(f'P{p}/'))):+.2f}" for p in ps)
        print(f"      paired, {lab}: {float(dd.sum() / Lt.sum()):+.3f}   {int((dd < 0).sum())}/{int((dd > 0).sum())} recordings   95% [{float(boot[100]):+.3f}, {float(boot[3899]):+.3f}]   {byp}")
    print("      constant shift B vs A per joint (deg, bone frame; L hip, R hip, L sh, R sh): " + " ".join(rv(Mj[j]) for j in range(4)) + f"   mean |B vs A| {float(ang(B, A).mean()):.2f}")
    for p in ps:
        m = part == p; print(f"      P{p}: label offsets of A {' '.join(rv(fit_right(A[m], G[m])[j]) for j in range(4))}  ->  of B {' '.join(rv(fit_right(B[m], G[m])[j]) for j in range(4))}")
