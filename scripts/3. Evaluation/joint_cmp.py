"""Per-joint root-relative global rotation error (deg) of saved predictions, several models side by side, and the
constant part of the error: angle of the mean rotation between prediction and label per joint (pooled over frames)."""
import sys, pickle, numpy as np, torch
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
NAMES = "pelvis lhip rhip spine1 lknee rknee spine2 lankle rankle spine3 lfoot rfoot neck lcollar rcollar head lshoulder rshoulder lelbow relbow lwrist rwrist lhand rhand".split()
def G(Rl):
    out = [torch.eye(3, dtype=Rl.dtype).expand(len(Rl), 3, 3)]
    for j in range(1, 24): out.append(out[PAR[j]] @ Rl[:, j])
    return torch.stack(out, 1)
def ang(A, B): return torch.rad2deg(torch.acos((((A * B).sum((-1, -2)) - 1) / 2).clamp(-1, 1)))
def proj(M):
    U, _, Vt = torch.linalg.svd(M); s = torch.ones(M.shape[:-2] + (3,), dtype=M.dtype); s[..., 2] = torch.det(U @ Vt); return U @ torch.diag_embed(s) @ Vt
res = {}
for kv in sys.argv[1:]:
    n, p = kv.split("=", 1); X = pickle.load(open(p, "rb")); c = list(X["p_m"])[0]
    pr = torch.from_numpy(X["p_m"][c]).double().view(-1, 24, 3, 3); gt = torch.from_numpy(X["t_m"][c]).double().view(-1, 24, 3, 3)
    P, T = G(pr), G(gt); e = ang(P, T).mean(0); C = proj((T.transpose(-1, -2) @ P).mean(0)); I = torch.eye(3, dtype=torch.float64).expand(24, 3, 3)
    e2 = ang(P @ C.transpose(-1, -2), T).mean(0)                      # error with the pooled constant (bone side) removed
    res[n] = (e.numpy(), ang(C, I).numpy(), e2.numpy())
names = list(res); print(f"{'joint':10s} " + " ".join(f"{n:>22s}" for n in names) + "    (error | size of constant offset | error with it removed)")
for j in range(1, 22):
    print(f"{NAMES[j]:10s} " + " ".join(f"{res[n][0][j]:8.2f} {res[n][1][j]:6.2f} {res[n][2][j]:6.2f}" for n in names))
sip = [1, 2, 16, 17]
print(f"{'SIP':10s} " + " ".join(f"{res[n][0][sip].mean():8.2f} {res[n][1][sip].mean():6.2f} {res[n][2][sip].mean():6.2f}" for n in names))
