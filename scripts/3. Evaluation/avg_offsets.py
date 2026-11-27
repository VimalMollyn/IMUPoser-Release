"""Average two offset estimates per recording (each given as a corrected copy of the same raw file) and write the result."""
import sys, torch
dd, raw_n, a_n, b_n, out_n = sys.argv[1:6]
raw, A, B = (torch.load(f"{dd}/{n}.pt") for n in (raw_n, a_n, b_n))
def proj(M):
    U, _, Vh = torch.linalg.svd(M); d = torch.linalg.det(U @ Vh); U = U.clone(); U[..., :, -1] *= d.unsqueeze(-1); return U @ Vh
new = dict(raw); new["ori"] = []; diff = []
for r, a, b in zip(raw["ori"], A["ori"], B["ori"]):
    r = r.view(-1, 6, 3, 3).double(); o = r.clone()
    for s in (0, 1, 3):
        Da = r[0, s].T @ a.view(-1, 6, 3, 3)[0, s].double(); Db = r[0, s].T @ b.view(-1, 6, 3, 3)[0, s].double()
        diff.append(float(torch.rad2deg(torch.acos((((Da * Db).sum() - 1) / 2).clamp(-1, 1)))))
        o[:, s] = r[:, s] @ proj(Da + Db)
    new["ori"].append(o.float())
torch.save(new, f"{dd}/{out_n}.pt"); print(f"wrote {out_n}.pt; mean angle between the two estimates {sum(diff) / len(diff):.1f} deg")
