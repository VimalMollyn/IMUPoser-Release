"""(1) Real recordings: can the offsets be explained as WORLD-side constants per sensor (the form the training augmentation
uses, bone_c ~ Rw_c raw_c)? Closed form per sensor. (2) Writes copies of a clean synthetic file with random constant
offsets injected per recording and sensor, on the right (mounting: ori R) or on the left (world side: R ori)."""
import sys, json, numpy as np, torch
from scipy.spatial.transform import Rotation as R
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
SENS = ((0, 18, "lw"), (1, 19, "rw"), (2, 1, "lp"), (3, 2, "rp"), (4, 15, "head"))
def proj(Mx):
    U, _, Vt = np.linalg.svd(Mx); return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
def ang(A, B): return np.degrees(np.arccos(np.clip((np.einsum("...ij,...ij->...", A, B) - 1) / 2, -1, 1)))
dd = sys.argv[1]
for split in ("imuposer_sel", "imuposer_test8"):
    d = torch.load(f"{dd}/{split}.pt"); res = []; Ls = []
    for ori, pose in zip(d["ori"], d["pose"]):
        Rl = pose.numpy().astype(np.float64); Rg = Rl.copy()
        for j in range(1, 24): Rg[:, j] = Rg[:, PAR[j]] @ Rl[:, j]
        o = ori.numpy().astype(np.float64)
        res.append([ang(proj(np.einsum("tij,tkj->ik", Rg[:, j], o[:, c])) @ o[:, c], Rg[:, j]).mean() for c, j, _ in SENS]); Ls.append(len(o))
    w = np.array(Ls, float); w /= w.sum(); res = np.array(res)
    print(f"{split}: M3 world-side constant per sensor, no mount offset:", "  ".join(f"{SENS[i][2]} {float((res[:, i] * w).sum()):5.1f}" for i in range(5)))
# measured mount-offset distribution (test8 json): draw from the empirical rotvecs of the SEL participants only
rm = np.array([r["rm"] for r in json.load(open(f"{dd}/../logs/mount_diag_imuposer_sel.json"))])   # (rec, 5, 3) radians
src = sys.argv[2]; d = torch.load(f"{dd}/{src}.pt"); rng = np.random.RandomState(0)
for tag in ("mountR", "mountL", "mountR_iso20", "mountL_iso20"):
    new = dict(d); new["ori"] = []; offs = []
    for ori in d["ori"]:
        o = ori.clone(); row = []
        for c in range(5):
            if "iso20" in tag:
                v = rng.randn(3); v = v / np.linalg.norm(v) * np.radians(20.0)
            else:
                v = rm[rng.randint(len(rm)), c]
            Rc = torch.from_numpy(R.from_rotvec(v).as_matrix()).to(o.dtype); row.append(v.tolist())
            o[:, c] = (o[:, c] @ Rc.T) if "mountR" in tag else (Rc @ o[:, c])        # mountR: raw = bone Rm^T, so bone = raw Rm
        new["ori"].append(o); offs.append(row)
    torch.save(new, f"{dd}/{src}_{tag}.pt"); json.dump(offs, open(f"{dd}/../logs/{src}_{tag}_offsets.json", "w"))
print("wrote", [f"{src}_{t}.pt" for t in ("mountR", "mountL", "mountR_iso20", "mountL_iso20")], "| mean |offset| drawn from sel (deg):", np.degrees(np.linalg.norm(rm, axis=-1)).mean(0).round(1))
