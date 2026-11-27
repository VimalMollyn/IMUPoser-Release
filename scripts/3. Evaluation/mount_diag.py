"""IMUPoser recordings: how far do the REAL sensor orientations sit from the convention the models are trained on
(orientation = the bone's global orientation, every sensor in one world frame)?

Models, per recording (bone_c(t) = ground-truth global orientation of the bone sensor c sits on, raw_c(t) = stored):
  M1  bone_c ~ Rw raw_c            one world rotation, sensors bone-aligned       (= the training convention)
  M2  bone_c ~ Rw raw_c Rm_c       one world rotation + a constant mount offset per sensor
  M4  bone_c ~ Rw_c raw_c Rm_c     a world rotation per sensor + mount offset     (sensors do not share a world frame)
The fits are initialised in closed form from RELATIVE rotations (bone_t bone_s^T = Rw raw_t raw_s^T Rw^T, so the
rotation vectors of relative rotations are related by Rw alone; the same in the body frame for Rm), because plain
alternating least squares from the identity gets stuck in local minima on rich motion.
With --write: variants of the file with the mount offsets removed (ori_c <- raw_c Rm_c) and with the orientation
replaced by the ground-truth bone orientation in the stored world frame (ori_c <- Rw^T bone_c), for headroom evals.
  python mount_diag.py <processed dir> <split> [--write]"""
import sys, json, collections, numpy as np, torch
from scipy.spatial.transform import Rotation as R
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
SENS = ((0, 18, "lw"), (1, 19, "rw"), (2, 1, "lp"), (3, 2, "rp"), (4, 15, "head"))
def proj(Mx):
    U, _, Vt = np.linalg.svd(Mx); return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
def ang(A, B): return np.degrees(np.arccos(np.clip((np.einsum("...ij,...ij->...", A, B) - 1) / 2, -1, 1)))
def fitR(raw, bone): return proj(np.einsum("tji,tjk->ik", raw, bone))
T_ = lambda X: np.swapaxes(X, -1, -2)
def relvec(Rs, world, deltas=(4, 9, 17, 33)):
    out = []
    for dl in deltas:
        if len(Rs) <= dl + 2: continue
        rel = Rs[dl:] @ T_(Rs[:-dl]) if world else T_(Rs[:-dl]) @ Rs[dl:]
        out.append(R.from_matrix(rel).as_rotvec())
    return np.concatenate(out)
def init_w(raws, bones):
    """closed-form world rotation from relative-rotation axes, pooled over the given sensors"""
    A = np.zeros((3, 3)); n = 0
    for raw, bone in zip(raws, bones):
        vr, vb = relvec(raw, True), relvec(bone, True); a = np.linalg.norm(vb, axis=1); ok = (a > np.radians(8)) & (a < np.radians(150)) & (np.linalg.norm(vr, axis=1) > np.radians(8))
        A += vb[ok].T @ vr[ok]; n += int(ok.sum())
    return (proj(A) if n >= 20 else np.eye(3)), n
def refine(raws, bones, Rw, shared=True, it=60, fixm=False):
    Rws = [Rw.copy() for _ in raws] if not shared else Rw.copy()
    for _ in range(it):
        Rms = [np.eye(3) if fixm else fitR((Rws if shared else Rws[i]) @ r, b) for i, (r, b) in enumerate(zip(raws, bones))]
        if shared: Rws = proj(sum(np.einsum("tij,tkj->ik", b, r @ m) for r, b, m in zip(raws, bones, Rms)))
        else: Rws = [proj(np.einsum("tij,tkj->ik", b, r @ m)) for r, b, m in zip(raws, bones, Rms)]
    Rms = [np.eye(3) if fixm else fitR((Rws if shared else Rws[i]) @ r, b) for i, (r, b) in enumerate(zip(raws, bones))]
    res = [ang((Rws if shared else Rws[i]) @ r @ Rms[i], b).mean() for i, (r, b) in enumerate(zip(raws, bones))]
    return Rws, Rms, res
def best(raws, bones, shared, fixm=False):
    cands = [init_w(raws, bones)[0], np.eye(3)] + [R.from_euler(ax, 180, degrees=True).as_matrix() for ax in "xyz"]
    outs = [refine(raws, bones, c, shared, fixm=fixm) for c in cands]
    return min(outs, key=lambda o: sum(o[2]))
dd, split = sys.argv[1], sys.argv[2]; write = "--write" in sys.argv
d = torch.load(f"{dd}/{split}.pt"); rows = []; fix_ori, orc_ori = [], []
for n, (ori, pose) in enumerate(zip(d["ori"], d["pose"])):
    Rl = pose.numpy().astype(np.float64); Rg = Rl.copy()
    for j in range(1, 24): Rg[:, j] = Rg[:, PAR[j]] @ Rl[:, j]
    o = ori.numpy().astype(np.float64); L = len(o)
    raws = [o[:, c] for c, _, _ in SENS]; bones = [Rg[:, j] for _, j, _ in SENS]
    _, npair = init_w(raws, bones)
    Rw1 = proj(sum(np.einsum("tij,tkj->ik", b, r) for r, b in zip(raws, bones))); m1 = [ang(Rw1 @ r, b).mean() for r, b in zip(raws, bones)]
    Rw2, Rm2, m2 = best(raws, bones, True)
    m4 = [best([r], [b], False)[2][0] for r, b in zip(raws, bones)]
    rows.append(dict(name=d["names"][n], L=L, npair=npair, m1=m1, m2=m2, m4=m4, rm=[R.from_matrix(m).as_rotvec().tolist() for m in Rm2]))
    f = ori.clone(); g = ori.clone()
    for i, (c, j, _) in enumerate(SENS):
        f[:, c] = torch.from_numpy(o[:, c] @ Rm2[i]).to(ori.dtype); g[:, c] = torch.from_numpy(Rw2.T @ Rg[:, j]).to(ori.dtype)
    fix_ori.append(f); orc_ori.append(g)
w = np.array([r["L"] for r in rows], float); w /= w.sum(); nm = [s[2] for s in SENS]
print(f"{split}: {len(rows)} recordings, {sum(r['L'] for r in rows) / 25 / 3600:.2f} h.  Orientation residual (deg), time-weighted mean:")
for k, lab in (("m1", "M1 one world rotation, bone-aligned (training convention)"), ("m2", "M2 + constant mount offset per sensor"), ("m4", "M4 + own world rotation per sensor")):
    s = np.array([r[k] for r in rows]); print(f"  {lab:60s}", "  ".join(f"{nm[i]} {float((s[:, i] * w).sum()):5.1f}" for i in range(5)))
rm = np.degrees(np.array([r["rm"] for r in rows])); mag = np.linalg.norm(rm, axis=-1)
print("mount offset |Rm| per sensor (deg): mean / median / p90 :", "  ".join(f"{nm[i]} {mag[:, i].mean():.1f}/{np.median(mag[:, i]):.1f}/{np.percentile(mag[:, i], 90):.1f}" for i in range(5)))
print("mount offset mean |component| about the bone-frame x / y / z axes:", "  ".join(f"{nm[i]} {np.abs(rm[:, i, 0]).mean():.0f}/{np.abs(rm[:, i, 1]).mean():.0f}/{np.abs(rm[:, i, 2]).mean():.0f}" for i in range(5)))
byp = collections.defaultdict(list)
for r, v in zip(rows, rm): byp[r["name"].split("/")[0]].append(v)
for p, v in sorted(byp.items(), key=lambda kv: int(kv[0][1:])):
    v = np.array(v); Rs = [R.from_rotvec(np.radians(v[:, i])) for i in range(5)]
    spread = [float(np.degrees((Rs[i].mean().inv() * Rs[i]).magnitude()).mean()) for i in range(5)]
    print(f"  {p:4s} n={len(v):2d}  mean mount offset (deg) " + " ".join(f"{nm[i]} {np.degrees(Rs[i].mean().magnitude()):5.1f}" for i in range(5)) + "   spread within participant " + " ".join(f"{s:4.1f}" for s in spread))
json.dump(rows, open(f"{dd}/../logs/mount_diag_{split}.json", "w"))
if write:
    for tag, oo in (("mountfix", fix_ori), ("oracleori", orc_ori)):
        new = dict(d); new["ori"] = oo; torch.save(new, f"{dd}/{split}_{tag}.pt")
    print("wrote", f"{split}_mountfix.pt", f"{split}_oracleori.pt")
