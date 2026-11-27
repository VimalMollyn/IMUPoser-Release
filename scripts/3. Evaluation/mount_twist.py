"""What is the time-varying part of the sensor-vs-bone orientation gap made of?  (diagnostic, uses ground truth)
After the M2 fit of mount_diag.py (bone_c ~ Rw raw_c Rm_c) the residual rotation in the bone frame is
    r_c(t) = bone_c(t)^T Rw raw_c(t) Rm_c .
For each sensor: RMS of its components about the bone-frame x / y / z axes (x = the long axis of forearm and of the
T-pose arm, y = the long axis of the thigh), and for the wrists how much of the x (twist) component is explained by the
ground-truth twist of the elbow joint and of the wrist joint -- a watch sits at the distal end of the forearm, the
training convention gives it the orientation of the elbow joint (SMPL 18/19).  Also refits M2 against alternative
targets: the hand (SMPL 20/21) and elbow orientation with a fraction f of the wrist joint's twist added.
  python mount_twist.py <processed dir> <split>"""
import sys, importlib.util, numpy as np, torch
from scipy.spatial.transform import Rotation as R
sys.argv, argv = [sys.argv[0], "", ""], sys.argv
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
SENS = ((0, 18, "lw"), (1, 19, "rw"), (2, 1, "lp"), (3, 2, "rp"), (4, 15, "head"))
T_ = lambda X: np.swapaxes(X, -1, -2)
def proj(Mx):
    U, _, Vt = np.linalg.svd(Mx); return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
def ang(A, B): return np.degrees(np.arccos(np.clip((np.einsum("...ij,...ij->...", A, B) - 1) / 2, -1, 1)))
def fitR(raw, bone): return proj(np.einsum("tji,tjk->ik", raw, bone))
def relvec(Rs, deltas=(4, 9, 17, 33)):
    return np.concatenate([R.from_matrix(Rs[dl:] @ T_(Rs[:-dl])).as_rotvec() for dl in deltas if len(Rs) > dl + 2])
def init_w(raws, bones):
    A = np.zeros((3, 3)); n = 0
    for raw, bone in zip(raws, bones):
        vr, vb = relvec(raw), relvec(bone); a = np.linalg.norm(vb, axis=1); ok = (a > np.radians(8)) & (a < np.radians(150)) & (np.linalg.norm(vr, axis=1) > np.radians(8))
        A += vb[ok].T @ vr[ok]; n += int(ok.sum())
    return proj(A) if n >= 20 else np.eye(3)
def refine(raws, bones, Rw, it=60):
    for _ in range(it):
        Rms = [fitR(Rw @ r, b) for r, b in zip(raws, bones)]
        Rw = proj(sum(np.einsum("tij,tkj->ik", b, r @ m) for r, b, m in zip(raws, bones, Rms)))
    Rms = [fitR(Rw @ r, b) for r, b in zip(raws, bones)]
    return Rw, Rms, [ang(Rw @ r @ m, b).mean() for r, b, m in zip(raws, bones, Rms)]
def best(raws, bones):
    cands = [init_w(raws, bones), np.eye(3)] + [R.from_euler(ax, 180, degrees=True).as_matrix() for ax in "xyz"]
    return min((refine(raws, bones, c) for c in cands), key=lambda o: sum(o[2]))
def twist_x(M):
    """signed twist angle (rad) of rotation matrices about the x axis, and the twist as rotation matrices"""
    q = R.from_matrix(M).as_quat(); a = 2 * np.arctan2(q[:, 0], q[:, 3]); a = (a + np.pi) % (2 * np.pi) - np.pi
    return a
def rotx(a): return R.from_rotvec(np.stack([a, 0 * a, 0 * a], 1)).as_matrix()
dd, split = argv[1], argv[2]
d = torch.load(f"{dd}/{split}.pt"); nm = [s[2] for s in SENS]
comp = [[] for _ in SENS]; reg = {0: [], 1: []}; alt = {}; W = []
for n, (ori, pose) in enumerate(zip(d["ori"], d["pose"])):
    Rl = pose.numpy().astype(np.float64); Rg = Rl.copy()
    for j in range(1, 24): Rg[:, j] = Rg[:, PAR[j]] @ Rl[:, j]
    o = ori.numpy().astype(np.float64); L = len(o); W.append(L)
    raws = [o[:, c] for c, _, _ in SENS]; bones = [Rg[:, j] for _, j, _ in SENS]
    Rw, Rms, res = best(raws, bones)
    for i in range(5):
        r = R.from_matrix(T_(bones[i]) @ Rw @ raws[i] @ Rms[i]).as_rotvec(); comp[i].append(np.degrees(r))
    for i, (je, jw) in ((0, (18, 20)), (1, (19, 21))):
        rx = np.degrees(R.from_matrix(T_(bones[i]) @ Rw @ raws[i] @ Rms[i]).as_rotvec()[:, 0])
        te, tw = np.degrees(twist_x(Rl[:, je])), np.degrees(twist_x(Rl[:, jw]))
        reg[i].append((rx, te, tw))
    # alternative targets for the wrist sensors (the other three sensors keep their bone)
    tgts = {"elbow (training convention)": (Rg[:, 18], Rg[:, 19]), "hand (wrist joint)": (Rg[:, 20], Rg[:, 21])}
    for f in (0.25, 0.5, 0.75, 1.0):
        tgts[f"elbow + {f:.2f} x wrist twist"] = tuple(Rg[:, je] @ rotx(f * twist_x(Rl[:, jw])) for je, jw in ((18, 20), (19, 21)))
    for f in (0.25, 0.5):
        tgts[f"elbow - {f:.2f} x elbow twist"] = tuple(Rg[:, je] @ rotx(-f * twist_x(Rl[:, je])) for je in (18, 19))
    for k, (bl, br) in (tgts.items() if "--alt" in argv else ()):
        _, _, rs = best(raws, [bl, br] + bones[2:]); alt.setdefault(k, []).append(rs[:2])
w = np.array(W, float); w /= w.sum()
print(f"{split}: {len(W)} recordings, {sum(W) / 25 / 3600:.2f} h")
print("residual after M2, RMS of the bone-frame components (deg)  x / y / z   |  mean angle")
for i in range(5):
    c = np.concatenate(comp[i]); print(f"  {nm[i]:5s} {np.sqrt((c[:, 0] ** 2).mean()):5.1f} / {np.sqrt((c[:, 1] ** 2).mean()):5.1f} / {np.sqrt((c[:, 2] ** 2).mean()):5.1f}   |  {np.linalg.norm(c, axis=1).mean():5.1f}")
def movavg(x, k):
    if len(x) <= k: return np.repeat(x.mean(0, keepdims=True), len(x), 0)
    c = np.cumsum(np.concatenate([np.zeros((1, x.shape[1])), x]), 0); h = k // 2; i = np.arange(len(x)); lo = np.clip(i - h, 0, len(x)); hi = np.clip(i + h + 1, 0, len(x))
    return (c[hi] - c[lo]) / (hi - lo)[:, None]
print("how fast is the residual?  RMS angle (deg) of: all | what a constant per 5 s window leaves | what a 1 s moving average leaves")
for i in range(5):
    tot = np.concatenate(comp[i]); f5 = np.concatenate([c - movavg(c, 125) for c in comp[i]]); f1 = np.concatenate([c - movavg(c, 25) for c in comp[i]])
    rms = lambda v: np.sqrt((v ** 2).sum(1).mean())
    print(f"  {nm[i]:5s} {rms(tot):5.1f} | {rms(f5):5.1f} | {rms(f1):5.1f}")
print("ground-truth joint twist about the forearm axis (deg, std over time):")
for i, lab in ((0, "left"), (1, "right")):
    rx = np.concatenate([a for a, _, _ in reg[i]]); te = np.concatenate([b for _, b, _ in reg[i]]); tw = np.concatenate([c for _, _, c in reg[i]])
    # per-recording demeaned regression of the residual twist on the elbow and wrist joint twist
    X, y = [], []
    for a, b, c in reg[i]: X.append(np.stack([b - b.mean(), c - c.mean()], 1)); y.append(a - a.mean())
    X = np.concatenate(X); y = np.concatenate(y); coef, *_ = np.linalg.lstsq(X, y, rcond=None); pred = X @ coef
    r2 = 1 - ((y - pred) ** 2).sum() / (y ** 2).sum()
    ce = np.corrcoef(X[:, 0], y)[0, 1]; cw = np.corrcoef(X[:, 1], y)[0, 1]
    print(f"  {lab:5s} elbow twist std {te.std():5.1f}  wrist twist std {tw.std():5.1f}  residual twist std {y.std():5.1f}"
          f"   corr(residual, elbow twist) {ce:+.2f}  corr(residual, wrist twist) {cw:+.2f}   fit: {coef[0]:+.2f} x elbow {coef[1]:+.2f} x wrist, R2 {r2:.2f}, left over {np.sqrt(((y - pred) ** 2).mean()):.1f}")
print("M2 residual at the wrists (deg, time-weighted) against alternative target orientations:")
for k, v in alt.items():
    v = np.array(v); print(f"  {k:32s} lw {float((v[:, 0] * w).sum()):5.2f}  rw {float((v[:, 1] * w).sum()):5.2f}")
