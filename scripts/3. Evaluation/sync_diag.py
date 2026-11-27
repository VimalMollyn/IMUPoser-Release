"""Is there a time offset between the real IMU streams and the ground-truth pose in the IMUPoser recordings?
Frame-invariant test: the angular SPEED of a sensor (from its orientation) and of the bone it sits on do not depend on any
constant rotation, so their cross-correlation gives the lag directly. Then the orientation residual (two constants per
recording) is re-measured at that lag. lag > 0 means the IMU stream is LATE (IMU sample t matches pose t - lag)."""
import sys, numpy as np, torch
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
def proj(Mx):
    U, _, Vt = np.linalg.svd(Mx); return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
def ang(A, B): return np.degrees(np.arccos(np.clip((np.einsum("...ij,...ij->...", A, B) - 1) / 2, -1, 1)))
def fitR(raw, bone): return proj(np.einsum("tji,tjk->ik", raw, bone) / len(raw))
def resid(raw, bone, it=25):
    Rw = np.eye(3)
    for _ in range(it):
        Rm = fitR(Rw @ raw, bone); Rw = proj(np.einsum("tij,tkj->ik", bone, raw @ Rm) / len(raw))
    return ang(Rw @ raw @ Rm, bone).mean()
def speed(Rs): return ang(Rs[1:], Rs[:-1]) * 25.0          # deg/s
def shift(a, b, k):                                         # pairs a[t + k] with b[t]
    return (a[k:], b[:len(b) - k]) if k >= 0 else (a[:len(a) + k], b[-k:])
dd, split = sys.argv[1], sys.argv[2]; K = 30
d = torch.load(f"{dd}/{split}.pt")
SENS = ((0, 18, "lw"), (1, 19, "rw"), (3, 2, "rp"), (2, 1, "lp"), (4, 15, "head"))
rows = []
for n, (ori, pose) in enumerate(zip(d["ori"], d["pose"])):
    Rl = pose.numpy().astype(np.float64); Rg = Rl.copy()
    for j in range(1, 24): Rg[:, j] = Rg[:, PAR[j]] @ Rl[:, j]
    o = ori.numpy().astype(np.float64); L = len(o)
    if L < 150: continue
    r = {"name": d["names"][n], "L": L}
    for c, j, nm in SENS:
        ws, wb = speed(o[:, c]), speed(Rg[:, j])
        if wb.std() < 3 or ws.std() < 3: r[nm] = None; continue
        cc = []
        for k in range(-K, K + 1):
            a, b = shift(ws, wb, k); cc.append(np.corrcoef(a, b)[0, 1])
        cc = np.array(cc); kb = int(np.argmax(cc)) - K
        a0, b0 = o[:, c], Rg[:, j]; a1, b1 = shift(o[:, c], Rg[:, j], kb)
        r[nm] = (kb, cc[K], cc.max(), resid(a0, b0), resid(a1, b1), wb.mean())
    rows.append(r)
    if n % 12 == 0:
        print(r["name"][:24].ljust(24), " ".join(f"{nm}:lag{r[nm][0]:+d} c0={r[nm][1]:.2f} c*={r[nm][2]:.2f} res {r[nm][3]:.0f}->{r[nm][4]:.0f}" if r[nm] else f"{nm}:-" for _, _, nm in SENS), flush=True)
print("\nsensor  recs | lag frames @25fps: median  p10  p90  mean|lag| | speed corr at lag 0 -> best | orientation residual at lag 0 -> at the recording's lag")
for _, _, nm in SENS:
    s = np.array([r[nm] for r in rows if r[nm]]); w = np.array([r["L"] for r in rows if r[nm]], float); w /= w.sum()
    if len(s) == 0: continue
    print(f"{nm:6s} {len(s):5d} | {np.median(s[:, 0]):6.1f} {np.percentile(s[:, 0], 10):5.1f} {np.percentile(s[:, 0], 90):5.1f} {np.abs(s[:, 0]).mean():6.1f} | {(s[:, 1] * w).sum():.2f} -> {(s[:, 2] * w).sum():.2f} | {(s[:, 3] * w).sum():5.1f} -> {(s[:, 4] * w).sum():5.1f}")
import collections
byp = collections.defaultdict(list)
for r in rows:
    for nm in ("lw", "rw"):
        if r[nm]: byp[r["name"].split("/")[0]].append(r[nm][0])
print("wrist lag by participant (median, min, max):", {p: (float(np.median(v)), int(min(v)), int(max(v))) for p, v in sorted(byp.items(), key=lambda kv: int(kv[0][1:]))})
import json; json.dump([{k: (list(map(float, v)) if isinstance(v, tuple) else v) for k, v in r.items()} for r in rows], open(f"{dd}/../logs/sync_diag_{split}.json", "w"))
