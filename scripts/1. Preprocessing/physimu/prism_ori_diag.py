import sys, glob, pickle, warnings, numpy as np
warnings.filterwarnings("ignore")
from scipy.spatial.transform import Rotation as R
root = sys.argv[1]; step = int(sys.argv[2]) if len(sys.argv) > 2 else 10
def proj(Mx):
    U, _, Vt = np.linalg.svd(Mx); return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
def ang(A, B): return np.degrees(np.arccos(np.clip((np.einsum("...ij,...ij->...", A, B) - 1) / 2, -1, 1)))
def fitR(raw, bone): return proj(np.einsum("tji,tjk->ik", raw, bone) / len(raw))
def fitLR(raw, bone, it=30, yaw=False):
    Rw = np.eye(3)
    for _ in range(it):
        Rm = fitR(Rw @ raw, bone)
        A = np.einsum("tij,tkj->ik", bone, raw @ Rm) / len(raw)
        if yaw:   # best rotation about z: maximise trace(Rz^T A)
            th = np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1]); Rw = R.from_euler("z", th).as_matrix()
        else: Rw = proj(A)
    return Rw, Rm
def box(x, n=20): 
    k = np.ones(n) / n; return np.stack([np.convolve(x[:, i], k, mode="same") for i in range(3)], 1)
files = sorted(glob.glob(f"{root}/subj*/*.pkl"))[::step]; rows = []
for f in files:
    d = pickle.load(open(f, "rb")); F = d["smpl_params"]["poses"].shape[0]
    syn = d["info"]["data_info"].get("synth_imu_frames") or {}
    for site in ("L_Wrist", "R_Wrist"):
        bad = np.zeros(F, bool)
        for k, v in syn.items():
            if str(k) in site or site in str(k):
                v = np.asarray(v).astype(int).ravel(); bad[v[v < F]] = True
        if bad.mean() > 0.02: continue
        raw = np.asarray(d["imu"][site]["ori_world"], np.float64)[::4]; gt = np.asarray(d["imu_gt"][site]["ori_world"], np.float64)[::4]
        Rw, Rm = fitLR(raw, gt); Rwy, Rmy = fitLR(raw, gt, yaw=True)
        rv = np.degrees(R.from_matrix(Rw).as_rotvec())
        # halves: fit on the first half, test on the second (is the offset constant within a take?)
        h = len(raw) // 2; Rw1, Rm1 = fitLR(raw[:h], gt[:h]); e_x = ang(Rw1 @ raw[h:] @ Rm1, gt[h:]).mean()
        a_r = box(np.asarray(d["imu"][site]["acc_world_filt"], np.float64))[100:-100:4]; a_g = box(np.asarray(d["imu_gt"][site]["acc_world"], np.float64))[100:-100:4]
        rm = lambda a: np.sqrt(((a - a_g) ** 2).sum(-1).mean())
        row = dict(e_R=ang(raw @ fitR(raw, gt), gt).mean(), e_LR=ang(Rw @ raw @ Rm, gt).mean(), e_yawLR=ang(Rwy @ raw @ Rmy, gt).mean(), e_half=e_x,
                   Rw_x=rv[0], Rw_y=rv[1], Rw_z=rv[2], acc_rmse=rm(a_r), acc_rmse_Rw=rm(a_r @ Rw.T), acc_rmse_yaw=rm(a_r @ Rwy.T),
                   corr=np.corrcoef(a_r.ravel(), a_g.ravel())[0, 1], corr_Rw=np.corrcoef((a_r @ Rw.T).ravel(), a_g.ravel())[0, 1])
        rows.append(row); print(f.split("/")[-2], f.split("/")[-1][:8], site[0], " ".join(f"{k}={v:.2f}" if "corr" in k or "rmse" in k else f"{k}={v:.1f}" for k, v in row.items()), flush=True)
print("MEAN", len(rows), " ".join(f"{k}={np.mean([r[k] for r in rows]):.2f}" for k in rows[0]))
print("MEAN |Rw| components", " ".join(f"{k}={np.mean([abs(r[k]) for r in rows]):.1f}" for k in ("Rw_x", "Rw_y", "Rw_z")))
