"""Are the REAL accelerations of the IMUPoser recordings on the scale of the synthetic ones the models are trained on?
(diagnostic, uses the labelled poses)
The labels are at 25 fps, the training accelerations are 2nd differences of 60 fps sensor-vertex positions, resampled to
25 fps and averaged over 5 frames.  Re-synthesising from linearly upsampled 25 fps poses inflates them (a piecewise-linear
path has impulsive 2nd differences: stored / re-synthesised = 0.62-0.66 on BMLmovi), so here the sensor-vertex POSITIONS
at 25 fps are interpolated to 60 fps with a cubic spline before the unchanged training steps.  --validate <training
file> checks that this reproduces the stored training accelerations (ratio ~1).
For the real recordings the ROOT TRANSLATION IS ZERO, because the release has none: the comparison is only meaningful
where the pelvis hardly moves (standing arm activities); there any pelvis sway ADDS to the real signal.
The real signal is brought into the label world frame with the world rotation of the M2 fit (bone ~ Rw raw Rm) and
shifted by the lag that maximises the correlation (+-8 frames).
Per sensor: correlation, RMS real, RMS synthetic, ratio of the RMS, least-squares slope of real on synthetic.
  python acc_scale_diag.py <data.pt>            python acc_scale_diag.py --validate <training file.pt> [max sequences]"""
import sys, re, numpy as np, torch
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from imuposer.config import Config
from scipy.interpolate import CubicSpline
from imuposer.datasets.synth_imu import syn_acc, _skeleton, _smooth_avg, _resample60
from imuposer.smpl.parametricModel import ParametricModel
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
SENS = ((0, 18, "lw"), (1, 19, "rw"), (3, 2, "rp"))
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
STILL = ("armraise", "armswing", "armscross", "armcross", "wav", "clap", "headmove", "box", "tennis")
dev = torch.device("cpu")
cfg = Config(project_root_dir=str(Path(__file__).resolve().parents[2]), device="cpu", mkdir=False); bm = ParametricModel(cfg.og_smpl_model_path, device=dev)
skel = _skeleton(bm, dev)
def synth25(Rl, tran=None):
    """local rotations (T,24,3,3) at 25 fps [+ root translation] -> training-style accelerations (T',6,3) at 25 fps"""
    L = torch.from_numpy(np.asarray(Rl)).float(); tr = torch.zeros(len(L), 3) if tran is None else torch.as_tensor(tran).float()
    G, P = skel.fk(L, tr); V = skel.sensor_vertices(G, P).double().numpy()                # (T,6,3) at 25 fps
    t25 = np.arange(len(V)) / 25.0; t60 = np.arange(0, t25[-1] + 1e-9, 1 / 60.0)
    V60 = torch.from_numpy(CubicSpline(t25, V, axis=0)(t60)).float()
    return _smooth_avg(_resample60(syn_acc(V60, 60.0), 25), s=5).numpy().astype(np.float64)
if sys.argv[1] == "--validate":
    d = torch.load(sys.argv[2]); mx = int(sys.argv[3]) if len(sys.argv) > 3 else 60; tot = {c: [0.0, 0.0, []] for c in (0, 1, 3)}; n = 0
    for i in range(0, len(d["pose"]), max(1, len(d["pose"]) // mx)):
        if len(d["pose"][i]) < 60: continue
        syn = synth25(d["pose"][i].numpy(), d["tran"][i]); acc = d["acc"][i].numpy().astype(np.float64); T = min(len(syn), len(acc)) - 4; n += 1
        for c in tot:
            a, b = acc[4:T, c].ravel(), syn[4:T, c].ravel(); tot[c][0] += float((a ** 2).sum()); tot[c][1] += float((b ** 2).sum()); tot[c][2].append(float(np.corrcoef(a, b)[0, 1]))
    print(f"{sys.argv[2].split('/')[-1]}: {n} sequences; stored training acceleration / re-synthesised from the 25 fps pose: " + "  ".join(f"{nm} ratio {np.sqrt(tot[c][0] / tot[c][1]):.3f} corr {np.mean(tot[c][2]):.3f}" for c, nm in ((0, "lw"), (1, "rw"), (3, "rp"))))
    sys.exit(0)
d = torch.load(sys.argv[1])
rows = []
for n, (ori, pose, acc) in enumerate(zip(d["ori"], d["pose"], d["acc"])):
    name = d["names"][n]; act = re.sub(r"^\d+\.\s*", "", name.split("/")[1]).lower().replace(" ", "")
    Rl = pose.numpy().astype(np.float64); Rg = Rl.copy()
    for j in range(1, 24): Rg[:, j] = Rg[:, PAR[j]] @ Rl[:, j]
    o = ori.numpy().astype(np.float64); raws = [o[:, c] for c, _, _ in SENS]; bones = [Rg[:, j] for _, j, _ in SENS]
    Rw, Rms, res = best(raws, bones)
    if max(np.degrees(R.from_matrix(m).magnitude()) for m in Rms) > 80: continue          # ambiguous fit (too little motion)
    syn = synth25(Rl)                                                                       # (T', 6, 3), label world frame
    real = np.einsum("ij,tsj->tsi", Rw, acc.numpy().astype(np.float64))                    # sensor world -> label world
    T = min(len(syn), len(real)) - 8; r = {}
    for c, _, nm in SENS:
        bestc = (-2, 0)
        for k in range(-8, 9):
            a = real[8 + k:T + k, c].ravel() if k >= 0 else real[8 + k:T + k, c].ravel(); b = syn[8:T, c].ravel()
            cc = np.corrcoef(a, b)[0, 1]
            if cc > bestc[0]: bestc = (cc, k)
        cc, k = bestc; a = real[8 + k:T + k, c].ravel(); b = syn[8:T, c].ravel()
        r[nm] = (cc, k, np.sqrt((a ** 2).mean()), np.sqrt((b ** 2).mean()), float((a * b).sum() / (b * b).sum()))
    rows.append((name, any(act.startswith(s) for s in STILL), len(o), r))
    print(f"{name:28s} {'still' if rows[-1][1] else '     '}  " + "   ".join(f"{nm} corr {r[nm][0]:.2f} lag {r[nm][1]:+d} rms real {r[nm][2]:5.2f} syn {r[nm][3]:5.2f} ratio {r[nm][2] / max(r[nm][3], 1e-9):4.2f} slope {r[nm][4]:4.2f}" for _, _, nm in SENS), flush=True)
for lab, sel in (("standing arm activities", [x for x in rows if x[1]]), ("all recordings (root motion missing from the synthetic signal)", rows)):
    print(lab + f" ({len(sel)} recordings):")
    for _, _, nm in SENS:
        w = np.array([x[2] for x in sel], float); rr = np.array([x[3][nm] for x in sel])
        good = rr[:, 0] > 0.6
        print(f"  {nm}: corr {np.average(rr[:, 0], weights=w):.2f}   RMS real {np.sqrt(np.average(rr[:, 2] ** 2, weights=w)):.2f}  synthetic {np.sqrt(np.average(rr[:, 3] ** 2, weights=w)):.2f}  "
              f"ratio {np.sqrt(np.average(rr[:, 2] ** 2, weights=w) / np.average(rr[:, 3] ** 2, weights=w)):.2f}   slope {np.average(rr[:, 4], weights=w):.2f}"
              + (f"   | recordings with corr > 0.6 ({int(good.sum())}): ratio {np.sqrt(np.average(rr[good, 2] ** 2, weights=w[good]) / np.average(rr[good, 3] ** 2, weights=w[good])):.2f}  slope {np.average(rr[good, 4], weights=w[good]):.2f}" if good.any() else ""))
