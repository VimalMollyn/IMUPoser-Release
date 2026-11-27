"""Degrade a clean mocap clip to RoMo-like (video-estimated) quality, calibrated on the two signatures measured in the RoMo
probe (NEWDATA_RESULTS section 18): wrist rotational acceleration ~55-60 % of mocap, and jitter (share of wrist acc power
above 6 Hz ~0.066 at 25 fps). Low-pass (zero-phase Butterworth on rotation matrices + translation) loses dynamics, per-frame
Gaussian noise adds jitter. Output: 30 fps clip npz (same format as the RoMo clip) + a plainly smoothed version.
  python tc_degrade.py <repo root> <clean clip.npz> <out stem>"""
import sys
import numpy as np, torch
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.spatial.transform import Rotation as sRot
from imuposer.config import Config
from imuposer.smpl.parametricModel import ParametricModel
from imuposer import math as M
from imuposer.datasets.synth_imu import synthesize_sequences, amass_dir_to_25fps, resample_linear, resample_pose_aa, _project_so3

root, clip_p, stem = sys.argv[1:4]
dev = torch.device("cpu"); torch.set_num_threads(6)
cfg = Config(project_root_dir=root, device="cpu", mkdir=False)
bm = ParametricModel(cfg.og_smpl_model_path, device=dev)
c = np.load(clip_p, allow_pickle=True)
aa30 = torch.from_numpy(c["aa60"][::2].copy()); tr30 = torch.from_numpy(c["tr60"][::2].copy()); T = aa30.shape[0]
R30 = M.axis_angle_to_rotation_matrix(aa30.reshape(-1, 3)).view(T, 24, 3, 3).numpy()

def lowpass(R, tr, fc, fs=30.0):
    b, a = butter(2, fc / (fs / 2))
    Rf = _project_so3(torch.from_numpy(filtfilt(b, a, R, axis=0).copy()).float())
    return Rf, torch.from_numpy(filtfilt(b, a, tr, axis=0).copy()).float()

def to_aa(R):
    return M.rotation_matrix_to_axis_angle(R.reshape(-1, 3, 3)).view(-1, 24, 3)

def imu(aa, tr):                                       # the RoMo conversion path: 30 -> 60 fps resample, synth, 25 fps
    aa60 = resample_pose_aa(aa, 30.0, 60.0); tr60 = resample_linear(tr, 30.0, 60.0)
    o = synthesize_sequences([(aa60, tr60, torch.zeros(10))], bm, dev)
    f = amass_dir_to_25fps(o, device=None)
    return aa60, tr60, o, f

def wrist_stats(f):
    a = f["acc"][0][2:-2, :2].numpy(); o = f["ori"][0][2:-2, :2].numpy()
    X = np.abs(np.fft.rfft(a - a.mean(0, keepdims=True), axis=0)) ** 2; fr = np.fft.rfftfreq(a.shape[0], 1 / 25)
    d = np.swapaxes(o[:-1], -1, -2) @ o[1:]; dd = np.swapaxes(d[:-1], -1, -2) @ d[1:]
    ang = lambda Rm: np.degrees(np.arccos(np.clip((np.trace(Rm, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    return dict(acc_med=float(np.median(np.linalg.norm(a, axis=-1))), hf6=float(X[fr > 6].sum() / X[fr > 0].sum()), angacc=float(ang(dd).mean() * 625))

clean = wrist_stats(imu(aa30, tr30)[3]); print("clean (30 fps path):", {k: round(v, 3) for k, v in clean.items()}, flush=True)
rng = np.random.default_rng(0)
best = None
for fc in (0.8, 1.0, 1.25, 1.5):
    Rf, trf = lowpass(R30, tr30.numpy(), fc)
    s0 = wrist_stats(imu(to_aa(Rf), trf)[3])
    for sr, st in ((0.05, 0.00025), (0.1, 0.0005), (0.15, 0.00075), (0.25, 0.001)):       # rotation noise (deg) per joint, translation noise (m)
        nz = sRot.from_rotvec(rng.normal(0, np.radians(sr) / np.sqrt(3), (T * 24, 3))).as_matrix().reshape(T, 24, 3, 3)
        Rn = torch.from_numpy(Rf.numpy() @ nz).float(); trn = trf + torch.from_numpy(rng.normal(0, st, (T, 3))).float()
        s = wrist_stats(imu(to_aa(Rn), trn)[3])
        # calibrate on the low-passed dynamics (angacc ratio before noise ~0.57) and the jitter share after noise (~0.066)
        score = abs(s0["angacc"] / clean["angacc"] - 0.57) / 0.57 + abs(s["hf6"] - 0.066) / 0.066
        print(f"fc {fc} Hz: angacc ratio (no noise) {s0['angacc'] / clean['angacc']:.2f}, acc_med {s0['acc_med']:.2f} | noise {sr} deg / {st * 1000:.2f} mm -> hf6 {s['hf6']:.3f}, angacc ratio {s['angacc'] / clean['angacc']:.2f}, acc_med {s['acc_med']:.2f} | score {score:.2f}", flush=True)
        if best is None or score < best[0]:
            best = (score, fc, sr, st, Rn, trn)
_, fc, sr, st, Rn, trn = best
print(f"CHOSEN: low-pass {fc} Hz + noise {sr} deg / {st * 1000:.2f} mm", flush=True)
def save(tag, aa, tr):
    aa60, tr60, o, f = imu(aa, tr)
    keep = {k: c[k] for k in ("real_acc60", "real_ori60", "real_acc25", "real_ori25")}
    np.savez(f"{stem}_{tag}.npz", sid=f"{c['sid']}_{tag}", fps=30.0, aa30=aa.numpy(), tr30=tr.numpy(), aa60=aa60.numpy(), tr60=tr60.numpy(),
             joint60=o["joint"][0].numpy(), vrot60=o["vrot"][0].numpy(), vacc60=o["vacc"][0].numpy(), acc25=f["acc"][0].numpy(), ori25=f["ori"][0].numpy(), **keep)
    print("saved", f"{stem}_{tag}.npz", {k: round(v, 3) for k, v in wrist_stats(f).items()}, flush=True)
aad = to_aa(Rn); save("deg", aad, trn)
# the cheap alternative to physics: plain zero-phase smoothing of the degraded motion (Savitzky-Golay, 9 frames at 30 fps, order 3)
Rs = _project_so3(torch.from_numpy(savgol_filter(Rn.numpy(), 9, 3, axis=0).copy()).float()); trs = torch.from_numpy(savgol_filter(trn.numpy(), 9, 3, axis=0).copy()).float()
save("degsmooth", to_aa(Rs), trs)
