"""Ground-truth check on TotalCapture: virtual IMU from (K) the mocap kinematics and (P) the PHC physics rollout of the
same mocap, each against the REAL Xsens IMU of that take. Sensors (TransPose layout): l/r forearm, l/r shank, head, pelvis.
  python tc_compare.py <repo root> <clip.npz> <label=dump.npz> ..."""
import sys, json
import numpy as np, torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from imuposer.config import Config
from imuposer.smpl.parametricModel import ParametricModel
from imuposer.datasets import synth_imu as S
from imuposer.datasets.soma_retarget import imu_from_pose
from sim_to_imu import sim_to_smpl, ang_deg

SENS = ["l forearm", "r forearm", "l shank", "r shank", "head", "pelvis"]
S.VI_MASK = torch.tensor([1961, 5424, 1176, 4662, 411, 3021]); S.JI_MASK = torch.tensor([18, 19, 4, 5, 15, 0])   # TransPose / TotalCapture layout


def synth(aa, tr, bm, dev):
    o = S.synthesize_sequences([(aa, tr, torch.zeros(10))], bm, dev, fast=False)          # full-mesh path (custom sensor vertices)
    f = S.amass_dir_to_25fps(o, device=None)
    return dict(acc60=o["vacc"][0].numpy(), ori60=o["vrot"][0].numpy(), acc25=f["acc"][0].numpy(), ori25=f["ori"][0].numpy())


def cmp(v, r, fps, maxlag):
    """virtual vs real, per sensor: best-lag acc correlation, RMS error, magnitude ratio, HF share, orientation error."""
    out = {}
    n = min(len(v["acc"]), len(r["acc"])); c = 3 * fps // 25 + 2
    for si, sn in enumerate(SENS):
        a, b = v["acc"][c:n - c, si], r["acc"][c:n - c, si]
        best = (-2, 0)
        for l in range(-maxlag, maxlag + 1):
            x, y = a[max(0, l):len(a) - max(0, -l)], b[max(0, -l):len(b) - max(0, l)]
            cc = float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
            best = max(best, (cc, l))
        l = best[1]; x, y = a[max(0, l):len(a) - max(0, -l)], b[max(0, -l):len(b) - max(0, l)]
        nx, ny = np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1)
        def hf(z):
            X = np.abs(np.fft.rfft(z - z.mean(0, keepdims=True), axis=0)) ** 2; f = np.fft.rfftfreq(z.shape[0], 1.0 / fps)
            return float(X[f > 6].sum() / X[f > 0].sum())
        ox, oy = v["ori"][c:n - c, si], r["ori"][c:n - c, si]
        ox, oy = ox[max(0, l):len(ox) - max(0, -l)], oy[max(0, -l):len(oy) - max(0, l)]
        out[sn] = dict(corr=round(best[0], 3), lag=l, rmse=round(float(np.sqrt(((x - y) ** 2).sum(-1).mean())), 3),
                       mag_med=round(float(np.median(nx)), 2), real_mag_med=round(float(np.median(ny)), 2),
                       mag_p95=round(float(np.quantile(nx, 0.95)), 2), real_mag_p95=round(float(np.quantile(ny, 0.95)), 2),
                       hf6=round(hf(x), 3), real_hf6=round(hf(y), 3), ori_err=round(float(ang_deg(ox, oy).mean()), 2))
    return out


def main():
    root, clip_p = sys.argv[1], sys.argv[2]
    dev = torch.device("cpu"); torch.set_num_threads(6)
    cfg = Config(project_root_dir=root, device="cpu", mkdir=False)
    bm = ParametricModel(cfg.og_smpl_model_path, device=dev); skel = S._skeleton(bm, dev)
    c = np.load(clip_p, allow_pickle=True)
    real = {25: dict(acc=c["real_acc25"], ori=c["real_ori25"]), 60: dict(acc=c["real_acc60"], ori=c["real_ori60"])}
    src = {"kinematic": synth(torch.from_numpy(c["aa60"]), torch.from_numpy(c["tr60"]), bm, dev)}
    for spec in sys.argv[3:]:
        lab, p = spec.split("=", 1); d = np.load(p, allow_pickle=True)
        if lab.startswith("K:"):                       # another KINEMATIC source: a clip npz with aa60 / tr60 (e.g. the degraded clip)
            src[lab[2:]] = synth(torch.from_numpy(d["aa60"]), torch.from_numpy(d["tr60"]), bm, dev); continue
        fc = None
        if "@" in lab:                                 # "label@fc": zero-phase low-pass of the simulated trajectory at fc Hz before IMU synthesis
            lab, fc = lab.split("@"); fc = float(fc)
        prog = d["progress"]; end = int(np.nonzero(np.diff(prog) < 0)[0][0]) + 1 if (np.diff(prog) < 0).any() else len(prog)
        aa, pos = sim_to_smpl(d["rb"][:end])
        if fc:
            from scipy.signal import butter, filtfilt
            from imuposer import math as M
            bb, ab = butter(2, fc / 30.0)
            R = M.axis_angle_to_rotation_matrix(torch.from_numpy(aa).reshape(-1, 3)).view(-1, 24, 3, 3).numpy()
            Rf = S._project_so3(torch.from_numpy(filtfilt(bb, ab, R, axis=0).copy()).float())
            aa = M.rotation_matrix_to_axis_angle(Rf.reshape(-1, 3, 3)).view(-1, 24, 3).numpy()
            pos = pos.copy(); pos[:, 0] = filtfilt(bb, ab, pos[:, 0], axis=0)
            lab = f"{lab}_lp{fc:g}"
        P0, _, _ = imu_from_pose(skel, torch.from_numpy(aa), torch.zeros(aa.shape[0], 3), 60.0)
        tran = torch.from_numpy(pos[:, 0]) - P0[:, 0]
        aa1 = torch.from_numpy(np.concatenate([aa[:1], aa])); tr1 = torch.cat([tran[:1], tran])
        src[lab] = synth(aa1, tr1, bm, dev)
        src[lab]["mpjpe"] = float(np.linalg.norm(d["pred_pos"] - d["gt_pos"], axis=-1).mean() * 1000)
    res = {}
    for k, v in src.items():
        res[k] = {"25fps": cmp(dict(acc=v["acc25"], ori=v["ori25"]), real[25], 25, 3), "60fps": cmp(dict(acc=v["acc60"], ori=v["ori60"]), real[60], 60, 8)}
        if "mpjpe" in v: res[k]["tracking_mpjpe_mm"] = round(v["mpjpe"], 1)
    json.dump(res, open(clip_p.replace(".npz", "_vs_real.json"), "w"), indent=1)
    for fps in ("25fps", "60fps"):
        print(f"\n== {fps}: virtual IMU vs REAL IMU (acc corr / RMSE m/s^2 / |acc| median virt:real / HF>6Hz share virt:real / orientation error deg)")
        for sn in SENS:
            for k in src:
                m = res[k][fps][sn]
                print(f"  {sn:10s} {k:16s} corr {m['corr']:.3f} (lag {m['lag']:+d})  rmse {m['rmse']:6.3f}  med {m['mag_med']:5.2f}:{m['real_mag_med']:5.2f}  p95 {m['mag_p95']:6.2f}:{m['real_mag_p95']:6.2f}  hf {m['hf6']:.3f}:{m['real_hf6']:.3f}  ori {m['ori_err']:5.2f}")
    print({k: v.get("tracking_mpjpe_mm") for k, v in res.items()})


if __name__ == "__main__":
    main()
