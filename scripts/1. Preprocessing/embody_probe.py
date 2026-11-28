r"""How does Embody 3D look as IMU-synthesis training data?  Side by side with an AMASS sample (optical mocap), Nymeria
(inertial mocap), RoMo (video-estimated pose) and REAL IMU recordings (the collected IMUPoser set and DIP-IMU).

Everything is measured on 10-second windows at 25 fps: the synthetic sets from their packed shards (virtual sensors
made by the same pipeline), the real sets from the evaluator files (real sensors; their poses are the labels).
Sensor signals (wrists = slots 0,1; thighs = 2,3; head = 4):
  |acc| median / p95 / p99.9 (m/s^2), share of frames above 30 m/s^2, share of still frames (|acc| < 0.5)
  hf      share of the acceleration's power above 3 Hz             (jitter / noise shows up here)
  rough   RMS of the frame-to-frame change of acc / RMS of acc     (1.41 = white noise, small = smooth)
  w       angular speed of the sensor, median / p95 (deg/s), and its roughness
Poses (labels for the real sets):
  jitter  mean |3rd time difference| of the joint positions, 10^2 m/s^3 (pelvis-rooted, root rotation kept)
  wrist   mean over windows of the std of the wrist joints' rotation angle (deg): how much the wrists articulate
          (video estimators tend to freeze them); elbow the same for the elbows
  python embody_probe.py [--n 300] [--seed 0]"""
import argparse, os, re, json
from pathlib import Path
import numpy as np, torch
from imuposer.datasets.shards import ShardStore

SH = Path(os.environ.get("IMUPOSER_SHARD_DIR", "/home/vimal/imuposer_data/shards_processed_imuposer_25fps"))
B = Path(os.environ.get("B", "/mnt/mx500-2/vimal_imuposer"))
W, FPS = 250, 25.0
CURATED = "CMU,BioMotionLab_NTroje,BMLmovi,KIT,EKUT,Transitions_mocap,HumanEva,SFU,HUMAN4D,SSM_synced,MPI_mosh,MPI_Limits".split(",")
GROUPS = {"wrist": [0, 1], "thigh": [2, 3], "head": [4]}
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]


def shard_windows(names, n, rng):
    stores = [ShardStore(SH / x) for x in names]; cand = []
    for si, st in enumerate(stores):
        off = 0
        for L in st.seq_lens:
            if L >= W: cand.append((si, off, L))
            off += L
    if not cand: return []
    hours = sum(st.n_frames for st in stores) / FPS / 3600; out = []
    wts = np.array([c[2] for c in cand], float); wts /= wts.sum()
    for i in rng.choice(len(cand), size=n, p=wts):
        si, off, L = cand[i]; s = off + int(rng.integers(0, L - W + 1)); st = stores[si]
        out.append((st.read("acc", s, W).numpy(), st.read("ori", s, W).numpy(), st.read("pose_aa", s, W).numpy(), st.read("joint", s, W).numpy()))
    return out, hours


def real_windows(path, n, rng, only=None):
    from scipy.spatial.transform import Rotation as R
    d = torch.load(path, weights_only=False); cand = [i for i, a in enumerate(d["acc"]) if len(a) >= W and (only is None or re.search(only, d.get("names", [""] * len(d["acc"]))[i], re.I))]
    if not cand: return [], 0
    wts = np.array([len(d["acc"][i]) for i in cand], float); hours = sum(len(a) for a in d["acc"]) / FPS / 3600; out = []
    for i in rng.choice(len(cand), size=n, p=wts / wts.sum()):
        i = cand[i]; L = len(d["acc"][i]); s = int(rng.integers(0, L - W + 1))
        acc = d["acc"][i].view(-1, 6, 3)[s:s + W, :5].numpy(); ori = d["ori"][i].view(-1, 6, 3, 3)[s:s + W, :5].numpy()
        pm = d["pose"][i].view(-1, 24, 3, 3)[s:s + W].numpy().astype(np.float64); aa = R.from_matrix(pm.reshape(-1, 3, 3)).as_rotvec().reshape(W, 24, 3)
        out.append((acc, ori, aa.astype(np.float32), None))
    return out, hours


def fk_joints(aa, skel):                              # pelvis-rooted joints from axis-angle with the neutral skeleton offsets
    from scipy.spatial.transform import Rotation as R
    Rl = R.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(len(aa), 24, 3, 3); G = Rl.copy(); P = np.zeros((len(aa), 24, 3))
    for j in range(1, 24): G[:, j] = G[:, PAR[j]] @ Rl[:, j]; P[:, j] = P[:, PAR[j]] + np.einsum("tij,j->ti", G[:, PAR[j]], skel[j])
    return P


def measure(wins, skel):
    if not wins: return None
    res = {}
    for g, sl in GROUPS.items():
        A = np.concatenate([w[0][:, sl].reshape(-1, 3) for w in wins]); mag = np.linalg.norm(A, axis=1)
        if not np.isfinite(mag).all() or mag.max() == 0: continue
        hf, rough, om, orough = [], [], [], []
        for acc, ori, _, _ in wins:
            for c in sl:
                a = acc[:, c] - acc[:, c].mean(0); p = (np.abs(np.fft.rfft(a, axis=0)) ** 2).sum(1); f = np.fft.rfftfreq(len(a), 1 / FPS)
                if p[1:].sum() > 1e-6: hf.append(p[f > 3].sum() / p[1:].sum()); rough.append(np.sqrt((np.diff(a, axis=0) ** 2).mean()) / max(np.sqrt((a ** 2).mean()), 1e-9))
                rel = ori[1:, c] @ np.swapaxes(ori[:-1, c], -1, -2); w_ = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1) / 2, -1, 1))) * FPS
                om.append(w_);
                if w_.std() > 1e-6: orough.append(np.sqrt((np.diff(w_) ** 2).mean()) / max(np.sqrt((w_ ** 2).mean()), 1e-9))
        om = np.concatenate(om)
        res[g] = dict(med=float(np.median(mag)), p95=float(np.percentile(mag, 95)), p999=float(np.percentile(mag, 99.9)), over30=float((mag > 30).mean() * 100), still=float((mag < 0.5).mean() * 100),
                      hf=float(np.mean(hf)), rough=float(np.mean(rough)), w_med=float(np.median(om)), w_p95=float(np.percentile(om, 95)), w_rough=float(np.mean(orough)))
    jit, wr, el = [], [], []
    for _, _, aa, _ in wins:
        P = fk_joints(aa.astype(np.float64), skel); jit.append(np.linalg.norm((P[3:] - 3 * P[2:-1] + 3 * P[1:-2] - P[:-3]) * FPS ** 3, axis=-1).mean() / 100)
        ang = np.degrees(np.linalg.norm(aa, axis=-1)); wr.append(ang[:, [20, 21]].std(0).mean()); el.append(ang[:, [18, 19]].std(0).mean())
    res["pose"] = dict(jitter=float(np.mean(jit)), wrist=float(np.mean(wr)), elbow=float(np.mean(el)))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=300); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    from imuposer.config import Config
    from imuposer.smpl.parametricModel import ParametricModel
    cfg = Config(project_root_dir=str(Path(__file__).resolve().parents[2]), device="cpu", mkdir=False); bm = ParametricModel(cfg.og_smpl_model_path, device=torch.device("cpu"))
    j0 = bm.forward_kinematics(torch.eye(3).expand(1, 24, 3, 3))[1][0].numpy(); skel = np.zeros((24, 3))
    for j in range(1, 24): skel[j] = j0[j] - j0[PAR[j]]
    ls = lambda pat: sorted(p.name for p in SH.iterdir() if re.match(pat, p.name) and (p / "meta.json").exists())
    D = B / "imuposer_data"
    src = [("AMASS sample (optical mocap)", lambda: shard_windows([x for x in CURATED if (SH / x / "meta.json").exists()], a.n, rng)),
           ("Nymeria (inertial mocap)", lambda: shard_windows(ls(r"Nymeria_")[::6], a.n, rng)),
           ("RoMo (video-estimated)", lambda: shard_windows(ls(r"ROMO_train_")[::12], a.n, rng)),
           ("Embody 3D, all", lambda: shard_windows(ls(r"EMBODY_")[::3], a.n, rng))]
    for c in ("LOCOMOTION", "DAYLIFE", "SCENARIOS", "CHARADES", "DYADIC", "MULTIPERSON", "HANDS"):
        src.append((f"  Embody {c.lower()}", lambda c=c: shard_windows(ls(rf"EMBODY_{c}_"), a.n // 2, rng)))
    src += [("REAL IMUPoser recordings", lambda: real_windows(D / "processed_imuposer_25fps/imuposer_all.pt", a.n, rng)),
            ("REAL DIP-IMU (train+test)", lambda: real_windows(D / "processed_orig_25fps/dip_train.pt", a.n, rng)),
            ("walking only: REAL IMUPoser", lambda: real_windows(D / "processed_imuposer_25fps/imuposer_all.pt", a.n // 3, rng, only="walk")),
            ("walking only: Embody locomotion", lambda: shard_windows(ls(r"EMBODY_LOCOMOTION_"), a.n // 3, rng)),
            ("walking only: AMASS BioMotionLab", lambda: shard_windows(["BioMotionLab_NTroje"], a.n // 3, rng))]
    allres = {}
    print(f"{'source':34s} {'hours':>6s} | wrist |acc| med  p95 p99.9 >30% still% |   hf rough | w med  p95 rough | thigh med  p95   hf | pose jitter wrist elbow")
    for name, fn in src:
        wins, hours = fn(); r = measure(wins, skel)
        if r is None: print(f"{name:34s} (no data)"); continue
        allres[name] = r; w, t, p = r.get("wrist"), r.get("thigh"), r["pose"]
        print(f"{name:34s} {hours:6.1f} | {w['med']:14.2f} {w['p95']:5.1f} {w['p999']:5.1f} {w['over30']:4.2f} {w['still']:5.1f} | {w['hf']:4.2f} {w['rough']:5.2f} | {w['w_med']:5.0f} {w['w_p95']:4.0f} {w['w_rough']:5.2f} | "
              + (f"{t['med']:9.2f} {t['p95']:4.1f} {t['hf']:4.2f}" if t else f"{'-':>19s}") + f" | {p['jitter']:11.2f} {p['wrist']:5.1f} {p['elbow']:5.1f}", flush=True)
    if a.out: json.dump(allres, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
