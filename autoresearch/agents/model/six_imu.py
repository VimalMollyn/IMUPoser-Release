"""Scaling-law study for full-body pose from SIX IMUs in the TransPose / PIP / DIP setting (60 fps; left / right forearm,
left / right lower leg, head, pelvis).  Data files come from scripts/1. Preprocessing/six_imu_preprocess.py.

Setting kept from TransPose: the input normalisation (accelerations and orientations of the five leaf sensors relative to
the pelvis sensor, in the pelvis frame, accelerations / 30; 72 numbers per frame), the output (rotations of the 15 "reduced"
joints relative to the root, 6D), the root orientation taken from the pelvis sensor, the eight "ignored" joints (feet,
hands) set to identity, and the five metrics of its evaluator on DIP-IMU test (s_09, s_10) and TotalCapture, both with real
sensors: SIP error (deg), angular error (deg), positional error (cm), mesh error (cm), jitter (100 m/s^3).
What is varied: the model (a bidirectional transformer over a window, width / depth / heads set on the command line), the
amount of training data (--frac of the sequences, --train files) and the number of optimizer steps.
Model types (--arch): tf = that transformer, IMU -> pose directly; lstm = a bidirectional LSTM, directly; cascade = TransPose's
three stages (leaf joint positions -> all joint positions -> pose) with LSTM or transformer stages; e2e = one transformer that
predicts the two position sets part-way and feeds them forward; --aux pos = joint positions as a second task of a direct model.

  train:  python six_imu.py train --data <dir> --out <run dir> --d 512 --layers 8 [--frac 1.0] [--steps 40000] ...
  eval:   python six_imu.py eval  --data <dir> --ckpt <run dir>/best.pt [--mesh 1]
Logs: <run dir>/log.jsonl (one line per evaluation), <run dir>/final.json (best-validation checkpoint, all five metrics).
"""
import argparse, glob, json, math, os, sys, time
from pathlib import Path


def _driver_libs():
    """New processes cannot initialise CUDA while the NVIDIA user-space libraries on disk are newer than the kernel module that is
    loaded (fig3, 4 Dec 2026: an unattended upgrade without a reboot; a run then fell back to the CPU). If a private copy of the
    libraries matching the loaded module exists under $B/tools/nvidia-libs/<module version>, start this script again with it first
    on the library path. Does nothing once the two agree again (after a reboot). env.sh does the same for jobs launched after the
    upgrade; this covers chains that were already running with the old environment."""
    try:
        kv = open("/sys/module/nvidia/version").read().strip()
    except OSError:
        return
    d = os.path.join(os.environ.get("B", "/mnt/mx500-2/vimal_imuposer"), "tools", "nvidia-libs", kv); have = os.environ.get("LD_LIBRARY_PATH", "")
    if os.path.exists(f"/usr/lib/x86_64-linux-gnu/libcuda.so.{kv}") or not os.path.isdir(d) or d in have.split(":"):
        return
    os.environ["LD_LIBRARY_PATH"] = d + (":" + have if have else "")
    os.execv(sys.executable, [sys.executable] + sys.argv)


if __name__ == "__main__":
    _driver_libs()

import numpy as np
import torch
import torch.nn as nn

REPO = next((p for p in Path(__file__).resolve().parents if (p / "src" / "imuposer").is_dir()), Path(os.environ.get("REPO", ".")))   # the checkout this file lies in (as before), else $REPO: a copy kept outside the checkout still runs
sys.path.insert(0, str(REPO / "src"))
from imuposer import math as M                                   # noqa: E402
from imuposer.smpl.parametricModel import ParametricModel        # noqa: E402

SMPL = REPO / "src/imuposer/smpl/basicmodel_m_lbs_10_207_0_v1.0.0_np.pkl"
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
REDUCED = [1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19]
IGNORED = [0, 7, 8, 10, 11, 20, 21, 22, 23]
SIP_J = [1, 2, 16, 17]
ACC_SCALE = 30.0
VEL_SCALE = 3.0                                                  # TransPose / PIP: velocities are learned in units of 3 m/s
FEET = [10, 11]; CONTACT_M = 0.008                               # a foot joint moving less than this per frame (60 fps) counts as in contact
TEST_SETS = {"dip": "dip_test.pt", "tc": "totalcapture.pt"}
# --tok: one learned vector per dataset group, added to the input of every frame, so that the sets' different labelling habits
# (which no constant removes) need not be averaged.  Fixed order: checkpoints of different data mixes agree on the numbering.
GROUPS = ["amass", "nymeria", "bones", "embody", "romo", "dip", "spare1", "spare2"]


def group_of(path, data):
    """Dataset group of a data file: its folder under --data; a file directly in --data (DIP-IMU train) is 'dip'."""
    parts = Path(os.path.relpath(path, data)).parts; g = parts[0] if len(parts) > 1 else "dip"
    if g.startswith("xsens_"):
        return GROUPS.index("spare1")                             # the public Xsens sets (xsens_andy, xsens_emokine, ...) share one vector
    return GROUPS.index(g if g in GROUPS else g.split("_")[0])     # nymeria_xsens, nymeria_xdir, ... share Nymeria's vector


# --stok: a second learned vector for the KIND OF SENSOR SIGNAL (0 synthetic, 1 measured), added next to the dataset vector, so
# that "labelled like AMASS" and "recorded with real sensors" can be asked for together (TotalCapture) although no training set
# is both.  Inside the trainer the two ids travel as one number: group + NG * sensor kind.
NG = len(GROUPS)
MEASURED = ("nymeria_xdir", "nymeria_xsens", "nymeria_xbar")      # folders with measured trackers; xsens_* (public Xsens sets) and DIP-IMU train too


def sensor_of(path, data):
    """1 if a data file holds measured sensor signals, 0 if they were synthesised from the labels."""
    parts = Path(os.path.relpath(path, data)).parts
    return int(len(parts) == 1 or parts[0] in MEASURED or parts[0].startswith("xsens_"))


CTX_EVAL = "seq"                                                  # --ctx models at test time: "seq" = one summary per recording, "win" = each window its own (ablation)


# ------------------------------------------------------------------ geometry
def global_rot(Rl):
    """(N,24,3,3) local -> global rotations along the SMPL tree."""
    out = [Rl[:, 0]]
    for j in range(1, 24):
        out.append(out[PAR[j]] @ Rl[:, j])
    return torch.stack(out, 1)


def r6d_to_mat(x):
    a, b = x[..., :3], x[..., 3:]
    b1 = nn.functional.normalize(a, dim=-1); b2 = nn.functional.normalize(b - (b1 * b).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], -1)


def mat_to_r6d(R): return torch.cat([R[..., 0], R[..., 1]], -1)


def normalize_input(acc, ori):
    """TransPose normalize_and_concat: (T,6,3), (T,6,3,3) global -> (T,72)."""
    root = ori[:, 5]
    a = torch.cat([acc[:, :5] - acc[:, 5:], acc[:, 5:]], 1) @ root / ACC_SCALE              # row vectors: a R = R^T a
    o = torch.cat([root.transpose(1, 2).unsqueeze(1) @ ori[:, :5], ori[:, 5:]], 1)
    return torch.cat([a.flatten(1), o.flatten(1)], 1)


WTWIST = False                                                    # --wtwist 1: synthetic forearm sensors carry the wrist's twist (wrist_twist)


def wrist_twist(ori, pose_aa):
    """(T,6,3,3) sensor orientations, (T,24,3) pose -> the two forearm orientations multiplied on the right by the twist of the
    wrist joint about the forearm's long axis (x in the body model's rest pose).  A sensor strapped near the wrist turns with the
    distal forearm; the default synthetic sensor (TransPose's) takes the elbow joint's rotation, which leaves that twist to the
    wrist joint.  Measured on TotalCapture, the real forearm sensors are twisted 7-11 deg against the label elbows (4 Dec 2026)."""
    Rl = M.axis_angle_to_rotation_matrix(pose_aa[:, [20, 21]].reshape(-1, 3)).view(-1, 2, 3, 3)
    th = 2 * torch.atan2(Rl[..., 2, 1] - Rl[..., 1, 2], 1 + Rl[..., 0, 0] + Rl[..., 1, 1] + Rl[..., 2, 2])       # twist of the quaternion about x
    Tw = torch.zeros_like(Rl); Tw[..., 0, 0] = 1; Tw[..., 1, 1] = Tw[..., 2, 2] = th.cos(); Tw[..., 2, 1] = th.sin(); Tw[..., 1, 2] = -th.sin()
    ori = ori.clone(); ori[:, :2] = ori[:, :2] @ Tw
    return ori


def mount_apply(x, R):
    """Mounting rotations on normalised input: x (B,T,72), R (B,6,3,3).  Equal to normalize_input(acc, ori @ R), i.e. R[s] multiplied
    on the right of sensor s's global orientation (the sensor sits rotated on its bone); accelerations are global and only turn with the root."""
    B, T, _ = x.shape; a = x[..., :18].view(B, T, 6, 3); o = x[..., 18:].view(B, T, 6, 3, 3); Rr = R[:, 5].unsqueeze(1)
    leaf = Rr.transpose(-1, -2).unsqueeze(2) @ o[:, :, :5] @ R[:, None, :5]; root = o[:, :, 5:] @ Rr.unsqueeze(2)
    return torch.cat([(a @ Rr).flatten(2), torch.cat([leaf, root], 2).flatten(2)], -1)


def mount_sample(B, sig, dev):
    """(B,6,3,3) random rotations: axis-angle with independent normal components, standard deviation sig[s] (radians) per axis of sensor s."""
    q = torch.randn(B, 6, 3, device=dev) * sig.view(1, 6, -1); K = torch.zeros(B, 6, 3, 3, device=dev)        # sig: (6,) per sensor or (6,3) per sensor and axis
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -q[..., 2], q[..., 1], q[..., 2], -q[..., 0], -q[..., 1], q[..., 0]
    return torch.matrix_exp(K)


def _rodrigues(w):
    """Axis-angle (...,3) -> rotation matrices (...,3,3)."""
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-8); k = w / th; K = torch.zeros(*w.shape[:-1], 3, 3, device=w.device, dtype=w.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 2], k[..., 1], k[..., 2], -k[..., 0], -k[..., 1], k[..., 0]
    s_, c_ = th.sin().unsqueeze(-1), th.cos().unsqueeze(-1)
    return torch.eye(3, device=w.device, dtype=w.dtype) + s_ * K + (1 - c_) * (K @ K)


def denormalize_input(x):
    """Inverse of normalize_input for batches: x (B,T,72) -> global accelerations (B,T,6,3) m/s^2 and orientations (B,T,6,3,3)."""
    B, T, _ = x.shape; a = x[..., :18].reshape(B, T, 6, 3) * ACC_SCALE; o = x[..., 18:].reshape(B, T, 6, 3, 3); root = o[:, :, 5]
    aw = a @ root.transpose(-1, -2)
    return torch.cat([aw[:, :, :5] + aw[:, :, 5:], aw[:, :, 5:]], 2), torch.cat([root.unsqueeze(2) @ o[:, :, :5], o[:, :, 5:]], 2)


def normalize_batch(acc, ori):
    """normalize_input for batches: (B,T,6,3), (B,T,6,3,3) global -> (B,T,72)."""
    root = ori[:, :, 5]; a = torch.cat([acc[:, :, :5] - acc[:, :, 5:], acc[:, :, 5:]], 2) @ root / ACC_SCALE
    return torch.cat([a.flatten(2), torch.cat([root.transpose(-1, -2).unsqueeze(2) @ ori[:, :, :5], ori[:, :, 5:]], 2).flatten(2)], -1)


def sim_signals(acc, R, k=1.0, fps=60.0):
    """Simulated sensor readings from clean synthetic ones, per window: the method of GlobalPose's imu_synthesis.py (Yi et al.,
    SIGGRAPH 2025, github.com/Xinyu-Yi/GlobalPose; their default without the Kalman filter), written for batches of windows.
    acc (B,T,6,3) global free acceleration of the sensor points, R (B,T,6,3,3) global bone orientations -> the same two as a
    real sensor would report them.  Per window and sensor: a random sensor-to-bone rotation; a position offset on the bone
    (constant ~0.6 cm per axis plus a slow random walk) and an orientation offset (~3.6 deg per axis plus a random walk); from
    that trajectory the accelerometer's specific force (gravity included) and the gyroscope's angular velocity in the sensor
    frame, each with white noise and a bias random walk; orientation by integrating the noisy gyroscope from the true first
    frame; per-frame orientation noise; and the free acceleration rotated back to the world with that erroneous orientation, so
    orientation error leaks gravity into the acceleration.  k scales every noise and offset (1 = the published values; 0 = none,
    which returns the input up to the error of the numerical integration).  Differences from the original: the clean
    acceleration is this pipeline's (TransPose's smoothed second difference) instead of a plain second difference, and windows
    are 2 s long, so drift never accumulates beyond a window."""
    B, T = acc.shape[:2]; dev = acc.device; s = k * math.sqrt(math.pi / 8); sdt = math.sqrt(1 / fps); rn = lambda *sh: torch.randn(*sh, device=dev)
    walk = lambda std: torch.cumsum(rn(B, T, 6, 3) * std, 1)
    def d2(p):                                                    # second time derivative, one-sided at the two ends
        return torch.cat([(2 * p[:, :1] - 5 * p[:, 1:2] + 4 * p[:, 2:3] - p[:, 3:4]), p[:, :-2] - 2 * p[:, 1:-1] + p[:, 2:], (2 * p[:, -1:] - 5 * p[:, -2:-1] + 4 * p[:, -3:-2] - p[:, -4:-3])], 1) * fps * fps
    def d1(p):                                                    # first time derivative
        return torch.cat([-3 * p[:, :1] + 4 * p[:, 1:2] - p[:, 2:3], p[:, 2:] - p[:, :-2], 3 * p[:, -1:] - 4 * p[:, -2:-1] + p[:, -3:-2]], 1) * fps / 2
    Q, Rq = torch.linalg.qr(rn(B, 1, 6, 3, 3)); Q = Q * torch.sign(torch.diagonal(Rq, dim1=-2, dim2=-1)).unsqueeze(-2)        # uniform random rotations
    RBS = Q * torch.linalg.det(Q)[..., None, None]
    dp = walk(1e-3 * s * sdt) + rn(B, 1, 6, 3) * 1e-2 * s; dR = _rodrigues(walk(1e-2 * s * sdt) + rn(B, 1, 6, 3) * 1e-1 * s)
    Ri = R @ RBS @ dR; aW = acc + d2((R @ dp.unsqueeze(-1)).squeeze(-1)); g = torch.tensor([0.0, -9.8, 0.0], device=dev)
    aS = (Ri.transpose(-1, -2) @ (aW - g).unsqueeze(-1)).squeeze(-1)
    Wh = Ri.transpose(-1, -2) @ d1(Ri); Wh = (Wh - Wh.transpose(-1, -2)) / 2; wS = torch.stack([Wh[..., 2, 1], Wh[..., 0, 2], Wh[..., 1, 0]], -1)
    aS = aS + rn(B, T, 6, 3) * 5e-2 * k + walk(1e-4 * k * sdt); wS = wS + rn(B, T, 6, 3) * 5e-3 * k + walk(1e-5 * k * sdt)
    dRi = _rodrigues(wS / fps); Rs = [Ri[:, 0]]
    for t in range(1, T):
        Rs.append(Rs[-1] @ dRi[:, t])
    Rs = torch.stack(Rs, 1) @ _rodrigues(rn(B, T, 6, 3) * 0.1 * s)
    return (Rs @ aS.unsqueeze(-1)).squeeze(-1) + g, Rs @ RBS.transpose(-1, -2)


def sim_apply(x, on, k=1.0):
    """sim_signals on normalised input: x (B,T,72); on (B,) bool, the windows with synthetic sensors.  Measured windows are returned unchanged."""
    acc, R = denormalize_input(x); a2, R2 = sim_signals(acc, R, k)
    return torch.where(on.view(-1, 1, 1), normalize_batch(a2, R2), x)


def rot_angle(E):
    """Rotation angle in degrees of rotation matrices (...,3,3)."""
    return torch.rad2deg(torch.acos(((E[..., 0, 0] + E[..., 1, 1] + E[..., 2, 2] - 1) / 2).clamp(-1, 1)))


def window_stats(acc, R, acc0, R0, T=120):
    """How readings (acc, R) differ from clean ones (acc0, R0) of the same motion, per 2 s window and sensor: the constant part of the
    orientation difference, what is left after removing it, its frame-to-frame change, and the acceleration difference (RMS, m/s^2)."""
    n = len(acc) // T
    if n == 0:
        return None
    cut = lambda v: v[:n * T].reshape(n, T, *v.shape[1:])
    acc, R, acc0, R0 = cut(acc), cut(R), cut(acc0), cut(R0); E = R0.transpose(-1, -2) @ R
    U, _, Vt = torch.linalg.svd(E.mean(1)); C = U @ torch.diag_embed(torch.stack([torch.ones_like(U[..., 0, 0]), torch.ones_like(U[..., 0, 0]), torch.linalg.det(U @ Vt)], -1)) @ Vt
    res = C.unsqueeze(1).transpose(-1, -2) @ E
    return dict(const=rot_angle(C), resid=rot_angle(res).pow(2).mean(1).sqrt(), jitter=rot_angle(res[:, :-1].transpose(-1, -2) @ res[:, 1:]).pow(2).mean(1).sqrt(),
                acc=(acc - acc0).pow(2).sum(-1).mean(1).sqrt(), acc0=acc0.pow(2).sum(-1).mean(1).sqrt())


def simstats(a):
    """Compare (1) measured sensors with clean synthetic ones of the same clips and labels and (2) simulated sensors with the same clean ones."""
    torch.manual_seed(0); pairs = []
    for f in sorted(glob.glob(str(Path(a.data) / a.meas)))[:: max(1, a.every)]:
        g = Path(a.data) / a.syn / Path(f).name
        if g.exists():
            pairs.append((f, str(g)))
    acc_m, R_m, acc_s, R_s = [], [], [], []
    for f, g in pairs[:a.n]:
        dm, ds = torch.load(f, weights_only=False), torch.load(g, weights_only=False)
        for i in range(min(len(dm["acc"]), len(ds["acc"]))):
            n = min(len(dm["acc"][i]), len(ds["acc"][i]), a.frames)
            acc_m.append(dm["acc"][i][:n].float()); R_m.append(dm["ori"][i][:n].float()); acc_s.append(ds["acc"][i][:n].float()); R_s.append(ds["ori"][i][:n].float())
    names = ["L forearm", "R forearm", "L lower leg", "R lower leg", "head", "pelvis"]
    def report(tag, st):
        cat = {k: torch.cat([s_[k] for s_ in st]) for k in st[0]}
        print(f"\n{tag}: {len(cat['const'])} windows of 2 s"); print(f"{'sensor':12s} {'constant offset':>16s} {'residual RMS':>13s} {'frame-to-frame':>15s} {'acc difference':>15s} {'acc RMS':>8s}")
        for j, nm in enumerate(names + ["all"]):
            sl = (lambda v: v[:, j]) if j < 6 else (lambda v: v.flatten())
            print(f"{nm:12s} {sl(cat['const']).median().item():13.2f} deg {sl(cat['resid']).median().item():10.2f} deg {sl(cat['jitter']).median().item():12.2f} deg {sl(cat['acc']).median().item():11.2f} m/s2 {sl(cat['acc0']).median().item():8.2f}")
    report(f"measured against clean synthetic ({len(pairs[:a.n])} recordings)", [w for w in (window_stats(am, Rm, as_, Rs) for am, Rm, as_, Rs in zip(acc_m, R_m, acc_s, R_s)) if w])
    def tri(v, n):                                                # triangular smoothing over +-(n-1) frames: what a second difference over +-n frames does to the acceleration
        w = torch.tensor([n - abs(j) for j in range(-n + 1, n)], dtype=v.dtype) / n ** 2; x_ = v.reshape(len(v), -1).t().unsqueeze(1)
        return torch.nn.functional.conv1d(torch.nn.functional.pad(x_, (n - 1, n - 1), mode="replicate"), w.view(1, 1, -1)).squeeze(1).t().reshape(v.shape)
    am_, as__ = torch.cat(acc_m), torch.cat(acc_s); rms = lambda v: v.pow(2).sum(-1).mean().sqrt().item(); cc = lambda u, v: ((u * v).sum() / (u.pow(2).sum() * v.pow(2).sum()).sqrt()).item()
    print(f"\nacceleration, all sensors, {len(am_) / 216000:.1f} h: measured RMS {rms(am_):.2f}, synthetic RMS {rms(as__):.2f}, difference {rms(am_ - as__):.2f} m/s2, correlation {cc(am_, as__):.2f}")
    for n in (2, 4, 8, 15):
        sm = tri(am_, n); print(f"  measured smoothed over +-{n - 1} frames: its RMS {rms(sm):.2f}, difference to synthetic {rms(sm - as__):.2f}, correlation {cc(sm, as__):.2f}; both smoothed: difference {rms(sm - tri(as__, n)):.2f}")
    hi = am_ - tri(am_, 4); print(f"  measured content above that smoothing (+-3 frames): RMS {rms(hi):.2f} m/s2; synthetic: {rms(as__ - tri(as__, 4)):.2f}")
    for j, nm in enumerate(names):
        print(f"  {nm:12s} measured RMS {rms(am_[:, j]):.2f}  synthetic {rms(as__[:, j]):.2f}  difference {rms(am_[:, j] - as__[:, j]):.2f}  vertical / horizontal difference {(am_[:, j, 1] - as__[:, j, 1]).pow(2).mean().sqrt().item():.2f} / {(am_[:, j, [0, 2]] - as__[:, j, [0, 2]]).pow(2).sum(-1).mean().sqrt().item():.2f}  mean difference {[round(v, 2) for v in (am_[:, j] - as__[:, j]).mean(0).tolist()]}")
    for k in [float(v) for v in a.k.split(",")]:
        st = []
        for as_, Rs in zip(acc_s, R_s):
            n = len(as_) // 120
            if n:
                a2, R2 = sim_signals(as_[:n * 120].reshape(n, 120, 6, 3), Rs[:n * 120].reshape(n, 120, 6, 3, 3), k)
                st.append(window_stats(a2.reshape(-1, 6, 3), R2.reshape(-1, 6, 3, 3), as_[:n * 120], Rs[:n * 120]))
        report(f"simulated (scale {k:g}) against clean synthetic", st)
    x = normalize_batch(acc_s[0][:240].reshape(2, 120, 6, 3), R_s[0][:240].reshape(2, 120, 6, 3, 3)); a0, R0 = denormalize_input(x)
    print(f"\nround trip normalise / denormalise: acc {(a0 - acc_s[0][:240].reshape(2, 120, 6, 3)).abs().max().item():.2e} m/s2, orientation {(R0 - R_s[0][:240].reshape(2, 120, 6, 3, 3)).abs().max().item():.2e}")
    print("SIX SIMSTATS DONE", flush=True)


def target_of(pose_aa):
    """(T,24,3) axis-angle -> (T,90): 6D rotations of the reduced joints relative to the root."""
    Rl = M.axis_angle_to_rotation_matrix(pose_aa.reshape(-1, 3)).view(-1, 24, 3, 3); G = global_rot(Rl)
    return mat_to_r6d(G[:, :1].transpose(2, 3) @ G[:, REDUCED]).flatten(1)


def full_local(red_rel, root):
    """Reduced root-relative global rotations (T,15,3,3) + root orientation (T,3,3) -> local pose (T,24,3,3) as TransPose."""
    T = red_rel.shape[0]; G = torch.eye(3, device=red_rel.device).repeat(T, 24, 1, 1); G[:, REDUCED] = red_rel
    L = G.clone()
    for j in range(1, 24):
        L[:, j] = G[:, PAR[j]].transpose(1, 2) @ G[:, j]
    L[:, IGNORED] = torch.eye(3, device=L.device); L[:, 0] = root
    return L


def angle_deg(A, B):
    return torch.rad2deg(torch.acos((((A.transpose(-1, -2) @ B).diagonal(dim1=-2, dim2=-1).sum(-1)) - 1).div(2).clamp(-1, 1)))


# ------------------------------------------------------------------ data
def load_files(paths):
    seqs = []
    for p in paths:
        d = torch.load(p)
        for i in range(len(d["pose"])):
            seqs.append((f"{Path(p).stem}/{d['names'][i]}", d["acc"][i].float(), d["ori"][i].float(), d["pose"][i].float()))
    return seqs


def cache_of(path):
    """Normalised inputs and targets of one data file as float16 memory maps next to it (<file>.x.f16 (N,72), <file>.y.f16
    (N,90), <file>.idx.json with sequence names and lengths), built on first use.  Runs share them through the page cache,
    so several hundred hours of 60 fps data cost no private memory."""
    p = Path(path); cx, cy, ci = (Path(str(p) + e) for e in (".x.f16", ".y.f16", ".idx.json")); fx = p.parent / "target_fix.json"
    # <folder>/target_fix.json {"B": 15 x 3 x 3}: a constant rotation per predicted joint that brings this dataset's labels to
    # the AMASS convention (six_probe.py --save): the label's root-relative global rotation G_j becomes G_j B_j.  Sensor data
    # are untouched (the constants of the sensor bones are left at identity by the probe).
    if not (ci.exists() and ci.stat().st_mtime >= p.stat().st_mtime and (not fx.exists() or ci.stat().st_mtime >= fx.stat().st_mtime)):
        d = torch.load(p); lens = [len(q) for q in d["pose"]]; N = sum(lens); tmp = f".tmp{os.getpid()}"
        Bfix = torch.tensor(json.loads(fx.read_text())["B"], dtype=torch.float32) if fx.exists() else None
        mx = np.memmap(str(cx) + tmp, dtype=np.float16, mode="w+", shape=(N, 72)); my = np.memmap(str(cy) + tmp, dtype=np.float16, mode="w+", shape=(N, 90)); o = 0
        for i, n in enumerate(lens):
            mx[o:o + n] = normalize_input(d["acc"][i].float(), d["ori"][i].float()).clamp(-6e4, 6e4).numpy().astype(np.float16)
            y = target_of(d["pose"][i].float())
            if Bfix is not None:
                y = mat_to_r6d(r6d_to_mat(y.view(-1, 15, 6)) @ Bfix).flatten(1)
            my[o:o + n] = y.numpy().astype(np.float16); o += n
        mx.flush(); my.flush(); del mx, my
        os.replace(str(cx) + tmp, cx); os.replace(str(cy) + tmp, cy)
        Path(str(ci) + tmp).write_text(json.dumps({"names": [f"{p.stem}/{n}" for n in d["names"]], "lens": lens})); os.replace(str(ci) + tmp, ci)
    idx = json.loads(ci.read_text()); N = sum(idx["lens"])
    if WTWIST and not p.name.startswith(("dip_", "totalcapture")):    # synthetic sets only: a second input cache with the wrist's twist on the forearm sensors
        cw = Path(str(p) + ".xw.f16")
        if not (cw.exists() and cw.stat().st_mtime >= p.stat().st_mtime):
            d = torch.load(p); tmp = f".tmp{os.getpid()}"; mw = np.memmap(str(cw) + tmp, dtype=np.float16, mode="w+", shape=(N, 72)); o = 0
            for i, n in enumerate(idx["lens"]):
                mw[o:o + n] = normalize_input(d["acc"][i].float(), wrist_twist(d["ori"][i].float(), d["pose"][i].float())).clamp(-6e4, 6e4).numpy().astype(np.float16); o += n
            mw.flush(); del mw; os.replace(str(cw) + tmp, cw)
        cx = cw
    return np.memmap(cx, dtype=np.float16, mode="r", shape=(N, 72)), np.memmap(cy, dtype=np.float16, mode="r", shape=(N, 90)), idx["names"], idx["lens"]


_BODY = None


def motion_targets(pose_aa, tran):
    """(T,24,3) axis-angle, (T,3) root translation -> (T,74): PIP's velocity and contact quantities.  Velocities of the 24
    joints between consecutive frames (global, m/s; mean body shape) expressed in the root's frame and divided by VEL_SCALE
    (72 numbers; joint 0 is the root velocity TransPose regresses), then the contact flags of the two feet (2)."""
    global _BODY
    if _BODY is None:
        _BODY = ParametricModel(str(SMPL))
    Rl = M.axis_angle_to_rotation_matrix(pose_aa.reshape(-1, 3)).view(-1, 24, 3, 3); T = len(Rl); J = []
    for s in range(0, T, 4000):
        J.append(_BODY.forward_kinematics(Rl[s:s + 4000], tran=tran[s:s + 4000])[1])
    J = torch.cat(J); v = torch.zeros_like(J); c = torch.zeros(T, 2)
    if T > 1:
        v[1:] = (J[1:] - J[:-1]) * 60.0; v[0] = v[1]
        c[1:] = ((J[1:, FEET] - J[:-1, FEET]).norm(dim=-1) < CONTACT_M).float(); c[0] = c[1]
    return torch.cat([((v @ Rl[:, 0]) / VEL_SCALE).clamp(-20, 20).flatten(1), c], 1)       # row vectors: v R = R^T v


def cache_z(path):
    """Velocity / contact targets of one data file as a float16 memory map next to it (<file>.z.f16 (N,74), <file>.z.json),
    built on first use, only for runs that train on them (--aux posvel).  Files without root translation (DIP-IMU,
    TotalCapture) get has_tran false, and their windows are left out of those two losses."""
    p = Path(path); cz, cj = Path(str(p) + ".z.f16"), Path(str(p) + ".z.json")
    if not (cj.exists() and cj.stat().st_mtime >= p.stat().st_mtime):
        d = torch.load(p); lens = [len(q) for q in d["pose"]]; N = sum(lens); tmp = f".tmp{os.getpid()}"; o = 0; rng = 0.0
        mz = np.memmap(str(cz) + tmp, dtype=np.float16, mode="w+", shape=(N, 74))
        for i, n in enumerate(lens):
            tr = d["tran"][i].float(); rng = max(rng, float((tr.max(0).values - tr.min(0).values).max())) if n else rng
            mz[o:o + n] = motion_targets(d["pose"][i].float(), tr).numpy().astype(np.float16); o += n
        mz.flush(); del mz; os.replace(str(cz) + tmp, cz)
        Path(str(cj) + tmp).write_text(json.dumps({"frames": N, "has_tran": rng > 1e-3})); os.replace(str(cj) + tmp, cj)
    info = json.loads(cj.read_text())
    return np.memmap(cz, dtype=np.float16, mode="r", shape=(info["frames"], 74)), bool(info["has_tran"])


def index_of(files):
    """[(file number, sequence number, offset in the file, length, name)] in file order."""
    out = []
    for fi, f in enumerate(files):
        _, _, names, lens = cache_of(f); o = 0
        for si, (nm, n) in enumerate(zip(names, lens)):
            out.append((fi, si, o, n, nm)); o += n
    return out


def val_sequences(data, val_glob, val_frac=0.02):
    """The synthetic validation set: a fixed 2 % of the sequences of the --val_from files (seed-0 permutation), the same for
    every run and never trained on.  Raw sequences for the evaluator, kept in <data>/val_<key>.pt after the first run."""
    import hashlib
    files = sorted(glob.glob(str(Path(data) / val_glob))); key = hashlib.md5(",".join(Path(f).name for f in files).encode()).hexdigest()[:8]
    c = Path(data) / f"val_{key}.pt"
    if c.exists():
        return torch.load(c)
    idx = index_of(files); g = torch.Generator().manual_seed(0); perm = torch.randperm(len(idx), generator=g).tolist()
    nval = max(1, int(round(val_frac * len(idx)))); byfile = {}
    for i in perm[:nval]:
        byfile.setdefault(idx[i][0], []).append(idx[i])
    seqs = []
    for fi in sorted(byfile):
        d = torch.load(files[fi])
        for _, si, _, _, nm in byfile[fi]:
            seqs.append((nm, d["acc"][si].float(), d["ori"][si].float(), d["pose"][si].float()))
    tmp = str(c) + f".tmp{os.getpid()}"; torch.save(seqs, tmp); os.replace(tmp, c)
    return seqs


def train_entries(files, val_names, frac, seed):
    """Training sequences: everything in the files that is not a validation sequence, taken in a fixed seeded order until
    --frac of the frames is reached, so that smaller fractions are subsets of larger ones."""
    idx = index_of(files); g = torch.Generator().manual_seed(0); perm = torch.randperm(len(idx), generator=g).tolist()
    rest = [idx[i] for i in perm if idx[i][4] not in val_names]
    g2 = torch.Generator().manual_seed(1000 + seed); order = torch.randperm(len(rest), generator=g2).tolist(); total = sum(e[3] for e in rest); tr, n = [], 0
    for i in order:
        if n >= frac * total:
            break
        tr.append(rest[i]); n += rest[i][3]
    return tr


class Windows:
    """Random training windows read straight from the memory-mapped caches."""
    def __init__(self, files, entries, T, groups=None, need_z=False, share=None, sens=None):
        self.mm = [cache_of(f)[:2] for f in files]; self.T = T; self.grp = groups if groups is not None else [0] * len(files)
        # --stok: the id handed to the model is group + NG * sensor kind; --share below keeps working on the plain group
        self.gid = self.grp if sens is None else [q + NG * s for q, s in zip(self.grp, sens)]
        self.mz = [cache_z(f) for f in files] if need_z else None             # velocity / contact targets, only when trained on
        self.ent = [(fi, o, n) for fi, _, o, n, _ in entries if n >= T]
        self.cum = np.cumsum([n - T + 1 for _, _, n in self.ent]); self.hours = sum(n for _, _, n in self.ent) / 216000
        # share {group id: fraction of every batch}: those groups are drawn at that rate, the others split the rest by their
        # number of windows.  Done by re-weighting the entries, so batch() itself is unchanged.
        self.p = None
        if share:
            w = np.array([n - T + 1 for _, _, n in self.ent], np.float64); g = np.array([self.grp[fi] for fi, _, _ in self.ent])
            assert all((g == k).any() for k in share), "--share names a dataset group that is not in the training files"
            rest = ~np.isin(g, list(share)); p = np.zeros_like(w); p[rest] = w[rest] / w[rest].sum() * (1.0 - sum(share.values()))
            for k, f in share.items():
                p[g == k] = w[g == k] / w[g == k].sum() * f
            self.p = p / p.sum(); self.w = w.astype(np.int64)

    def batch(self, B, rng, K=1):
        """K > 1 (--ctx): rows come in runs of K windows of the SAME sequence.  B / K sequences are drawn exactly as the
        windows are for K = 1 (so every window keeps its probability), then each run gets K fresh starts inside its sequence."""
        T = self.T; B0 = B // K
        if self.p is None:
            r = rng.integers(0, int(self.cum[-1]), B0); si = np.searchsorted(self.cum, r, side="right")
        else:                                                     # --share: sequence by its re-weighted probability, then a window in it
            si = rng.choice(len(self.ent), size=B0, p=self.p); r = (self.cum[si] - self.w[si]) + rng.integers(0, self.w[si])
        if K > 1:
            si = np.repeat(si, K); nw = np.array([self.ent[i][2] for i in si], np.int64) - T + 1; r = (self.cum[si] - nw) + rng.integers(0, nw)
        xs, ys, gs = np.empty((B, T, 72), np.float16), np.empty((B, T, 90), np.float16), np.empty(B, np.int64)
        for k in range(B):
            fi, o, n = self.ent[si[k]]; st = o + int(r[k] - (self.cum[si[k] - 1] if si[k] else 0))
            xs[k] = self.mm[fi][0][st:st + T]; ys[k] = self.mm[fi][1][st:st + T]; gs[k] = self.gid[fi]
        return torch.from_numpy(xs.astype(np.float32)), torch.from_numpy(ys.astype(np.float32)), torch.from_numpy(gs)

    def batch_z(self, B, rng):
        """As batch(), plus z (B,T,75): the 74 velocity / contact targets and a last channel that is 1 where they exist."""
        T = self.T; r = rng.integers(0, int(self.cum[-1]), B); si = np.searchsorted(self.cum, r, side="right")
        xs, ys, gs, zs = np.empty((B, T, 72), np.float16), np.empty((B, T, 90), np.float16), np.empty(B, np.int64), np.zeros((B, T, 75), np.float32)
        for k in range(B):
            fi, o, n = self.ent[si[k]]; st = o + int(r[k] - (self.cum[si[k] - 1] if si[k] else 0))
            xs[k] = self.mm[fi][0][st:st + T]; ys[k] = self.mm[fi][1][st:st + T]; gs[k] = self.grp[fi]
            if self.mz[fi][1]:
                zs[k, :, :74] = self.mz[fi][0][st:st + T]; zs[k, :, 74] = 1.0
        return torch.from_numpy(xs.astype(np.float32)), torch.from_numpy(ys.astype(np.float32)), torch.from_numpy(gs), torch.from_numpy(zs)


# ------------------------------------------------------------------ model
LEAF = [7, 8, 12, 20, 21]                                        # TransPose's leaf joints (ankles, neck, wrists)
_REST = None


def rest_offsets():
    """Offset of every SMPL joint from its parent in the rest pose of the mean shape, (24,3)."""
    global _REST
    if _REST is None:
        J = ParametricModel(str(SMPL)).forward_kinematics(torch.eye(3).repeat(1, 24, 1, 1))[1][0]
        _REST = torch.stack([J[j] - J[PAR[j]] if j else torch.zeros(3) for j in range(24)]).float()
    return _REST


class Kin(nn.Module):
    """Joint positions relative to the root, in the root's frame, from the 15 predicted rotations: (..., 90) -> (..., 24, 3).
    These are TransPose's intermediate targets (mean shape; feet and hands follow their parents, as in its evaluator)."""
    def __init__(self):
        super().__init__(); self.register_buffer("off", rest_offsets().clone(), persistent=False)

    def forward(self, y):
        lead = y.shape[:-1]; R = r6d_to_mat(y.reshape(*lead, 15, 6).float())
        G = [torch.eye(3, device=y.device).expand(*lead, 3, 3)] + [None] * 23; P = [torch.zeros(*lead, 3, device=y.device)] + [None] * 23
        for j in range(1, 24):
            P[j] = P[PAR[j]] + G[PAR[j]] @ self.off[j]
            G[j] = R[..., REDUCED.index(j), :, :] if j in REDUCED else G[PAR[j]]
        return torch.stack(P, -2)


class Seq(nn.Module):
    """One sequence model (B,T,n_in) -> (B,T,n_out).  kind 'tf': linear, sinusoidal positions, pre-norm transformer encoder,
    norm, linear.  kind 'lstm': TransPose's RNN block (input dropout, linear, ReLU, bidirectional LSTM, linear); d = hidden size."""
    def __init__(self, kind, n_in, n_out, d, layers, heads, ff, drop, tok=0, causal=False, stok=0, ctx=0, ctx_at=0):
        super().__init__(); self.kind = kind; self.causal = bool(causal)       # causal (tf only): a frame attends to itself and the past
        self.inp = nn.Linear(n_in, d); self.tok = nn.Embedding(tok, d) if tok else None
        if tok:
            nn.init.zeros_(self.tok.weight)                       # dataset tokens start as no-ops
        self.stok = nn.Embedding(2, d) if stok else None          # --stok: sensor kind (0 synthetic, 1 measured), see sensor_of
        if stok:
            nn.init.zeros_(self.stok.weight)
        self.ctx = int(ctx) if kind == "tf" else 0                # --ctx K: summary of the whole recording fed back to every frame, see ctx_run
        if self.ctx:
            self.ctx_at = ctx_at or max(1, layers // 3); self.ctxp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            nn.init.zeros_(self.ctxp[2].weight); nn.init.zeros_(self.ctxp[2].bias)                # starts as a no-op, like the tokens
        if kind == "tf":
            pe = torch.zeros(4096, d); pos = torch.arange(4096).unsqueeze(1); div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
            pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div); self.register_buffer("pe", pe, persistent=False)
            layer = nn.TransformerEncoderLayer(d, heads, ff, drop, activation="gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); self.norm = nn.LayerNorm(d); self.fdim = d
        else:
            self.drop = nn.Dropout(drop); self.rnn = nn.LSTM(d, d, layers, bidirectional=True, batch_first=True); self.fdim = 2 * d
        self.out = nn.Linear(self.fdim, n_out)

    def feat(self, x, g=None, c=None, k=1):
        h = self.inp(x) + self.pe[:x.shape[1]] if self.kind == "tf" else self.inp(self.drop(x))
        if self.stok is not None:                                 # g = group + NG * sensor kind; none given = AMASS, synthetic sensors
            g = torch.zeros(len(x), dtype=torch.long, device=x.device) if g is None else g
            h = h + self.stok(g // NG)[:, None]; g = g % NG
        if self.tok is not None:                                  # g: (B,) dataset group of each window; none given = group 0 (AMASS)
            h = h + self.tok(torch.zeros(len(x), dtype=torch.long, device=x.device) if g is None else g)[:, None]
        if self.kind != "tf":
            return self.rnn(torch.relu(h))[0]
        if self.ctx:
            return self.ctx_run(h, c, k)
        if self.causal:
            n = x.shape[1]; return self.norm(self.enc(h, mask=torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), 1)))
        return self.norm(self.enc(h))

    def ctx_run(self, h, c, k):
        """--ctx: the encoder with one pooling step across windows.  After the first ctx_at layers every window is reduced to its
        mean feature; the mean of those over the windows of one recording (the K rows of a training run, or c: the summary of
        the whole recording at test time, (B,d)) goes through a small MLP and is added to every frame before the remaining
        layers.  What is constant over a recording and invisible in 2 s (how the sensors sit on the limbs, the wearer) can be
        estimated there and conditioned on.  c is True: return the window summaries (B,d) and stop."""
        n = h.shape[1]; mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=h.device), 1) if self.causal else None
        for i, layer in enumerate(self.enc.layers):
            if i == self.ctx_at:
                s = h.mean(1)
                if c is True:
                    return s
                if c is None:                                     # rows are runs of k windows of one recording (k = 1: the window alone)
                    c = s.view(-1, k, s.shape[-1]).mean(1, keepdim=True).expand(-1, k, -1).reshape(s.shape)
                h = h + self.ctxp(c)[:, None]
            h = layer(h, src_mask=mask)
        return self.norm(h)

    def forward(self, x, g=None, c=None): return self.out(self.feat(x, g, c))


class Net(Seq):
    """Direct model, IMU -> pose (arch 'tf' or 'lstm').  aux 'pos': an extra linear head on the last features predicts the 23
    joint positions as a second task (training only).  aux 'posvel': also PIP's joint velocities (72) and foot contacts (2),
    on the windows that have them (z's last channel).  causal: no look-ahead (transformer only)."""
    def __init__(self, cfg):
        super().__init__(cfg.get("arch", "tf"), 72, 90, cfg["d"], cfg["layers"], cfg["heads"], cfg["ff"], cfg["drop"], cfg.get("tok", 0), cfg.get("causal", 0),
                         cfg.get("stok", 0), cfg.get("ctx", 0), cfg.get("ctx_at", 0))
        self.geo = cfg.get("loss", "mse") == "geo"; self.geo_delta = cfg.get("geo_delta", 0.1); self.geo_w = cfg.get("geo_w", 0.1); self.geo_mse = cfg.get("geo_mse", 0.1)
        self.aux = cfg.get("aux", ""); self.aux_w = cfg.get("aux_w", 1.0); self.vel_w = cfg.get("vel_w", 0.2); self.con_w = cfg.get("con_w", 0.01)
        if self.aux:
            self.auxh = nn.Linear(self.fdim, 69); self.kin = Kin()
        if self.aux == "posvel":
            self.velh = nn.Linear(self.fdim, 72); self.conh = nn.Linear(self.fdim, 2)

    def pose_loss(self, p, y):
        """Default: mean squared error of the 6D numbers, whose minimiser is the MEAN of the poses that fit the input.
        --loss geo: the scored quantity itself, the angle between predicted and labelled rotation of each joint, with a
        Huber shape (quadratic below geo_delta rad, linear above), whose minimiser is the MEDIAN: where two poses fit the
        input it settles on the likelier one instead of the pose between them, and a wrong label pulls with a bounded force.
        A small share of the 6D error stays in, so that the 6D numbers keep unit scale (windows are averaged in 6D)."""
        l = nn.functional.mse_loss(p, y)
        if not self.geo:
            return l
        E = r6d_to_mat(p.reshape(*p.shape[:-1], 15, 6)).transpose(-1, -2) @ r6d_to_mat(y.reshape(*y.shape[:-1], 15, 6))
        sn = 0.5 * torch.sqrt((E[..., 2, 1] - E[..., 1, 2]) ** 2 + (E[..., 0, 2] - E[..., 2, 0]) ** 2 + (E[..., 1, 0] - E[..., 0, 1]) ** 2 + 1e-12)
        th = torch.atan2(sn, (E[..., 0, 0] + E[..., 1, 1] + E[..., 2, 2] - 1) / 2); d = self.geo_delta   # angle in [0, pi], finite gradient everywhere
        return self.geo_w * torch.where(th < d, 0.5 * th * th / d, th - 0.5 * d).mean() + self.geo_mse * l

    def loss(self, x, y, g=None, z=None):
        f = self.feat(x, g, k=self.ctx or 1); l = self.pose_loss(self.out(f), y)
        if self.aux:
            l = l + self.aux_w * nn.functional.mse_loss(self.auxh(f), self.kin(y)[..., 1:, :].flatten(-2))
        if self.aux == "posvel" and z is not None and bool((z[:, 0, 74] > 0).any()):
            k = z[:, 0, 74] > 0                                   # windows whose data file has root translation
            l = l + self.vel_w * nn.functional.mse_loss(self.velh(f[k]), z[k][..., :72]) + self.con_w * nn.functional.binary_cross_entropy_with_logits(self.conh(f[k]), z[k][..., 72:74])
        return l

    def clip_groups(self): return [list(self.parameters())]


class Cascade(nn.Module):
    """TransPose's three stages as three separate models: IMU -> leaf joint positions (15) -> all joint positions (69) -> pose
    (90), each later stage also given the IMU input.  Trained as TransPose trains them: every stage on its own loss, the later
    stages fed the true positions plus Gaussian noise (cfg sig, metres); at test time the stages are chained."""
    def __init__(self, cfg):
        super().__init__(); t = cfg.get("tok", 0)
        mk = lambda n_in, n_out, d: Seq(cfg["stage"], n_in, n_out, d, cfg["sl"], max(1, d // 64), 4 * d, cfg["drop"], t)
        self.s1, self.s2, self.s3 = mk(72, 15, cfg["sd"][0]), mk(87, 69, cfg["sd"][1]), mk(141, 90, cfg["sd"][2]); self.kin = Kin(); self.sig = cfg["sig"]

    def forward(self, x, g=None):
        leaf = self.s1(x, g); full = self.s2(torch.cat([leaf, x], -1), g)
        return self.s3(torch.cat([full, x], -1), g)

    def loss(self, x, y, g=None, z=None):
        P = self.kin(y); leaf, full = P[..., LEAF, :].flatten(-2), P[..., 1:, :].flatten(-2); mse = nn.functional.mse_loss
        return (mse(self.s1(x, g), leaf) + mse(self.s2(torch.cat([leaf + self.sig[0] * torch.randn_like(leaf), x], -1), g), full)
                + mse(self.s3(torch.cat([full + self.sig[1] * torch.randn_like(full), x], -1), g), y))

    def clip_groups(self): return [list(m.parameters()) for m in (self.s1, self.s2, self.s3)]


class E2E(nn.Module):
    """One transformer with TransPose's intermediate quantities inside it: after a third of the layers a head predicts the leaf
    joint positions, after two thirds all joint positions; each prediction is embedded and added back to the stream, so the
    later layers see it.  Trained end to end: pose loss + aux_w * (the two position losses)."""
    def __init__(self, cfg):
        super().__init__(); d, L, t = cfg["d"], cfg["layers"], cfg.get("tok", 0); assert L % 3 == 0, "--arch e2e needs --layers divisible by 3"
        self.inp = nn.Linear(72, d); self.tok = nn.Embedding(t, d) if t else None
        if t:
            nn.init.zeros_(self.tok.weight)
        pe = torch.zeros(4096, d); pos = torch.arange(4096).unsqueeze(1); div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div); self.register_buffer("pe", pe, persistent=False)
        blk = lambda: nn.TransformerEncoder(nn.TransformerEncoderLayer(d, cfg["heads"], cfg["ff"], cfg["drop"], activation="gelu", batch_first=True, norm_first=True),
                                            L // 3, enable_nested_tensor=False)
        self.b1, self.b2, self.b3 = blk(), blk(), blk(); self.n1, self.n2, self.norm = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.h1, self.h2, self.out = nn.Linear(d, 15), nn.Linear(d, 69), nn.Linear(d, 90); self.e1, self.e2 = nn.Linear(15, d), nn.Linear(69, d)
        self.kin = Kin(); self.aux_w = cfg.get("aux_w", 1.0)

    def run(self, x, g=None):
        h = self.inp(x) + self.pe[:x.shape[1]]
        if self.tok is not None:
            h = h + self.tok(torch.zeros(len(x), dtype=torch.long, device=x.device) if g is None else g)[:, None]
        h = self.b1(h); leaf = self.h1(self.n1(h)); h = self.b2(h + self.e1(leaf)); full = self.h2(self.n2(h))
        return leaf, full, self.out(self.norm(self.b3(h + self.e2(full))))

    def forward(self, x, g=None): return self.run(x, g)[2]

    def loss(self, x, y, g=None, z=None):
        P = self.kin(y); leaf, full, pose = self.run(x, g); mse = nn.functional.mse_loss
        return mse(pose, y) + self.aux_w * (mse(leaf, P[..., LEAF, :].flatten(-2)) + mse(full, P[..., 1:, :].flatten(-2)))

    def clip_groups(self): return [list(self.parameters())]


def build(cfg, T=None):
    """cfg['arch']: 'tf' (default; the direct transformer of the scaling runs), 'lstm' (direct bidirectional LSTM), 'cascade'
    (TransPose's three stages), 'e2e' (intermediate positions inside one transformer)."""
    arch = cfg.get("arch", "tf")
    return Cascade(cfg) if arch == "cascade" else E2E(cfg) if arch == "e2e" else Net(cfg)


@torch.no_grad()
def predict(model, x, T, stride, dev, bs=256, g=None):
    """Sliding windows over one sequence (T,72), overlapping predictions averaged in 6D.  g: dataset group asked of a --tok model."""
    n = len(x)
    if n < T:
        x = torch.cat([x, x[-1:].expand(T - n, -1)])
    st = list(range(0, len(x) - T + 1, stride))
    if st[-1] != len(x) - T:
        st.append(len(x) - T)
    acc = torch.zeros(len(x), 90, device=dev); cnt = torch.zeros(len(x), 1, device=dev); causal = getattr(model, "causal", False); done = 0
    gv = lambda n: None if g is None else torch.full((n,), g, dtype=torch.long, device=dev); c = None
    if getattr(model, "ctx", 0) and CTX_EVAL == "seq":            # --ctx: first the summary of the whole recording (mean over all its windows), then the pass that uses it
        c = torch.cat([model.feat(torch.stack([x[s:s + T] for s in st[b:b + bs]]).to(dev), gv(len(st[b:b + bs])), True) for b in range(0, len(st), bs)]).mean(0, keepdim=True)
    for b in range(0, len(st), bs):
        w = torch.stack([x[s:s + T] for s in st[b:b + bs]]).to(dev)
        p = model(w, gv(len(w))) if c is None else model(w, gv(len(w)), c.expand(len(w), -1))
        for k, s in enumerate(st[b:b + bs]):
            if causal:                                            # online use: each frame once, from the window in which it lies furthest to the end
                acc[done:s + T] = p[k][done - s:]; cnt[done:s + T] = 1; done = s + T     # (at least T - stride frames of past, none of future)
            else:
                acc[s:s + T] += p[k]; cnt[s:s + T] += 1
    return (acc / cnt)[:n]


class Evaluator:
    def __init__(self, dev):
        self.body = ParametricModel(str(SMPL), device=dev); self.dev = dev

    @torch.no_grad()
    def seq(self, pred6d, root, pose_aa, mesh):
        """TransPose's FullMotionEvaluator numbers for one sequence (sums over frames, so sequences pool by frame)."""
        dev = self.dev; T = len(pred6d)
        Pl = full_local(r6d_to_mat(pred6d.view(T, 15, 6)), root.to(dev))
        Tl = M.axis_angle_to_rotation_matrix(pose_aa.reshape(-1, 3).to(dev)).view(T, 24, 3, 3).clone()
        Pl[:, IGNORED] = torch.eye(3, device=dev); Tl[:, IGNORED] = torch.eye(3, device=dev)       # TransPose's PoseEvaluator: root and the ignored joints are identity in both
        out = {"n": T, "sip": 0.0, "ang": 0.0, "pos": 0.0, "mesh": 0.0, "jit": 0.0}
        jp_all = []
        for s in range(0, T, 2000):
            if mesh:
                Gp, Jp, Vp = self.body.forward_kinematics(Pl[s:s + 2000], calc_mesh=True); Gt, Jt, Vt = self.body.forward_kinematics(Tl[s:s + 2000], calc_mesh=True)
                out["mesh"] += float(((Vp - Jp[:, :1]) - (Vt - Jt[:, :1])).norm(dim=-1).mean(1).sum())
            else:
                Gp, Jp = self.body.forward_kinematics(Pl[s:s + 2000]); Gt, Jt = self.body.forward_kinematics(Tl[s:s + 2000])
            e = angle_deg(Gp, Gt); out["sip"] += float(e[:, SIP_J].mean(1).sum()); out["ang"] += float(e.mean(1).sum())
            out["pos"] += float(((Jp - Jp[:, :1]) - (Jt - Jt[:, :1])).norm(dim=-1).mean(1).sum()); jp_all.append(Jp)
        J = torch.cat(jp_all)
        if T > 3:
            out["jit"] = float(((J[3:] - 3 * J[2:-1] + 3 * J[1:-2] - J[:-3]) * 60 ** 3).norm(dim=-1).mean(1).sum()); out["njit"] = T - 3
        else:
            out["njit"] = 0
        return out

    def dataset(self, model, seqs, T, stride, mesh=False, g=None):
        tot = {"n": 0, "njit": 0, "sip": 0.0, "ang": 0.0, "pos": 0.0, "mesh": 0.0, "jit": 0.0}
        for _, acc, ori, pose in seqs:
            x = normalize_input(acc, ori); p = predict(model, x, T, stride, self.dev, g=g)
            r = self.seq(p, ori[:, 5], pose, mesh)
            for k in tot:
                tot[k] += r[k]
            if mesh and self.dev.type == "cuda":                  # the mesh pass allocates large blocks of many sizes; without this the cached
                del p, r; torch.cuda.empty_cache()                # pool swells to whatever the card has free and starves the jobs sharing it
        n = max(tot["n"], 1)
        return {"sip": tot["sip"] / n, "ang": tot["ang"] / n, "pos_cm": 100 * tot["pos"] / n, "mesh_cm": 100 * tot["mesh"] / n if mesh else None,
                "jitter": tot["jit"] / max(tot["njit"], 1) / 100, "frames": tot["n"]}


# ------------------------------------------------------------------ train / eval
def train(a):
    if os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_available():      # never fall back to the CPU silently
        sys.exit("CUDA_VISIBLE_DEVICES is set but CUDA cannot be initialised: not training on the CPU (set CUDA_VISIBLE_DEVICES='' to do that on purpose)")
    global WTWIST
    WTWIST = bool(a.wtwist)
    torch.manual_seed(a.seed); dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(sum([glob.glob(str(Path(a.data) / pat)) for pat in a.train.split(",")], []))
    va = val_sequences(a.data, a.val_from); tr = train_entries(files, {v[0] for v in va}, a.frac, a.seed)
    if WTWIST:                                                    # the synthetic validation set follows the training convention; the real test sets are left as recorded
        va = [(n, acc, wrist_twist(ori, pose), pose) for n, acc, ori, pose in va]
    groups = None
    if a.tok:                                                     # --token_as: every training window carries that group (fine-tuning a --tok model on DIP-IMU train as "amass")
        groups = [GROUPS.index(a.token_as)] * len(files) if a.token_as else [group_of(f, a.data) for f in files]
    eg = GROUPS.index(a.eval_token) if a.tok else None            # the group asked for on validation and test data
    need_z = a.aux == "posvel" or (bool(a.init) and torch.load(a.init, map_location="cpu")["cfg"].get("aux") == "posvel")
    share = {GROUPS.index(k): float(v) for k, v in (kv.split(":") for kv in a.share.split(","))} if a.share else None
    assert not share or a.tok, "--share needs --tok 1 (the shares are per dataset group)"
    etok = {"dip": GROUPS.index(a.dip_token)} if (a.tok and a.dip_token) else {}    # test sets asked with their own group instead of --eval_token
    icfg = torch.load(a.init, map_location="cpu")["cfg"] if a.init else {}          # a fine-tune inherits --stok / --ctx / --loss from its checkpoint
    stok = bool(a.stok or icfg.get("stok")); K = max(1, int(icfg.get("ctx", 0) if a.init else a.ctx))
    assert not stok or a.tok, "--stok needs --tok 1 (the sensor kind is asked for next to the dataset group)"
    assert not ((stok or K > 1) and need_z) and a.bs // a.accum % K == 0, "--stok / --ctx: not with --aux posvel; --bs / --accum must be a multiple of --ctx"
    tg = lambda k: etok.get(k, eg) + NG if stok else etok.get(k, eg)                # the real test sets are asked with "measured sensors", the synthetic validation set is not
    W = Windows(files, tr, a.T, groups, need_z, share, [sensor_of(f, a.data) for f in files] if stok else None); tests = {k: load_files([str(Path(a.data) / f)]) for k, f in TEST_SETS.items() if (Path(a.data) / f).exists()}
    cfg = dict(d=a.d, layers=a.layers, heads=a.heads or max(1, a.d // 64), ff=a.ff or 4 * a.d, drop=a.drop, T=a.T)
    if a.arch != "tf":
        cfg["arch"] = a.arch
    if a.arch == "cascade":
        cfg.update(stage=a.stage, sd=[int(v) for v in a.sd.split(",")], sl=a.sl, sig=[float(v) for v in a.sig.split(",")])
    if a.aux or a.arch == "e2e":
        cfg.update(aux=a.aux, aux_w=a.aux_w)
    if a.aux == "posvel":
        cfg.update(vel_w=a.vel_w, con_w=a.con_w)
    if a.causal:
        cfg["causal"] = 1
    if a.tok:
        cfg["tok"] = len(GROUPS)
    assert a.arch == "tf" or not (a.stok or a.ctx or a.loss != "mse"), "--stok / --ctx / --loss are options of the direct transformer"
    if a.stok:
        cfg["stok"] = 1
    if a.ctx:
        cfg.update(ctx=a.ctx, ctx_at=a.ctx_at or max(1, a.layers // 3))
    if a.loss != "mse":
        cfg.update(loss=a.loss, geo_delta=a.geo_delta)
    if a.init:                                                    # a fine-tune keeps the model of its checkpoint, whatever the model arguments say
        ck = torch.load(a.init, map_location="cpu"); cfg = dict(ck["cfg"], T=a.T)
        if a.tok and not cfg.get("tok"):                          # ... except that dataset tokens can be added to a model trained without them
            cfg["tok"] = len(GROUPS)
        if stok:                                                  # ... and the sensor-kind vectors likewise (they start at zero)
            cfg["stok"] = 1
    model = build(cfg, a.T).to(dev)
    if a.init:
        miss = model.load_state_dict(ck["state_dict"], strict=False)
        assert not miss.unexpected_keys and all(k.endswith("tok.weight") for k in miss.missing_keys), f"checkpoint does not fit the model: {miss}"
    nparam = sum(p.numel() for p in model.parameters())
    if a.train_only:                                              # adapt only the named parameters (name prefixes), everything else frozen
        pre = tuple(a.train_only.split(","))
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith(pre))
        assert any(p.requires_grad for p in model.parameters()), f"--train_only {a.train_only}: no parameter name starts with it"
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * (a.lr_min + (1 - a.lr_min) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    ev = Evaluator(dev); gen = np.random.default_rng(a.seed); best = (1e9, -1); t0 = time.time(); run = 0.0
    sim_groups = torch.tensor([GROUPS.index(n) for n in a.sim.split(",")], device=dev) if a.sim else None
    msig = None
    if a.mount:                                                   # per-axis standard deviation in degrees: one value, or six (forearms, lower legs, head, pelvis)
        v = [float(t) for t in a.mount.split(",")]; assert len(v) in (1, 6, 18), "--mount: 1 value, 6 (per sensor) or 18 (per sensor and axis x, y, z)"
        msig = torch.deg2rad(torch.tensor(v * 6 if len(v) == 1 else v, device=dev)).view(6, -1)
    meta = dict(cfg=cfg, params=nparam, train_hours=W.hours, train_seqs=len(tr), val_seqs=len(va), frac=a.frac, files=[Path(f).name for f in files], steps=a.steps, bs=a.bs, lr=a.lr,
                seed=a.seed, init=a.init, accum=a.accum, tok=a.tok, eval_token=a.eval_token if a.tok else "", token_as=a.token_as if a.tok else "",
                mount=a.mount, sim=a.sim, sim_k=a.sim_k, wtwist=a.wtwist, train_only=a.train_only, trained_params=sum(p.numel() for p in model.parameters() if p.requires_grad), share=a.share, dip_token=a.dip_token if a.tok else "")
    if stok or K > 1 or cfg.get("loss"):                          # new options are recorded only when used: an unchanged run writes the same meta.json as before
        meta.update(stok=int(stok), ctx=K if K > 1 else 0, loss=cfg.get("loss", "mse"), measured_files=sum(sensor_of(f, a.data) for f in files) if stok else None)
    print(json.dumps(meta), flush=True); (out / "meta.json").write_text(json.dumps(meta))
    log = open(out / "log.jsonl", "a"); start = 0
    if (out / "state.pt").exists():                               # an interrupted run of the same name continues from its last evaluation
        st = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(st["state_dict"]); opt.load_state_dict(st["opt"]); gen.bit_generator.state = st["gen"]
        start, best, run = st["step"], tuple(st["best"]), st["run"]; t0 = time.time() - st["sec"]; del st
        print(f"RESUMED at step {start} (best validation {best[0]:.3f} at step {best[1]})", flush=True)
    for step in range(start, a.steps + 1):
        if (step % a.eval_every == 0 or step == a.steps) and not (start and step == start):
            model.eval()
            r = {"step": step, "train_loss": run, "sec": time.time() - t0, "val": ev.dataset(model, va, a.T, a.T // 4, g=eg)}
            for k, s in tests.items():
                r[k] = ev.dataset(model, s, a.T, a.T // 4, g=tg(k))
            log.write(json.dumps(r) + "\n"); log.flush()
            print(f"step {step}/{a.steps} loss {run:.5f} | val sip {r['val']['sip']:.2f} ang {r['val']['ang']:.2f} | " + " | ".join(
                f"{k} sip {r[k]['sip']:.2f} ang {r[k]['ang']:.2f} pos {r[k]['pos_cm']:.2f}" for k in tests) + f" ({time.time() - t0:.0f}s)", flush=True)
            if r["val"]["ang"] < best[0]:
                best = (r["val"]["ang"], step); torch.save({"state_dict": model.state_dict(), "cfg": cfg, "step": step}, out / "best.pt")
            if step < a.steps:                                    # all that is needed to continue from here (the machine may be restarted under a run)
                torch.save({"state_dict": model.state_dict(), "opt": opt.state_dict(), "gen": gen.bit_generator.state, "step": step, "best": best, "run": run,
                            "sec": time.time() - t0}, out / "state.pt.tmp"); os.replace(out / "state.pt.tmp", out / "state.pt")
            model.train()
        if step == a.steps:
            break
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(step)
        opt.zero_grad(set_to_none=True); lv = 0.0
        for _ in range(a.accum):                                  # --bs windows per step in --accum equal parts (memory of the large models)
            x, y, g, z = W.batch_z(a.bs // a.accum, gen) if need_z else W.batch(a.bs // a.accum, gen, K) + (None,)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if sim_groups is not None:                            # optional: synthetic windows become simulated sensor readings (sim_signals)
                on = torch.isin(g.to(dev) % NG, sim_groups) if a.tok else torch.ones(len(x), dtype=torch.bool, device=dev)
                x = sim_apply(x, on, a.sim_k)
            if msig is not None:                                  # optional: every window gets its own constant mounting rotation per sensor
                R = mount_sample(len(x) // K, msig, dev)
                if K > 1:                                         # --ctx: the K windows of one recording share its mounting, which is what the summary can find
                    R = R.repeat_interleave(K, 0)
                if a.tok:                                         # ... except real DIP-IMU windows (group dip), which keep the mounting they were recorded with
                    R[g.to(dev) % NG == GROUPS.index("dip")] = torch.eye(3, device=dev)
                x = mount_apply(x, R)
            if a.noise > 0:                                       # optional input noise (off by default: clean synthetic sensors as TransPose)
                x = x + a.noise * torch.randn_like(x)
            loss = model.loss(x, y, g.to(dev) if a.tok else None, z.to(dev) if need_z else None) / a.accum; loss.backward(); lv += loss.item()
        for ps in model.clip_groups():                            # the stages of a cascade are clipped separately: they are separate models
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        run = lv if step == 0 else 0.98 * run + 0.02 * lv
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "step": a.steps}, out / "last.pt")
    del opt
    if dev.type == "cuda":                                        # give the training pool back before the final (mesh) evaluation
        torch.cuda.empty_cache()
    if a.pick == "best":                                          # fine-tuning on real data reports the last step: the synthetic validation set cannot choose there
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu")["state_dict"])
    model.eval()
    fin = dict(meta, best_step=best[1] if a.pick == "best" else a.steps, pick=a.pick, val=ev.dataset(model, va, a.T, a.T // 4, mesh=True, g=eg), sec=time.time() - t0)
    for k, s in tests.items():
        fin[k] = ev.dataset(model, s, a.T, a.T // 4, mesh=True, g=tg(k))
    (out / "final.json").write_text(json.dumps(fin)); (out / "state.pt").unlink(missing_ok=True)
    print("FINAL " + json.dumps(fin), flush=True); print("SIX TRAIN DONE", flush=True)


def evaluate(a):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"); ck = torch.load(a.ckpt, map_location="cpu"); cfg = ck["cfg"]
    model = build(cfg, cfg["T"]).to(dev); model.load_state_dict(ck["state_dict"]); model.eval(); ev = Evaluator(dev)
    eg = GROUPS.index(a.token) if cfg.get("tok") else None
    global CTX_EVAL
    CTX_EVAL = a.ctx_eval
    if cfg.get("stok"):                                           # --sensor syn on a real test set = the ablation that shows what the sensor-kind vector does
        eg += NG * (a.sensor == "real")
    for k, f in TEST_SETS.items():
        if (Path(a.data) / f).exists():
            print(k, json.dumps(ev.dataset(model, load_files([str(Path(a.data) / f)]), cfg["T"], a.stride or cfg["T"] // 4, mesh=bool(a.mesh), g=eg)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--out", required=True); t.add_argument("--train", default="amass/*.pt")
    t.add_argument("--val_from", default="amass/*.pt", help="glob (relative to --data): the files whose fixed 2 %% of sequences is the synthetic validation set of every run")
    t.add_argument("--frac", type=float, default=1.0); t.add_argument("--T", type=int, default=120); t.add_argument("--d", type=int, default=256); t.add_argument("--layers", type=int, default=6)
    t.add_argument("--heads", type=int, default=0); t.add_argument("--ff", type=int, default=0); t.add_argument("--drop", type=float, default=0.1); t.add_argument("--bs", type=int, default=256)
    t.add_argument("--steps", type=int, default=40000); t.add_argument("--lr", type=float, default=3e-4); t.add_argument("--lr_min", type=float, default=0.02); t.add_argument("--warmup", type=int, default=1000)
    t.add_argument("--wd", type=float, default=0.01); t.add_argument("--noise", type=float, default=0.0); t.add_argument("--eval_every", type=int, default=2000); t.add_argument("--seed", type=int, default=1)
    t.add_argument("--init", default="", help="checkpoint to start from (fine-tuning)"); t.add_argument("--pick", default="best", choices=["best", "last"], help="checkpoint reported in final.json"); t.add_argument("--accum", type=int, default=1, help="split each step's batch into this many parts")
    t.add_argument("--tok", type=int, default=0, help="1: dataset tokens (one learned input vector per dataset group, see GROUPS)"); t.add_argument("--eval_token", default="amass", help="group asked for on validation / test data (--tok)")
    t.add_argument("--token_as", default="", help="--tok: give every training window this group instead of its own (fine-tuning)")
    t.add_argument("--arch", default="tf", choices=["tf", "lstm", "cascade", "e2e"], help="model type, see build(); for lstm --d is the hidden size")
    t.add_argument("--stage", default="lstm", choices=["tf", "lstm"], help="cascade: the type of its three stage models"); t.add_argument("--sd", default="256,64,128", help="cascade: width / hidden size of the three stages (default: TransPose's)")
    t.add_argument("--sl", type=int, default=2, help="cascade: layers per stage"); t.add_argument("--sig", default="0.04,0.025", help="cascade: noise (m) on the true leaf / all joint positions fed to stages 2 / 3 in training")
    t.add_argument("--aux", default="", choices=["", "pos", "posvel"], help="direct models: auxiliary heads, joint positions / + joint velocities and foot contacts"); t.add_argument("--aux_w", type=float, default=1.0, help="weight of the position losses (--aux, --arch e2e)")
    t.add_argument("--vel_w", type=float, default=0.2, help="--aux posvel: weight of the velocity loss"); t.add_argument("--con_w", type=float, default=0.01, help="--aux posvel: weight of the contact loss")
    t.add_argument("--causal", type=int, default=0, help="1: direct transformer without look-ahead, evaluated as it would run online")
    t.add_argument("--mount", default="", help="random constant mounting rotation per training window and sensor: per-axis standard deviation in degrees, one value, six (L forearm, R forearm, L lower leg, R lower leg, head, pelvis) or eighteen (the same sensors, each with its x, y, z axis; e.g. twist only: the arms' long axis is x, the legs' y)")
    t.add_argument("--sim", default="", help="comma-separated dataset groups whose (synthetic) windows are turned into simulated sensor readings in training, e.g. amass,bones,embody,romo; see sim_signals")
    t.add_argument("--sim_k", type=float, default=1.0, help="--sim: scale of every simulated noise and offset (1 = GlobalPose's values)")
    t.add_argument("--wtwist", type=int, default=0, help="1: the synthetic forearm sensors carry the wrist joint's twist about the forearm (own input cache <file>.xw.f16; real data untouched)")
    t.add_argument("--train_only", default="", help="comma-separated parameter-name prefixes to train (e.g. inp.bias,out.); all other parameters stay fixed")
    t.add_argument("--share", default="", help="--tok: fraction of every batch per dataset group, e.g. dip:0.2 (the other groups split the rest by size)")
    t.add_argument("--dip_token", default="", help="--tok: group asked for on the DIP-IMU test set (e.g. dip when DIP-IMU train is one of the training sets); default --eval_token")
    t.add_argument("--ctx", type=int, default=0, help="K > 1: recording-level context. Training rows come as K windows of one sequence sharing one mounting rotation; a summary pooled over them (at test time: over the whole recording) is fed to every frame, see Seq.ctx_run")
    t.add_argument("--ctx_at", type=int, default=0, help="--ctx: number of layers before the pooling step (default: a third of the layers)")
    t.add_argument("--stok", type=int, default=0, help="1 (with --tok 1): a second learned vector for the kind of sensor signal, synthetic or measured (see sensor_of); the real test sets are asked with 'measured'")
    t.add_argument("--loss", default="mse", choices=["mse", "geo"], help="geo: Huber loss on the rotation angle of every joint (median-seeking, the scored quantity) instead of the squared 6D error, see Net.pose_loss")
    t.add_argument("--geo_delta", type=float, default=0.1, help="--loss geo: angle (rad) below which the loss is quadratic")
    c = sub.add_parser("cache", help="build the memory-mapped caches of data files ahead of the runs"); c.add_argument("--data", required=True); c.add_argument("--train", default="amass/*.pt")
    e = sub.add_parser("eval"); e.add_argument("--data", required=True); e.add_argument("--ckpt", required=True); e.add_argument("--mesh", type=int, default=1); e.add_argument("--stride", type=int, default=0); e.add_argument("--token", default="amass", help="group asked of a --tok model")
    e.add_argument("--sensor", default="real", choices=["real", "syn"], help="sensor kind asked of a --stok model"); e.add_argument("--ctx_eval", default="seq", choices=["seq", "win"], help="--ctx models: summary of the whole recording, or of each window alone (ablation)")
    q = sub.add_parser("simstats", help="measured against synthetic sensors of the same clips, and what sim_signals produces"); q.add_argument("--data", required=True)
    q.add_argument("--meas", default="nymeria_xdir/*.pt"); q.add_argument("--syn", default="nymeria_xdsyn"); q.add_argument("--n", type=int, default=40); q.add_argument("--every", type=int, default=25)
    q.add_argument("--frames", type=int, default=36000); q.add_argument("--k", default="1,0.5,0.25,0")
    a = ap.parse_args()
    if a.cmd == "cache":
        for f in sorted(sum([glob.glob(str(Path(a.data) / pat)) for pat in a.train.split(",")], [])):
            x, _, names, lens = cache_of(f); print(f"{Path(f).name}: {len(names)} sequences, {len(x) / 216000:.2f} h", flush=True)
        print("SIX CACHE DONE", flush=True)
    else:
        {"train": train, "eval": evaluate, "simstats": simstats}[a.cmd](a)
