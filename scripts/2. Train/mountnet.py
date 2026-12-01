r"""
MountNet: estimate each sensor's constant MOUNTING offset from the IMU signals alone, so real recordings can be put into
the convention the pose models are trained on (sensor orientation = orientation of the bone it sits on).

WHY (NEWDATA_RESULTS section 23). On the collected IMUPoser recordings every sensor carries a constant sensor-to-bone
rotation per recording (median 21-24 deg at the wrists, 15-17 deg at the pocket). Removing it with constants fitted from
the ground truth lowers the H5 ensemble from 13.83 to 11.99 SIP on the report participants. A pose model cannot serve as
the estimator: its best guess for the bone under a zero-mean unknown offset is the raw reading itself (mount_s20: its
prediction moves 2-4 deg off the input per round). So the offset is regressed directly, with a confidence:

  window (125 frames, lw / rw / rp) of world-frame acceleration and orientation, plus the features in which the offset is
  physically visible: acceleration and angular velocity expressed in the SENSOR frame (a limb's centripetal acceleration
  points along the bone and its hinge axes are fixed in the bone frame, so in the sensor frame they appear rotated by
  the offset)  ->  transformer  ->  per sensor a correction rotation C (bone = raw C) and a log-sigma.

Training data: the control shards, orientation recomputed by forward kinematics from the stored pose (bone-aligned by
construction), a random right-side offset per sensor and window (plus heading randomisation and small sensor noise).
Loss: Gaussian NLL on the rotation error, so uninformative windows (standing still) learn to report a large sigma. At
test time the per-window estimates of a recording or of a participant's whole session are combined by inverse-variance
weighted rotation averaging, applied, and re-estimated a few times.

  train:  uv run python "scripts/2. Train/mountnet.py" train --out <dir> [--steps 30000] [--val prism_virtual.pt]
  apply:  uv run python "scripts/2. Train/mountnet.py" apply --ckpt <dir>/mountnet.pt --data imuposer_sel.pt --pool part \
              --rounds 3 --out_name imuposer_sel_mn [--mount_json mount_diag_imuposer_sel.json]
"""
import argparse, json, math as pymath, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from imuposer import math as M
from imuposer.datasets.shards import ShardStore

DD = Path(os.environ.get("IMUPOSER_25FPS_DIR", str(Path(os.environ.get("IMUPOSER_DATA_DIR", "/home/vimal/imuposer_data")) / "processed_imuposer_25fps")))
SH = Path(os.environ.get("IMUPOSER_SHARD_DIR", "/home/vimal/imuposer_data/shards_processed_imuposer_25fps"))
CURATED = "CMU,BioMotionLab_NTroje,BMLmovi,KIT,EKUT,Transitions_mocap,HumanEva,SFU,HUMAN4D,SSM_synced,MPI_mosh,MPI_Limits".split(",")
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
SLOTS = [0, 1, 3]            # lw, rw, rp in the 5-sensor layout
BONES = [18, 19, 2]          # the bones those sensors sit on
W, FPS, ACC_SCALE, GYR_SCALE = 125, 25.0, 30.0, 10.0


def rotvec_to_mat(v):
    return M.axis_angle_to_rotation_matrix(v.reshape(-1, 3)).view(*v.shape[:-1], 3, 3)


def r6d_to_mat(x):
    a, b = x[..., :3], x[..., 3:]
    b1 = torch.nn.functional.normalize(a, dim=-1)
    b2 = torch.nn.functional.normalize(b - (b1 * b).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], dim=-1)          # columns


def proj_so3(Mx):
    U, _, Vh = torch.linalg.svd(Mx)
    d = torch.linalg.det(U @ Vh)
    U = U.clone(); U[..., :, -1] = U[..., :, -1] * d.unsqueeze(-1)
    return U @ Vh


def angle_deg(A, B):
    return torch.rad2deg(torch.acos(((A * B).sum(dim=(-1, -2)) - 1).div(2).clamp(-1 + 1e-7, 1 - 1e-7)))


def bone_global(aa, wrist_twist=None):
    """aa (T,24,3) axis-angle -> global rotations of BONES (T,3,3,3).
    wrist_twist=(lo, hi): a watch sits at the distal end of the forearm and follows part of the twist SMPL assigns to the
    wrist joint (0.25-0.4 of it on the IMUPoser selection participants, mount_twist.py); each wrist sensor gets
    forearm @ Rx(f * twist_x(wrist joint)) with f ~ U(lo, hi) per window."""
    R = rotvec_to_mat(aa)
    G = [R[:, 0]]
    for j in range(1, 24):
        G.append(G[PAR[j]] @ R[:, j])
    out = torch.stack([G[j] for j in BONES], 1)
    if wrist_twist is not None:
        for s, jw in ((0, 20), (1, 21)):
            Rw = R[:, jw]
            th = 2.0 * torch.atan2(Rw[:, 2, 1] - Rw[:, 1, 2], 1.0 + Rw[:, 0, 0] + Rw[:, 1, 1] + Rw[:, 2, 2])
            th = th * (wrist_twist[0] + torch.rand(()) * (wrist_twist[1] - wrist_twist[0]))
            Rx = torch.zeros(th.shape[0], 3, 3, dtype=out.dtype)
            Rx[:, 0, 0] = 1.0; Rx[:, 1, 1] = torch.cos(th); Rx[:, 2, 2] = torch.cos(th); Rx[:, 1, 2] = -torch.sin(th); Rx[:, 2, 1] = torch.sin(th)
            out[:, s] = out[:, s] @ Rx
    return out


def features(acc, ori):
    """acc (..., T, S, 3) scaled world-frame acceleration, ori (..., T, S, 3, 3) -> (..., T, S*21)."""
    rel = ori[..., 1:, :, :, :] @ ori[..., :-1, :, :, :].transpose(-1, -2)
    w = torch.stack([rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0], rel[..., 1, 0] - rel[..., 0, 1]], -1) * (0.5 * FPS / GYR_SCALE)
    w = torch.cat([w, w[..., -1:, :, :]], dim=-3)                                   # world-frame angular velocity (small-angle), padded
    a_s = (ori.transpose(-1, -2) @ acc.unsqueeze(-1)).squeeze(-1)                  # acceleration in the sensor frame
    w_s = (ori.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
    f = torch.cat([acc, ori.flatten(-2), w, a_s, w_s], dim=-1)                     # (..., T, S, 21)
    return f.flatten(-2)


class MountNet(nn.Module):
    def __init__(self, d=256, heads=4, layers=4, ff=1024, dropout=0.1, S=3):
        super().__init__()
        self.S = S
        self.inp = nn.Linear(S * 21, d)
        self.pos = nn.Parameter(torch.zeros(1, W, d)); nn.init.normal_(self.pos, std=0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True), layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, S * 7))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, acc, ori):
        """acc (B,T,S,3), ori (B,T,S,3,3) -> C (B,S,3,3) with bone = raw C, log_sigma (B,S)."""
        h = self.enc(self.inp(features(acc, ori)) + self.pos[:, :acc.shape[1]])
        o = self.head(h.mean(1)).view(-1, self.S, 7)
        eye6 = torch.tensor([1., 0, 0, 0, 1, 0], device=o.device)
        return r6d_to_mat(o[..., :6] + eye6), o[..., 6].clamp(-4.5, 1.5)


class Windows(torch.utils.data.Dataset):
    """Random-offset training windows from the control shards (orientation from FK of the stored pose)."""
    def __init__(self, names, sigma, stride=62, calib=0.05, ori_noise=0.02, acc_noise=0.3, real=None, wrist_twist=None, strides=None):
        self.wrist_twist = wrist_twist
        self.stores = [ShardStore(SH / n) for n in names]
        idx = []
        for si, st in enumerate(self.stores):
            off = 0; sd = strides.get(names[si], stride) if strides else stride     # per-dataset window stride (extra data mix)
            for L in st.seq_lens:
                idx += [(si, off + s) for s in range(0, L - W + 1, sd)]
                off += L
        self.idx = np.array(idx, dtype=np.int64)
        self.sigma, self.calib, self.ori_noise, self.acc_noise, self.real = sigma, calib, ori_noise, acc_noise, real or {}
        print(f"[mountnet] {len(names)} datasets, {len(self.idx)} windows ({sum(s.n_frames for s in self.stores) / FPS / 3600:.1f} h)", flush=True)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        si, s = self.idx[i]
        st = self.stores[si]
        acc = st.read("acc", int(s), W)[:, SLOTS].clamp(-150, 150) / ACC_SCALE
        ori = bone_global(st.read("pose_aa", int(s), W), self.wrist_twist)
        return corrupt(acc, ori, self.sigma, self.calib, self.ori_noise, self.acc_noise, **self.real)


def corrupt(acc, ori, sigma, calib=0.05, ori_noise=0.02, acc_noise=0.3, gen=None, lf=0.0, acc_bias=0.0, acc_gain=0.0):
    """acc (T,S,3) scaled, ori (T,S,3,3) bone-aligned -> (acc, raw ori, C) with bone = raw C.
    lf: slow sensor-frame wobble (rad, per-axis amplitude std of two random sinusoids at 0.05-0.6 Hz), the soft-tissue /
    drift error real sensors keep after their constant offset is removed (5-8 deg on the IMUPoser and PRISM recordings);
    acc_bias (m/s^2) and acc_gain (fraction): constant accelerometer bias and scale error per sensor and window."""
    S = ori.shape[1]
    rn = lambda *shape: torch.randn(*shape, generator=gen)
    th = (torch.rand(1, generator=gen) * 2 * pymath.pi).item()                      # heading
    Y = torch.tensor([[pymath.cos(th), 0, pymath.sin(th)], [0, 1, 0], [-pymath.sin(th), 0, pymath.cos(th)]])
    acc = acc @ Y.T; ori = Y @ ori
    if calib > 0:
        ori = rotvec_to_mat(rn(S, 3) * calib).unsqueeze(0) @ ori                    # small world-side error
    if ori_noise > 0:
        ori = ori @ rotvec_to_mat(rn(ori.shape[0], S, 3) * ori_noise)               # per-frame sensor noise
    if lf > 0:
        t = torch.arange(ori.shape[0]).view(-1, 1, 1) / FPS
        w = torch.zeros(ori.shape[0], S, 3)
        for _ in range(2):
            f = 0.05 + 0.55 * torch.rand(1, S, 1, generator=gen); ph = 2 * pymath.pi * torch.rand(1, S, 3, generator=gen)
            w = w + rn(1, S, 3) * lf * torch.sin(2 * pymath.pi * f * t + ph)
        ori = ori @ rotvec_to_mat(w)
    if acc_gain > 0:
        acc = acc * (1 + rn(1, S, 3) * acc_gain)
    if acc_bias > 0:
        acc = acc + rn(1, S, 3) * (acc_bias / ACC_SCALE)
    Rm = rotvec_to_mat(rn(S, 3) * torch.as_tensor(sigma).view(-1, 1))               # mounting offset: raw = bone Rm
    raw = ori @ Rm.unsqueeze(0)
    if acc_noise > 0:
        acc = acc + rn(*acc.shape) * (acc_noise / ACC_SCALE)
    return acc.float(), raw.float(), Rm.transpose(-1, -2).float()


def load_pt(name):
    d = torch.load(DD / name, weights_only=False)
    acc = [x.view(-1, 6, 3)[:, SLOTS].float().clamp(-150, 150) / ACC_SCALE for x in d["acc"]]
    ori = [x.view(-1, 6, 3, 3)[:, SLOTS].float() for x in d["ori"]]
    return d, acc, ori


def windows_of(T, stride):
    if T <= W:
        return [0]
    s = list(range(0, T - W + 1, stride))
    return s if s[-1] == T - W else s + [T - W]


@torch.no_grad()
def estimate(model, acc, ori, dev, stride=31, bs=512):
    """Per-window (C, log_sigma) for one recording (padded by repeating the last frame when shorter than a window)."""
    T = acc.shape[0]
    if T < W:
        acc = torch.cat([acc, acc[-1:].expand(W - T, -1, -1)]); ori = torch.cat([ori, ori[-1:].expand(W - T, -1, -1, -1)])
    st = windows_of(acc.shape[0], stride)
    Cs, Ls = [], []
    for b in range(0, len(st), bs):
        a = torch.stack([acc[s:s + W] for s in st[b:b + bs]]).to(dev); o = torch.stack([ori[s:s + W] for s in st[b:b + bs]]).to(dev)
        C, ls = model(a, o); Cs.append(C.cpu()); Ls.append(ls.cpu())
    return torch.cat(Cs), torch.cat(Ls)


def combine(Cs, Ls):
    """Inverse-variance weighted rotation average over windows: (N,S,3,3), (N,S) -> (S,3,3)."""
    w = torch.exp(-2 * Ls).unsqueeze(-1).unsqueeze(-1)
    return proj_so3((w * Cs).sum(0))


@torch.no_grad()
def validate(model, dev, val_name, sigma, seed=0):
    _, acc, ori = load_pt(val_name)
    g = torch.Generator().manual_seed(seed)
    ew, es, e0, sig = [], [], [], []
    for a, o in zip(acc, ori):
        if a.shape[0] < W:
            continue
        a2, raw, C = corrupt(a, o, sigma, calib=0.0, ori_noise=0.0, acc_noise=0.0, gen=g)
        Cs, Ls = estimate(model, a2, raw, dev, stride=62)
        ew.append(angle_deg(Cs, C.unsqueeze(0))); sig.append(Ls)
        es.append(angle_deg(combine(Cs, Ls), C)); e0.append(angle_deg(torch.eye(3).expand(3, 3, 3), C))
    ew, es, e0, sig = torch.cat(ew), torch.stack(es), torch.stack(e0), torch.cat(sig)
    f = lambda x: " ".join(f"{v:.1f}" for v in x.tolist())
    return (f"val {val_name}: offset before {f(e0.mean(0))} | per-window error mean {f(ew.mean(0))} median {f(ew.median(0).values)} | "
            f"per-recording (weighted) mean {f(es.mean(0))} median {f(es.median(0).values)} | sigma deg median {f(torch.rad2deg(torch.exp(sig)).median(0).values)}"), float(es.mean())


def train(a):
    global W
    W = a.window                                                    # window length in frames (default 125 = 5 s)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    names = [n for n in CURATED if (SH / n / "meta.json").exists()] + sorted(p.name for p in SH.glob("Nymeria_*") if (p / "meta.json").exists())
    sigma = [float(x) for x in a.sigma.split(",")]
    wt = tuple(float(x) for x in a.wrist_twist.split(",")) if a.wrist_twist else None
    extra = [q.name for pat in a.extra.split(",") if pat for q in sorted(SH.glob(pat)) if (q / "meta.json").exists()]
    if extra: print(f"[mountnet] + {len(extra)} extra datasets ({a.extra}) at window stride {a.extra_stride}", flush=True)
    ds = Windows(names + extra, sigma, real=dict(lf=a.lf, acc_bias=a.acc_bias, acc_gain=a.acc_gain), wrist_twist=wt, strides={n: a.extra_stride for n in extra})
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=True)
    model = MountNet(a.d, a.heads, a.layers, a.ff).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = dict(d=a.d, heads=a.heads, layers=a.layers, ff=a.ff, sigma=sigma, lf=a.lf, acc_bias=a.acc_bias, acc_gain=a.acc_gain, wrist_twist=a.wrist_twist, W=W, extra=a.extra, extra_stride=a.extra_stride)
    step, t0, run = 0, time.time(), [0.0, 0.0, 0]
    print(f"[mountnet] {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, sigma {sigma} rad/axis, {a.steps} steps of {a.bs}", flush=True)
    while step < a.steps:
        for acc, raw, C in dl:
            acc, raw, C = acc.to(dev), raw.to(dev), C.to(dev)
            Cp, ls = model(acc, raw)
            d2 = ((Cp - C) ** 2).sum(dim=(-1, -2)) / 2                                # ~ squared rotation angle (rad^2)
            loss = (d2 / (2 * torch.exp(2 * ls)) + 3 * ls).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            step += 1; run[0] += loss.item(); run[1] += torch.rad2deg(d2.detach().sqrt()).mean().item(); run[2] += 1
            if step % a.log_every == 0 or step == a.steps:
                msg = f"step {step}/{a.steps}  nll {run[0] / run[2]:.3f}  train err {run[1] / run[2]:.1f} deg  ({time.time() - t0:.0f}s)"
                run = [0.0, 0.0, 0]
                if a.val and (step % a.val_every == 0 or step == a.steps):
                    model.eval(); v, _ = validate(model, dev, a.val, sigma); model.train(); msg += "\n   " + v
                    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "step": step}, out / "mountnet.pt")
                print(msg, flush=True)
            if step >= a.steps:
                break
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "step": step}, out / "mountnet.pt")
    print(f"MOUNTNET TRAIN DONE {out / 'mountnet.pt'}", flush=True)


@torch.no_grad()
def apply(a):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    global W
    models = []                                                    # --ckpt a,b,c pools the window estimates of several estimators
    for cp in a.ckpt.split(","):
        ck = torch.load(cp, map_location="cpu"); c = ck["cfg"]; W = c.get("W", 125)      # (pooled estimators must share a window length)
        m = MountNet(c["d"], c["heads"], c["layers"], c["ff"]).to(dev); m.load_state_dict(ck["state_dict"]); m.eval(); models.append(m)
    def estimate_all(ac, orr):
        es = [estimate(m, ac, orr, dev) for m in models]
        return torch.cat([e[0] for e in es]), a.w_pow * torch.cat([e[1] for e in es])       # w_pow < 1 flattens the 1 / sigma^2 weights
    d, acc, ori = load_pt(a.data)
    N = len(acc)
    parts = [n.split("/")[0] for n in d["names"]] if (a.pool == "part" and "names" in d) else [str(i) for i in range(N)]
    gt = None
    if a.mount_json:
        from scipy.spatial.transform import Rotation as sRot
        gt = [torch.from_numpy(sRot.from_rotvec(np.array(r["rm"])[SLOTS]).as_matrix()).float() for r in json.load(open(a.mount_json))]
    D = [torch.eye(3).expand(3, 3, 3).clone() for _ in range(N)]
    used_for_calib = set()
    f = lambda x: " ".join(f"{v:.1f}" for v in x.tolist())
    for rnd in range(a.rounds + 1):
        if gt is not None:
            e = torch.stack([angle_deg(D[i], gt[i]) for i in range(N)]); m = torch.stack([angle_deg(D[i], torch.eye(3).expand(3, 3, 3)) for i in range(N)])
            print(f"round {rnd}: estimate vs ground-truth fit (deg, lw rw rp) mean {f(e.mean(0))} median {f(e.median(0).values)} | size of the estimate {f(m.mean(0))}", flush=True)
        if rnd == a.rounds:
            break
        est = [estimate_all(acc[i], ori[i] @ D[i].unsqueeze(0)) for i in range(N)]
        if a.kappa:
            # hierarchical pooling: each recording's own weighted sum A_i plus kappa_s x (median recording weight) x the
            # participant's weighted mean.  kappa = 0 is per recording, a large kappa is per participant.  A grid
            # ("0,0.3,1;..." = several settings separated by ';', each 1 or 3 values for lw,rw,rp) prints the error against
            # the ground-truth fit for every setting; the LAST setting is the one applied.
            pp = [n.split("/")[0] for n in d["names"]]
            A = torch.stack([(torch.exp(-2 * est[i][1]).unsqueeze(-1).unsqueeze(-1) * est[i][0]).sum(0) for i in range(N)])      # (N,S,3,3)
            Wt = torch.stack([torch.exp(-2 * est[i][1]).sum(0) for i in range(N)])                                               # (N,S)
            Wmed = Wt.median(0).values
            for setting in a.kappa.split(";"):
                k = torch.tensor([float(x) for x in setting.split(",")]); k = k.expand(3) if k.numel() == 1 else k
                Dn = []
                for i in range(N):
                    ii = [j for j in range(N) if pp[j] == pp[i]]
                    Ap = A[ii].sum(0) / Wt[ii].sum(0).view(-1, 1, 1)
                    Dn.append(D[i] @ proj_so3(A[i] + (k * Wmed).view(-1, 1, 1) * Ap))
                if gt is not None:
                    e = torch.stack([angle_deg(Dn[i], gt[i]) for i in range(N)])
                    print(f"  kappa {setting}: estimate vs ground-truth fit mean {f(e.mean(0))} median {f(e.median(0).values)}", flush=True)
            D = Dn
            continue
        for p in sorted(set(parts)):
            ii = [i for i in range(N) if parts[i] == p]
            src = ii
            if a.calib_first and a.pool == "part":                 # calibrate once, then use: only the participant's first K recordings
                import re
                key = lambda i: int(re.match(r"\s*(\d+)", d["names"][i].split("/", 1)[1]).group(1))
                src = sorted(ii, key=key)[:a.calib_first]
                used_for_calib.update(src)
            Cg = combine(torch.cat([est[i][0] for i in src]), torch.cat([est[i][1] for i in src]))
            if a.gain != 1.0:
                from scipy.spatial.transform import Rotation as sRot
                Cg = torch.from_numpy(sRot.from_rotvec(a.gain * sRot.from_matrix(Cg.numpy()).as_rotvec()).as_matrix()).float()
            for i in ii:
                D[i] = D[i] @ Cg
    if a.out_name:
        new = dict(d); new["ori"] = []
        for i, o in enumerate(d["ori"]):
            o = o.clone().view(-1, 6, 3, 3)
            for k, s in enumerate(SLOTS):
                o[:, s] = o[:, s] @ D[i][k].to(o.dtype)
            new["ori"].append(o)
        torch.save(new, DD / f"{a.out_name}.pt"); print("wrote", DD / f"{a.out_name}.pt")
        if a.calib_first:                                          # the recordings NOT used for calibration, as their own file
            keep = [i for i in range(N) if i not in used_for_calib]
            held = {k: ([v[i] for i in keep] if isinstance(v, list) and len(v) == N else v) for k, v in new.items()}
            raw_held = {k: ([v[i] for i in keep] if isinstance(v, list) and len(v) == N else v) for k, v in d.items()}
            torch.save(held, DD / f"{a.out_name}_held.pt"); torch.save(raw_held, DD / f"{a.out_name}_heldraw.pt")
            print("wrote", f"{a.out_name}_held.pt", f"{a.out_name}_heldraw.pt", f"({len(keep)} of {N} recordings)")
    print("MOUNTNET APPLY DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True); t.add_argument("--steps", type=int, default=30000); t.add_argument("--bs", type=int, default=256)
    t.add_argument("--lr", type=float, default=3e-4); t.add_argument("--sigma", default="0.30,0.30,0.30", help="per-axis std (rad) of the offset for lw,rw,rp")
    t.add_argument("--d", type=int, default=256); t.add_argument("--heads", type=int, default=4); t.add_argument("--layers", type=int, default=4); t.add_argument("--ff", type=int, default=1024)
    t.add_argument("--lf", type=float, default=0.0); t.add_argument("--acc_bias", type=float, default=0.0); t.add_argument("--acc_gain", type=float, default=0.0)
    t.add_argument("--workers", type=int, default=12); t.add_argument("--seed", type=int, default=1)
    t.add_argument("--window", type=int, default=125, help="window length in frames")
    t.add_argument("--wrist_twist", default="", help="lo,hi: wrist sensors follow a random fraction of the wrist joint's twist")
    t.add_argument("--extra", default="", help="comma-separated shard-name globs added to the control data (e.g. 'ROMO_train_*')"); t.add_argument("--extra_stride", type=int, default=62, help="window stride for the extra data (sets its share of the mix)")
    t.add_argument("--val", default="prism_virtual.pt"); t.add_argument("--val_every", type=int, default=2000); t.add_argument("--log_every", type=int, default=500)
    p = sub.add_parser("apply")
    p.add_argument("--ckpt", required=True); p.add_argument("--data", required=True); p.add_argument("--pool", default="part", choices=["rec", "part"])
    p.add_argument("--w_pow", type=float, default=1.0, help="exponent on the inverse-variance window weights when pooling (1 = as trained, 0 = unweighted); an over-confident estimator pools better per recording with a value below 1")
    p.add_argument("--calib_first", type=int, default=0, help="per participant: estimate from the first K recordings (session order) only"); p.add_argument("--kappa", default="", help="hierarchical pooling weight(s), see apply()"); p.add_argument("--rounds", type=int, default=3); p.add_argument("--gain", type=float, default=1.0); p.add_argument("--out_name", default=""); p.add_argument("--mount_json", default="")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else apply(a)
