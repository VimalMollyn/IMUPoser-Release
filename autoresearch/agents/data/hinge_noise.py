"""Team DATA, analysis 7: how consistent each data set's LABELS are with a hinge at the knee and a two-axis joint at the elbow.

In DIP-IMU every bone's label is that bone's own IMU (dip17.py), so the thigh label and the shank label come from two independent
sensors.  Whatever those two sensors disagree about (heading drift, soft tissue, per-take calibration) appears in the labels as knee
motion that is not flexion.  A six-sensor model sees the shank and has to predict the thigh: the non-hinge part of the label knee
rotation is noise to it, and SIP counts it in full.  Optical labels (AMASS, TotalCapture) come from one whole-body fit.

Per take (or 60 s chunk), per knee:   R_knee(t) ~ A Rot_x(theta_t) B      A, B constant, theta_t free
               per elbow:  R_elbow(t) ~ A Rot_y(theta_t) Rot_x(psi_t) B   (flexion, then forearm twist)
fitted by alternating Procrustes steps from the identity.  Reported: rms of what the fit leaves (deg) = label motion that is
neither hinge motion nor a constant, and the size of the constants A, B.

  python hinge_noise.py
"""
import json
import numpy as np
import torch
from common import *                                             # noqa: F401,F403

RIDX = {j: RED.index(j) for j in RED}


def rx(t):
    c, s_ = t.cos(), t.sin(); o, z = torch.ones_like(t), torch.zeros_like(t)
    return torch.stack([o, z, z, z, c, -s_, z, s_, c], -1).view(*t.shape, 3, 3)


def ry(t):
    c, s_ = t.cos(), t.sin(); o, z = torch.ones_like(t), torch.zeros_like(t)
    return torch.stack([c, z, s_, z, o, z, -s_, z, c], -1).view(*t.shape, 3, 3)


def fit_knee(R, iters=25):
    A = torch.eye(3); Bc = torch.eye(3)
    for _ in range(iters):
        Mm = A.T @ R @ Bc.T; th = torch.atan2(Mm[:, 2, 1] - Mm[:, 1, 2], Mm[:, 1, 1] + Mm[:, 2, 2]); H = rx(th)
        A = proj((R @ (H @ Bc).transpose(-1, -2)).sum(0)); Bc = proj(((A @ H).transpose(-1, -2) @ R).sum(0))
    Mm = A.T @ R @ Bc.T; th = torch.atan2(Mm[:, 2, 1] - Mm[:, 1, 2], Mm[:, 1, 1] + Mm[:, 2, 2])
    return ang((A @ rx(th) @ Bc).transpose(-1, -2) @ R), A, Bc, th


def fit_elbow(R, iters=25):
    A = torch.eye(3); Bc = torch.eye(3)
    def angles(Mm):                                               # M ~ Ry(th) Rx(ps): least-squares angles
        th = torch.atan2(-Mm[:, 2, 0], Mm[:, 0, 0]); Q = ry(th).transpose(-1, -2) @ Mm; ps = torch.atan2(Q[:, 2, 1] - Q[:, 1, 2], Q[:, 1, 1] + Q[:, 2, 2]); return th, ps
    for _ in range(iters):
        th, ps = angles(A.T @ R @ Bc.T); H = ry(th) @ rx(ps)
        A = proj((R @ (H @ Bc).transpose(-1, -2)).sum(0)); Bc = proj(((A @ H).transpose(-1, -2) @ R).sum(0))
    th, ps = angles(A.T @ R @ Bc.T)
    return ang((A @ ry(th) @ rx(ps) @ Bc).transpose(-1, -2) @ R), A, Bc, th


def main():
    rng = np.random.default_rng(0); res = {}; CH = 1800
    plan = {"dip_train": None, "dip_test": None, "totalcapture": None, "amass_TC": None, "amass": 300, "nymeria_xdir": 300, "nymeria_xsens": 300, "xsens_andy": 200, "xsens_virginia": 200, "embody": 200, "bones": 0, "romo": 0}
    SETS["nymeria_xsens"] = sorted(glob.glob(D + "/nymeria_xsens/*.pt"))
    for setname, nchunks in plan.items():
        if nchunks == 0:
            continue
        files = SETS[setname]; chunks = []
        if nchunks is None:
            x, y, names, lens = get(files[0]); off = np.concatenate([[0], np.cumsum(lens)])
            chunks = [(subject_of(names[i]), np.asarray(y[off[i] + s0:off[i] + s0 + CH], np.float32)) for i in range(len(lens)) for s0 in range(0, lens[i] - CH + 1, CH)]
            whole = [(subject_of(names[i]), np.asarray(y[off[i]:off[i + 1]], np.float32)) for i in range(len(lens)) if lens[i] >= CH]
        else:
            _, ys, tags = sample_chunks(files, nchunks * CH, CH, rng); chunks = [(t, ys[i]) for i, t in enumerate(tags)]
        rows = []
        for tag, y in chunks:
            G = y_rot(y); r = {"tag": tag}
            for nm, jp, jd, f in (("L knee", 1, 4, fit_knee), ("R knee", 2, 5, fit_knee), ("L elbow", 16, 18, fit_elbow), ("R elbow", 17, 19, fit_elbow)):
                R = G[:, RIDX[jp]].transpose(-1, -2) @ G[:, RIDX[jd]]; e, A, Bc, th = f(R)
                r[nm] = {"rms": float(e.pow(2).mean().sqrt()), "med": float(e.median()), "A": float(ang(A)), "B": float(ang(Bc)), "range": float(torch.rad2deg(torch.quantile(th[::3], 0.95) - torch.quantile(th[::3], 0.05)))}
            rows.append(r)
        res[setname] = rows
        if nchunks is None:                                       # whole takes too: slow drift between the two sensors shows as a larger remainder
            wr = []
            for tag, y in whole:
                G = y_rot(y); r = {"tag": tag}
                for nm, jp, jd, f in (("L knee", 1, 4, fit_knee), ("R knee", 2, 5, fit_knee), ("L elbow", 16, 18, fit_elbow), ("R elbow", 17, 19, fit_elbow)):
                    e = f(G[:, RIDX[jp]].transpose(-1, -2) @ G[:, RIDX[jd]])[0]; r[nm] = float(e.pow(2).mean().sqrt())
                wr.append(r)
            res[setname + "_whole"] = wr
            print(f"{setname:15s} whole takes {len(wr)}: " + " | ".join(f"{nm} rms {np.median([r[nm] for r in wr]):4.1f}" for nm in ("L knee", "R knee", "L elbow", "R elbow")), flush=True)
        mv = lambda nm, k, rg=20: [r[nm][k] for r in rows if r[nm]["range"] > rg]
        print(f"{setname:15s} chunks {len(rows):4d} | " + " | ".join(f"{nm}: rms {np.median(mv(nm, 'rms')) if mv(nm, 'rms') else float('nan'):4.1f} (p90 {np.quantile(mv(nm, 'rms'), 0.9) if mv(nm, 'rms') else float('nan'):4.1f}) const {np.median(mv(nm, 'A')) if mv(nm, 'A') else float('nan'):4.1f}/{np.median(mv(nm, 'B')) if mv(nm, 'B') else float('nan'):4.1f} n {len(mv(nm, 'rms'))}"
                                                                      for nm in ("L knee", "R knee", "L elbow", "R elbow")), flush=True)
        if nchunks is None:
            for sj in sorted({r["tag"] for r in rows}):
                rr = [r for r in rows if r["tag"] == sj]
                print(f"    {sj}: " + " | ".join(f"{nm} rms {np.median([r[nm]['rms'] for r in rr]):4.1f} const {np.median([r[nm]['A'] for r in rr]):4.1f}/{np.median([r[nm]['B'] for r in rr]):4.1f}" for nm in ("L knee", "R knee", "L elbow", "R elbow")))
    json.dump(res, open(f"{OUT}/hinge_noise.json", "w"))
    for tag in ("dip_jt", "dip_ft", "tc_pre"):                    # per-joint error of the baseline, for scale
        try:
            z = np.load(f"{OUT}/pred_{tag}.npz", allow_pickle=True); e = z["err"].astype(np.float32).mean(0)
            print(f"{tag}: mean error per joint (deg): L hip {e[1]:.2f} R hip {e[2]:.2f} L shoulder {e[16]:.2f} R shoulder {e[17]:.2f} | L collar {e[13]:.2f} R collar {e[14]:.2f} spine3 {e[9]:.2f} L knee {e[4]:.2f} R knee {e[5]:.2f} L elbow {e[18]:.2f} R elbow {e[19]:.2f} head {e[15]:.2f}")
        except Exception as ex:
            print(tag, "no predictions", ex)
    print("HINGE NOISE DONE", flush=True)


if __name__ == "__main__":
    main()
