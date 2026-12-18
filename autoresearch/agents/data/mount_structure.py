"""Team DATA, analysis 3: the structure of the disagreement between real sensor orientations and label bones (TotalCapture, DIP-IMU).

Per take and sensor, global sensor orientation Rs(t) against global label-bone orientation Rb(t):
  none        angle(Rs, Rb), median over frames
  right       after the best constant on the bone side      Rs ~ Rb D        (mounting)
  left        after the best constant on the world side     Rs ~ G Rb        (reference-frame / heading calibration)
  both        after both                                    Rs ~ G Rb D
then, for what is left after `both` (E(t) = Rs (G Rb D)^T, a rotation in the world frame; rotation vector e(t)):
  vertical    share of its power that is rotation about the vertical axis (heading error of the IMU)
  slow        share of its power below ~0.1 Hz (moving average over 10 s): drift rather than soft tissue / noise
  rms         its rms angle (deg)
and the same for the quantity the model actually sees for the five leaf sensors: the sensor relative to the pelvis sensor against
the bone relative to the label root (`rel`), after a constant on each side.
Finally a leave-one-subject-out linear regression of the bone-side residual on the neighbouring joints' label rotations says
how much of it is a systematic function of the pose (which a sensor model could learn) rather than noise.

  python mount_structure.py
"""
import json
import numpy as np
import torch
from common import *                                             # noqa: F401,F403
from imuposer import math as M

NB = {0: [18, 16, 20], 1: [19, 17, 21], 2: [4, 1, 7], 3: [5, 2, 8], 4: [15, 12, 9], 5: [3, 1, 2]}     # joints whose local label rotation may explain a sensor's residual


def fit_both(Rb, Rs, iters=30, lag=30):
    """Rs ~ G Rb D per sensor: (T,S,3,3) x2 -> G, D (S,3,3).  Start from the relative-rotation solution (never from identity)."""
    vb = rotvec(Rb[lag:] @ Rb[:-lag].transpose(-1, -2)); vs = rotvec(Rs[lag:] @ Rs[:-lag].transpose(-1, -2))
    G = proj((vs.unsqueeze(-1) @ vb.unsqueeze(-2)).sum(0))                          # per sensor: vs = G vb
    for _ in range(iters):
        Dm = proj(((G.unsqueeze(0) @ Rb).transpose(-1, -2) @ Rs).sum(0))
        G = proj((Rs @ (Rb @ Dm.unsqueeze(0)).transpose(-1, -2)).sum(0))
    Dm = proj(((G.unsqueeze(0) @ Rb).transpose(-1, -2) @ Rs).sum(0))
    return G, Dm


def slow_part(e, win=600):
    """Moving average of (T,...) over `win` frames (10 s at 60 fps), same length."""
    T = len(e); c = torch.cat([torch.zeros_like(e[:1]), e.cumsum(0)]); h = win // 2; i = torch.arange(T)
    lo = (i - h).clamp(min=0); hi = (i + h + 1).clamp(max=T)
    return (c[hi] - c[lo]) / (hi - lo).view(-1, *([1] * (e.dim() - 1)))


LAGS = list(range(-8, 9))


def tri_smooth(a, n=4):
    k = torch.tensor([n - abs(i) for i in range(-n + 1, n)], dtype=torch.float32); k = k / k.sum(); S_ = a.shape[1]
    x = a.permute(1, 2, 0).reshape(-1, 1, len(a)); x = torch.nn.functional.pad(x, (n - 1, n - 1), mode="replicate")
    return torch.nn.functional.conv1d(x, k.view(1, 1, -1)).reshape(S_, 3, len(a)).permute(2, 0, 1)


def shifted(a, b, L):
    """Pairs a[t], b[t+L]."""
    return (a[:len(a) - L], b[L:]) if L >= 0 else (a[-L:], b[:L])


def refine(v):
    """Sub-frame position of the minimum of a curve sampled at LAGS."""
    i = int(v.argmin())
    if 0 < i < len(v) - 1:
        a_, b_, c_ = float(v[i - 1]), float(v[i]), float(v[i + 1]); den = a_ - 2 * b_ + c_
        return LAGS[i] + (0.5 * (a_ - c_) / den if abs(den) > 1e-9 else 0.0)
    return float(LAGS[i])


def main():
    from imuposer.smpl.parametricModel import ParametricModel
    body = ParametricModel(str(S.SMPL)); res = {}
    import sys, glob as _g
    todo = {k: SETS[k] for k in ("totalcapture", "dip_test", "dip_train")}
    for arg in sys.argv[1:]:                                      # extra sets: name=glob
        todo = {} if arg == "--only" else todo
        if "=" in arg:
            todo[arg.split("=", 1)[0]] = sorted(_g.glob(arg.split("=", 1)[1]))
    for key, flist in todo.items():
        d = load_many(flist); rows = []; reg = {s: [] for s in range(6)}
        for i in range(len(d["pose"])):
            pose = d["pose"][i].float(); Rl = M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(-1, 24, 3, 3); G0 = S.global_rot(Rl)
            Rb = G0[:, SENS_J]; Rs = d["ori"][i].float(); T = len(Rs)
            if T < 600:
                continue
            r = {"name": str(d["names"][i]), "subj": subject_of(d["names"][i]), "T": T}
            r["none"] = ang(Rb.transpose(-1, -2) @ Rs).median(0).values.tolist()
            Dr = proj((Rb.transpose(-1, -2) @ Rs).sum(0)); r["right"] = ang((Rb @ Dr).transpose(-1, -2) @ Rs).median(0).values.tolist(); r["right_const"] = rotvec(Dr).tolist()
            Gl = proj((Rs @ Rb.transpose(-1, -2)).sum(0)); r["left"] = ang((Gl @ Rb).transpose(-1, -2) @ Rs).median(0).values.tolist(); r["left_const"] = rotvec(Gl).tolist()
            G, Dm = fit_both(Rb, Rs); fitd = G.unsqueeze(0) @ Rb @ Dm.unsqueeze(0); E = Rs @ fitd.transpose(-1, -2); e = rotvec(E)          # (T,6,3) deg, world frame
            r["both"] = ang(E).median(0).values.tolist(); r["both_G"] = rotvec(G).tolist(); r["both_D"] = rotvec(Dm).tolist()
            p = e.pow(2).mean(0); r["rms"] = p.sum(-1).sqrt().tolist(); r["vertical"] = (p[:, 1] / p.sum(-1).clamp_min(1e-9)).tolist()
            sl = slow_part(e); r["slow"] = (sl.pow(2).mean(0).sum(-1) / p.sum(-1).clamp_min(1e-9)).tolist()
            # what the model sees: leaves relative to the pelvis sensor against bones relative to the label root
            Rsr = Rs[:, 5:].transpose(-1, -2) @ Rs[:, :5]; Rbr = Rb[:, 5:].transpose(-1, -2) @ Rb[:, :5]
            r["rel_none"] = ang(Rbr.transpose(-1, -2) @ Rsr).median(0).values.tolist()
            Dr2 = proj((Rbr.transpose(-1, -2) @ Rsr).sum(0)); r["rel_right"] = ang((Rbr @ Dr2).transpose(-1, -2) @ Rsr).median(0).values.tolist()
            G2, D2 = fit_both(Rbr, Rsr); E2 = Rsr @ (G2.unsqueeze(0) @ Rbr @ D2.unsqueeze(0)).transpose(-1, -2); r["rel_both"] = ang(E2).median(0).values.tolist()
            r["rel_both_rms"] = rotvec(E2).pow(2).mean(0).sum(-1).sqrt().tolist()
            # timing: at which shift of the labels do the sensors agree best?  (L > 0: the label stream is late by L frames)
            cur = []
            for L in LAGS:
                s_, b_ = shifted(Rs, Rb, L); Dc = proj((b_.transpose(-1, -2) @ s_).sum(0)); cur.append(ang((b_ @ Dc).transpose(-1, -2) @ s_).mean(0))
            cur = torch.stack(cur); r["ori_lag"] = [refine(cur[:, s]) for s in range(6)]; r["ori_lag_gain"] = (cur[LAGS.index(0)] - cur.min(0).values).tolist()
            _, vert = P.fk_sensors(body, pose, None, None, torch.device("cpu")); syn = P.syn_acc(vert); ms = tri_smooth(d["acc"][i].float())
            am = ms[:, :5] - ms[:, 5:]; asy = syn[:, :5] - syn[:, 5:]; cc = []
            for L in LAGS:
                x_, y_ = shifted(am[8:-8], asy[8:-8], L); cc.append(torch.stack([torch.corrcoef(torch.stack([x_[:, s].flatten(), y_[:, s].flatten()]))[0, 1] for s in range(5)]))
            cc = torch.stack(cc); r["acc_corr0"] = cc[LAGS.index(0)].tolist(); r["acc_corr_best"] = cc.max(0).values.tolist(); r["acc_lag"] = [refine(-cc[:, s]) for s in range(5)]
            r["acc_rms_meas"] = am[8:-8].pow(2).sum(-1).mean(0).sqrt().tolist(); r["acc_rms_syn"] = asy[8:-8].pow(2).sum(-1).mean(0).sqrt().tolist()
            raw = d["acc"][i].float(); rr_ = raw[:, :5] - raw[:, 5:]; r["acc_rms_raw"] = rr_.pow(2).sum(-1).mean(0).sqrt().tolist()
            r["acc_err_rms"] = (am[8:-8] - asy[8:-8]).pow(2).sum(-1).mean(0).sqrt().tolist()
            rows.append(r)
            # regression data: bone-side residual after the take's right constant, against neighbouring joints' local rotations
            mres = rotvec((Rb @ Dr).transpose(-1, -2) @ Rs)       # (T,6,3) in the sensor frame
            for s in range(6):
                f = rotvec(Rl[:, NB[s]]).flatten(1) / 57.3; f = torch.cat([f, f.pow(2), torch.ones(T, 1)], 1)
                reg[s].append((r["subj"], f[::6], mres[::6, s]))
        agg = {}
        for k in ("none", "right", "left", "both", "rms", "vertical", "slow"):
            w = torch.tensor([r["T"] for r in rows], dtype=torch.float32); v = torch.tensor([r[k] for r in rows]); agg[k] = ((v * w[:, None]).sum(0) / w.sum()).tolist()
        for k in ("ori_lag", "ori_lag_gain", "acc_corr0", "acc_corr_best", "acc_lag", "acc_rms_meas", "acc_rms_syn", "acc_rms_raw", "acc_err_rms"):
            w = torch.tensor([r["T"] for r in rows], dtype=torch.float32); v = torch.tensor([r[k] for r in rows]); agg[k] = ((v * w[:, None]).sum(0) / w.sum()).tolist()
            agg[k + "_sd"] = v.std(0).tolist()
        for k in ("rel_none", "rel_right", "rel_both", "rel_both_rms"):
            w = torch.tensor([r["T"] for r in rows], dtype=torch.float32); v = torch.tensor([r[k] for r in rows]); agg[k] = ((v * w[:, None]).sum(0) / w.sum()).tolist()
        # leave-one-subject-out linear regression of the residual on the pose
        subs = sorted({r["subj"] for r in rows}); r2 = []
        for s in range(6):
            num = den = 0.0
            for held in subs:
                tr = [(f, y) for sj, f, y in reg[s] if sj != held]; te = [(f, y) for sj, f, y in reg[s] if sj == held]
                if not tr or not te:
                    continue
                F = torch.cat([f for f, _ in tr]); Y = torch.cat([y for _, y in tr]); W = torch.linalg.lstsq(F.T @ F + 1e-3 * torch.eye(F.shape[1]), F.T @ Y).solution
                Ft = torch.cat([f for f, _ in te]); Yt = torch.cat([y for _, y in te]); num += float((Yt - Ft @ W).pow(2).sum()); den += float(Yt.pow(2).sum())
            r2.append(1 - num / max(den, 1e-9))
        agg["pose_r2_loso"] = r2
        res[key] = {"takes": rows, "agg": agg}
        print(f"\n{key} ({len(rows)} takes; sensors: " + ", ".join(SENS) + ")")
        for k, lab in (("none", "sensor vs bone, as recorded (median deg)"), ("right", "after a bone-side constant per take"), ("left", "after a world-side constant per take"),
                       ("both", "after both constants per take"), ("rms", "rms of what is left (deg)"), ("vertical", "share about the vertical axis"), ("slow", "share slower than 10 s"),
                       ("pose_r2_loso", "share explained by pose (other subjects' fit)")):
            print(f"  {lab:46s} " + " ".join(f"{v:6.2f}" for v in agg[k]))
        for k, lab in (("rel_none", "RELATIVE to pelvis: as recorded"), ("rel_right", "RELATIVE: after a bone-side constant"), ("rel_both", "RELATIVE: after both constants"), ("rel_both_rms", "RELATIVE: rms left")):
            print(f"  {lab:46s} " + " ".join(f"{v:6.2f}" for v in agg[k]))
        for k, lab in (("ori_lag", "label lateness, frames (orientation)"), ("ori_lag_sd", "  its spread over takes"), ("ori_lag_gain", "  deg gained by shifting"),
                       ("acc_lag", "label lateness, frames (acceleration)"), ("acc_lag_sd", "  its spread over takes"), ("acc_corr0", "measured vs label-synthesised acc: correlation"),
                       ("acc_corr_best", "  at the best shift"), ("acc_rms_raw", "measured acc rms, unsmoothed (m/s2)"), ("acc_rms_meas", "measured acc rms, smoothed as synthetic"),
                       ("acc_rms_syn", "label-synthesised acc rms"), ("acc_err_rms", "rms of their difference")):
            print(f"  {lab:46s} " + " ".join(f"{v:6.2f}" for v in agg[k]))
        for sj in subs:
            rr = [r for r in rows if r["subj"] == sj]; w = torch.tensor([r["T"] for r in rr], dtype=torch.float32)
            f = lambda k: " ".join(f"{x:5.1f}" for x in ((torch.tensor([r[k] for r in rr]) * w[:, None]).sum(0) / w.sum()).tolist())
            print(f"    {sj}: none {f('none')} | right {f('right')} | both {f('both')}")
    json.dump(res, open(f"{OUT}/mount_structure{'_' + '_'.join(todo) if len(sys.argv) > 1 else ''}.json", "w"))
    print("MOUNT STRUCTURE DONE", flush=True)


if __name__ == "__main__":
    main()
