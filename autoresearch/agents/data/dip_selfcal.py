"""Team DATA, analysis 10: can a take's label twist on the upper arms / thighs be found WITHOUT its labels?

In DIP-IMU every take is calibrated on its own, so the label frame of an upper arm (thigh) is turned about the bone's long axis by a
take-specific amount relative to the elbow (knee) hinge (dip_take.py).  The forearm (shank) is a sensed bone: where the hinge sits in
ITS frame can be read from the model's own output (predicted upper-arm direction + the sensor), without labels.  If a take's
calibration turns the whole limb, the two offsets go together, and the relation can be learned on DIP-IMU TRAIN labels.

Steps: (1) on DIP-IMU train labels, per take and limb: offset of the proximal label frame d_p and of the distal (sensed) frame d_d,
both relative to their train means; regression d_p ~ beta d_d.  (2) on DIP-IMU test, from the saved PREDICTIONS only: d_d of each
take; the predicted upper arm / thigh is turned about its long axis so that its hinge sits at  train mean + beta d_d.
Scored against the unchanged test labels:
   as is | hinge at the train mean for every take (beta = 0) | label-free (beta from train) | oracle twist (the take's own label hinge; uses test labels)

  python dip_selfcal.py [dip_jt]
"""
import sys
import numpy as np
import torch
from common import *                                             # noqa: F401,F403
from imuposer import math as M

LIMBS = {"L thigh": (0, 6, "leg", 1, 4), "R thigh": (1, 7, "leg", 2, 5), "L upper arm": (2, 8, "arm", 16, 18), "R upper arm": (3, 9, "arm", 17, 19)}      # positions in the saved arrays, SMPL joints


def hinge(Gp_, Gd_, kind, min_bend=25):
    """Proximal and distal global rotations (T,3,3) -> circular means (deg) of the hinge direction in the proximal and in the distal frame."""
    R = Gp_.transpose(-1, -2) @ Gd_; ax = 1 if kind == "leg" else 0; e = torch.zeros(3); e[ax] = 1; v = R[:, :, ax]; k = torch.rad2deg(torch.acos(v[:, ax].clamp(-1, 1))) > min_bend
    if int(k.sum()) < 60:
        return None
    n_p = torch.cross(e.expand_as(v), v, dim=-1)[k]; u = R.transpose(-1, -2)[:, :, ax]; n_d = torch.cross(u, e.expand_as(u), dim=-1)[k]; o = [0, 2] if kind == "leg" else [1, 2]
    cm = lambda n: float(torch.rad2deg(torch.atan2(torch.atan2(n[:, o[1]], n[:, o[0]]).sin().mean(), torch.atan2(n[:, o[1]], n[:, o[0]]).cos().mean())))
    return cm(n_p), cm(n_d)


def wrap(a):
    return (np.asarray(a, dtype=np.float64) + 180) % 360 - 180


def cmean(v):
    r = np.deg2rad(np.asarray(v)); return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))


def rot_long(deg, kind):
    t = torch.deg2rad(torch.tensor(float(deg))); c, s_ = t.cos(), t.sin()
    return torch.tensor([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]) if kind == "leg" else torch.tensor([[1, 0, 0], [0, c, -s_], [0, s_, c]])


def turn_to(Gp_, Gd_, kind, target):
    """Turn the proximal frame about its long axis until its hinge direction is `target` (deg).  Returns the turned frames."""
    h = hinge(Gp_, Gd_, kind)
    if h is None:
        return Gp_
    d = float(wrap(h[0] - target)); best = None
    for sg in (1.0, -1.0):
        G2 = Gp_ @ rot_long(sg * d, kind); h2 = hinge(G2, Gd_, kind); c = abs(float(wrap(h2[0] - target)))
        if best is None or c < best[0]:
            best = (c, G2)
    return best[1]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "dip_jt"; tr = torch.load(SETS["dip_train"][0]); stat = {}
    for nm, (_, _, kind, jp, jd) in LIMBS.items():                # (1) DIP-IMU train labels
        hp, hd, sj = [], [], []
        for i in range(len(tr["pose"])):
            G = S.global_rot(M.axis_angle_to_rotation_matrix(tr["pose"][i].float().reshape(-1, 3)).view(-1, 24, 3, 3)); h = hinge(G[:, jp], G[:, jd], kind)
            if h:
                hp.append(h[0]); hd.append(h[1]); sj.append(subject_of(tr["names"][i]))
        cp, cd = cmean(hp), cmean(hd); dp, dd = wrap(np.array(hp) - cp), wrap(np.array(hd) - cd); beta = float((dp * dd).sum() / (dd * dd).sum())
        # leave-one-subject-out: how much of the proximal offset does beta * distal offset explain on subjects it was not fitted on?
        num = den = 0.0
        for s_ in sorted(set(sj)):
            k = np.array([x == s_ for x in sj]); b = float((dp[~k] * dd[~k]).sum() / (dd[~k] * dd[~k]).sum()); num += float(((dp[k] - b * dd[k]) ** 2).sum()); den += float((dp[k] ** 2).sum())
        stat[nm] = dict(cp=cp, cd=cd, beta=beta); print(f"train labels, {nm:12s}: {len(hp)} takes; label-frame offset sd {dp.std():5.1f} deg, sensed-bone offset sd {dd.std():5.1f} deg, correlation {np.corrcoef(dp, dd)[0, 1]:+.2f}, beta {beta:+.2f}, "
                                                             f"explained on left-out subjects {1 - num / max(den, 1e-9):+.2f}")
    z = np.load(f"{OUT}/pred_{tag}.npz", allow_pickle=True); Gp = torch.tensor(z["Gp"].astype(np.float32)); Gt = torch.tensor(z["Gt"].astype(np.float32)); lens = z["lens"]; off = np.concatenate([[0], np.cumsum(lens)])
    keys = ["as is", "hinge at the train mean (beta = 0)", "label-free (beta from train)", "label-free, first 30 s of the take only", "oracle twist (uses the take's labels)"]; tot = {k: [0.0, 0] for k in keys}; per = {nm: {k: [0.0, 0] for k in keys} for nm in LIMBS}
    for i in range(len(lens)):
        gp, gt = Gp[off[i]:off[i + 1]], Gt[off[i]:off[i + 1]]; out = {k: gp[:, :4].clone() for k in keys}
        for nm, (pp, pd, kind, _, _) in LIMBS.items():
            st = stat[nm]; hpred = hinge(gp[:, pp], gp[:, pd], kind); hlab = hinge(gt[:, pp], gt[:, pd], kind)
            if hpred is None:
                continue
            dd = float(wrap(hpred[1] - st["cd"])); out[keys[1]][:, pp] = turn_to(gp[:, pp], gp[:, pd], kind, st["cp"]); out[keys[2]][:, pp] = turn_to(gp[:, pp], gp[:, pd], kind, st["cp"] + st["beta"] * dd)
            h30 = hinge(gp[:1800, pp], gp[:1800, pd], kind)
            if h30 is not None:                                   # the offset estimated on the first 30 s, applied to the whole take
                tgt = st["cp"] + st["beta"] * float(wrap(h30[1] - st["cd"])); d = float(wrap(h30[0] - tgt)); best = None
                for sg in (1.0, -1.0):
                    G2 = gp[:1800, pp] @ rot_long(sg * d, kind); c = abs(float(wrap(hinge(G2, gp[:1800, pd], kind)[0] - tgt)))
                    if best is None or c < best[0]:
                        best = (c, rot_long(sg * d, kind))
                out[keys[3]][:, pp] = gp[:, pp] @ best[1]
            if hlab is not None:
                out[keys[4]][:, pp] = turn_to(gp[:, pp], gp[:, pd], kind, hlab[0])
        for k in keys:
            e = ang(out[k].transpose(-1, -2) @ gt[:, :4]); tot[k][0] += e.mean(1).sum().item(); tot[k][1] += len(e)
            for nm, (pp, *_r) in LIMBS.items():
                per[nm][k][0] += e[:, pp].sum().item(); per[nm][k][1] += len(e)
    print(f"\nDIP-IMU test, predictions {tag}, SIP (deg): " + " | ".join(f"{k} {v[0] / v[1]:.2f}" for k, v in tot.items()))
    for nm in LIMBS:
        print(f"   {nm:12s} " + " | ".join(f"{per[nm][k][0] / per[nm][k][1]:.2f}" for k in keys))
    print("DIP SELFCAL DONE", flush=True)


if __name__ == "__main__":
    main()
