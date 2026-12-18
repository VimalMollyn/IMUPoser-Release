"""Team DATA, analysis 9: the per-TAKE constant in DIP-IMU's upper-arm and upper-leg labels.

subj_const.py found that on DIP-IMU test one constant rotation per take and joint (label ~ prediction x constant) removes 3.5 deg of
SIP, holds from the first to the second half of a take, and does NOT carry between takes of the same subject.  DIP-IMU calibrates
every take in a pose at its start, so each take's labels can carry their own offset.  This script checks that reading without
the model:
  1. per take, the twist of the upper-arm / thigh LABEL frame about the bone's long axis relative to the elbow / knee hinge (phi,
     hinge_const.py) -- a label-only number -- against the twist component of the model-vs-label constant of that take;
  2. the same twist seen in the frame of the SENSED bone (forearm / shank): if the two go together, the take's offset is visible in
     the model's input, and a model with more context than 2 s could in principle find it;
  3. a model-free normalisation of the labels: turn each take's upper-arm / thigh labels about their long axis until the hinge sits
     where it sits on average over DIP-IMU train, and score the SAME predictions against the normalised labels.  A diagnostic of
     how much of SIP is this label offset -- it changes test labels and is not a result.
  4. what the labels say at the first frames of a take (is it the calibration pose?).

  python dip_take.py [tag of saved predictions, default dip_jt]
"""
import sys
import numpy as np
import torch
from common import *                                             # noqa: F401,F403
from imuposer import math as M

BONES = {"L thigh": (1, 4, "leg"), "R thigh": (2, 5, "leg"), "L upper arm": (16, 18, "arm"), "R upper arm": (17, 19, "arm")}
SAVE_J = [1, 2, 16, 17, 13, 14, 4, 5, 18, 19, 9, 3, 6, 12, 15]


def phis(G, jp, jd, kind, min_bend=25):
    """Global rotations (T,24,3,3) -> circular mean (deg) of the hinge direction seen in the proximal frame and in the distal frame, share of bent frames."""
    R = G[:, jp].transpose(-1, -2) @ G[:, jd]; ax = 1 if kind == "leg" else 0; e = torch.zeros(3); e[ax] = 1
    v = R[:, :, ax]; bend = torch.rad2deg(torch.acos(v[:, ax].clamp(-1, 1))); k = bend > min_bend
    if int(k.sum()) < 60:
        return None
    n_p = torch.cross(e.expand_as(v), v, dim=-1)[k]; u = R.transpose(-1, -2)[:, :, ax]; n_d = torch.cross(u, e.expand_as(u), dim=-1)[k]      # hinge normal in the proximal / distal frame
    o = [0, 2] if kind == "leg" else [1, 2]
    def cm(n):
        a = torch.atan2(n[:, o[1]], n[:, o[0]]); return float(torch.rad2deg(torch.atan2(a.sin().mean(), a.cos().mean())))
    return cm(n_p), cm(n_d), float(k.float().mean())


def wrap(a):
    return (np.asarray(a) + 180) % 360 - 180


def rot_long(deg, kind):
    t = torch.deg2rad(torch.tensor(float(deg))); c, s_ = t.cos(), t.sin()
    return torch.tensor([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]) if kind == "leg" else torch.tensor([[1, 0, 0], [0, c, -s_], [0, s_, c]])


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "dip_jt"; tr = torch.load(SETS["dip_train"][0]); te = torch.load(SETS["dip_test"][0])
    def table(d):
        rows = []
        for i in range(len(d["pose"])):
            G = S.global_rot(M.axis_angle_to_rotation_matrix(d["pose"][i].float().reshape(-1, 3)).view(-1, 24, 3, 3)); r = {"name": str(d["names"][i]), "subj": subject_of(d["names"][i]), "G": G}
            for nm, (jp, jd, kind) in BONES.items():
                r[nm] = phis(G, jp, jd, kind)
            rows.append(r)
        return rows
    Rtr, Rte = table(tr), table(te)
    canon = {nm: float(np.rad2deg(np.arctan2(np.mean([np.sin(np.deg2rad(r[nm][0])) for r in Rtr if r[nm]]), np.mean([np.cos(np.deg2rad(r[nm][0])) for r in Rtr if r[nm]])))) for nm in BONES}
    print("mean hinge direction over DIP-IMU train takes (deg):", {k: round(v, 1) for k, v in canon.items()})
    for nm in BONES:
        a = np.array([[r[nm][0], r[nm][1]] for r in Rtr + Rte if r[nm]]); dp, dd = wrap(a[:, 0] - canon[nm]), wrap(a[:, 1] - np.rad2deg(np.arctan2(np.sin(np.deg2rad(a[:, 1])).mean(), np.cos(np.deg2rad(a[:, 1])).mean())))
        print(f"  {nm:12s} over all {len(a)} takes: spread of the label-frame twist {dp.std():5.1f} deg; of the sensed bone's frame {dd.std():5.1f} deg; correlation between the two {np.corrcoef(dp, dd)[0, 1]:+.2f}")
    # per-take model constants of the saved predictions against the label-only twist
    z = np.load(f"{OUT}/pred_{tag}.npz", allow_pickle=True); Gp = torch.tensor(z["Gp"].astype(np.float32)); Gt = torch.tensor(z["Gt"].astype(np.float32)); lens = z["lens"]; off = np.concatenate([[0], np.cumsum(lens)])
    print(f"\nper take of DIP-IMU test ({tag}): twist component of the model-vs-label constant (deg) | label-frame twist relative to the train mean (deg)")
    xs = {nm: [] for nm in BONES}; pos = {"L thigh": 0, "R thigh": 1, "L upper arm": 2, "R upper arm": 3}
    for i, r in enumerate(Rte):
        fr = slice(off[i], off[i + 1]); C = proj((Gp[fr].transpose(-1, -2) @ Gt[fr]).sum(0)); rv = rotvec(C); line = f"  {r['name']:16s}"
        for nm, (jp, jd, kind) in BONES.items():
            tw = float(rv[pos[nm], 1 if kind == "leg" else 0]); lab = float(wrap(r[nm][0] - canon[nm])) if r[nm] else float("nan"); line += f" | {nm} {tw:+6.1f} {lab:+6.1f}"
            if r[nm]:
                xs[nm].append((tw, lab))
        print(line + f" | SIP {z['err'][fr][:, [1, 2, 16, 17]].astype(np.float32).mean():.2f}")
    for nm in BONES:
        a = np.array(xs[nm]); print(f"  {nm}: correlation of the two over {len(a)} takes {np.corrcoef(a[:, 0], a[:, 1])[0, 1]:+.2f}; slope {np.polyfit(a[:, 1], a[:, 0], 1)[0]:+.2f}")
    # model-free normalisation of the test labels: twist each take's upper arms / thighs to the train-mean hinge direction
    tot = {"as is": [0.0, 0], "labels twist-normalised (all four bones)": [0.0, 0], "upper arms only": [0.0, 0], "thighs only": [0.0, 0]}
    for i, r in enumerate(Rte):
        fr = slice(off[i], off[i + 1]); gp, gt = Gp[fr][:, :4], Gt[fr][:, :4].clone(); n = gp.shape[0]; fix = {}
        for nm, (jp, jd, kind) in BONES.items():                  # the twist about the long axis that puts this take's hinge at the train-mean direction (sign found on the labels themselves)
            fix[nm] = torch.eye(3)
            if r[nm]:
                d = float(wrap(r[nm][0] - canon[nm])); best = None
                for sg in (1.0, -1.0):
                    Rz = rot_long(sg * d, kind); Gm = r["G"].clone(); Gm[:, jp] = Gm[:, jp] @ Rz; p2 = phis(Gm, jp, jd, kind); c = abs(float(wrap(p2[0] - canon[nm]))) if p2 else 1e9
                    if best is None or c < best[0]:
                        best = (c, Rz)
                fix[nm] = best[1]
        tot["as is"][0] += ang(gp.transpose(-1, -2) @ gt).mean(1).sum().item(); tot["as is"][1] += n
        for key, which in (("labels twist-normalised (all four bones)", list(BONES)), ("upper arms only", ["L upper arm", "R upper arm"]), ("thighs only", ["L thigh", "R thigh"])):
            g2 = gt.clone()
            for nm in which:
                g2[:, pos[nm]] = gt[:, pos[nm]] @ fix[nm]
            tot[key][0] += ang(gp.transpose(-1, -2) @ g2).mean(1).sum().item(); tot[key][1] += n
    print("\nSIP of the SAME predictions (deg): " + " | ".join(f"{k} {v[0] / v[1]:.2f}" for k, v in tot.items()))
    print("\nlabels at the start of each take (angle of the local rotation, deg; first frame kept / mean of the first second):")
    for r, d in [(r, te) for r in Rte[:6]] + [(r, tr) for r in Rtr[:6]]:
        i = d["names"].index(r["name"]) if r["name"] in d["names"] else [str(x) for x in d["names"]].index(r["name"]); Rl = M.axis_angle_to_rotation_matrix(d["pose"][i].float()[:60].reshape(-1, 3)).view(-1, 24, 3, 3); a = ang(Rl)
        print(f"  {r['name']:16s} " + " ".join(f"{nm} {float(a[0, j]):.1f}/{float(a[:, j].mean()):.1f}" for nm, j in (("Lhip", 1), ("Rhip", 2), ("Lcollar", 13), ("Rcollar", 14), ("Lshoulder", 16), ("Rshoulder", 17), ("Lelbow", 18), ("Relbow", 19))))
    print("DIP TAKE DONE", flush=True)


if __name__ == "__main__":
    main()
