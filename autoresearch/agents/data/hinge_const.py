"""Team DATA, analysis 6: per-subject label constants on the four SIP bones, measured WITHOUT a model, from the labels alone.

A knee and an elbow bend about an axis fixed in the proximal bone.  With the bone directions only (so forearm pronation does not
enter), the normal of the plane in which the distal bone swings, seen in the proximal bone's label frame, gives the TWIST of that
label frame about the bone's long axis relative to the anatomical hinge:
    thigh  (long axis y):  n = e_y x (R_knee e_y),  phi = atan2(n_z, n_x)
    upper arm (long axis x): n = e_x x (R_elbow e_x), phi = atan2(n_z, n_y)
(frames with more than 25 deg of bend; circular mean per subject).  A subject whose labels were calibrated in a pose with the legs
or arms turned differently carries a different phi: a constant twist of that subject's upper-leg / upper-arm labels which the six
sensors cannot reveal, and which SIP (global rotation error of exactly these bones) counts in full.
Also: the bend that is left when the limb is straightest (5th percentile of the bend angle) = a constant flexion offset.
Reported per subject for DIP-IMU and TotalCapture, and as mean / between-subject spread for the training sets.

  python hinge_const.py
"""
import json, re
import numpy as np
import torch
from common import *                                             # noqa: F401,F403

RIDX = {j: RED.index(j) for j in RED}
PAIRS = {"L thigh": (1, 4, "leg"), "R thigh": (2, 5, "leg"), "L upper arm": (16, 18, "arm"), "R upper arm": (17, 19, "arm")}


def measure(y):
    """y (N,90) -> per bone: phi (deg, circular mean over bent frames), share of bent frames, 5th-percentile bend, resultant length."""
    G = y_rot(y); out = {}
    for nm, (jp, jd, kind) in PAIRS.items():
        R = G[:, RIDX[jp]].transpose(-1, -2) @ G[:, RIDX[jd]]
        if kind == "leg":
            v = R[:, :, 1]; bend = torch.rad2deg(torch.acos(v[:, 1].clamp(-1, 1))); nx, nz = v[:, 2], -v[:, 0]     # e_y x v = (v_z, 0, -v_x)
            a = torch.atan2(nz, nx)
        else:
            v = R[:, :, 0]; bend = torch.rad2deg(torch.acos(v[:, 0].clamp(-1, 1))); ny, nz = -v[:, 2], v[:, 1]     # e_x x v = (0, -v_z, v_y)
            a = torch.atan2(nz, ny)
        k = bend > 25
        if int(k.sum()) < 50:
            out[nm] = None; continue
        c, s_ = a[k].cos().mean(), a[k].sin().mean()
        out[nm] = {"phi": float(torch.rad2deg(torch.atan2(s_, c))), "R": float((c * c + s_ * s_).sqrt()), "bent": float(k.float().mean()), "min_bend": float(torch.quantile(bend[::5], 0.05)), "n": int(k.sum())}
    return out


def subj_key(setname, name):
    n = name.split("/", 1)[1] if "/" in name else name
    if setname in ("dip_train", "dip_test", "totalcapture", "amass_TC"):
        return subject_of(name)
    if setname == "amass":
        p = name.split("/"); return "/".join(p[1:3])               # <file stem>/<set>/<subject>/...
    if setname.startswith("nymeria"):
        m = re.match(r"\d+_s\d_([a-z]+_[a-z]+)_", n); return m.group(1) if m else n
    if setname == "xsens_andy":
        m = re.search(r"Participant_(\d+)", n); return m.group(1) if m else n
    if setname == "xsens_virginia":
        m = re.search(r"__([PW]\d+)_", n); return m.group(1) if m else n
    if setname == "embody":
        p = n.split("/"); return p[1] if len(p) > 1 else n
    return n


def circ_sd(v):
    r = np.deg2rad(np.array(v)); c, s_ = np.cos(r).mean(), np.sin(r).mean(); return float(np.rad2deg(np.sqrt(max(0.0, -2 * np.log(max(np.hypot(c, s_), 1e-9))))))


def circ_mean(v):
    r = np.deg2rad(np.array(v)); return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))


def main():
    rng = np.random.default_rng(0); res = {}
    plan = {"dip_train": None, "dip_test": None, "totalcapture": None, "amass_TC": None, "amass": None, "nymeria_xdir": 160, "xsens_andy": None, "xsens_virginia": None, "embody": 24}
    for setname, nfiles in plan.items():
        files = SETS[setname]
        if nfiles and len(files) > nfiles:
            files = [files[i] for i in sorted(rng.choice(len(files), nfiles, replace=False))]
        bys = {}; byt = {}
        for f in files:
            x, y, names, lens = get(f); off = np.concatenate([[0], np.cumsum(lens)])
            for i, n in enumerate(lens):
                if n < 300:
                    continue
                k = subj_key(setname, names[i]); step = 1 if setname in ("dip_train", "dip_test", "totalcapture") else 4
                yy = np.asarray(y[off[i]:off[i + 1]:step], np.float32); bys.setdefault(k, []).append(yy)
                if setname in ("dip_train", "dip_test", "totalcapture"):
                    byt[(k, names[i])] = measure(yy)
        subj = {k: measure(np.concatenate(v)) for k, v in bys.items() if sum(len(q) for q in v) >= 2000}
        res[setname] = {"subjects": subj, "takes": {f"{k[0]}|{k[1]}": v for k, v in byt.items()}}
        line = f"{setname:15s} subjects {len(subj):4d} |"
        for nm in PAIRS:
            ph = [v[nm]["phi"] for v in subj.values() if v[nm] is not None and v[nm]["R"] > 0.5]
            mb = [v[nm]["min_bend"] for v in subj.values() if v[nm] is not None]
            if len(ph) >= 2:
                line += f" {nm}: phi {circ_mean(ph):+6.1f} sd {circ_sd(ph):4.1f} (n {len(ph)}) minbend {np.mean(mb):4.1f} sd {np.std(mb):3.1f} |"
            res[setname].setdefault("summary", {})[nm] = {"phi_mean": circ_mean(ph) if ph else None, "phi_sd_between": circ_sd(ph) if len(ph) >= 2 else None, "n": len(ph),
                                                             "min_bend_mean": float(np.mean(mb)) if mb else None, "min_bend_sd": float(np.std(mb)) if mb else None}
        print(line, flush=True)
        if setname in ("dip_train", "dip_test", "totalcapture", "amass_TC"):
            for k in sorted(subj):
                within = {nm: [v[nm]["phi"] for (kk, _), v in byt.items() if kk == k and v[nm] is not None and v[nm]["R"] > 0.5] for nm in PAIRS}
                print(f"    {k}: " + " | ".join(f"{nm} phi {subj[k][nm]['phi']:+6.1f} (takes sd {circ_sd(within[nm]) if len(within[nm]) > 1 else float('nan'):4.1f}, R {subj[k][nm]['R']:.2f}) minbend {subj[k][nm]['min_bend']:4.1f}"
                                                 if subj[k][nm] else f"{nm} -" for nm in PAIRS))
    json.dump(res, open(f"{OUT}/hinge_const.json", "w"))
    print("HINGE DONE", flush=True)


if __name__ == "__main__":
    main()
