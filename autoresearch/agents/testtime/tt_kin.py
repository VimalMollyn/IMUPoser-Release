"""6-IMU study, test-time levers, part 3 (imported by tt.py): the knee and elbow as constraints between a bone that carries a
sensor (lower leg, forearm) and its parent, which is what SIP scores (upper leg, upper arm).

The checkpoints were trained with a random twist on the limb sensors, so they cannot use the sensor's twist about the limb.
A knee is close to a hinge: upper leg = lower leg x (flexion about one axis) x (a constant).  Given the measured lower-leg
orientation, the predicted upper leg is replaced by the nearest orientation that satisfies this, with the flexion angle taken
from the prediction and the constant from the subject's own predictions (no labels).  The elbow has two degrees of freedom
(flexion, forearm twist); there the third angle is pulled to the subject's mean.

  knee:  L = G_thigh^T G_shank = Q R_x(phi);  Q -> (1 - lam) Q + lam Qbar          (Qbar: chordal mean of Q over the subject)
  elbow: L = G_upperarm^T G_forearm = R_y(a) R_z(b) R_x(c);  b -> (1 - lam) b + lam bbar
"""
import collections, json, math
import torch
import tt
from tt import six, log

KNEE = [(tt.RI[1], 2), (tt.RI[2], 3)]                                # (index of the parent among the 15 joints, sensor slot of the child)
ELBOW = [(tt.RI[16], 0), (tt.RI[17], 1)]
CHILD = {tt.RI[1]: tt.RI[4], tt.RI[2]: tt.RI[5], tt.RI[16]: tt.RI[18], tt.RI[17]: tt.RI[19]}


def sensor_rel(seqs, rots=None):
    """Measured orientation of the five leaf sensors relative to the pelvis sensor, all sequences (N,5,3,3); rots: per-subject corrections."""
    out = []
    for name, subj, acc, ori, pose in seqs:
        oo = ori if rots is None else ori @ rots[subj]; out.append(oo[:, 5:].transpose(-1, -2) @ oo[:, :5])
    return torch.cat(out)


def subj_slices(seqs):
    d = collections.defaultdict(list); o = 0
    for s in seqs:
        d[s[1]].append((o, o + len(s[2]))); o += len(s[2])
    return d


def subj_index(seqs):
    return {s: torch.cat([torch.arange(a, b) for a, b in sl]) for s, sl in subj_slices(seqs).items()}


def euler_yzx(L):
    """L = R_y(a) R_z(b) R_x(c) -> a, b, c (radians)."""
    return torch.atan2(-L[..., 2, 0], L[..., 0, 0]), torch.asin(L[..., 1, 0].clamp(-1, 1)), torch.atan2(-L[..., 1, 2], L[..., 1, 1])


def knee_fix(Gp, Gc, sidx, lam, const=True):
    """Gp (N,3,3) predicted upper leg, Gc (N,3,3) measured lower leg -> upper leg consistent with a hinge about x."""
    L = Gp.transpose(-1, -2) @ Gc; phi = tt.twist_of(L, 0); Rx = tt.rot_axis(0, phi); Q = L @ Rx.transpose(-1, -2); Qn = torch.empty_like(Q)
    for s, idx in sidx.items():
        Qb = tt.proj_svd(Q[idx].double().sum(0)).float() if const else torch.eye(3)
        Qn[idx] = Qb if lam >= 1 else tt.proj((1 - lam) * Q[idx] + lam * Qb)
    return Gc @ (Qn @ Rx).transpose(-1, -2)


def elbow_fix(Gp, Gc, sidx, lam):
    L = Gp.transpose(-1, -2) @ Gc; a, b, c = euler_yzx(L); bn = b.clone()
    for s, idx in sidx.items():
        bn[idx] = (1 - lam) * b[idx] + lam * b[idx].mean()
    return Gc @ (tt.rot_axis(1, a) @ tt.rot_axis(2, bn) @ tt.rot_axis(0, c)).transpose(-1, -2)


def apply_kin(R, Ms, sidx, knee=0.0, elbow=0.0, const=True):
    """R (N,15,3,3) predictions, Ms (N,5,3,3) measured sensors -> R with the upper legs / upper arms projected."""
    R = R.clone()
    if knee > 0:
        for ip, sl in KNEE:
            R[:, ip] = knee_fix(R[:, ip], Ms[:, sl], sidx, knee, const)
    if elbow > 0:
        for ip, sl in ELBOW:
            R[:, ip] = elbow_fix(R[:, ip], Ms[:, sl], sidx, elbow)
    return R


def spread(Q, sidx):
    """Mean angle (deg) between Q and its per-subject chordal mean."""
    tot = 0.0
    for s, idx in sidx.items():
        Qb = tt.proj_svd(Q[idx].double().sum(0)).float(); tot += float(tt.angle_of(Qb.t() @ Q[idx]).sum())
    return tot / len(Q)


def sd_deg(x, sidx):
    """Standard deviation (deg) of an angle about its per-subject mean."""
    tot = 0.0
    for s, idx in sidx.items():
        tot += float(((x[idx] - x[idx].mean()) ** 2).sum())
    return math.degrees(math.sqrt(tot / len(x)))


def diagnostics(setname, R, Rt, Ms, sidx, tag):
    """How far the labels, the prediction, and prediction-with-measured-child are from the constraint."""
    out = {}
    for nm, pairs in (("knee", KNEE), ("elbow", ELBOW)):
        for ip, sl in pairs:
            ic = CHILD[ip]; side = "L" if sl in (0, 2) else "R"
            for src, Gp, Gc in (("labels", Rt[:, ip], Rt[:, ic]), ("prediction", R[:, ip], R[:, ic]), ("predicted parent, measured child", R[:, ip], Ms[:, sl]), ("label parent, measured child", Rt[:, ip], Ms[:, sl])):
                L = Gp.transpose(-1, -2) @ Gc
                if nm == "knee":
                    phi = tt.twist_of(L, 0); Q = L @ tt.rot_axis(0, phi).transpose(-1, -2); out[f"{nm} {side} | {src}"] = {"off_hinge_spread_deg": spread(Q, sidx), "flexion_sd_deg": sd_deg(phi, sidx)}
                else:
                    a, b, c = euler_yzx(L); out[f"{nm} {side} | {src}"] = {"a_flex_sd": sd_deg(a, sidx), "b_sd": sd_deg(b, sidx), "c_twist_sd": sd_deg(c, sidx)}
    for k, v in out.items():
        log(f"   {setname} {tag} {k}: " + " ".join(f"{q} {x:.1f}" for q, x in v.items()))
    return out


def exp_sel_kin(a):
    """Selection: knee / elbow projection on the selection sets, ensemble and single models."""
    res = {}
    for setname, fams in (("xs", ["tc6", "dip7"]), ("dipT", ["tc6", "dip7"])):
        seqs = tt.load_set(setname); Rt = tt.targets(setname, seqs); Ms = sensor_rel(seqs); sidx = subj_index(seqs)
        for fam in fams:
            runs = tt.FAM[fam]; tt.ensure(setname, runs, ["u30"], a.bs, seqs); P = [tt.pred(setname, r, "u30") for r in runs]; E = tt.cproj(sum(P))
            res[f"{setname}|{fam}|diag"] = diagnostics(setname, E, Rt, Ms, sidx, fam + " ensemble")
            grid = [("none", dict()), ("knee plain 1.0", dict(knee=1.0, const=False)), ("knee 1.0", dict(knee=1.0)), ("knee 0.5", dict(knee=0.5)), ("elbow 1.0", dict(elbow=1.0)), ("elbow 0.5", dict(elbow=0.5)),
                    ("knee 1.0 + elbow 1.0", dict(knee=1.0, elbow=1.0)), ("knee 0.5 + elbow 0.5", dict(knee=0.5, elbow=0.5))]
            for lab, kw in grid:
                qe = tt.quick(apply_kin(E, Ms, sidx, **kw), Rt); je = tt.joint_err(apply_kin(E, Ms, sidx, **kw), Rt)
                qs = [tt.quick(apply_kin(p, Ms, sidx, **kw), Rt) for p in (P[0], P[len(P) // 2], P[-1])]
                res[f"{setname}|{fam}|{lab}"] = {"ens": qe, "single3_sip": sum(q["sip"] for q in qs) / 3, "single3_ang": sum(q["ang"] for q in qs) / 3, "ens_joint": {str(j): float(je[tt.RI[j]]) for j in (1, 2, 16, 17)}}
                log(f"== {setname} {fam} {lab:22s}: ensemble sip {qe['sip']:.3f} ang {qe['ang']:.3f} | three single models sip {sum(q['sip'] for q in qs) / 3:.3f} | ensemble hips {je[tt.RI[1]]:.2f} {je[tt.RI[2]]:.2f} shoulders {je[tt.RI[16]]:.2f} {je[tt.RI[17]]:.2f}")
            del P, E
    tt.save("sel_kin", res)


# ------------------------------------------------------------------ rebase: hang the predicted limb on the measured distal bone
LIMBS = {"legs": [(tt.RI[1], tt.RI[4], 2), (tt.RI[2], tt.RI[5], 3)], "arms": [(tt.RI[16], tt.RI[18], 0), (tt.RI[17], tt.RI[19], 1)]}


def frac_rot(D, w):
    """D^w for rotation matrices (N,3,3), via axis-angle."""
    if w == 1.0:
        return D
    aa = six.M.rotation_matrix_to_axis_angle(D.reshape(-1, 3, 3)) * w
    return six.M.axis_angle_to_rotation_matrix(aa).view(D.shape)


def rebase(R, Ms, legs=0.0, arms=0.0):
    """The correction that takes the predicted distal bone (lower leg / forearm) onto the measured sensor orientation, applied to
    the whole limb (proximal bone included) with weight w: the predicted knee / elbow angle is kept, the limb follows the sensor."""
    R = R.clone()
    for key, w in (("legs", legs), ("arms", arms)):
        if w <= 0:
            continue
        for ip, ic, sl in LIMBS[key]:
            D = frac_rot(Ms[:, sl] @ R[:, ic].transpose(-1, -2), w); R[:, ip] = D @ R[:, ip]; R[:, ic] = D @ R[:, ic]
    return R


def exp_sel_rebase(a):
    res = {}
    for setname, fams in (("xs", ["tc6", "dip7"]), ("dipT", ["tc6", "dip7"])):
        seqs = tt.load_set(setname); Rt = tt.targets(setname, seqs); Ms = sensor_rel(seqs)
        for fam in fams:
            runs = tt.FAM[fam]; tt.ensure(setname, runs, ["u30"], a.bs, seqs); P = [tt.pred(setname, r, "u30") for r in runs]; E = tt.cproj(sum(P))
            grid = [("none", {})] + [(f"legs {w}", dict(legs=w)) for w in (0.25, 0.5, 0.75, 1.0)] + [(f"arms {w}", dict(arms=w)) for w in (0.25, 0.5, 0.75, 1.0)] + [(f"both {w}", dict(legs=w, arms=w)) for w in (0.5, 1.0)]
            for lab, kw in grid:
                Re = rebase(E, Ms, **kw); qe = tt.quick(Re, Rt); je = tt.joint_err(Re, Rt); qs = [tt.quick(rebase(p, Ms, **kw), Rt) for p in (P[0], P[len(P) // 2], P[-1])]
                res[f"{setname}|{fam}|{lab}"] = {"ens": qe, "single3_sip": sum(q["sip"] for q in qs) / 3, "single3_ang": sum(q["ang"] for q in qs) / 3, "ens_joint": {str(j): float(je[tt.RI[j]]) for j in (1, 2, 4, 5, 16, 17, 18, 19)}}
                log(f"== {setname} {fam} rebase {lab:10s}: ensemble sip {qe['sip']:.3f} ang {qe['ang']:.3f} | three single models sip {res[f'{setname}|{fam}|{lab}']['single3_sip']:.3f} ang {res[f'{setname}|{fam}|{lab}']['single3_ang']:.3f} | ensemble hips {je[tt.RI[1]]:.2f} {je[tt.RI[2]]:.2f} shoulders {je[tt.RI[16]]:.2f} {je[tt.RI[17]]:.2f} lower legs {je[tt.RI[4]]:.2f} {je[tt.RI[5]]:.2f} forearms {je[tt.RI[18]]:.2f} {je[tt.RI[19]]:.2f}")
            del P, E
    tt.save("sel_rebase", res)


def exp_pairs(a):
    """Two-member ensembles on the held-out Xsens set by kind of pair: seeds of one recipe, sizes, data mixes (a description; selects nothing)."""
    setname = "xs"; seqs = tt.load_set(setname); Rt = tt.targets(setname, seqs); res = {}
    for fam in ("tc6", "dip7"):
        runs = tt.FAM[fam]; P = {r: tt.pred(setname, r, "u30") for r in runs}; S = {r: tt.quick(P[r], Rt) for r in runs}
        for r1, r2 in __import__("itertools").combinations(runs, 2):
            q = tt.quick(tt.cproj(P[r1] + P[r2]), Rt); a1, a2 = tt.SHORT[r1], tt.SHORT[r2]
            kind = "seeds" if a1.replace("_s2", "") == a2.replace("_s2", "") else ("size" if a1.split("_")[2:4] == a2.split("_")[2:4] or a1.split("_")[2] == a2.split("_")[2] else "data")
            g = q["sip"] - (S[r1]["sip"] + S[r2]["sip"]) / 2; res[f"{fam}|{a1}+{a2}"] = {"kind": kind, "sip": q["sip"], "ang": q["ang"], "gain_vs_mean_single": g, "single": [S[r1]["sip"], S[r2]["sip"]]}
            log(f"xs {fam} {a1} + {a2} ({kind}): sip {q['sip']:.3f} ang {q['ang']:.3f} | gain over the two singles' mean {g:+.3f}")
    tt.save("pairs_xs", res)


def own_removed(R, Rt, sidx):
    """SIP after removing each subject's own constant rotation per SIP joint (prediction -> label, chordal mean): the part of the
    error that no constant per wearer explains.  Uses labels: a diagnostic, as shift_kind.py in the three-sensor work."""
    R = R.clone()
    for s, idx in sidx.items():
        for j in tt.SIP_I:
            E = R[idx, j].transpose(-1, -2) @ Rt[idx, j]; C = tt.proj_svd(E.double().sum(0)).float(); R[idx, j] = R[idx, j] @ C
    return tt.quick(R, Rt)["sip"]


def exp_shift(a):
    """Is a selection-set gain a constant per wearer?  Raw SIP and own-constants-removed SIP, ensembles, with and without each lever."""
    res = {}
    for setname in ("xs", "dipT"):
        seqs = tt.load_set(setname); Rt = tt.targets(setname, seqs); Ms = sensor_rel(seqs); sidx = subj_index(seqs)
        for fam in ("tc6", "dip7"):
            runs = tt.FAM[fam]; P = [tt.pred(setname, r, "u30") for r in runs]; E = tt.cproj(sum(P))
            rows = {"single (first member)": P[0], "ensemble": E, "ensemble + knee 0.5": apply_kin(E, Ms, sidx, knee=0.5), "ensemble + rebase legs 0.5": rebase(E, Ms, legs=0.5)}
            for lab, R in rows.items():
                raw = tt.quick(R, Rt)["sip"]; rem = own_removed(R, Rt, sidx); res[f"{setname}|{fam}|{lab}"] = {"raw": raw, "own_removed": rem}
                log(f"{setname} {fam} {lab:28s}: SIP raw {raw:.3f} | each wearer's own constants removed {rem:.3f}")
    tt.save("shift", res)


def exp_diag_sensors(a):
    """Post-hoc diagnostic (after the report-set run; uses labels, chooses nothing): per sensor bone, the error of the measured
    sensor orientation against the label bone (both relative to the pelvis), its constant part per subject, and the ensemble's
    own error on that bone; on every set.  Explains when writing measured orientations into the output can help."""
    res = {}
    for setname, fam in (("xs", "tc6"), ("dipT", "tc6"), ("tc", "tc6"), ("dip", "dip7"), ("xs", "dip7")):
        seqs = tt.load_set(setname); Rt = tt.targets(setname, seqs); Ms = sensor_rel(seqs); sidx = subj_index(seqs)
        E = tt.cproj(sum(tt.pred(setname, r, "u30") for r in tt.FAM[fam])); row = {}
        for k, (nm, ji) in enumerate(zip(tt.SENS_N[:5], tt.SENS_I)):
            D = Rt[:, ji].transpose(-1, -2) @ Ms[:, k]; meas = float(tt.angle_of(D).mean()); const = 0.0; resid = 0.0
            for s, idx in sidx.items():
                C = tt.proj_svd(D[idx].double().sum(0)).float(); const += float(tt.angle_of(C)) * len(idx); resid += float(tt.angle_of(C.t() @ D[idx]).sum())
            row[nm] = {"measured_vs_label": meas, "constant_per_subject": const / len(Rt), "measured_minus_constant": resid / len(Rt), "ensemble_vs_label": float(tt.angle_of(Rt[:, ji].transpose(-1, -2) @ E[:, ji]).mean())}
        res[f"{setname}|{fam}"] = row
        log(f"{setname} ({fam} ensemble) per sensor bone: " + " | ".join(f"{nm}: measured {v['measured_vs_label']:.1f} (constant {v['constant_per_subject']:.1f}, rest {v['measured_minus_constant']:.1f}), ensemble {v['ensemble_vs_label']:.1f}" for nm, v in row.items()))
    tt.save("diag_sensors", res)
