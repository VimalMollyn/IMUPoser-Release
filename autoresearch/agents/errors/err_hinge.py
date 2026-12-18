"""Team "errors": are the slow / constant errors at the hips and shoulders a property of the LABELS (a different calibration of the
thigh / upper-arm frame in every recording) or of the MODEL?  A model-free look at the labels, then the same on predictions.

Knees and elbows are close to hinges.  The axis about which the child bone turns relative to its parent, expressed in the PARENT's
frame, is anatomy: it should be the same in every recording of a person.  If a recording's label of the parent bone carries a constant
offset c (G_label = G_true c), the axis seen in the label frame turns by c^T, whatever the offset of the child.  So the scatter of that
axis between the recordings of one subject measures how consistently the thigh / upper-arm labels are calibrated (two of the three
degrees of freedom; a rotation about the hinge axis itself is invisible).  Estimate: principal axis of the relative angular velocity
rotvec(R_{t+3} R_t^T), R = G_parent^T G_child, over the frames in which the joint moves.

  runcpu.sh $B/agents/errors/err_hinge.py
Output: hinge.json and tables: scatter of the axis within a subject across recordings and between subjects, for labels (DIP-IMU train +
test, TotalCapture, TotalCapture's AMASS labels) and for predictions; and how much of the label-vs-prediction axis difference per
recording the fitted per-sequence constant explains."""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from err_common import *                                          # noqa: F401,F403
torch.set_num_threads(16); torch.set_grad_enabled(False); T_ = lambda x: x.transpose(-1, -2)
PAIRS = {"L knee (thigh frame)": (0, 3), "R knee (thigh frame)": (1, 4), "L elbow (upper-arm frame)": (11, 13), "R elbow (upper-arm frame)": (12, 14)}
STEP, THR, MINF, MINR = 3, 1.5, 150, 0.6


def axis(G):
    """(T,15,3,3) -> per pair: (unit axis in the parent frame, share of the motion about it, frames used)."""
    out = {}
    for k, (p, c) in PAIRS.items():
        R = T_(G[:, p]) @ G[:, c]; W = rotvec(R[STEP:] @ T_(R[:-STEP])).double(); W = W[W.norm(dim=-1) > THR]
        if len(W) < MINF:
            out[k] = None; continue
        ev, V = torch.linalg.eigh(W.t() @ W); out[k] = (V[:, -1], float(ev[-1] / ev.sum()), len(W))
    return out


def angle(u, v): return float(torch.rad2deg(torch.acos((u * v).sum().abs().clamp(max=1))))


def scatter(axes, subj, label):
    """axes: per sequence {pair: (a, share, n) or None}.  Prints / returns, per pair: within-subject and between-subject scatter (deg)."""
    res = {}
    for k in PAIRS:
        ok = [i for i in range(len(axes)) if axes[i][k] is not None and axes[i][k][1] >= MINR]
        if len(ok) < 3:
            continue
        ref = torch.linalg.eigh(sum(torch.outer(axes[i][k][0], axes[i][k][0]) for i in ok))[1][:, -1]; a = {i: axes[i][k][0] * torch.sign((axes[i][k][0] * ref).sum()) for i in ok}
        subs = sorted(set(subj[i] for i in ok)); mean = {}; within = []
        for s in subs:
            ii = [i for i in ok if subj[i] == s]
            if len(ii) < 2:
                continue
            m = torch.nn.functional.normalize(sum(a[i] for i in ii), dim=0); mean[s] = m; within += [angle(a[i], m) for i in ii]
        gm = torch.nn.functional.normalize(sum(mean.values()), dim=0) if mean else ref; between = [angle(m, gm) for m in mean.values()]
        rms = lambda v: float(torch.tensor(v).pow(2).mean().sqrt()) if v else float("nan")
        res[k] = {"sequences": len(ok), "subjects": len(mean), "within_subject_rms_deg": rms(within), "between_subjects_rms_deg": rms(between), "share_about_axis": sum(axes[i][k][1] for i in ok) / len(ok),
                  "mean_axis": gm.tolist()}
        print(f"    {label:44s} {k:26s} {len(ok):3d} recordings, {len(mean):2d} subjects | recording against its subject's mean axis: {rms(within):5.2f} deg RMS | subject against the mean of subjects: {rms(between):5.2f} | share of the motion about the axis {res[k]['share_about_axis']:.2f}")
    return res


def labels(key):
    seqs = load_seqs(key); return [s[0] for s in seqs], [subject_of(key, s[0]) for s in seqs], [six.r6d_to_mat(six.target_of(s[3]).view(-1, 15, 6)) for s in seqs]


def preds(m, key, tok):
    f = OUT / "preds" / f"{m}__{key}__{tok}.pt"
    return [six.r6d_to_mat(p.view(-1, 15, 6)) for p in torch.load(f)["pred"]] if f.exists() else None


R = {}; print("scatter of the hinge axis as seen in the parent bone's frame (a constant offset of the parent's label or prediction turns it)")
D = {k: labels(k) for k in ("dip", "diptrain", "tc", "tcsyn")}
print("  LABELS")
for key, lab in (("diptrain", "DIP-IMU train labels (IMU-based, 8 subjects)"), ("dip", "DIP-IMU test labels (IMU-based, 2 subjects)"), ("tc", "TotalCapture labels (the test file)"), ("tcsyn", "TotalCapture in AMASS (optical mocap fit)")):
    names, subj, G = D[key]; ax = [axis(g) for g in G]; R[f"labels_{key}"] = scatter(ax, subj, lab); D[key] = (names, subj, G, ax)
print("  PREDICTIONS (same recordings)")
for key, ms, tok, lab in (("dip", [SHORT[r] for r in JT], "dip", "joint-trained models on DIP-IMU test"), ("diptrain", [SHORT[r] for r in S6], "amass", "unadapted models on DIP-IMU train"),
                          ("dip", [SHORT[r] for r in S6], "amass", "unadapted models on DIP-IMU test"), ("tc", [SHORT[r] for r in S6], "amass", "unadapted models on TotalCapture"),
                          ("tcsyn", [SHORT[r] for r in S6], "amass", "unadapted models on TotalCapture in AMASS")):
    names, subj, G, axl = D[key]; acc = {}
    for m in ms:
        P = preds(m, key, tok)
        if P is None:
            continue
        axp = [axis(p) for p in P]; r = scatter(axp, subj, f"{lab} [{m}]"); acc[m] = r
        # per recording: label axis against predicted axis, before and after the constant fitted between prediction and label (P ~ G B  =>  a_label ~ B a_pred)
        for k, (pj, cj) in PAIRS.items():
            d0, d1, d2 = [], [], []; Bs = {}
            for s in sorted(set(subj)):
                ii = [i for i in range(len(G)) if subj[i] == s]; Bs[s] = proj(sum((T_(G[i][:, pj]) @ P[i][:, pj]).double().sum(0) for i in ii))
            for i in range(len(G)):
                if axl[i][k] is None or axp[i][k] is None or axl[i][k][1] < MINR or axp[i][k][1] < MINR:
                    continue
                B = proj((T_(G[i][:, pj]) @ P[i][:, pj]).double().sum(0)); al, apd = axl[i][k][0], axp[i][k][0]
                d0.append(angle(al, apd)); d1.append(angle(al, B @ apd)); d2.append(angle(al, Bs[subj[i]] @ apd))
            if d0:
                mn = lambda v: sum(v) / len(v); r.setdefault("label_vs_pred", {})[k] = {"n": len(d0), "raw": mn(d0), "after_sequence_constant": mn(d1), "after_subject_constant": mn(d2)}
                print(f"      {k:26s} label axis against predicted axis, mean over {len(d0)} recordings: {mn(d0):5.2f} deg; with the subject's constant applied {mn(d2):5.2f}; with the recording's constant applied {mn(d1):5.2f}")
    R[f"pred_{key}_{tok}"] = acc
# detail for the two test sets: each recording's label axis against its subject's mean
for key in ("dip", "tc"):
    names, subj, G, ax = D[key]; print(f"  {key}: label axis of each recording against the subject's mean axis (deg) -- " + " | ".join(PAIRS)); det = {}
    for k in PAIRS:
        ok = [i for i in range(len(ax)) if ax[i][k] is not None and ax[i][k][1] >= MINR]
        if not ok:
            continue
        ref = torch.linalg.eigh(sum(torch.outer(ax[i][k][0], ax[i][k][0]) for i in ok))[1][:, -1]
        for s in sorted(set(subj)):
            ii = [i for i in ok if subj[i] == s]
            if len(ii) < 2:
                continue
            a = {i: ax[i][k][0] * torch.sign((ax[i][k][0] * ref).sum()) for i in ii}; m = torch.nn.functional.normalize(sum(a.values()), dim=0)
            for i in ii:
                det.setdefault(names[i], {})[k] = angle(a[i], m)
    for n in names:
        if n in det:
            print(f"    {n:28s} " + " | ".join(f"{det[n].get(k, float('nan')):5.1f}" for k in PAIRS))
    R[f"detail_{key}"] = det
(OUT / "hinge.json").write_text(json.dumps(R, indent=1)); print("ERR HINGE DONE", flush=True)
