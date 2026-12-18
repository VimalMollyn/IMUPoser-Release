"""Team DATA, analysis 4: how much of the remaining error is one constant rotation per subject and joint (a label / calibration
convention the inputs cannot reveal), from the predictions saved by oracle_inputs.py (pred_<tag>.npz).

For each subject and each saved joint j, the constant C_j with label ~ prediction C_j (bone side) is the chordal mean of
pred^T label.  Reported, in SIP (upper legs + upper arms) and over the 15 predicted joints:
  as is        the run's own numbers
  own          every subject's own constants, fitted on all its takes (ceiling)
  own, cv      fitted on every other take of the subject, applied to the rest (both ways round)
  others       constants fitted on the OTHER subjects of the same test set (a shared convention offset)
and the size of the constants (deg) per SIP joint and subject.  A diagnostic: uses test labels.

  python subj_const.py dip_jt tc_pre ...
"""
import sys
import numpy as np
import torch
from common import *                                             # noqa: F401,F403

SIP = [0, 1, 2, 3]                                                # positions of joints 1, 2, 16, 17 in the saved arrays
JN = ["L hip", "R hip", "L shoulder", "R shoulder", "L collar", "R collar", "L knee", "R knee", "L elbow", "R elbow", "spine3", "spine1", "spine2", "neck", "head"]


def const(Gp, Gt):
    return proj((Gp.transpose(-1, -2) @ Gt).sum(0))               # (J,3,3)


def score(Gp, Gt, C=None):
    e = ang((Gp @ C if C is not None else Gp).transpose(-1, -2) @ Gt)        # (T,J)
    return e[:, SIP].mean(1).sum().item(), e.mean(1).sum().item(), len(e)


def main():
    for tag in sys.argv[1:]:
        z = np.load(f"{OUT}/pred_{tag}.npz", allow_pickle=True); Gp = torch.tensor(z["Gp"].astype(np.float32)); Gt = torch.tensor(z["Gt"].astype(np.float32)); lens = z["lens"]; names = z["names"]
        off = np.concatenate([[0], np.cumsum(lens)]); subj = [subject_of(n) for n in names]; subs = sorted(set(subj)); tot = {k: [0.0, 0.0, 0] for k in ("as is", "own", "own, cv", "others")}
        print(f"\n=== {tag}: {len(names)} takes, {off[-1]} frames, subjects {subs}")
        idx = lambda ii: torch.cat([torch.arange(off[i], off[i + 1]) for i in ii])
        Call = {}; pt = [0.0, 0.0, 0]; half = [0.0, 0.0, 0]
        for i in range(len(names)):                               # one constant per TAKE: fitted on the take itself (ceiling), and on its first half applied to its second
            fr = idx([i]); r = score(Gp[fr], Gt[fr], const(Gp[fr], Gt[fr])); pt = [pt[q] + r[q] for q in range(3)]; h = len(fr) // 2
            r = score(Gp[fr[h:]], Gt[fr[h:]], const(Gp[fr[:h]], Gt[fr[:h]])); r0 = score(Gp[fr[:h]], Gt[fr[:h]]); half = [half[q] + r[q] + r0[q] for q in range(3)]
        print(f"  per TAKE constants: fitted on the take itself {pt[0] / pt[2]:.2f} / {pt[1] / pt[2]:.2f}; first half -> second half (first half scored as is) {half[0] / half[2]:.2f} / {half[1] / half[2]:.2f}")
        for s in subs:
            ii = [i for i, x in enumerate(subj) if x == s]; fr = idx(ii); C = const(Gp[fr], Gt[fr]); Call[s] = C; per = {}
            per["as is"] = score(Gp[fr], Gt[fr]); per["own"] = score(Gp[fr], Gt[fr], C)
            a, b = ii[0::2], ii[1::2]; cv = [0.0, 0.0, 0]
            for fit, app in ((a, b), (b, a)):
                if fit and app:
                    r = score(Gp[idx(app)], Gt[idx(app)], const(Gp[idx(fit)], Gt[idx(fit)])); cv = [cv[k] + r[k] for k in range(3)]
            per["own, cv"] = tuple(cv)
            oth = [i for i, x in enumerate(subj) if x != s]; per["others"] = score(Gp[fr], Gt[fr], const(Gp[idx(oth)], Gt[idx(oth)])) if oth else per["as is"]
            for k in tot:
                tot[k] = [tot[k][q] + per[k][q] for q in range(3)]
            print(f"  {s}: " + " | ".join(f"{k} {per[k][0] / max(per[k][2], 1):.2f} / {per[k][1] / max(per[k][2], 1):.2f}" for k in tot) +
                  "   constants (deg) " + " ".join(f"{JN[j]} {float(ang(C[j])):.1f}" for j in range(6)))
            print("      rotation vectors of the SIP constants (bone frame, deg): " + "  ".join(f"{JN[j]} ({', '.join(f'{v:+.1f}' for v in rotvec(C[j]).tolist())})" for j in SIP))
        print("  ALL (SIP / mean of the 15 joints): " + " | ".join(f"{k} {tot[k][0] / tot[k][2]:.2f} / {tot[k][1] / tot[k][2]:.2f}" for k in tot))
        if len(subs) > 1:                                         # how different are the subjects' constants from one another?
            for j in SIP:
                print(f"    {JN[j]}: angle between subjects' constants " + " ".join(f"{float(ang(Call[a].transpose(-1, -2)[j] @ Call[b][j])):.1f}" for q, a in enumerate(subs) for b in subs[q + 1:]))


if __name__ == "__main__":
    main()
