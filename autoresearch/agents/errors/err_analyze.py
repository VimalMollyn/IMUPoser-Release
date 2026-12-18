"""Team "errors": anatomy of the remaining error, from saved predictions (err_dump.py) and the test labels.  CPU only.

  run5.sh cpu $B/agents/errors/err_analyze.py [--cfg dip_jt,tc_s6,...] [--parts const,decomp,noise,where]
Everything fitted here (constant rotations, time shifts, low-pass corrections) is fitted WITH the test labels: diagnostic ceilings, never methods.
Result: analysis_<cfg>.json next to the printed tables."""
import argparse, itertools, json, math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from err_common import *                                          # noqa: F401,F403

JTS = [SHORT[r] for r in JT]; S6S = [SHORT[r] for r in S6]
CFG = {"dip_jt": (["dip"], JTS, "dip"), "tc_s6": (["tc"], S6S, "amass"), "tc_jt": (["tc"], JTS, "amass"), "dip_s6": (["dip"], S6S, "amass"), "tcfix_s6": (["tcfix"], S6S, "amass"), "tcfix_jt": (["tcfix"], JTS, "amass"),
       "dipall_s6": (["diptrain", "dip"], S6S, "amass"), "diptrain_jt": (["diptrain"], JTS, "dip"), "tcsyn_s6": (["tcsyn"], S6S, "amass"), "val_s6": (["val"], S6S, "amass")}
ap = argparse.ArgumentParser(); ap.add_argument("--cfg", default="dip_jt,tc_s6"); ap.add_argument("--parts", default="const,decomp,noise,where"); ap.add_argument("--variant", default="", help="score predictions of an input variant (err_inputs.py --save) instead: <variant>")
a = ap.parse_args(); torch.set_num_threads(16); torch.set_grad_enabled(False)
T_ = lambda x: x.transpose(-1, -2)
mean_ = lambda v: sum(v) / len(v)


def get(cfg):
    keys, models, tok = CFG[cfg]; L = dict(names=[], subj=[], act=[], G=[], acc=[], ori=[], key=[])
    for key in keys:
        for n, acc, ori, pose in load_seqs(key):
            L["names"].append(n); L["subj"].append(subject_of(key, n)); L["act"].append(activity_of(key, n)); L["G"].append(six.r6d_to_mat(six.target_of(pose).view(-1, 15, 6)))
            L["acc"].append(acc); L["ori"].append(ori); L["key"].append(key)
    P, P6 = {}, {}
    for m in models:
        p6 = []
        for key in keys:
            f = OUT / "preds" / (f"{m}__{key}__{a.variant}.pt" if a.variant else f"{m}__{'tc' if key == 'tcfix' else key}__{tok}.pt")
            if not f.exists():
                p6 = None; break
            d = torch.load(f); p6 += d["pred"] if a.variant else cut_pred(key, d["names"], d["pred"])
        if p6 is not None:
            P6[m] = p6; P[m] = [six.r6d_to_mat(p.view(-1, 15, 6)) for p in p6]
    return L, P, P6


def score(P, G, idx=None):
    e = torch.cat([ang(P[i], G[i]) for i in (range(len(P)) if idx is None else idx)])
    return float(e[:, SIP15].mean()), float((e * W24).sum(1).mean() / 24), e[:, SIP15].mean(0).tolist()


# ------------------------------------------------------------------ 1. constant rotations
def errs(Pl, G): return [ang(p, g) for p, g in zip(Pl, G)]


def summ(El, idx=None):
    e = torch.cat(El if idx is None else [El[i] for i in idx])
    return float(e[:, SIP15].mean()), float((e * W24).sum(1).mean() / 24), e[:, SIP15].mean(0).tolist()


def consts(L, P):
    G, subj = L["G"], L["subj"]; S = len(G); subs = sorted(set(subj)); res = {"schemes": {}, "per_subject": {}, "const": {}}
    rows = {}; persub = {}; Bsub = {}; Bhalf = {}; of = {s: [i for i in range(S) if subj[i] == s] for s in subs}
    for m, Pm in P.items():
        MR = torch.stack([(T_(g) @ p).double().sum(0) for p, g in zip(Pm, G)]); ML = torch.stack([(p @ T_(g)).double().sum(0) for p, g in zip(Pm, G)])
        tot = MR.sum(0); bys = {s: MR[of[s]].sum(0) for s in subs}; bysL = {s: ML[of[s]].sum(0) for s in subs}
        right = {"one constant for the whole test set": [proj(tot).float()] * S, "per subject (own; ceiling)": [proj(bys[subj[i]]).float() for i in range(S)],
                 "per subject, from the OTHER subjects": [proj(tot - bys[subj[i]]).float() for i in range(S)] if len(subs) > 1 else None,
                 "per subject, from its OTHER sequences": [proj(bys[subj[i]] - MR[i]).float() if len(of[subj[i]]) > 1 else torch.eye(3).expand(15, 3, 3) for i in range(S)],
                 "per sequence (own; ceiling)": [proj(MR[i]).float() for i in range(S)]}
        out = {"as scored": errs(Pm, G)}
        for k, Bs in right.items():
            if Bs is not None:
                out[k] = errs([p @ T_(b) for p, b in zip(Pm, Bs)], G)
        half = []
        for p, g in zip(Pm, G):                                   # within a sequence: constants of one half applied to the other half
            h = len(p) // 2; b1 = proj((T_(g[:h]) @ p[:h]).double().sum(0)).float(); b2 = proj((T_(g[h:]) @ p[h:]).double().sum(0)).float()
            half.append(torch.cat([p[:h] @ T_(b2), p[h:] @ T_(b1)]))
        out["per sequence, from its other half"] = errs(half, G)
        # one rotation in the ROOT frame shared by all joints (what a pelvis-sensor offset would do): P ~ C G
        Cs = {s: proj(bysL[s].sum(0)).float() for s in subs}
        out["root-frame rotation per subject (own)"] = errs([T_(Cs[subj[i]]) @ Pm[i] for i in range(S)], G)
        out["root-frame rotation per sequence (own)"] = errs([T_(proj(ML[i].sum(0)).float()) @ Pm[i] for i in range(S)], G)
        out["per joint in the ROOT frame, per subject (own)"] = errs([T_(proj(bysL[subj[i]]).float()) @ Pm[i] for i in range(S)], G)
        both = [None] * S
        for s in subs:                                            # root-frame rotation AND bone-frame constants per subject, alternating
            Pc = torch.cat([Pm[i] for i in of[s]]); Gc = torch.cat([G[i] for i in of[s]]); Bq = torch.eye(3).expand(15, 3, 3)
            for _ in range(4):
                C = proj((Pc @ T_(Bq) @ T_(Gc)).double().sum((0, 1))).float(); Bq = proj((T_(Gc) @ (T_(C) @ Pc)).double().sum(0)).float()
            for i in of[s]:
                both[i] = T_(C) @ Pm[i] @ T_(Bq)
        out["root-frame + bone-frame per subject (own)"] = errs(both, G)
        rows[m] = {k: summ(v) for k, v in out.items()}; Bsub[m] = {s: proj(bys[s]).float() for s in subs}
        Bhalf[m] = {s: (proj(MR[of[s][0::2]].sum(0)).float(), proj(MR[of[s][1::2]].sum(0)).float()) for s in subs if len(of[s]) > 1}
        persub[m] = {s: {k: summ(v, of[s])[0] for k, v in out.items()} | {"frames": sum(len(G[i]) for i in of[s])} for s in subs}
    ms = list(P); print(f"\n  constant rotations (fitted with labels), mean of {len(ms)} models [range of SIP]  -- SIP / angular | hips L R, shoulders L R")
    for k in rows[ms[0]]:
        v = [rows[m][k] for m in ms]; sj = [mean_([x[2][j] for x in v]) for j in range(4)]
        print(f"    {k:48s} {mean_([x[0] for x in v]):6.2f} [{min(x[0] for x in v):.2f}-{max(x[0] for x in v):.2f}] / {mean_([x[1] for x in v]):5.2f} | {sj[0]:5.2f} {sj[1]:5.2f} {sj[2]:5.2f} {sj[3]:5.2f}")
        res["schemes"][k] = {"sip": mean_([x[0] for x in v]), "sip_models": {m: rows[m][k][0] for m in ms}, "ang": mean_([x[1] for x in v]), "sip_joints": sj}
    print("  per subject (SIP, mean over models): frames | as scored | own constants | from other subjects | from its other sequences | per sequence")
    for s in subs:
        r = {k: mean_([persub[m][s][k] for m in ms]) for k in persub[ms[0]][s]}; res["per_subject"][s] = r
        print(f"    {s:6s} {int(r['frames']):7d} | {r['as scored']:6.2f} | {r['per subject (own; ceiling)']:6.2f} | {r.get('per subject, from the OTHER subjects', float('nan')):6.2f} | {r['per subject, from its OTHER sequences']:6.2f} | {r['per sequence (own; ceiling)']:6.2f}")
    # the constants themselves: size per joint, agreement between models, between subjects, between halves of a subject's sequences
    Bbar = {s: proj(sum(Bsub[m][s] for m in ms).double()).float() for s in subs}; I = torch.eye(3).expand(15, 3, 3)
    print("  per-subject constants (mean over models), size in deg per joint: " + " ".join(NAMES15))
    for s in subs:
        sz = ang(Bbar[s], I); rv = rotvec(Bbar[s][SIP15])
        agree = mean_([float(ang(Bsub[m1][s], Bsub[m2][s])[SIP15].mean()) for m1, m2 in itertools.combinations(ms, 2)]) if len(ms) > 1 else float("nan")
        hf = mean_([float(ang(*Bhalf[m][s])[SIP15].mean()) for m in ms]) if s in Bhalf[ms[0]] else float("nan")
        res["const"][s] = {"size_deg": sz.tolist(), "sip_rotvec_deg": rv.tolist(), "between_models_deg": agree, "between_halves_deg": hf}
        print(f"    {s:6s} " + " ".join(f"{v:4.1f}" for v in sz.tolist()) + " | SIP joints as rotation vectors (bone frame): " + "  ".join("[" + ",".join(f"{x:+5.1f}" for x in r) + "]" for r in rv.tolist())
              + f" | models agree to {agree:.1f}, the subject's two halves of sequences to {hf:.1f}")
    if len(subs) > 1:
        print("  distance between subjects' constants at the SIP joints (deg; L hip, R hip, L shoulder, R shoulder | mean):"); res["between_subjects"] = {}
        for s1, s2 in itertools.combinations(subs, 2):
            d = ang(Bbar[s1], Bbar[s2])[SIP15]; res["between_subjects"][f"{s1}-{s2}"] = d.tolist()
            if len(subs) <= 5:
                print(f"    {s1} vs {s2}: " + " ".join(f"{v:5.1f}" for v in d.tolist()) + f" | {float(d.mean()):.1f}")
        allp = torch.tensor(list(res["between_subjects"].values())); sizes = torch.stack([ang(Bbar[s], I)[SIP15] for s in subs])
        print(f"    mean over the {len(allp)} pairs: " + " ".join(f"{v:5.1f}" for v in allp.mean(0).tolist()) + f" | {float(allp.mean()):.1f}   (mean size of a subject's own constant: " + " ".join(f"{v:5.1f}" for v in sizes.mean(0).tolist()) + f" | {float(sizes.mean()):.1f})")
        res["between_subjects_mean"] = float(allp.mean()); res["own_size_mean"] = float(sizes.mean())
    return res


# ------------------------------------------------------------------ 2. mean-square decomposition of the SIP-joint error
BANDS = [0.0, 0.05, 0.2, 1.0, 3.0, 10.0, 30.01]


def decomp(L, P):
    G, subj = L["G"], L["subj"]; S = len(G); subs = sorted(set(subj)); acc = {}
    for m, Pm in P.items():
        e = [rotvec(T_(g[:, SIP15]) @ p[:, SIP15]).double() for p, g in zip(Pm, G)]; N = sum(len(x) for x in e)       # (T,4,3) deg, bone frame
        gm = sum(x.sum(0) for x in e) / N; ms = {s: sum(e[i].sum(0) for i in range(S) if subj[i] == s) / sum(len(e[i]) for i in range(S) if subj[i] == s) for s in subs}
        tot = sum((x ** 2).sum((0, 2)) for x in e) / N                                                                # per joint (4,)
        comp = {"constant of the whole test set": (gm ** 2).sum(-1), "constant per subject": sum(len(e[i]) * ((ms[subj[i]] - gm) ** 2).sum(-1) for i in range(S)) / N,
                "constant per sequence": sum(len(e[i]) * ((e[i].mean(0) - ms[subj[i]]) ** 2).sum(-1) for i in range(S)) / N}
        bands = torch.zeros(len(BANDS) - 1, 4, dtype=torch.double); sip = {k: 0.0 for k in ("as scored", "subject constant removed", "sequence constant removed", "... and everything slower than 0.2 Hz", "... and everything slower than 1 Hz", "... and everything slower than 3 Hz")}
        for i, x in enumerate(e):
            xc = x - x.mean(0); X = torch.fft.fft(xc, dim=0); f = torch.fft.fftfreq(len(x), 1 / 60.0).abs(); pw = (X.abs() ** 2).sum(-1) / len(x)       # (T,4): sums to sum_t |xc|^2
            for b in range(len(BANDS) - 1):
                bands[b] += pw[(f >= BANDS[b]) & (f < BANDS[b + 1])].sum(0)
            sip["as scored"] += float(x.norm(dim=-1).mean(1).sum()); sip["subject constant removed"] += float((x - ms[subj[i]]).norm(dim=-1).mean(1).sum()); sip["sequence constant removed"] += float(xc.norm(dim=-1).mean(1).sum())
            for fc in (0.2, 1.0, 3.0):
                hp = torch.fft.ifft(X * (f >= fc).view(-1, 1, 1).to(X.dtype), dim=0).real; sip[f"... and everything slower than {fc:g} Hz"] += float(hp.norm(dim=-1).mean(1).sum())
        for b in range(len(BANDS) - 1):
            comp[f"within a sequence, {BANDS[b]:g}-{min(BANDS[b + 1], 30):g} Hz"] = bands[b] / N
        ax_tot = sum((x ** 2).sum(0) for x in e) / N; ax_dyn = sum(((x - x.mean(0)) ** 2).sum(0) for x in e) / N                       # (4,3): by bone-frame axis
        acc[m] = ({k: v / tot.sum() for k, v in comp.items()}, tot, {k: v / N for k, v in sip.items()}, {k: (v[:2].sum() / tot[:2].sum(), v[2:].sum() / tot[2:].sum()) for k, v in comp.items()}, ax_tot, ax_dyn)
    ms_ = list(acc); res = {"fractions": {}, "sip_after": {}, "rms_deg": float(mean_([acc[m][1].mean().sqrt() for m in ms_]))}
    at = mean_([acc[m][4] for m in ms_]).sqrt(); ad = mean_([acc[m][5] for m in ms_]).sqrt(); res["rms_by_axis"] = at.tolist(); res["rms_by_axis_within_sequence"] = ad.tolist()
    print("  RMS error by axis of the bone's own frame, deg (thighs: x = flexion axis, y = twist about the bone, z = abduction; upper arms: x = twist about the bone, y = the elbow's flexion axis, z = elevation in the T-pose frame)")
    for j, nm in enumerate(("L hip", "R hip", "L shoulder", "R shoulder")):
        print(f"    {nm:11s} as scored x {at[j, 0]:5.2f}  y {at[j, 1]:5.2f}  z {at[j, 2]:5.2f}   | sequence constant removed x {ad[j, 0]:5.2f}  y {ad[j, 1]:5.2f}  z {ad[j, 2]:5.2f}")
    print(f"\n  where the mean-square SIP-joint error sits (rotation-vector error per joint, RMS {res['rms_deg']:.2f} deg; shares add to 100 %; mean of {len(ms_)} models): all four | hips | shoulders")
    for k in acc[ms_[0]][0]:
        fr = mean_([float(acc[m][0][k].sum()) for m in ms_]); fh = mean_([float(acc[m][3][k][0]) for m in ms_]); fs = mean_([float(acc[m][3][k][1]) for m in ms_])
        res["fractions"][k] = {"all": fr, "hips": fh, "shoulders": fs}; print(f"    {k:40s} {100 * fr:5.1f} % | {100 * fh:5.1f} % | {100 * fs:5.1f} %")
    print("  SIP if an oracle removed (rotation-vector approximation, with labels):")
    for k in acc[ms_[0]][2]:
        res["sip_after"][k] = mean_([acc[m][2][k] for m in ms_]); print(f"    {k:44s} {res['sip_after'][k]:6.2f}")
    return res


# ------------------------------------------------------------------ 3. noise floor: model against model
def noise(L, P, P6):
    G, subj = L["G"], L["subj"]; ms = list(P); res = {"pairs": {}, "ensembles": {}}
    if len(ms) < 2:
        return res
    Gc = torch.cat(G); Pc = {m: torch.cat(P[m]) for m in ms}; E = {m: rotvec(T_(Gc[:, SIP15]) @ Pc[m][:, SIP15]).double() for m in ms}
    sid = torch.cat([torch.full((len(g),), sorted(set(subj)).index(s)) for g, s in zip(G, subj)]); Ed = {}
    for m in ms:                                                  # each subject's own constant removed (rotation-vector mean)
        x = E[m].clone()
        for k in sid.unique():
            x[sid == k] -= x[sid == k].mean(0)
        Ed[m] = x
    print("\n  model against model (prediction scored against prediction; SIP / angular deg), and how much of the error two models share")
    print("    pair | SIP error of each vs labels | A vs B: SIP / angular | shared share of the mean-square SIP-joint error: all, with subject constants removed")
    for m1, m2 in itertools.combinations(ms, 2):
        s, an = sip_ang(Pc[m1], Pc[m2]); c = lambda X: float((X[m1] * X[m2]).sum(-1).mean() / math.sqrt(float((X[m1] ** 2).sum(-1).mean()) * float((X[m2] ** 2).sum(-1).mean())))
        r = {"sip_ab": float(s.mean()), "ang_ab": float(an.mean()), "sip_a": score(P[m1], G)[0], "sip_b": score(P[m2], G)[0], "shared": c(E), "shared_dynamic": c(Ed),
             "rms_a": math.sqrt(float((E[m1] ** 2).sum(-1).mean())), "rms_diff": math.sqrt(float(((E[m1] - E[m2]) ** 2).sum(-1).mean()))}
        res["pairs"][f"{m1}|{m2}"] = r; print(f"    {m1:13s} vs {m2:13s} | {r['sip_a']:5.2f} {r['sip_b']:5.2f} | {r['sip_ab']:5.2f} / {r['ang_ab']:5.2f} | {100 * r['shared']:5.1f} % , {100 * r['shared_dynamic']:5.1f} %")
    print("    ensembles (6D outputs averaged): members -> SIP / angular (mean over the combinations; best single for reference)")
    for K in range(1, len(ms) + 1):
        out = []
        for comb in itertools.combinations(ms, K):
            Pe = [six.r6d_to_mat(sum(P6[m][i] for m in comb).div(K).view(-1, 15, 6)) for i in range(len(G))]; out.append(score(Pe, G)[:2] + (comb,))
        res["ensembles"][K] = {"sip": mean_([o[0] for o in out]), "ang": mean_([o[1] for o in out]), "min": min(o[0] for o in out), "max": max(o[0] for o in out), "each": {"+".join(o[2]): o[0] for o in out}}
        print(f"      {K} member(s): {res['ensembles'][K]['sip']:.3f} / {res['ensembles'][K]['ang']:.3f}   [{res['ensembles'][K]['min']:.3f} - {res['ensembles'][K]['max']:.3f}]")
    # mean-square view: MS(K members) = shared + individual / K  ->  the limit of an infinite ensemble of such models
    msq = lambda comb: float((sum(E[m] for m in comb) / len(comb)).pow(2).sum(-1).mean())
    m1 = mean_([msq((m,)) for m in ms]); m2 = mean_([msq(c) for c in itertools.combinations(ms, 2)]); ind = 2 * (m1 - m2); res["ms_single"] = m1; res["ms_individual"] = ind; res["ms_shared"] = m1 - ind
    s1 = res["ensembles"][1]["sip"]; res["sip_limit_estimate"] = s1 * math.sqrt(max(m1 - ind, 0) / m1)
    print(f"    mean-square SIP-joint error of one model {m1:.1f} deg^2 = shared {m1 - ind:.1f} ({100 * (m1 - ind) / m1:.1f} %) + individual {ind:.1f} ({100 * ind / m1:.1f} %);"
          f" an infinite ensemble of such models would be near SIP {res['sip_limit_estimate']:.2f} (single {s1:.2f})")
    return res


# ------------------------------------------------------------------ 4. where and when
def runs_of(mask):
    """Lengths of the runs of True in a 1-D bool tensor."""
    d = torch.diff(torch.cat([torch.tensor([0]), mask.int(), torch.tensor([0])])); return (torch.nonzero(d == -1).flatten() - torch.nonzero(d == 1).flatten())


def binned(x, y, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (x >= lo) & (x < hi); out.append((lo, hi, float(k.float().mean()), float(y[k].mean()) if k.any() else float("nan")))
    return out


def where(L, P):
    G, subj, act, names = L["G"], L["subj"], L["act"], L["names"]; ms = list(P); S = len(G); res = {}
    Eseq = [mean_([ang(P[m][i], G[i]) for m in ms]) for i in range(S)]; E = torch.cat(Eseq); sipf = E[:, SIP15].mean(1); N = len(E)          # per-frame errors, mean over models (not an ensemble)
    seqid = torch.cat([torch.full((len(g),), i) for i, g in enumerate(G)])
    print(f"\n  error per joint (deg, mean of {len(ms)} models): " + "  ".join(f"{n} {v:.1f}" for n, v in zip(NAMES15, E.mean(0).tolist()))); res["per_joint"] = dict(zip(NAMES15, E.mean(0).tolist()))
    # swing (direction of the bone) against twist (about the bone) at the SIP joints
    off = six.rest_offsets(); axes = torch.nn.functional.normalize(off[[4, 5, 18, 19]], dim=-1); sw, tw = torch.zeros(4), torch.zeros(4)
    for m in ms:
        Pc, Gc = torch.cat(P[m])[:, SIP15], torch.cat(G)[:, SIP15]; dp, dg = Pc @ axes.unsqueeze(-1), Gc @ axes.unsqueeze(-1)
        sw += torch.rad2deg(torch.acos((dp * dg).sum((-1, -2)).clamp(-1, 1))).mean(0) / len(ms); Er = T_(Gc) @ Pc
        v = torch.stack([Er[..., 2, 1] - Er[..., 1, 2], Er[..., 0, 2] - Er[..., 2, 0], Er[..., 1, 0] - Er[..., 0, 1]], -1)
        tw += torch.rad2deg(2 * torch.atan2((v * axes).sum(-1), 1 + Er.diagonal(dim1=-2, dim2=-1).sum(-1))).abs().mean(0) / len(ms)
    res["swing"] = sw.tolist(); res["twist"] = tw.tolist()
    print("  SIP joints (L hip, R hip, L shoulder, R shoulder): total " + " ".join(f"{v:5.2f}" for v in E[:, SIP15].mean(0).tolist()) + " | bone direction (swing) " + " ".join(f"{v:5.2f}" for v in sw.tolist()) + " | twist about the bone " + " ".join(f"{v:5.2f}" for v in tw.tolist()))
    print("  per sequence: SIP | hips | shoulders   (frames)"); res["per_sequence"] = {}
    for i in range(S):
        e = Eseq[i]; res["per_sequence"][names[i]] = {"sip": float(e[:, SIP15].mean()), "hips": float(e[:, SIP15[:2]].mean()), "shoulders": float(e[:, SIP15[2:]].mean()), "frames": len(e), "subject": subj[i], "activity": act[i]}
        if S <= 60:
            print(f"    {names[i]:28s} {float(e[:, SIP15].mean()):6.2f} | {float(e[:, SIP15[:2]].mean()):6.2f} | {float(e[:, SIP15[2:]].mean()):6.2f}   ({len(e)})")
    for lab, key in (("subject", subj), ("activity", act)):
        res[f"per_{lab}"] = {}
        for k in sorted(set(key)):
            e = torch.cat([Eseq[i] for i in range(S) if key[i] == k]); res[f"per_{lab}"][k] = {"sip": float(e[:, SIP15].mean()), "hips": float(e[:, SIP15[:2]].mean()), "shoulders": float(e[:, SIP15[2:]].mean()), "ang": float((e * W24).sum(1).mean() / 24), "share_of_frames": len(e) / N, "share_of_sip_error": float(e[:, SIP15].mean(1).sum() / sipf.sum())}
        print(f"  per {lab}: " + "  ".join(f"{k} {v['sip']:.2f} (hips {v['hips']:.1f}, shoulders {v['shoulders']:.1f}; {100 * v['share_of_frames']:.0f} % of frames, {100 * v['share_of_sip_error']:.0f} % of error)" for k, v in res[f"per_{lab}"].items()))
    # covariates per frame: speed of the labelled SIP bones, size of the measured accelerations, pose
    box = lambda v, n=7: torch.nn.functional.avg_pool1d(torch.nn.functional.pad(v.view(1, 1, -1), (n // 2, n // 2), mode="replicate"), n, 1).flatten()
    speed, accm, hipflex, kneeflex, elev, elbow = [], [], [], [], [], []
    for i in range(S):
        g = G[i]; sp = torch.zeros(len(g)); sp[1:] = ang(g[1:, SIP15], g[:-1, SIP15]).mean(1) * 60; sp[0] = sp[1] if len(g) > 1 else 0; speed.append(box(sp))
        accm.append(box((L["acc"][i][:, :5] - L["acc"][i][:, 5:]).norm(dim=-1).mean(1)))
        hipflex.append(ang(g[:, [0, 1]], torch.eye(3).expand(len(g), 2, 3, 3))); kneeflex.append(ang(g[:, [0, 1]], g[:, [3, 4]]))
        d = (g[:, [11, 12]] @ axes[2:].unsqueeze(-1)).squeeze(-1); elev.append(torch.rad2deg(torch.acos((-d[..., 1]).clamp(-1, 1)))); elbow.append(ang(g[:, [11, 12]], g[:, [13, 14]]))
    speed, accm = torch.cat(speed), torch.cat(accm); hipflex, kneeflex, elev, elbow = (torch.cat(v) for v in (hipflex, kneeflex, elev, elbow)); res["by"] = {}
    for lab, x in (("speed of the labelled SIP bones (deg/s)", speed), ("measured leaf-minus-pelvis acceleration (m/s^2)", accm)):
        q = torch.quantile(x, torch.linspace(0, 1, 11)); q[-1] += 1e-6; b = binned(x, sipf, q.tolist()); res["by"][lab] = b
        print(f"  SIP by decile of {lab}: " + "  ".join(f"<{hi:.1f}: {v:.2f}" for _, hi, _, v in b))
    hip_e, sh_e = E[:, SIP15[:2]], E[:, SIP15[2:]]
    for lab, x, y, edges in (("hip error by the thigh's rotation from the rest pose (deg)", hipflex, hip_e, [0, 10, 20, 40, 70, 110, 181]), ("hip error by knee flexion (deg)", kneeflex, hip_e, [0, 10, 20, 40, 70, 110, 181]),
                             ("shoulder error by arm elevation from hanging (deg)", elev, sh_e, [0, 20, 45, 75, 105, 181]), ("shoulder error by elbow flexion (deg)", elbow, sh_e, [0, 15, 30, 60, 90, 181])):
        b = binned(x.flatten(), y.flatten(), edges); res["by"][lab] = b
        print(f"  {lab}: " + "  ".join(f"{lo:g}-{hi:g}: {v:.2f} ({100 * fr:.0f} %)" for lo, hi, fr, v in b))
    # concentration
    srt = torch.sort(sipf, descending=True).values; cs = srt.cumsum(0) / srt.sum(); res["concentration"] = {f"top {int(100 * p)} %": float(cs[int(p * N) - 1]) for p in (0.01, 0.05, 0.1, 0.2, 0.5)}
    thr = float(srt[int(0.1 * N)]); top = sipf >= thr; res["concentration"]["threshold_top10"] = thr; res["concentration"]["sip_of_other_90"] = float(sipf[~top].mean()); res["concentration"]["sip_median"] = float(sipf.median())
    print("  concentration: share of the summed SIP error carried by the worst frames: " + "  ".join(f"{k} -> {100 * v:.1f} %" for k, v in res["concentration"].items() if k.startswith("top"))
          + f"; worst 10 % are frames above {thr:.1f} deg, the other 90 % average {float(sipf[~top].mean()):.2f}, median frame {float(sipf.median()):.2f}")
    rl = torch.cat([runs_of(top[seqid == i]) for i in range(S)]).float(); res["concentration"]["episodes"] = {"n": len(rl), "median_s": float(rl.median() / 60), "mean_s": float(rl.mean() / 60), "share_in_runs_1s": float(rl[rl >= 60].sum() / rl.sum()), "share_in_runs_3s": float(rl[rl >= 180].sum() / rl.sum())}
    print(f"    the worst 10 % come as {len(rl)} episodes, median {float(rl.median() / 60):.2f} s, mean {float(rl.mean() / 60):.2f} s; {100 * float(rl[rl >= 60].sum() / rl.sum()):.0f} % of those frames lie in episodes of 1 s or longer, {100 * float(rl[rl >= 180].sum() / rl.sum()):.0f} % in 3 s or longer")
    print(f"    in the worst 10 %: hips {float(hip_e[top].mean()):.1f} (all frames {float(hip_e.mean()):.1f}), shoulders {float(sh_e[top].mean()):.1f} (all {float(sh_e.mean()):.1f}); speed {float(speed[top].mean()):.0f} deg/s (all {float(speed.mean()):.0f}); by activity: "
          + "  ".join(f"{k} {100 * float(top[torch.cat([torch.full((len(G[i]),), act[i] == k) for i in range(S)])].float().mean()):.0f} %" for k in sorted(set(act))) + "; by subject: "
          + "  ".join(f"{k} {100 * float(top[torch.cat([torch.full((len(G[i]),), subj[i] == k) for i in range(S)])].float().mean()):.0f} %" for k in sorted(set(subj))))
    res["concentration"]["top10_hips"] = float(hip_e[top].mean()); res["concentration"]["top10_shoulders"] = float(sh_e[top].mean())
    # autocorrelation of the SIP-joint error vector within a sequence (sequence mean removed)
    lags = [6, 30, 60, 120, 300, 600, 1800]; num = {l: 0.0 for l in lags}; den = {l: 0.0 for l in lags}
    for i in range(S):
        x = mean_([rotvec(T_(G[i][:, SIP15]) @ P[m][i][:, SIP15]) for m in ms]).flatten(1); x = x - x.mean(0)
        for l in lags:
            if len(x) > l + 60:
                num[l] += float((x[l:] * x[:-l]).sum()); den[l] += float((x ** 2).sum()) * (len(x) - l) / len(x)
    res["autocorr"] = {f"{l / 60:g} s": num[l] / max(den[l], 1e-9) for l in lags}
    print("  autocorrelation of the SIP-joint error within a sequence (mean removed): " + "  ".join(f"{k}: {v:.2f}" for k, v in res["autocorr"].items()))
    # time shift between prediction and label
    ks = list(range(-10, 11)); tab = torch.zeros(S, len(ks)); cnt = torch.tensor([max(len(g) - 20, 0) if len(g) > 60 else 0 for g in G]).float()
    for i in range(S):
        n = len(G[i])
        if n <= 60:
            continue
        for c, k in enumerate(ks):
            tab[i, c] = mean_([float(ang(P[m][i][10 + k:n - 10 + k, SIP15], G[i][10:n - 10, SIP15]).mean()) for m in ms])
    glob = (tab * cnt[:, None]).sum(0) / cnt.sum(); best = tab.argmin(1); kb = int(glob.argmin())
    res["lag"] = {"global_curve": dict(zip(ks, glob.tolist())), "best_global_shift_frames": ks[kb], "sip_at_0": float(glob[ks.index(0)]), "sip_at_best_global": float(glob[kb]),
                  "sip_per_sequence_best": float((tab.min(1).values * cnt).sum() / cnt.sum()), "per_sequence_best_frames": {names[i]: ks[int(best[i])] for i in range(S)}}
    print(f"  time shift (prediction taken k frames later than the label): SIP at 0 = {res['lag']['sip_at_0']:.3f}; best single shift {ks[kb]:+d} frames -> {float(glob[kb]):.3f}; best shift per sequence -> {res['lag']['sip_per_sequence_best']:.3f} (ceiling);"
          f" per-sequence best shifts: " + " ".join(f"{ks[int(b)]:+d}" for b in best))
    return res


for cfg in a.cfg.split(","):
    L, P, P6 = get(cfg)
    if not P:
        print(f"== {cfg}: no predictions found"); continue
    print(f"\n==================== {cfg}{' variant ' + a.variant if a.variant else ''}: {len(L['G'])} sequences, {sum(len(g) for g in L['G'])} frames, subjects {sorted(set(L['subj']))[:12]}, models {list(P)}")
    for m in P:
        s = score(P[m], L["G"]); print(f"  {m:14s} SIP {s[0]:.3f} angular {s[1]:.3f}")
    R = {"models": {m: score(P[m], L["G"])[:2] for m in P}}
    for part, fn in (("const", lambda: consts(L, P)), ("decomp", lambda: decomp(L, P)), ("noise", lambda: noise(L, P, P6)), ("where", lambda: where(L, P))):
        if part in a.parts.split(","):
            R[part] = fn()
    f = OUT / f"analysis_{cfg}{'_' + a.variant if a.variant else ''}.json"; old = json.loads(f.read_text()) if f.exists() else {}; old.update(R); f.write_text(json.dumps(old, indent=1))
print("ERR ANALYZE DONE", flush=True)
