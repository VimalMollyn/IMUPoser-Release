"""6-IMU study, test-time levers, part 2 (imported by tt.py): mounting calibration without labels, its label-based reference,
and the runs on the report sets.

Label-free calibration ("self-consistency"): the checkpoints were trained with a random twist of the four limb sensors about the
limb's axis, so they predict the bone without trusting the sensor's twist.  For one subject, the mean rotation between the
predicted bone and the measured sensor orientation (both relative to the pelvis sensor) over all of the subject's recordings
estimates how the sensor sits on the bone; its inverse is applied to the sensor data and the model is run again.
"""
import collections, itertools, json, math, os, time
from pathlib import Path
import torch
import tt
from tt import six, log

LIMB_AXIS = [0, 0, 1, 1]                                            # twist axis in the sensor frame: x for the forearms, y for the lower legs


def variant(tag, base="u30"): return base + (f"+rot={tag}" if tag else "")


def save_rots(setname, tag, rots):
    f = tt.rot_file(setname, tag); f.parent.mkdir(parents=True, exist_ok=True); torch.save(rots, str(f) + ".tmp"); os.replace(str(f) + ".tmp", f)


def eye_rots(seqs): return {s: torch.eye(3).repeat(6, 1, 1) for s in sorted({q[1] for q in seqs})}


def make_inj(setname, seqs, sd_deg=10.0, seed=0):
    """Known twists for the recovery test: per subject and limb sensor an angle ~ N(0, sd) about the limb axis.  -> tag, {subject: [4 angles deg]}"""
    g = torch.Generator().manual_seed(seed); rots = {}; ang = {}
    for s in sorted({q[1] for q in seqs}):
        th = torch.randn(4, generator=g) * sd_deg; R = torch.eye(3).repeat(6, 1, 1)
        for i in range(4):
            R[i] = tt.rot_axis(LIMB_AXIS[i], torch.deg2rad(th[i]))
        rots[s] = R; ang[s] = th.tolist()
    save_rots(setname, "inj", rots)
    return "inj", ang


def estimate(seqs, R, cur, mode):
    """R (N,15,3,3): predictions made on the inputs corrected by cur {subject: (6,3,3)}.  -> new corrections, {subject: estimated angle per sensor (deg; signed twist in twist mode)}"""
    S = collections.defaultdict(lambda: torch.zeros(5, 3, 3, dtype=torch.float64)); o = 0
    for name, subj, acc, ori, pose in seqs:
        n = len(ori); oc = ori @ cur[subj]; Mrel = oc[:, 5:].transpose(-1, -2) @ oc[:, :5]
        S[subj] += (R[o:o + n, tt.SENS_I].transpose(-1, -2) @ Mrel).double().sum(0); o += n
    new, est = {}, {}
    for subj, Sm in S.items():
        C = cur[subj].clone(); e = []
        for s in range(5):
            if mode == "twist":
                if s < 4:
                    th = tt.twist_of(Sm[s], LIMB_AXIS[s]); C[s] = C[s] @ tt.rot_axis(LIMB_AXIS[s], th.float()).t(); e.append(math.degrees(float(th)))
                else:
                    e.append(0.0)
            else:
                D = tt.proj_svd(Sm[s]).float(); C[s] = C[s] @ D.t(); e.append(float(tt.angle_of(D)))
        new[subj] = C; est[subj] = e
    return new, est


def selfcal(setname, seqs, est_runs, mode, rounds, name, base_tag="", bs=128):
    """-> tags after each round, estimates per round.  The rotation file of a tag holds base rotation x corrections so far."""
    cur = torch.load(tt.rot_file(setname, base_tag)) if base_tag else eye_rots(seqs); tag = base_tag; tags = []; hist = []
    for r in range(1, rounds + 1):
        tt.ensure(setname, est_runs, [variant(tag)], bs, seqs); R = tt.mean_rot(setname, [(run, variant(tag)) for run in est_runs])
        cur, est = estimate(seqs, R, cur, mode); tag = (base_tag + "." if base_tag else "") + f"sc{mode[0]}_{name}_r{r}"; save_rots(setname, tag, cur); tags.append(tag); hist.append(est)
    return tags, hist


def exp_sel_cal_jt(a):
    """The chosen calibration, estimated and scored with three joint-trained models on the held-out Xsens set as recorded.  --arg mode,rounds,est"""
    mode, rounds, est = a.arg.split(","); rounds = int(rounds); runs = [tt.RUN[r] for r in (a.runs or "jt_d512x8_BER_90k_s2,jt_d384x6_BE_360k,jt_d768x8_BER_90k").split(",")]
    setname = "xs"; seqs = tt.load_set(setname); Rt = tt.targets(setname, seqs); tt.ensure(setname, runs, ["u30"], a.bs, seqs); res = {}
    base = {r: tt.quick(tt.pred(setname, r, "u30"), Rt) for r in runs}
    if est == "ens":
        tags = {r: selfcal(setname, seqs, runs, mode, rounds, "ensjt3", "", a.bs)[0][-1] for r in runs[:1]}; tags = {r: tags[runs[0]] for r in runs}
    else:
        tags = {r: selfcal(setname, seqs, [r], mode, rounds, tt.SHORT[r], "", a.bs)[0][-1] for r in runs}
    for r in runs:
        tt.ensure(setname, [r], [variant(tags[r])], a.bs, seqs); q = tt.quick(tt.pred(setname, r, variant(tags[r])), Rt); res[tt.SHORT[r]] = {"base": base[r], "cal": q}
        log(f"xs {tt.SHORT[r]} as recorded {base[r]['sip']:.3f}/{base[r]['ang']:.3f} | calibrated ({mode}, {rounds} rounds, {est}) {q['sip']:.3f}/{q['ang']:.3f}")
    mb = sum(v["base"]["sip"] for v in res.values()) / len(res); mc = sum(v["cal"]["sip"] for v in res.values()) / len(res)
    log(f"== xs joint-trained, mean of {len(res)}: as recorded {mb:.3f}, calibrated {mc:.3f} ({mc - mb:+.3f})"); tt.save("sel_cal_jt", res)


def exp_sel_cal(a):
    """Selection of the label-free calibration: synthetic validation with known twists (best case), DIP-IMU train as recorded and
    with known twists, held-out Xsens as recorded.  Unadapted checkpoints only (--runs, default three of them)."""
    runs = [tt.RUN[r] for r in (a.runs or "s6_d384x6_BE_180k,s6_d384x6_BER_180k_s2,s6_d512x8_BER_90k").split(",")]; res = {}; want = (a.arg or "valp,dipT,xs").split(",")
    grid = {"valp": [("twist", 3), ("full", 2)], "dipT": [("twist", 3), ("full", 2)], "xs": [("twist", 2), ("full", 1)]}
    for setname in want:
        seqs = tt.load_set(setname); Rt = tt.targets(setname, seqs); tt.ensure(setname, runs, ["u30"], a.bs, seqs)
        base = {r: tt.quick(tt.pred(setname, r, "u30"), Rt) for r in runs}
        log(f"== {setname} as recorded: " + " | ".join(f"{tt.SHORT[r]} {base[r]['sip']:.3f}/{base[r]['ang']:.3f}" for r in runs))
        res[f"{setname}|base"] = {tt.SHORT[r]: base[r] for r in runs}
        bw = {r: tt.quick(tt.inject(tt.pred(setname, r, "u30"), seqs, "rep"), Rt) for r in runs}; res[f"{setname}|base_written"] = {tt.SHORT[r]: bw[r] for r in runs}
        log(f"   {setname} as recorded, sensor orientations written into the output: mean ang {sum(bw[r]['ang'] for r in runs) / len(runs):.3f} (model's own {sum(base[r]['ang'] for r in runs) / len(runs):.3f})")
        cases = [("", None)]
        if setname in ("valp", "dipT"):
            tag, inj = make_inj(setname, seqs); cases.append((tag, inj)); tt.ensure(setname, runs, [variant(tag)], a.bs, seqs)
            bi = {r: tt.quick(tt.pred(setname, r, variant(tag)), Rt) for r in runs}; res[f"{setname}|inj"] = {tt.SHORT[r]: bi[r] for r in runs}; res[f"{setname}|inj_angles"] = inj
            log(f"== {setname} with injected twists (10 deg s.d.), not calibrated: " + " | ".join(f"{tt.SHORT[r]} {bi[r]['sip']:.3f}/{bi[r]['ang']:.3f}" for r in runs))
            injr = torch.load(tt.rot_file(setname, tag)); bw = {r: tt.quick(tt.inject(tt.pred(setname, r, variant(tag)), seqs, "rep", injr), Rt) for r in runs}; res[f"{setname}|inj_written"] = {tt.SHORT[r]: bw[r] for r in runs}
            log(f"   {setname} injected twists, not calibrated, sensor orientations written into the output: mean ang {sum(bw[r]['ang'] for r in runs) / len(runs):.3f} (model's own {sum(bi[r]['ang'] for r in runs) / len(runs):.3f})")
        ref_est = {}
        for base_tag, inj in cases:
            for mode, rounds in grid[setname]:
                for est_name, est_of in [("self", lambda r: [r]), ("ens", lambda r: runs)]:
                    out = {}
                    for r in runs:
                        nm = tt.SHORT[r] if est_name == "self" else "ens" + str(len(runs))
                        if est_name == "ens" and r != runs[0]:
                            tags, hist = out[runs[0]]["tags"], out[runs[0]]["hist"]
                        else:
                            tags, hist = selfcal(setname, seqs, est_of(r), mode, rounds, nm, base_tag, a.bs)
                        tt.ensure(setname, [r], [variant(t) for t in tags], a.bs, seqs)
                        out[r] = {"tags": tags, "hist": hist, "score": [tt.quick(tt.pred(setname, r, variant(t)), Rt) for t in tags],
                                  "written": [tt.quick(tt.inject(tt.pred(setname, r, variant(t)), seqs, "rep", torch.load(tt.rot_file(setname, t))), Rt) for t in tags]}
                    key = f"{setname}|{'inj' if base_tag else 'rec'}|{mode}|{est_name}"; res[key] = {tt.SHORT[r]: {"score": out[r]["score"], "written": out[r]["written"], "est": out[r]["hist"]} for r in runs}
                    for k in range(rounds):
                        ms = sum(out[r]["score"][k]["sip"] for r in runs) / len(runs); ma = sum(out[r]["score"][k]["ang"] for r in runs) / len(runs)
                        b0 = res[f"{setname}|{'inj' if base_tag else 'base'}"]; bs_ = sum(b0[tt.SHORT[r]]["sip"] for r in runs) / len(runs); ba_ = sum(b0[tt.SHORT[r]]["ang"] for r in runs) / len(runs)
                        line = f"   {key} round {k + 1}: mean of {len(runs)} models sip {ms:.3f} ({ms - bs_:+.3f}) ang {ma:.3f} ({ma - ba_:+.3f}); calibrated sensor orientations written into the output: ang {sum(out[r]['written'][k]['ang'] for r in runs) / len(runs):.3f}"
                        # size of the estimates, and recovery of the injected twists
                        tot = {r: [[sum(out[r]["hist"][j][s][i] for j in range(k + 1)) for i in range(5)] for s in sorted(out[r]["hist"][0])] for r in runs} if mode == "twist" else None
                        if mode == "twist":
                            subs = sorted(out[runs[0]]["hist"][0]); flat = torch.tensor([tot[r] for r in runs])[..., :4]      # (runs, subjects, 4) summed twist estimates
                            line += f" | mean |estimated twist| forearms {flat[..., :2].abs().mean():.1f} lower legs {flat[..., 2:].abs().mean():.1f} deg"
                            if base_tag:
                                injt = torch.tensor([inj[s] for s in subs]); d = flat - ref_est[(mode, est_name, k)] ; slope = float((d * injt).sum() / (len(runs) * (injt ** 2).sum())); rms = float((d - injt).pow(2).mean().sqrt())
                                line += f" | recovery of the injected twist: slope {slope:.2f}, residual RMS {rms:.1f} deg (injected RMS {float(injt.pow(2).mean().sqrt()):.1f})"
                            else:
                                ref_est[(mode, est_name, k)] = flat if setname != "valp" else torch.zeros_like(flat)
                        log(line)
            if setname == "valp" and not base_tag:                   # clean synthetic sensors: the reference estimate is zero whatever the model says
                for kk in list(ref_est):
                    ref_est[kk] = torch.zeros_like(ref_est[kk])
        tt.save(f"sel_cal_{setname}", res)


# ------------------------------------------------------------------ label-based reference
def rot_q(q, mode):
    """Parameters -> (6,3,3): mode full: axis-angle (6,3); twist: four angles about the limb axes."""
    if mode == "full":
        K = torch.zeros(6, 3, 3, device=q.device)
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -q[:, 2], q[:, 1], q[:, 2], -q[:, 0], -q[:, 1], q[:, 0]
        return torch.matrix_exp(K)
    return torch.stack([tt.rot_axis(LIMB_AXIS[i], q[i]) for i in range(4)] + [torch.eye(3, device=q.device)] * 2)


def fit_labels(model, T, g, seqs, mode, steps, bs, lr, seed):
    gen = torch.Generator().manual_seed(seed); dev = tt.DEV
    data = [(acc.to(dev), ori.to(dev), six.target_of(pose).to(dev)) for _, _, acc, ori, pose in seqs if len(acc) >= T]
    w = torch.tensor([len(d[0]) - T + 1 for d in data], dtype=torch.float)
    q = torch.zeros((6, 3) if mode == "full" else (4,), device=dev, requires_grad=True); opt = torch.optim.Adam([q], lr=lr)
    for step in range(steps):
        R = rot_q(q, mode); xs, ys = [], []
        for i in torch.multinomial(w, bs, replacement=True, generator=gen).tolist():
            acc, ori, y = data[i]; s = int(torch.randint(0, len(acc) - T + 1, (1,), generator=gen))
            xs.append(six.normalize_input(acc[s:s + T], ori[s:s + T] @ R)); ys.append(y[s:s + T])
        x = torch.stack(xs); p = model(x) if g is None else model(x, torch.full((len(x),), g, dtype=torch.long, device=dev))
        loss = ((p - torch.stack(ys)) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return rot_q(q.detach(), mode).cpu(), torch.rad2deg(q.detach()).cpu().tolist()


def exp_oracle(a):
    """Reference that uses the labels of the scored set: one rotation per sensor per subject fitted through the frozen model on
    the output error (as six_mount_oracle.py).  'fold': fitted on the subject's other sequences (two halves); 'ceil': on all."""
    setname = a.set; runs = [tt.RUN[r] for r in a.runs.split(",")]; seqs = tt.load_set(setname); Rt = tt.targets(setname, seqs); res = {}; steps = int(a.arg or 300)
    by = collections.defaultdict(list)
    for q in seqs:
        by[q[1]].append(q)
    for run in runs:
        tt.ensure(setname, [run], ["u30"], a.bs, seqs); model, cfg, _ = tt.get_model(run); g = six.GROUPS.index(tt.set_tok(run, setname)) if cfg.get("tok") else None; T = cfg["T"]; tags = {}
        for mode in ("twist", "full"):
            fold, ceil, qs = {}, {}, {}
            for sj, ss in sorted(by.items()):
                for k, (tr, te) in enumerate(((ss[0::2], ss[1::2]), (ss[1::2], ss[0::2]))):
                    R, qd = fit_labels(model, T, g, tr, mode, steps, 32, 0.01, k); qs[f"{sj}|fold{k}"] = qd
                    for q in te:
                        fold[q[0]] = R
                R, qd = fit_labels(model, T, g, ss, mode, steps, 32, 0.01, 2); ceil[sj] = R; qs[f"{sj}|ceil"] = qd
                log(f"   {setname} {tt.SHORT[run]} {mode} {sj}: fitted on all of the subject (deg) {[round(v, 1) if not isinstance(v, list) else [round(u, 1) for u in v] for v in qd]}")
            for kind, rots in (("fold", fold), ("ceil", ceil)):
                tag = f"or{mode[0]}_{tt.SHORT[run]}_{kind}"; save_rots(setname, tag, rots); tags[f"{mode}_{kind}"] = tag
            res[f"{setname}|{tt.SHORT[run]}|{mode}|q_deg"] = qs
        del model
        tt.ensure(setname, [run], [variant(t) for t in tags.values()], a.bs, seqs)
        b = tt.quick(tt.pred(setname, run, "u30"), Rt); res[f"{setname}|{tt.SHORT[run]}|base"] = b; line = f"== {setname} {tt.SHORT[run]} as is {b['sip']:.3f}/{b['ang']:.3f}"
        for k, t in tags.items():
            q = tt.quick(tt.pred(setname, run, variant(t)), Rt); res[f"{setname}|{tt.SHORT[run]}|{k}"] = q; line += f" | {k} {q['sip']:.3f}/{q['ang']:.3f}"
        log(line)
    tt.save(f"oracle_{setname}_{a.runs.replace(',', '+')}", res)


# ------------------------------------------------------------------ the report sets, once
def _mean_rows(outs):
    """Mean over members of the evaluator's numbers and of the per-sequence sums (the paired 'average single model')."""
    keys = ("sip", "ang", "pos_cm", "mesh_cm", "jitter"); r = {k: sum(o["r"][k] for o in outs) / len(outs) for k in keys}; r["frames"] = outs[0]["r"]["frames"]
    per = [dict(name=p[0]["name"], subj=p[0]["subj"], **{k: sum(q[k] for q in p) / len(p) for k in ("n", "sip", "ang", "pos", "mesh", "jit", "njit")}) for p in zip(*[o["per"] for o in outs])]
    return {"r": r, "per": per, "members": {k: [o["r"][k] for o in outs] for k in keys}}


def mean_rots(setname, tags):
    """Per subject and sensor, the chordal mean of several rotation files (one calibration per member -> one for the measured orientations)."""
    rs = [torch.load(tt.rot_file(setname, t)) for t in sorted(set(tags))]
    return {s: tt.proj_svd(sum(r[s] for r in rs).double()).float() for s in rs[0]}


def exp_final(a):
    """The report sets, run once.  --arg @file.json: {"name": ..., "tc": {"alone": {...}, "combo": {...}}, "dip": {...}}; each block has
    tta (list of variant suffixes, "" = plain), win (variant base, e.g. "u30"), sigma, inj ("no" / "rep" / "half"), kin ({} or
    {"knee": lam, "elbow": lam}), cal (null or {"mode", "rounds", "est"}).  Levers 6 / 7 use calibrated sensor orientations in the
    combination when cal is set (the chordal mean of the members' calibrations), raw ones in their own 'alone' row."""
    import tt_kin
    cfg = json.loads(Path(a.arg[1:]).read_text()) if a.arg.startswith("@") else json.loads(a.arg); res = {"config": cfg}; tagname = cfg.get("name", "final")
    for setname, fam in (("tc", "tc6"), ("dip", "dip7")):
        al, co = cfg[setname]["alone"], cfg[setname]["combo"]
        seqs = tt.load_set(setname); bnds = tt.bounds(seqs); Rt = tt.targets(setname, seqs); runs = tt.FAM[fam]; rows = collections.OrderedDict(); sidx = tt_kin.subj_index(seqs)
        def score(R):
            r, per = tt.full(R, seqs, mesh=True); return {"r": r, "per": per}
        def single(label, fn):
            rows[label] = _mean_rows([score(fn(r)) for r in runs]); log(f"{setname} {label:40s} (mean of {len(runs)} single models) {tt.fmt(rows[label]['r'])} | sip per member " + " ".join(f"{v:.2f}" for v in rows[label]["members"]["sip"]))
        def ens(label, R):
            rows[label] = score(R); log(f"{setname} {label:40s} {tt.fmt(rows[label]['r'])}")
        def cal_tags(c):
            if not c:
                return {r: "" for r in runs}
            if c["est"] == "ens":
                t = selfcal(setname, seqs, runs, c["mode"], c["rounds"], "ens" + fam, "", a.bs)[0][-1]; return {r: t for r in runs}
            return {r: selfcal(setname, seqs, [r], c["mode"], c["rounds"], tt.SHORT[r], "", a.bs)[0][-1] for r in runs}
        def post(R, c, rots):
            """Smoothing, then the kinematic projection and the sensor orientations (measured, calibrated by rots if given)."""
            R = tt.smooth(R, bnds, c["sigma"])
            if c.get("kin"):
                R = tt_kin.apply_kin(R, tt_kin.sensor_rel(seqs, rots), sidx, **c["kin"])
            return tt.inject(R, seqs, c["inj"], rots)
        tt.ensure(setname, runs, ["u30"], a.bs, seqs)
        single("as is", lambda r: tt.pred(setname, r, "u30"))
        ens(f"ensemble of {len(runs)}", tt.mean_rot(setname, [(r, "u30") for r in runs]))
        P = [tt.pred(setname, r, "u30") for r in runs]; curve = {}
        for k in range(1, len(runs) + 1):
            vals = [tt.quick(tt.cproj(sum(P[i] for i in c)) if k > 1 else P[c[0]], Rt) for c in itertools.combinations(range(len(runs)), k)]
            curve[k] = {"sip": sum(v["sip"] for v in vals) / len(vals), "ang": sum(v["ang"] for v in vals) / len(vals), "sip_min": min(v["sip"] for v in vals), "sip_max": max(v["sip"] for v in vals), "subsets": len(vals)}
            if k <= 2:
                curve[k]["each"] = {"+".join(tt.SHORT[runs[i]] for i in c): {"sip": v["sip"], "ang": v["ang"]} for c, v in zip(itertools.combinations(range(len(runs)), k), vals)}
        res[f"{setname}|curve"] = curve; del P
        log(f"{setname} members -> mean sip / ang over all subsets (min-max sip): " + " ".join(f"{k}:{v['sip']:.3f}/{v['ang']:.3f}({v['sip_min']:.2f}-{v['sip_max']:.2f})" for k, v in curve.items()))
        if setname == "tc":                                          # secondary, flagged: the seven joint-trained checkpoints added
            tt.ensure(setname, tt.DIP7, ["u30"], a.bs, seqs); ens("ensemble of 13 (secondary)", tt.mean_rot(setname, [(r, "u30") for r in tt.TC6 + tt.DIP7]))
        # every lever alone, at the setting chosen on the selection sets
        tv = ["u30" + s for s in al["tta"]]; tt.ensure(setname, runs, tv, a.bs, seqs); single(f"augmentation {al['tta']}", lambda r: tt.mean_rot(setname, [(r, v) for v in tv]))
        tt.ensure(setname, runs, [al["win"]], a.bs, seqs); single(f"windows {al['win']}", lambda r: tt.pred(setname, r, al["win"]))
        single(f"smoothing sigma {al['sigma']}", lambda r: tt.smooth(tt.pred(setname, r, "u30"), bnds, al["sigma"]))
        single(f"sensor orientations ({al['inj']})", lambda r: tt.inject(tt.pred(setname, r, "u30"), seqs, al["inj"]))
        if al.get("kin"):
            Ms = tt_kin.sensor_rel(seqs); single(f"knee / elbow projection {al['kin']}", lambda r: tt_kin.apply_kin(tt.pred(setname, r, "u30"), Ms, sidx, **al["kin"]))
        if al.get("cal"):
            tg = cal_tags(al["cal"]); tt.ensure(setname, runs, sorted({variant(t) for t in tg.values()}), a.bs, seqs)
            res[f"{setname}|cal_rot_deg"] = {tt.SHORT[r]: {s: [float(tt.angle_of(R_)) for R_ in Rs] for s, Rs in torch.load(tt.rot_file(setname, tg[r])).items()} for r in runs}
            log(f"{setname} calibration rotations (deg; L / R forearm, L / R lower leg, head, pelvis), first member: " + " | ".join(f"{s} " + " ".join(f"{v:.1f}" for v in d) for s, d in res[f"{setname}|cal_rot_deg"][tt.SHORT[runs[0]]].items()))
            single(f"calibration {al['cal']}", lambda r: tt.pred(setname, r, variant(tg[r])))
        # the combination: adopted settings only
        tg = cal_tags(co.get("cal")); rots = mean_rots(setname, tg.values()) if co.get("cal") else None
        vs = {r: [variant(tg[r], co["win"] + s) for s in co["tta"]] for r in runs}
        for r in runs:
            tt.ensure(setname, [r], vs[r], a.bs, seqs)
        single("combination without the ensemble", lambda r: post(tt.mean_rot(setname, [(r, v) for v in vs[r]]), co, rots))
        ens("combination", post(tt.mean_rot(setname, [(r, v) for r in runs for v in vs[r]]), co, rots))
        base = rows["as is"]
        for lab, row in rows.items():
            row["subjects"] = tt.by_subject(row["per"])
            if lab != "as is":
                row["vs_single"] = {k: tt.boot(base["per"], row["per"], k) for k in ("sip", "ang", "pos", "mesh")}
                log(f"   {setname} {lab} minus single model, paired over sequences [95 %]: " + " | ".join(f"{k} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in row["vs_single"].items()))
        if "combination" in rows and f"ensemble of {len(runs)}" in rows:
            d = {k: tt.boot(rows[f"ensemble of {len(runs)}"]["per"], rows["combination"]["per"], k) for k in ("sip", "ang", "pos", "mesh")}; rows["combination"]["vs_ensemble"] = d
            log(f"   {setname} combination minus plain ensemble [95 %]: " + " | ".join(f"{k} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in d.items()))
        for lab in ("as is", f"ensemble of {len(runs)}", "combination"):
            log(f"   {setname} {lab} per subject: " + " | ".join(f"{s} {tt.fmt(v)}" for s, v in rows[lab]["subjects"].items()))
        res[setname] = rows
    tt.save(tagname, res)


def exp_sel_robust(a):
    """Amendment 4: levers that write sensor orientations into the output, on DIP-IMU train with the injected twists.
    --arg JSON {"cal": null or {"mode", "rounds", "est"}, "fams": ["tc6", "dip7"]}"""
    import tt_kin
    c = json.loads(Path(a.arg[1:]).read_text()) if a.arg.startswith("@") else json.loads(a.arg); setname = "dipT"; seqs = tt.load_set(setname); Rt = tt.targets(setname, seqs); sidx = tt_kin.subj_index(seqs); res = {}
    for fam in c.get("fams", ["tc6", "dip7"]):
        runs = tt.FAM[fam]; cal = c.get("cal")
        if cal and cal["est"] == "ens":
            t = selfcal(setname, seqs, runs, cal["mode"], cal["rounds"], "ens" + fam, "inj", a.bs)[0][-1]; tags = {r: t for r in runs}
        elif cal:
            tags = {r: selfcal(setname, seqs, [r], cal["mode"], cal["rounds"], tt.SHORT[r], "inj", a.bs)[0][-1] for r in runs}
        else:
            tags = {r: "inj" for r in runs}
        tt.ensure(setname, runs, ["u30+rot=inj"] + sorted({variant(t) for t in tags.values()}), a.bs, seqs)
        rots = mean_rots(setname, tags.values()); Ms = tt_kin.sensor_rel(seqs, rots)
        E0 = tt.mean_rot(setname, [(r, "u30+rot=inj") for r in runs]); E = tt.mean_rot(setname, [(r, variant(tags[r])) for r in runs])
        rows = {"injected, raw": E0, "injected, calibrated" if cal else "injected (no calibration)": E}
        for lab, kw in (("knee 0.5", dict(knee=0.5)), ("knee 1.0", dict(knee=1.0)), ("elbow 0.5", dict(elbow=0.5))):
            rows[lab] = tt_kin.apply_kin(E, Ms, sidx, **kw)
        for lab, kw in (("rebase legs 0.5", dict(legs=0.5)), ("rebase arms 0.5", dict(arms=0.5))):
            rows[lab] = tt_kin.rebase(E, Ms, **kw)
        rows["inject rep"] = tt.inject(E, seqs, "rep", rots); rows["inject half"] = tt.inject(E, seqs, "half", rots)
        for lab, R in rows.items():
            q = tt.quick(R, Rt); res[f"{fam}|{lab}"] = q; log(f"== dipT injected twists, {fam} ensemble, {lab:28s}: sip {q['sip']:.3f} ang {q['ang']:.3f}")
    tt.save("sel_robust" + ("_cal" if c.get("cal") else "_raw"), res)
