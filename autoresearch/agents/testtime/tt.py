"""6-IMU study, test-time levers on finished checkpoints (no training): ensembles, test-time augmentation, windowing, output
smoothing, label-free mounting calibration, sensor orientations written into the output.  Protocol: PROTOCOL.md; results: REPORT.md.

Runs on fig3 from $REPO with the repository's interpreter (see job.sh).  Predictions of every (set, checkpoint, variant) are
cached as root-relative rotations of the 15 predicted joints, so that combinations cost no model passes.

  variant = <kind><stride>[+m][+y<deg>][+rot=<tag>]
     kind u: overlapping windows averaged with equal weights in 6D (the evaluator's scheme at stride 30)
          h: Hann weights     c: centre-only (each frame from the window in which it is central)
          m: equal weights, rotation matrices averaged and projected
     +m: left-right mirrored input, prediction mirrored back     +y<deg>: heading turned about gravity
     +rot=<tag>: sensor orientations multiplied on the right by the per-subject rotations in cache/rot/<set>__<tag>.pt
"""
import argparse, collections, glob, importlib.util, itertools, json, math, os, sys, time
from pathlib import Path
import torch

B = Path(os.environ.get("B", "/mnt/mx500-2/vimal_imuposer")); J = B / "imuposer_data"; DATA = J / "six60"; CK = J / "ckpt_six"
OUT = B / "agents" / "testtime"; CACHE = OUT / "cache"; RES = OUT / "results"
REPO = Path(os.environ.get("REPO", str(B / "IMUPoser-Release")))
_spec = importlib.util.spec_from_file_location("six", str(REPO / "scripts" / "2. Train" / "six_imu.py")); six = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(six)

TC6 = ["s6_d384x6_noTC_AXdirBE_tok_mounttw10_180k", "s6_d384x6_noTC_AXdirBE_tok_mounttw10_180k_s2", "s6_d384x6_noTC_AXdirBER_tok_mounttw10_180k",
       "s6_d384x6_noTC_AXdirBER_tok_mounttw10_180k_s2", "s6_d512x8_noTC_AXdirBER_tok_mounttw10_90k", "s6_d512x8_noTC_AXdirBER_tok_mounttw10_90k_s2"]
DIP7 = ["jt_d512x8_noTC_AXdirBER_tok_mounttw10_90k", "jt_d512x8_noTC_AXdirBER_tok_mounttw10_90k_s2", "jt_d768x8_noTC_AXdirBER_tok_mounttw10_90k",
        "jt_d768x8_noTC_AXdirBER_tok_mounttw10_90k_s2", "jt_d384x6_noTC_AXdirBE_tok_mounttw10_360k", "jt_d384x6_noTC_AXdirBER_tok_mounttw10_180k",
        "jt_d384x6_noTC_AXdirBER_tok_mounttw10_180k_s2"]
SHORT = {r: r.replace("_noTC_AXdir", "_").replace("_tok_mounttw10", "") for r in TC6 + DIP7}       # e.g. s6_d384x6_BE_180k_s2
RUN = {v: k for k, v in SHORT.items()}
FAM = {"tc6": TC6, "dip7": DIP7, "all13": TC6 + DIP7}
RI = {j: i for i, j in enumerate(six.REDUCED)}
SIP_I = [RI[j] for j in six.SIP_J]
ANG_W = torch.tensor([3.0 if j in (4, 5, 18, 19) else 1.0 for j in six.REDUCED])       # knees / elbows also stand for ankle + foot / wrist + hand in the evaluator's 24-joint mean
SENS_J = [18, 19, 4, 5, 15]; SENS_I = [RI[j] for j in SENS_J]                           # bones of the five leaf sensors (L / R forearm, L / R lower leg, head)
SENS_N = ["L forearm", "R forearm", "L lower leg", "R lower leg", "head", "pelvis"]
S_MIR = torch.diag(torch.tensor([-1.0, 1.0, 1.0])); S_PERM = [1, 0, 3, 2, 4, 5]
_JM = {1: 2, 2: 1, 4: 5, 5: 4, 13: 14, 14: 13, 16: 17, 17: 16, 18: 19, 19: 18}
J_PERM = [RI[_JM.get(j, j)] for j in six.REDUCED]
DEV = None


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ------------------------------------------------------------------ rotations
def proj(Msum):
    """Nearest rotation to (...,3,3) matrices (sums of rotations): the chordal mean.  Newton iteration for the polar factor."""
    X = Msum / Msum.flatten(-2).norm(dim=-1).clamp_min(1e-12)[..., None, None] * math.sqrt(3.0)
    for _ in range(12):
        a, b, c = X[..., 0], X[..., 1], X[..., 2]
        cof = torch.stack([torch.cross(b, c, dim=-1), torch.cross(c, a, dim=-1), torch.cross(a, b, dim=-1)], -1)
        det = (a * cof[..., 0]).sum(-1)
        X = 0.5 * (X + cof / det[..., None, None])
    return X


def proj_svd(Msum):
    U, _, Vt = torch.linalg.svd(Msum); d = torch.det(U @ Vt)
    return U @ torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1)) @ Vt


def gchunks(fn, *tensors, size=120000):
    """fn on the compute device in chunks of frames; inputs and result stay on the CPU (the Xsens selection set is 840,000 frames)."""
    return torch.cat([fn(*[t[s:s + size].to(DEV) for t in tensors]).cpu() for s in range(0, len(tensors[0]), size)])


def cproj(Msum): return gchunks(proj, Msum)


def rot_axis(axis, th):
    """Rotation by angles th (tensor, radians) about coordinate axis 0 / 1 / 2 -> (...,3,3)."""
    c, s = torch.cos(th), torch.sin(th); R = torch.zeros(*th.shape, 3, 3, dtype=th.dtype, device=th.device); i, j, k = axis, (axis + 1) % 3, (axis + 2) % 3
    R[..., i, i] = 1; R[..., j, j] = c; R[..., k, k] = c; R[..., k, j] = s; R[..., j, k] = -s
    return R


def twist_of(S, axis):
    """Angle (rad) of the rotation about a coordinate axis closest (least squares) to the summed matrix S (3,3)."""
    i, j, k = axis, (axis + 1) % 3, (axis + 2) % 3
    return torch.atan2(S[..., k, j] - S[..., j, k], S[..., j, j] + S[..., k, k])


def angle_of(R):
    return torch.rad2deg(torch.acos(((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1) / 2).clamp(-1, 1)))


def to6(R): return six.mat_to_r6d(R).flatten(-2) if R.dim() == 4 else six.mat_to_r6d(R)


# ------------------------------------------------------------------ data
def load_set(name):
    """-> list of (name, subject, acc (T,6,3), ori (T,6,3,3), pose (T,24,3))."""
    c = CACHE / f"set_{name}.pt"
    if c.exists():
        return torch.load(c)
    out = []
    if name in ("tc", "dip", "dipT"):
        f = {"tc": "totalcapture.pt", "dip": "dip_test.pt", "dipT": "dip_train.pt"}[name]
        for n, acc, ori, pose in six.load_files([str(DATA / f)]):
            out.append((n, n.split("/")[1].split("_")[0] if name == "tc" else n.split("/")[1], acc, ori, pose))
    elif name in ("val", "valp"):                                    # valp: the first 120 sequences as 12 pseudo-subjects (calibration recovery test)
        for i, (n, acc, ori, pose) in enumerate(torch.load(DATA / "val_275970d5.pt")):
            if name == "val" or i < 120:
                out.append((n, "val" if name == "val" else f"p{i // 10:02d}", acc.float(), ori.float(), pose.float()))
    elif name == "xs":
        pats = ["xsens_andy/Participant_909__*.pt", "xsens_andy/Participant_9266__*.pt", "xsens_andy/Participant_9875__*.pt", "xsens_virginia/mvnx-dataset__W*.pt", "xsens_emokine/*.pt"]
        for pat in pats:
            for p in sorted(glob.glob(str(DATA / pat))):
                d = torch.load(p)
                for i in range(len(d["pose"])):
                    acc, ori, pose = d["acc"][i].float(), d["ori"][i].float(), d["pose"][i].float(); st = Path(p).stem
                    if "virginia" in pat:
                        s0 = len(acc) // 3; acc, ori, pose = acc[s0:s0 + 18000].clone(), ori[s0:s0 + 18000].clone(), pose[s0:s0 + 18000].clone(); sj = "va_" + st.split("__")[1].split("_")[0]
                    elif "andy" in pat:
                        sj = "andy_" + st.split("__")[0].split("_")[1]
                    else:
                        sj = "emokine"
                    out.append((f"{st}/{d['names'][i]}", sj, acc, ori, pose))
    else:
        raise SystemExit(f"unknown set {name}")
    CACHE.mkdir(parents=True, exist_ok=True)
    if name == "xs":
        torch.save(out, str(c) + ".tmp"); os.replace(str(c) + ".tmp", c)
    return out


_TGT = {}


def targets(name, seqs):
    """Root-relative label rotations of the 15 predicted joints, all sequences concatenated (N,15,3,3), on the CPU."""
    if name not in _TGT:
        _TGT[name] = torch.cat([six.r6d_to_mat(six.target_of(s[4]).view(-1, 15, 6)) for s in seqs])
    return _TGT[name]


def bounds(seqs):
    o = 0; out = []
    for s in seqs:
        out.append((o, o + len(s[2]))); o += len(s[2])
    return out


def set_tok(run, setname):
    """Dataset vector asked: held-out Xsens -> nymeria; DIP-IMU with a joint-trained model -> dip; otherwise amass (as in the runs)."""
    if setname == "xs":
        return "nymeria"
    if setname in ("dip", "dipT") and run.startswith("jt_"):
        return "dip"
    return "amass"


def get_model(run):
    f = CK / run / ("last.pt" if run.startswith("jt_") else "best.pt"); ck = torch.load(f, map_location="cpu"); cfg = ck["cfg"]
    m = six.build(cfg, cfg["T"]).to(DEV); m.load_state_dict(ck["state_dict"]); m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, cfg, ck.get("step")


# ------------------------------------------------------------------ prediction
def parse(v):
    parts = v.split("+"); kind, stride = parts[0][0], int(parts[0][1:]); mirror = False; yaw = 0.0; rot = ""
    for p in parts[1:]:
        if p == "m":
            mirror = True
        elif p.startswith("y"):
            yaw = float(p[1:])
        elif p.startswith("rot="):
            rot = p[4:]
        else:
            raise SystemExit(f"bad variant {v}")
    return kind, stride, mirror, yaw, rot


def aug_inputs(acc, ori, mirror, yaw):
    if mirror:
        ori = S_MIR @ ori[:, S_PERM] @ S_MIR; acc = acc[:, S_PERM] * torch.tensor([-1.0, 1.0, 1.0])
    if yaw:
        Ry = rot_axis(1, torch.tensor(math.radians(yaw))); ori = Ry @ ori; acc = acc @ Ry.t()
    return acc, ori


def unaug(R, mirror):
    if mirror:
        S = S_MIR.to(R.device); R = S @ R[:, J_PERM] @ S
    return R


def win_weights(kind, T, stride):
    if kind in ("u", "m"):
        return torch.ones(T)
    if kind == "h":
        return torch.sin(math.pi * (torch.arange(T) + 0.5) / T) ** 2
    if kind == "c":
        w = torch.full((T,), 1e-6); lo = (T - stride) // 2; w[lo:lo + stride] = 1.0; return w
    raise SystemExit(f"bad kind {kind}")


@torch.no_grad()
def predict_multi(model, x, T, stride, kinds, g, bs, prof=None):
    """Sliding windows over one sequence (n,72) -> {kind: (n,15,3,3)}.  kind u at stride T/4 is six.predict + the evaluator's 6D -> matrix.
    prof: optional (fn, acc) to accumulate a per-window-position statistic of the raw window outputs."""
    n = len(x)
    if n < T:
        x = torch.cat([x, x[-1:].expand(T - n, -1)])
    L = len(x); st = list(range(0, L - T + 1, stride))
    if st[-1] != L - T:
        st.append(L - T)
    st = torch.tensor(st); xw = x.unfold(0, T, 1); ar = torch.arange(T, device=DEV)
    W = {k: win_weights(k, T, stride).to(DEV) for k in kinds}
    acc = {k: torch.zeros(L, 135 if k == "m" else 90, device=DEV) for k in kinds}; cnt = {k: torch.zeros(L, 1, device=DEV) for k in kinds}
    for b in range(0, len(st), bs):
        s = st[b:b + bs]; win = xw[s].permute(0, 2, 1).contiguous().to(DEV)
        p = model(win) if g is None else model(win, torch.full((len(win),), g, dtype=torch.long, device=DEV))
        idx = (s.to(DEV)[:, None] + ar[None]).flatten()
        if prof is not None:
            prof(p, s)
        for k in kinds:
            q = six.r6d_to_mat(p.view(len(s), T, 15, 6)).flatten(2) if k == "m" else p
            acc[k].index_add_(0, idx, (q * W[k][None, :, None]).flatten(0, 1)); cnt[k].index_add_(0, idx, W[k].repeat(len(s))[:, None])
    out = {}
    for k in kinds:
        a = (acc[k] / cnt[k])[:n]
        out[k] = proj(a.view(n, 15, 3, 3)) if k == "m" else six.r6d_to_mat(a.view(n, 15, 6))
    return out


def cpath(setname, run, variant): return CACHE / setname / f"{SHORT[run]}__{variant}.pt"


def rot_file(setname, tag): return CACHE / "rot" / f"{setname}__{tag}.pt"


def ensure(setname, runs, variants, bs=128, seqs=None):
    """Compute and cache the predictions that are missing."""
    seqs = seqs or load_set(setname); (CACHE / setname).mkdir(parents=True, exist_ok=True)
    for run in runs:
        need = list(dict.fromkeys(v for v in variants if not cpath(setname, run, v).exists()))     # (a variant named twice was once cached twice over)
        if not need:
            continue
        t0 = time.time(); model, cfg, _ = get_model(run); g = six.GROUPS.index(set_tok(run, setname)) if cfg.get("tok") else None
        groups = collections.defaultdict(list)
        for v in need:
            kind, stride, mirror, yaw, rot = parse(v); groups[(stride, mirror, yaw, rot)].append((kind, v))
        for (stride, mirror, yaw, rot), kv in groups.items():
            rots = torch.load(rot_file(setname, rot)) if rot else None; outs = {v: [] for _, v in kv}
            for name, subj, acc, ori, pose in seqs:
                if rots is not None:                             # keyed by subject, or by sequence (cross-fitted label-based reference)
                    ori = ori @ (rots[name] if name in rots else rots[subj])
                a2, o2 = aug_inputs(acc, ori, mirror, yaw)
                Rs = predict_multi(model, six.normalize_input(a2, o2), cfg["T"], stride, [k for k, _ in kv], g, bs)
                for k, v in kv:
                    outs[v].append(to6(unaug(Rs[k], mirror)).half().cpu())
            for v, lst in outs.items():
                f = cpath(setname, run, v); torch.save(torch.cat(lst), str(f) + ".tmp"); os.replace(str(f) + ".tmp", f)
        del model
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        log(f"predicted {setname} {SHORT[run]} {need} in {time.time() - t0:.0f}s")


def pred(setname, run, variant, dev=None):
    """Cached prediction (N,15,3,3), on the CPU."""
    x = torch.load(cpath(setname, run, variant)).float()
    return six.r6d_to_mat(x.view(len(x), 15, 6))


def mean_rot(setname, items, dev=None):
    """Chordal mean over (run, variant) pairs."""
    S = None
    for run, v in items:
        R = pred(setname, run, v); S = R if S is None else S + R
    return cproj(S) if len(items) > 1 else S


def smooth(R, bnds, sigma):
    """Gaussian smoothing over time of (N,15,3,3) rotations, per sequence, projected back."""
    if sigma <= 0:
        return R
    r = max(1, int(math.ceil(3 * sigma))); k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2); k = (k / k.sum()).view(1, 1, -1); out = torch.empty_like(R)
    for a, b in bnds:
        x = R[a:b].to(DEV).reshape(b - a, 135).t().unsqueeze(1); x = torch.nn.functional.pad(x, (r, r), mode="replicate")
        out[a:b] = proj(torch.nn.functional.conv1d(x, k.to(DEV)).squeeze(1).t().reshape(b - a, 15, 3, 3)).cpu()
    return out


def inject(R, seqs, mode, rots=None):
    """Write the measured sensor orientations (relative to the pelvis sensor) into the output for the five sensor bones.
    mode 'rep': replace; 'half': chordal mean of prediction and measurement.  rots: per-subject (6,3,3) applied first."""
    if mode == "no":
        return R
    R = R.clone(); o = 0
    for name, subj, acc, ori, pose in seqs:
        n = len(ori); oo = ori if rots is None else ori @ rots[subj]; Mrel = oo[:, 5:].transpose(-1, -2) @ oo[:, :5]
        R[o:o + n, SENS_I] = Mrel if mode == "rep" else cproj(Mrel + R[o:o + n, SENS_I]); o += n
    return R


# ------------------------------------------------------------------ scoring
def quick(Rp, Rt, bnds=None):
    """SIP and angular error exactly as the evaluator defines them, from the 15 rotations alone (no body model).
    -> dict of means; with bnds also per-sequence sums."""
    e = gchunks(six.angle_deg, Rp, Rt); sip = e[:, SIP_I].mean(1); ang = (e * ANG_W).sum(1) / 24
    out = {"sip": float(sip.mean()), "ang": float(ang.mean()), "n": len(e)}
    if bnds is not None:
        out["seq"] = [(b - a, float(sip[a:b].sum()), float(ang[a:b].sum())) for a, b in bnds]
    return out


def joint_err(Rp, Rt):
    """Mean error (deg) per predicted joint, (15,)."""
    return gchunks(six.angle_deg, Rp, Rt).mean(0)


_EV = None


@torch.no_grad()
def full(Rp, seqs, mesh=True, chunk=400):
    """The evaluator's five numbers (six.Evaluator.seq, with smaller chunks for the mesh pass) for predictions (N,15,3,3).
    -> totals, per-sequence list."""
    global _EV
    if _EV is None:
        _EV = six.Evaluator(DEV)
    body = _EV.body; eye = torch.eye(3, device=DEV); tot = collections.defaultdict(float); per = []; o = 0
    for name, subj, acc, ori, pose in seqs:
        T = len(pose); Pl = six.full_local(Rp[o:o + T].to(DEV), ori[:, 5].to(DEV)); o += T
        Tl = six.M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3).to(DEV)).view(T, 24, 3, 3).clone()
        Pl[:, six.IGNORED] = eye; Tl[:, six.IGNORED] = eye; r = {"n": T, "sip": 0.0, "ang": 0.0, "pos": 0.0, "mesh": 0.0, "jit": 0.0}; jp = []
        for s in range(0, T, chunk):
            if mesh:
                Gp, Jp, Vp = body.forward_kinematics(Pl[s:s + chunk], calc_mesh=True); Gt, Jt, Vt = body.forward_kinematics(Tl[s:s + chunk], calc_mesh=True)
                r["mesh"] += float(((Vp - Jp[:, :1]) - (Vt - Jt[:, :1])).norm(dim=-1).mean(1).sum()); del Vp, Vt
            else:
                Gp, Jp = body.forward_kinematics(Pl[s:s + chunk]); Gt, Jt = body.forward_kinematics(Tl[s:s + chunk])
            e = six.angle_deg(Gp, Gt); r["sip"] += float(e[:, six.SIP_J].mean(1).sum()); r["ang"] += float(e.mean(1).sum())
            r["pos"] += float(((Jp - Jp[:, :1]) - (Jt - Jt[:, :1])).norm(dim=-1).mean(1).sum()); jp.append(Jp)
        Jc = torch.cat(jp)
        if T > 3:
            r["jit"] = float(((Jc[3:] - 3 * Jc[2:-1] + 3 * Jc[1:-2] - Jc[:-3]) * 60 ** 3).norm(dim=-1).mean(1).sum()); r["njit"] = T - 3
        else:
            r["njit"] = 0
        for k, v in r.items():
            tot[k] += v
        per.append(dict(r, name=name, subj=subj))
    return summ(tot, mesh), per


def summ(tot, mesh=True):
    n = max(tot["n"], 1)
    return {"sip": tot["sip"] / n, "ang": tot["ang"] / n, "pos_cm": 100 * tot["pos"] / n, "mesh_cm": 100 * tot["mesh"] / n if mesh else None, "jitter": tot["jit"] / max(tot["njit"], 1) / 100, "frames": int(tot["n"])}


def by_subject(per, mesh=True):
    d = collections.defaultdict(lambda: collections.defaultdict(float))
    for r in per:
        for k in ("n", "sip", "ang", "pos", "mesh", "jit", "njit"):
            d[r["subj"]][k] += r[k]
    return {s: summ(t, mesh) for s, t in sorted(d.items())}


def fmt(r):
    m = f" mesh {r['mesh_cm']:.2f}" if r.get("mesh_cm") is not None else ""
    return f"sip {r['sip']:.2f} ang {r['ang']:.2f} pos {r['pos_cm']:.2f}{m} jit {r['jitter']:.1f}"


def boot(perA, perB, key="sip", n=2000, seed=0):
    """Paired bootstrap over sequences of (B - A) in a frame-weighted mean -> (difference, lo, hi) 95 %."""
    g = torch.Generator().manual_seed(seed); a = torch.tensor([r[key] for r in perA]); b = torch.tensor([r[key] for r in perB]); w = torch.tensor([float(r["n"]) for r in perA])
    idx = torch.randint(0, len(a), (n, len(a)), generator=g); d = ((b - a)[idx].sum(1) / w[idx].sum(1)).sort().values; sc = 100.0 if key in ("pos", "mesh") else 1.0
    return float((b - a).sum() / w.sum()) * sc, float(d[int(0.025 * n)]) * sc, float(d[int(0.975 * n)]) * sc


def save(name, obj):
    RES.mkdir(parents=True, exist_ok=True); (RES / f"{name}.json").write_text(json.dumps(obj, indent=1)); log(f"wrote results/{name}.json")


# ------------------------------------------------------------------ experiments
def exp_repro(a):
    """Baselines: every checkpoint as its final.json scored it; this pipeline must agree to 0.02 deg."""
    res = {}; worst = 0.0
    for setname in ("tc", "dip"):
        seqs = load_set(setname); fam = TC6 + DIP7
        ensure(setname, fam, ["u30"], a.bs, seqs)
        for run in fam:
            f = json.loads((CK / run / "final.json").read_text()); ref = f[setname]; tok = set_tok(run, setname)
            ok = (setname == "tc") or run.startswith("jt_")       # final.json of an unadapted run asks DIP-IMU test with the amass vector, as here
            r, per = full(pred(setname, run, "u30"), seqs, mesh=True); d = {k: r[k] - ref[k] for k in ("sip", "ang", "pos_cm", "mesh_cm", "jitter")}
            worst = max(worst, abs(d["sip"]), abs(d["ang"])); res[f"{setname}|{SHORT[run]}"] = {"mine": r, "final_json": {k: ref[k] for k in d}, "diff": d, "token": tok, "per": per}
            log(f"{setname} {SHORT[run]:28s} tok {tok:6s} | {fmt(r)} | final.json sip {ref['sip']:.2f} ang {ref['ang']:.2f} pos {ref['pos_cm']:.2f} mesh {ref['mesh_cm']:.2f} jit {ref['jitter']:.1f} | diff sip {d['sip']:+.3f} ang {d['ang']:+.3f} pos {d['pos_cm']:+.3f} mesh {d['mesh_cm']:+.3f}")
    log(f"REPRO worst |difference| in sip / ang: {worst:.4f} deg  ->  {'OK' if worst < 0.02 else 'NOT REPRODUCED'}")
    save("repro", res)


def exp_sanity(a):
    """Code checks: projection against SVD; quick scores against the evaluator; mirroring on synthetic data."""
    torch.manual_seed(0); Mx = six.mount_sample(2000, torch.full((6, 1), 0.3), torch.device("cpu")).view(-1, 4, 3, 3).sum(1)
    log(f"proj vs SVD, max abs difference: {(proj(Mx) - proj_svd(Mx)).abs().max().item():.2e}")
    seqs = load_set("dip"); Rt = targets("dip", seqs); Rp = pred("dip", DIP7[0], "u30"); q = quick(Rp, Rt); r, _ = full(Rp, seqs, mesh=False)
    log(f"quick vs evaluator on dip {SHORT[DIP7[0]]}: sip {q['sip']:.4f} / {r['sip']:.4f}, ang {q['ang']:.4f} / {r['ang']:.4f}")
    val = load_set("val")[:60]; run = TC6[2]; model, cfg, _ = get_model(run); g = six.GROUPS.index("amass"); tot = collections.defaultdict(float)
    for name, subj, acc, ori, pose in val:
        Rt_ = six.r6d_to_mat(six.target_of(pose).view(-1, 15, 6))
        pm = pose.clone()[:, [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22]] * torch.tensor([1.0, -1.0, -1.0])     # mirrored pose: swap sides, negate y / z of the axis-angle
        Rt_m = six.r6d_to_mat(six.target_of(pm).view(-1, 15, 6)); tot["label_mirror_maxdiff"] = max(tot["label_mirror_maxdiff"], float((unaug(Rt_m, True) - Rt_).abs().max()))
        for key, mir in (("plain", False), ("mirror", True)):
            a2, o2 = aug_inputs(acc, ori, mir, 0.0); R = unaug(predict_multi(model, six.normalize_input(a2, o2), cfg["T"], 30, ["u"], g, a.bs)["u"], mir).cpu()
            qq = quick(R, Rt_); tot[key + "_sip"] += qq["sip"] * qq["n"]; tot[key + "_ang"] += qq["ang"] * qq["n"]; tot[key + "_n"] += qq["n"]
        a2, o2 = aug_inputs(acc, ori, True, 0.0); G = six.global_rot(six.M.axis_angle_to_rotation_matrix(pm.reshape(-1, 3)).view(-1, 24, 3, 3))
        tot["sensor_mirror_maxdeg"] = max(tot["sensor_mirror_maxdeg"], float(six.angle_deg(o2, G[:, [18, 19, 4, 5, 15, 0]]).max()), )
        tot["sensor_plain_maxdeg"] = max(tot["sensor_plain_maxdeg"], float(six.angle_deg(ori, six.global_rot(six.M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(-1, 24, 3, 3))[:, [18, 19, 4, 5, 15, 0]]).max()))
    log(f"mirroring, synthetic validation ({int(tot['plain_n'])} frames, {SHORT[run]}): labels mirrored twice vs mirrored pose, max abs diff {tot['label_mirror_maxdiff']:.2e}; "
        f"mirrored synthetic sensors vs bones of the mirrored pose, max {tot['sensor_mirror_maxdeg']:.3f} deg (unmirrored: {tot['sensor_plain_maxdeg']:.3f}); "
        f"model plain sip {tot['plain_sip'] / tot['plain_n']:.3f} ang {tot['plain_ang'] / tot['plain_n']:.3f} | mirrored input, mirrored back: sip {tot['mirror_sip'] / tot['mirror_n']:.3f} ang {tot['mirror_ang'] / tot['mirror_n']:.3f}")
    save("sanity", dict(tot))


def fam_runs(setname, fam):
    return FAM[fam]


def exp_pred(a):
    """Cache predictions: --set, --fam or --runs (short names), --variants."""
    runs = [RUN[r] for r in a.runs.split(",")] if a.runs else FAM[a.fam]
    ensure(a.set, runs, a.variants.split(","), a.bs)


def table(setname, rows, Rt, bnds, base_key=None):
    """rows {label: R}; prints sip / ang and the paired difference to the first (or named) row."""
    out = {}
    for lab, R in rows.items():
        out[lab] = quick(R, Rt, bnds)
    return out


def exp_sel_tta(a):
    """Selection: test-time augmentation on the selection sets, per model and averaged over models."""
    res = {}
    for setname, fams in (("xs", ["tc6", "dip7"]), ("dipT", ["tc6"])):
        seqs = load_set(setname); Rt = targets(setname, seqs); yv = ["u30+y90", "u30+y180", "u30+y270"]; mv = ["u30+m"]; myv = ["u30+m+y90", "u30+m+y180", "u30+m+y270"]
        for fam in fams:
            runs = FAM[fam]; ensure(setname, runs, ["u30"] + mv, a.bs, seqs); yr = [r for r in runs if SHORT[r] in a.yaw_runs.split(",")]; ensure(setname, yr, yv + myv, a.bs, seqs)
            for run in runs:
                cfgs = {"none": ["u30"], "mirror_alone": mv, "mirror": ["u30"] + mv}
                if run in yr:
                    cfgs.update({"y90_alone": ["u30+y90"], "heading4": ["u30"] + yv, "mirror_x_heading4": ["u30"] + mv + yv + myv})
                for lab, vs in cfgs.items():
                    q = quick(mean_rot(setname, [(run, v) for v in vs]), Rt); res[f"{setname}|{SHORT[run]}|{lab}"] = q
                log(f"{setname} {SHORT[run]:28s} " + " | ".join(f"{lab} {res[f'{setname}|{SHORT[run]}|{lab}']['sip']:.3f}/{res[f'{setname}|{SHORT[run]}|{lab}']['ang']:.3f}" for lab in cfgs))
            for lab in ("none", "mirror_alone", "mirror", "y90_alone", "heading4", "mirror_x_heading4"):
                rr = [r for r in runs if f"{setname}|{SHORT[r]}|{lab}" in res]
                if rr:
                    m = {k: sum(res[f"{setname}|{SHORT[r]}|{lab}"][k] for r in rr) / len(rr) for k in ("sip", "ang")}; b = {k: sum(res[f"{setname}|{SHORT[r]}|none"][k] for r in rr) / len(rr) for k in ("sip", "ang")}
                    res[f"{setname}|{fam}|mean|{lab}"] = dict(m, n_models=len(rr), base=b)
                    log(f"== {setname} {fam} mean of {len(rr)} models, {lab}: sip {m['sip']:.3f} ({m['sip'] - b['sip']:+.3f}) ang {m['ang']:.3f} ({m['ang'] - b['ang']:+.3f})")
    save("sel_tta", res)


def exp_sel_win(a):
    """Selection: how windows are combined; error by position in the window."""
    res = {}; runs = [RUN[r] for r in a.runs.split(",")]
    for setname in ("xs", "dipT"):
        seqs = load_set(setname); Rt = targets(setname, seqs)
        for run in runs:
            if setname == "dipT" and run.startswith("jt_"):
                continue
            vs = ["u30", "h30", "m30", "u10", "h10", "c10", "m10"] + (["u2", "h2", "c2"] if (setname == "xs" and SHORT[run] == a.dense_run) else [])
            ensure(setname, [run], vs, a.bs, seqs)
            for v in vs:
                res[f"{setname}|{SHORT[run]}|{v}"] = quick(pred(setname, run, v), Rt)
            log(f"{setname} {SHORT[run]:28s} " + " | ".join(f"{v} {res[f'{setname}|{SHORT[run]}|{v}']['sip']:.3f}/{res[f'{setname}|{SHORT[run]}|{v}']['ang']:.3f}" for v in vs))
        # error by position inside the window (first run): every window scored on its own
        run = runs[0]
        if not (setname == "dipT" and run.startswith("jt_")):
            model, cfg, _ = get_model(run); g = six.GROUPS.index(set_tok(run, setname)); T = cfg["T"]; psum = torch.zeros(T, 2, device=DEV); pn = 0; o = 0
            for name, subj, acc, ori, pose in seqs:
                n = len(acc)
                if n >= T:
                    tgt = Rt[o:o + n].to(DEV)
                    def prof(p, s, tgt=tgt):
                        nonlocal psum, pn
                        Rw = six.r6d_to_mat(p.view(len(s), T, 15, 6)); idx = s.to(DEV)[:, None] + torch.arange(T, device=DEV)[None]; e = six.angle_deg(Rw, tgt[idx])
                        psum[:, 0] += e[..., SIP_I].mean(-1).sum(0); psum[:, 1] += ((e * ANG_W.to(DEV)).sum(-1) / 24).sum(0); pn += len(s)
                    predict_multi(model, six.normalize_input(acc, ori), T, 30, ["u"], g, a.bs, prof)
                o += n
            pp = (psum / pn).cpu(); res[f"{setname}|{SHORT[run]}|profile"] = pp.tolist()
            log(f"{setname} {SHORT[run]} single-window SIP by position in the window (frames 0,5,10,20,30,45,59,60,75,90,100,110,115,119): " + " ".join(f"{pp[i, 0]:.2f}" for i in (0, 5, 10, 20, 30, 45, 59, 60, 75, 90, 100, 110, 115, 119)) + f" | mean over positions {pp[:, 0].mean():.3f}, centre 60 frames {pp[30:90, 0].mean():.3f}")
            del model
    save("sel_win", res)


def exp_sel_post(a):
    """Selection: ensembles (curve over the number of members), smoothing, sensor orientations written into the output."""
    res = {}
    for setname, fams in (("xs", ["tc6", "dip7", "all13"]), ("dipT", ["tc6", "dip7"])):
        seqs = load_set(setname); Rt = targets(setname, seqs); bnds = bounds(seqs); sub = 4 if setname == "xs" else 1       # the subset curve on every 4th frame of the Xsens set
        for fam in fams:
            runs = FAM[fam]; ensure(setname, runs, ["u30"], a.bs, seqs); P = [pred(setname, r, "u30") for r in runs] if fam != "all13" else None
            if P is None:
                e = quick(mean_rot(setname, [(r, "u30") for r in runs]), Rt); res[f"{setname}|{fam}|ens"] = e; log(f"== {setname} {fam} ensemble of {len(runs)}: sip {e['sip']:.3f} ang {e['ang']:.3f}"); continue
            single = [quick(p, Rt) for p in P]
            for r, q in zip(runs, single):
                res[f"{setname}|{SHORT[r]}|single"] = q
            curve = {}; Ps = [p[::sub] for p in P]; Rts = Rt[::sub]
            for k in range(1, len(runs) + 1):
                vals = [quick(cproj(sum(Ps[i] for i in c)) if k > 1 else Ps[c[0]], Rts) for c in itertools.combinations(range(len(runs)), k)]
                curve[k] = {"sip": sum(v["sip"] for v in vals) / len(vals), "ang": sum(v["ang"] for v in vals) / len(vals), "sip_min": min(v["sip"] for v in vals), "sip_max": max(v["sip"] for v in vals), "subsets": len(vals)}
                if k <= 2:
                    curve[k]["each"] = {"+".join(SHORT[runs[i]] for i in c): {"sip": v["sip"], "ang": v["ang"]} for c, v in zip(itertools.combinations(range(len(runs)), k), vals)}
            res[f"{setname}|{fam}|curve"] = curve
            log(f"== {setname} {fam} singles sip " + " ".join(f"{q['sip']:.2f}" for q in single) + " | members -> mean sip/ang over subsets: " + " ".join(f"{k}:{v['sip']:.3f}/{v['ang']:.3f}" for k, v in curve.items()))
            E = cproj(sum(P)); eq = quick(E, Rt); sq = {k: sum(q[k] for q in single) / len(single) for k in ("sip", "ang")}; res[f"{setname}|{fam}|ens"] = eq; res[f"{setname}|{fam}|single_mean"] = sq
            log(f"   {setname} {fam} all frames: singles mean sip {sq['sip']:.3f} ang {sq['ang']:.3f} | ensemble of {len(runs)} sip {eq['sip']:.3f} ang {eq['ang']:.3f}")
            # smoothing: single models (mean over members) and the ensemble
            for sg in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
                sm = [quick(smooth(p, bnds, sg), Rt) for p in P]; se = quick(smooth(E, bnds, sg), Rt)
                res[f"{setname}|{fam}|smooth{sg}"] = {"single_sip": sum(q["sip"] for q in sm) / len(sm), "single_ang": sum(q["ang"] for q in sm) / len(sm), "ens_sip": se["sip"], "ens_ang": se["ang"]}
                log(f"   {setname} {fam} smoothing sigma {sg}: singles sip {res[f'{setname}|{fam}|smooth{sg}']['single_sip']:.3f} ({res[f'{setname}|{fam}|smooth{sg}']['single_sip'] - sq['sip']:+.3f}) ang {res[f'{setname}|{fam}|smooth{sg}']['single_ang']:.3f} ({res[f'{setname}|{fam}|smooth{sg}']['single_ang'] - sq['ang']:+.3f}) | ensemble sip {se['sip']:.3f} ({se['sip'] - eq['sip']:+.3f}) ang {se['ang']:.3f} ({se['ang'] - eq['ang']:+.3f})")
            # sensor orientations written into the output
            for mode in ("rep", "half"):
                im = [quick(inject(p, seqs, mode), Rt) for p in P]; ie = quick(inject(E, seqs, mode), Rt)
                res[f"{setname}|{fam}|inject_{mode}"] = {"single_sip": sum(q["sip"] for q in im) / len(im), "single_ang": sum(q["ang"] for q in im) / len(im), "ens_sip": ie["sip"], "ens_ang": ie["ang"]}
                log(f"   {setname} {fam} sensor orientations into the output ({mode}): singles ang {res[f'{setname}|{fam}|inject_{mode}']['single_ang']:.3f} ({res[f'{setname}|{fam}|inject_{mode}']['single_ang'] - sq['ang']:+.3f}) | ensemble ang {ie['ang']:.3f} ({ie['ang'] - eq['ang']:+.3f})")
            je = joint_err(E, Rt); js = sum(joint_err(p, Rt) for p in P) / len(P); jm = joint_err(inject(E, seqs, "rep"), Rt)
            res[f"{setname}|{fam}|joint_err"] = {"joints": six.REDUCED, "single_mean": js.tolist(), "ensemble": je.tolist(), "sensor_measured": [float(jm[i]) for i in SENS_I]}
            log(f"   {setname} {fam} error per joint (deg), singles mean / ensemble: " + " ".join(f"j{j}:{js[i]:.1f}/{je[i]:.1f}" for i, j in enumerate(six.REDUCED)) + " | measured sensor against the label bone (L/R forearm, L/R lower leg, head): " + " ".join(f"{jm[i]:.1f}" for i in SENS_I))
            del P, E
    save("sel_post", res)


def main():
    global DEV
    ap = argparse.ArgumentParser(); ap.add_argument("exp"); ap.add_argument("--mem_mib", type=float, default=0); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--set", default="tc"); ap.add_argument("--fam", default="tc6"); ap.add_argument("--runs", default=""); ap.add_argument("--variants", default="u30")
    ap.add_argument("--yaw_runs", default="s6_d384x6_BER_180k_s2,jt_d384x6_BE_360k"); ap.add_argument("--dense_run", default="s6_d384x6_BER_180k")
    ap.add_argument("--arg", default=""); a = ap.parse_args()
    DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if DEV.type == "cuda" and a.mem_mib:
        torch.cuda.set_per_process_memory_fraction(min(0.95, a.mem_mib / (torch.cuda.get_device_properties(0).total_memory / 2 ** 20)), 0)
    torch.set_num_threads(16 if DEV.type == "cpu" else 4)            # CPU jobs at most 16 threads; GPU jobs need few
    log(f"tt.py {' '.join(sys.argv[1:])} on {DEV}")
    fn = globals().get("exp_" + a.exp)
    if fn is None:
        import tt_cal, tt_kin                                        # calibration / final runs and the kinematic projection live in two more files
        fn = getattr(tt_cal, "exp_" + a.exp, None) or getattr(tt_kin, "exp_" + a.exp, None)
    if fn is None:
        raise SystemExit(f"no experiment {a.exp}")
    fn(a); log(f"DONE {a.exp}")


if __name__ == "__main__":
    import tt                                                        # run as the module 'tt', so that tt_cal shares these globals
    tt.main()
