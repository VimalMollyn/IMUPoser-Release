"""Team DATA, analysis 8: which training set is closest to each test set, and is anything missing (nearest neighbours + small classifiers, CPU).

A. Nearest neighbours.  For frames of DIP-IMU test, TotalCapture, PRISM (real sensors) and the held-out AMASS validation sequences, the
   nearest frame of each training set, in two spaces:
     pose   the 15 predicted rotations relative to the root (label space; contains each set's label convention)
     input  what the model sees of orientation: the five leaf sensors relative to the pelvis sensor + the pelvis tilt
   Reported: median / 90th percentile of the mean angle (deg) to the nearest neighbour, per training set and for the baseline's mix,
   and how the baseline's per-frame SIP error relates to that distance (rank correlation; mean error in the nearest and farthest quarter).
B. Sensor-domain classifier: logistic regression on 1 s window statistics (acceleration size and fast content, angular speed and its
   roughness per sensor), trained to tell Nymeria's MEASURED sensors from the SAME clips with synthetic sensors; applied to every set:
   the share of windows it calls measured.
C. Set classifier: a small MLP on the same statistics plus the window's mean orientations, trained to name the training set
   (AMASS / Nymeria measured / BONES-SEED / Embody / RoMo); applied to the test sets: which training set they look like.

  python nn_cover.py
"""
import glob, json
import numpy as np
import torch
from common import *                                             # noqa: F401,F403

rng = np.random.default_rng(0)
PRISM = sorted(glob.glob(OUT + "/six60v/spare2_prism/*.pt"))


def frames_of(files, n_frames):
    """About n_frames single frames drawn at random from the caches of `files` (in proportion to file length)."""
    cs = [cache(f) for f in files]; tot = np.array([sum(c[3]) for c in cs], float); k = np.maximum(1, np.round(n_frames * tot / tot.sum())).astype(int); xs, ys = [], []
    for c, n, kk in zip(cs, tot.astype(int), k):
        idx = np.sort(rng.choice(n, size=min(kk, n), replace=False)); xs.append(np.asarray(c[0][idx], np.float32)); ys.append(np.asarray(c[1][idx], np.float32))
    return np.concatenate(xs), np.concatenate(ys)


def all_frames(files, every):
    """Every `every`-th frame of every sequence (per sequence, so that saved per-frame errors can be aligned)."""
    xs, ys = [], []
    for f in files:
        c = cache(f)
        if c is None:
            c = test_cache(f)
        off = np.concatenate([[0], np.cumsum(c[3])])
        for i in range(len(c[3])):
            xs.append(np.asarray(c[0][off[i]:off[i + 1]][::every], np.float32)); ys.append(np.asarray(c[1][off[i]:off[i + 1]][::every], np.float32))
    return np.concatenate(xs), np.concatenate(ys)


def inp_feat(x):
    """Orientation part of the input: five leaf sensors relative to the pelvis (first two columns each = 30 numbers) + world up in the pelvis frame (3)."""
    o = torch.as_tensor(x[:, 18:]).reshape(-1, 6, 3, 3)
    return torch.cat([o[:, :5, :, :2].reshape(len(o), -1), o[:, 5, 1, :]], 1)


def nn(q, bank, bs=512):
    """Index and squared distance of the nearest bank row for every query row."""
    q = torch.as_tensor(q).float(); bank = torch.as_tensor(bank).float(); b2 = bank.pow(2).sum(1); idx = []; dd = []
    for s in range(0, len(q), bs):
        d = b2[None] - 2 * q[s:s + bs] @ bank.T; m = d.min(1); idx.append(m.indices); dd.append(m.values + q[s:s + bs].pow(2).sum(1))
    return torch.cat(idx), torch.cat(dd)


def mean_angle_pose(a, b, joints=None):
    Ra, Rb = y_rot(a), y_rot(b); e = ang(Ra.transpose(-1, -2) @ Rb)
    return e.mean(1) if joints is None else e[:, joints].mean(1)


def mean_angle_inp(xa, xb):
    oa = torch.as_tensor(xa[:, 18:]).reshape(-1, 6, 3, 3); ob = torch.as_tensor(xb[:, 18:]).reshape(-1, 6, 3, 3)
    return ang(oa[:, :5].transpose(-1, -2) @ ob[:, :5]).mean(1)


def win_feats(x):
    """x (K,60,72) -> (K,F) window statistics, and the names of the feature groups."""
    acc, ori = split_x(torch.as_tensor(x)); a_rms = acc.pow(2).sum(-1).mean(1).sqrt()                      # (K,6)
    d1 = (acc[:, 1:] - acc[:, :-1]); a_hf = d1.pow(2).sum(-1).mean(1).sqrt() / (a_rms + 0.3)
    w = ang(ori[:, :-1].transpose(-1, -2) @ ori[:, 1:]) * 60; w_mean = w.mean(1); w_rough = (w[:, 1:] - w[:, :-1]).abs().mean(1) / (w_mean + 5.0)       # deg/s
    sens = torch.cat([a_rms.log1p(), a_hf, w_mean.log1p(), w_rough], 1)
    content = torch.cat([ori.mean(1)[:, :, :, :2].reshape(len(x), -1), ori[:, :, 5, 1, :].mean(1)], 1)
    return sens, content


def fit_clf(X, y, n_cls, hidden=0, epochs=300, lr=0.05):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Xn = (X - mu) / sd
    net = torch.nn.Linear(X.shape[1], n_cls) if not hidden else torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(), torch.nn.Linear(hidden, n_cls))
    opt = torch.optim.Adam(net.parameters(), lr=lr if not hidden else 3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad(); torch.nn.functional.cross_entropy(net(Xn), y).backward(); opt.step()
    return lambda Z: net((Z - mu) / sd).softmax(-1).detach()


def main():
    res = {}
    # ---------------------------------------------------------------- A. nearest neighbours
    banks = {}
    for name in ("amass", "nymeria_xdir", "bones", "embody", "romo"):
        banks[name] = frames_of(SETS[name], 400000); print("bank", name, banks[name][0].shape, flush=True)
    banks["dip_train"] = all_frames(SETS["dip_train"], 2); banks["amass_TC"] = all_frames(SETS["amass_TC"], 2)
    if PRISM:
        banks["prism(subj1-4)"] = all_frames(PRISM[:4], 2)
    val = torch.load(D + "/val_275970d5.pt"); vx = np.concatenate([S.normalize_input(a, o).numpy()[::12] for _, a, o, _ in val]); vy = np.concatenate([S.target_of(p).numpy()[::12] for _, _, _, p in val])
    queries = {"dip_test": all_frames(SETS["dip_test"], 6) + (6, "dip_jt"), "totalcapture": all_frames(SETS["totalcapture"], 12) + (12, "tc_pre"), "amass_val(held out)": (vx, vy, 12, None)}
    if PRISM:
        queries["prism(subj5-6)"] = all_frames(PRISM[4:], 12) + (12, None)
    mix = ["amass", "nymeria_xdir", "bones", "embody"]
    for qn, (qx, qy, every, tag) in queries.items():
        res[qn] = {}; print(f"\n{qn}: {len(qx)} frames; nearest neighbour mean angle, deg (median / p90)   [pose: 15 joints | SIP joints]   [input: 5 leaf sensors]")
        best_pose = None; best_inp = None
        for bn, (bx, by) in banks.items():
            if bn == "amass_TC" and qn != "totalcapture":
                continue
            ip, _ = nn(qy, by); ap = mean_angle_pose(qy, by[ip.numpy()]); asip = mean_angle_pose(qy, by[ip.numpy()], [0, 1, 11, 12])
            ii, _ = nn(inp_feat(qx), inp_feat(bx)); ai = mean_angle_inp(qx, bx[ii.numpy()])
            res[qn][bn] = {"pose_med": float(ap.median()), "pose_p90": float(torch.quantile(ap, 0.9)), "sip_med": float(asip.median()), "inp_med": float(ai.median()), "inp_p90": float(torch.quantile(ai, 0.9))}
            print(f"  {bn:16s} pose {ap.median():5.1f} / {torch.quantile(ap, 0.9):5.1f} | SIP {asip.median():5.1f} / {torch.quantile(asip, 0.9):5.1f}   input {ai.median():5.1f} / {torch.quantile(ai, 0.9):5.1f}", flush=True)
            if bn in mix or (bn == "dip_train" and qn == "dip_test"):
                best_pose = ap if best_pose is None else torch.minimum(best_pose, ap); best_inp = ai if best_inp is None else torch.minimum(best_inp, ai)
        print(f"  {'baseline mix' + (' + dip_train' if qn == 'dip_test' else ''):16s} pose {best_pose.median():5.1f} / {torch.quantile(best_pose, 0.9):5.1f}                       input {best_inp.median():5.1f} / {torch.quantile(best_inp, 0.9):5.1f}")
        res[qn]["mix"] = {"pose_med": float(best_pose.median()), "pose_p90": float(torch.quantile(best_pose, 0.9)), "inp_med": float(best_inp.median()), "inp_p90": float(torch.quantile(best_inp, 0.9))}
        if tag:
            try:
                z = np.load(f"{OUT}/pred_{tag}.npz", allow_pickle=True); lens = z["lens"]; off = np.concatenate([[0], np.cumsum(lens)]); e = z["err"].astype(np.float32)[:, [1, 2, 16, 17]].mean(1)
                es = torch.tensor(np.concatenate([e[off[i]:off[i + 1]][::every] for i in range(len(lens))]))
                for nm, dist in (("pose", best_pose), ("input", best_inp)):
                    r = lambda v: torch.argsort(torch.argsort(v)).float(); rho = float(torch.corrcoef(torch.stack([r(es), r(dist)]))[0, 1]); q = torch.quantile(dist, torch.tensor([0.25, 0.75]))
                    print(f"    SIP error vs {nm}-space distance to the mix: rank correlation {rho:+.2f}; nearest quarter {es[dist <= q[0]].mean():.2f} deg, farthest quarter {es[dist >= q[1]].mean():.2f} deg (all {es.mean():.2f})")
                    res[qn][f"err_vs_{nm}"] = {"rho": rho, "near": float(es[dist <= q[0]].mean()), "far": float(es[dist >= q[1]].mean())}
            except Exception as ex:
                print("    (no saved predictions:", ex, ")")
    del banks
    # ---------------------------------------------------------------- B / C. classifiers on 1 s windows
    def wins(files, n):
        x, _, tags = sample_chunks(files, n * 60, 60, rng); return x
    nf = len(SETS["nymeria_xdir"]); cut = int(0.8 * nf)
    Xm_tr, Xs_tr = win_feats(wins(SETS["nymeria_xdir"][:cut], 20000))[0], win_feats(wins(SETS["nymeria_xdsyn"][:cut], 20000))[0]
    Xm_te, Xs_te = win_feats(wins(SETS["nymeria_xdir"][cut:], 5000))[0], win_feats(wins(SETS["nymeria_xdsyn"][cut:], 5000))[0]
    clf = fit_clf(torch.cat([Xm_tr, Xs_tr]), torch.cat([torch.ones(len(Xm_tr)), torch.zeros(len(Xs_tr))]).long(), 2)
    print(f"\nB. measured-vs-synthetic classifier (trained on Nymeria, same clips): held-out recordings, called measured: measured {float((clf(Xm_te)[:, 1] > 0.5).float().mean()):.3f}, synthetic {float((clf(Xs_te)[:, 1] > 0.5).float().mean()):.3f}")
    apply = {"amass": SETS["amass"], "bones": SETS["bones"], "embody": SETS["embody"], "romo": SETS["romo"], "xsens_andy": SETS["xsens_andy"], "xsens_virginia": SETS["xsens_virginia"],
             "dip_train": SETS["dip_train"], "dip_test": SETS["dip_test"], "totalcapture": SETS["totalcapture"], "amass_TC": SETS["amass_TC"]}
    if PRISM:
        apply["prism (real)"] = PRISM; apply["prism (synthetic twin)"] = sorted(glob.glob(OUT + "/six60v/spare2_prismsyn/*.pt"))
    W = {k: wins(v, 4000) for k, v in apply.items()}; res["measured_share"] = {}
    for k, x in W.items():
        p = clf(win_feats(x)[0])[:, 1]; res["measured_share"][k] = float((p > 0.5).float().mean()); print(f"   {k:24s} share of 1 s windows called measured: {res['measured_share'][k]:.3f}   (mean probability {float(p.mean()):.3f})")
    names = ["amass", "nymeria_xdir", "bones", "embody", "romo"]; Xtr, ytr, Xte, yte = [], [], [], []
    for i, k in enumerate(names):
        f = SETS[k]; c = max(1, int(0.8 * len(f))); a_, b_ = win_feats(wins(f[:c], 12000)), win_feats(wins(f[c:] if len(f) > 1 else f, 3000))
        Xtr.append(torch.cat(a_, 1)); ytr.append(torch.full((len(a_[0]),), i)); Xte.append(torch.cat(b_, 1)); yte.append(torch.full((len(b_[0]),), i))
    clf5 = fit_clf(torch.cat(Xtr), torch.cat(ytr), 5, hidden=128, epochs=400); pr = clf5(torch.cat(Xte)).argmax(1); yt = torch.cat(yte)
    print(f"\nC. set classifier (5 training sets), held-out files: accuracy {float((pr == yt).float().mean()):.3f}; per set " + " ".join(f"{k} {float((pr[yt == i] == i).float().mean()):.2f}" for i, k in enumerate(names)))
    res["set_share"] = {}
    for k in [q for q in W if q not in names]:
        p = clf5(torch.cat(win_feats(W[k]), 1)).mean(0); res["set_share"][k] = p.tolist(); print(f"   {k:24s} looks like: " + "  ".join(f"{n} {float(v):.2f}" for n, v in zip(names, p)))
    json.dump(res, open(f"{OUT}/nn_cover.json", "w"), indent=1)
    print("NN COVER DONE", flush=True)


if __name__ == "__main__":
    main()
