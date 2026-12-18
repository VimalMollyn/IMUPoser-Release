"""Team "errors": are the slow / per-recording offsets between prediction and label PREDICTABLE from the inputs over a long context?
If yes, a model with recording-level context could remove them; if no, they are a floor for any model that sees only the six sensors.

Test (linear, deliberately simple): each recording is cut into chunks of L frames.  Per chunk, the constant rotation per joint between
the unadapted models' prediction and the label (prediction ~ label @ B) is the target; label-free statistics of the SAME chunk are the
features: the mean orientation of each leaf sensor relative to the pelvis sensor, the distribution of each limb sensor's rotation axes
in its own frame (6 numbers per sensor), and the model's own mean predicted pose.  A ridge regression is fitted on DIP-IMU TRAIN
subjects only (the regularisation chosen by leave-one-subject-out inside train) and applied to the two TEST subjects.  Compared, on
DIP-IMU test, SIP of the unadapted model's prediction corrected with
   (a) nothing, (b) the mean constant of the train subjects, (c) the constant predicted per chunk from label-free statistics,
   (d) the chunk's own constant fitted with its labels (ceiling).
The share of the (b) -> (d) gap that (c) closes is the predictable part.  Also leave-one-subject-out over all ten DIP subjects and over
the five TotalCapture subjects (there every constant comes from other test subjects: diagnostic only).  CPU.
  runcpu.sh $B/agents/errors/err_recctx.py [--L 1200,3600]"""
import argparse, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from err_common import *                                          # noqa: F401,F403
ap = argparse.ArgumentParser(); ap.add_argument("--L", default="1200,3600"); a = ap.parse_args(); torch.set_num_threads(16); torch.set_grad_enabled(False); T_ = lambda x: x.transpose(-1, -2)
S6S = [SHORT[r] for r in S6]; out = {}


def chunks_of(key, L):
    """Per chunk: subject, frames, P (mean of the unadapted models' rotations, projected), G, features."""
    seqs = load_seqs(key); pk = "tc" if key == "tcfix" else key; P6 = None
    for m in S6S:
        d = torch.load(OUT / "preds" / f"{m}__{pk}__amass.pt"); p = cut_pred(key, d["names"], d["pred"]); P6 = p if P6 is None else [u + v for u, v in zip(P6, p)]
    res = []
    for (name, acc, ori, pose), p6 in zip(seqs, P6):
        P = six.r6d_to_mat((p6 / len(S6S)).view(-1, 15, 6)); G = six.r6d_to_mat(six.target_of(pose).view(-1, 15, 6)); n = len(G); k = max(1, round(n / L)); edges = [round(i * n / k) for i in range(k + 1)]
        rel = T_(ori[:, 5:]) @ ori[:, :5]
        for lo, hi in zip(edges[:-1], edges[1:]):
            r = rel[lo:hi]; f1 = rotvec(proj(r.double().sum(0)).float()).flatten() / 30
            w = rotvec(T_(r[:-3]) @ r[3:]).double(); C = torch.einsum("tsi,tsj->sij", w, w); C = C / C.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-9)[:, None, None]
            f2 = torch.stack([C[:4, 0, 0], C[:4, 1, 1], C[:4, 2, 2], C[:4, 0, 1], C[:4, 0, 2], C[:4, 1, 2]], -1).flatten().float()
            f3 = rotvec(proj(P[lo:hi].double().sum(0)).float()).flatten() / 30
            res.append(dict(subj=subject_of(key, name), key=key, n=hi - lo, P=P[lo:hi], G=G[lo:hi], M=(T_(G[lo:hi]) @ P[lo:hi]).double().sum(0), x=torch.cat([f1, f2, f3])))
    return res


def sip_of(ch, Bs):
    """SIP over the chunks with per-chunk constants Bs (list of (15,3,3) or None)."""
    tot = 0.0; n = 0
    for c, B in zip(ch, Bs):
        Pc = c["P"] if B is None else c["P"] @ T_(B); tot += float(ang(Pc[:, SIP15], c["G"][:, SIP15]).mean(1).sum()); n += c["n"]
    return tot / n


def ridge(X, Y, lam):
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6); Xs = ((X - mu) / sd).double(); ym = Y.mean(0); Yc = (Y - ym).double()
    W = torch.linalg.solve(Xs.t() @ Xs + lam * len(X) * torch.eye(X.shape[1], dtype=torch.double), Xs.t() @ Yc)
    return lambda Xq: ((((Xq - mu) / sd).double() @ W) + ym.double()).float()


def run(train, test, lams=(0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)):
    """Fit on the train chunks (lambda by leave-one-subject-out inside train), apply to the test chunks."""
    Bbar = proj(sum(c["M"] for c in train)).float(); tgt = lambda c: rotvec(T_(Bbar) @ proj(c["M"]).float()).flatten()
    X = torch.stack([c["x"] for c in train]); Y = torch.stack([tgt(c) for c in train]); subs = sorted(set(c["subj"] for c in train)); best = (1e9, None)
    pred_B = lambda f, cs: [Bbar @ six._rodrigues(torch.deg2rad(f(c["x"][None])[0].view(15, 3))) for c in cs]
    for lam in lams:
        s = 0.0; n = 0
        for sj in subs:
            tr = [i for i, c in enumerate(train) if c["subj"] != sj]; te = [c for c in train if c["subj"] == sj]; f = ridge(X[tr], Y[tr], lam)
            s += sip_of(te, pred_B(f, te)) * sum(c["n"] for c in te); n += sum(c["n"] for c in te)       # (only chooses lambda; the reference constant Bbar is the full train mean here)
        if s / n < best[0]:
            best = (s / n, lam)
    f = ridge(X, Y, best[1])
    return {"lambda": best[1], "train_loso_sip": best[0], "raw": sip_of(test, [None] * len(test)), "mean_constant": sip_of(test, [Bbar] * len(test)), "predicted": sip_of(test, pred_B(f, test)),
            "own": sip_of(test, [proj(c["M"]).float() for c in test]), "chunks_train": len(train), "chunks_test": len(test)}


for L in [int(v) for v in a.L.split(",")]:
    dtr, dte, tc = chunks_of("diptrain", L), chunks_of("dip", L), chunks_of("tcfix", L); out[L] = {}
    r = run(dtr, dte); out[L]["dip_train_to_test"] = r; share = (r["mean_constant"] - r["predicted"]) / max(r["mean_constant"] - r["own"], 1e-9)
    print(f"\n== chunks of {L / 60:.0f} s.  DIP-IMU: fitted on the 8 train subjects ({r['chunks_train']} chunks), applied to the 2 test subjects ({r['chunks_test']} chunks); unadapted models (mean of 4)")
    print(f"   SIP on DIP-IMU test: as predicted {r['raw']:.2f} | + mean constant of the train subjects {r['mean_constant']:.2f} | + constant predicted per chunk from label-free statistics {r['predicted']:.2f} | + the chunk's own constant (ceiling) {r['own']:.2f}"
          f"   -> predictable share of the gap {100 * share:.0f} %  (ridge {r['lambda']})")
    for name, ch in (("DIP-IMU, all ten subjects", dtr + dte), ("TotalCapture (re-aligned), five subjects", tc)):
        subs = sorted(set(c["subj"] for c in ch)); acc = {k: 0.0 for k in ("raw", "mean_constant", "predicted", "own")}; n = 0
        for sj in subs:
            te = [c for c in ch if c["subj"] == sj]; r = run([c for c in ch if c["subj"] != sj], te, lams=(0.3, 1.0, 3.0, 10.0)); w = sum(c["n"] for c in te); n += w
            for k in acc:
                acc[k] += r[k] * w
        acc = {k: v / n for k, v in acc.items()}; share = (acc["mean_constant"] - acc["predicted"]) / max(acc["mean_constant"] - acc["own"], 1e-9); out[L][name] = acc | {"share": share}
        print(f"   {name}, each subject from the others: as predicted {acc['raw']:.2f} | + mean constant of the others {acc['mean_constant']:.2f} | + predicted per chunk {acc['predicted']:.2f} | + own (ceiling) {acc['own']:.2f}   -> predictable share {100 * share:.0f} %")
    (OUT / "recctx.json").write_text(json.dumps(out, indent=1))
print("ERR RECCTX DONE")
