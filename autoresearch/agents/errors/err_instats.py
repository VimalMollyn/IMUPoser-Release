"""Team "errors", input side without a model: how do the real test sensors differ from what the training data's synthetic sensors
would have been for the same labels, and does that predict where the models fail?  CPU only.  Uses the labels (diagnostic).

Per sequence and sensor:
  orientation  M_t = bone_t^T ori_t (sensor against its label bone): the constant part per sequence (deg), what is left around it
               (mean angle), how much of that residual is heading (rotation about the vertical, in the world frame) and how much is
               slower than 0.2 Hz; the same per subject; and the orientation of the leaf sensors relative to the pelvis sensor as the
               model sees it, against the label's.
  acceleration leaf-minus-pelvis acceleration measured against synthesised from the label (independent of root translation): RMS of
               each, RMS difference, correlation, the lag (frames) of best correlation.
Then, per 2 s window: rank correlation of the models' SIP error (mean of the listed models) with speed, acceleration size, input
orientation error, acceleration mismatch, knee / elbow flexion.

  runcpu.sh $B/agents/errors/err_instats.py [--sets tc,dip,diptrain,nymeria] """
import argparse, glob, importlib.util, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from err_common import *                                          # noqa: F401,F403
sp = importlib.util.spec_from_file_location("pre", str(REPO / "scripts/1. Preprocessing/six_imu_preprocess.py")); pre = importlib.util.module_from_spec(sp); sp.loader.exec_module(pre)
ap = argparse.ArgumentParser(); ap.add_argument("--sets", default="tc,dip,diptrain,nymeria"); a = ap.parse_args(); torch.set_num_threads(16); torch.set_grad_enabled(False)
cpu = torch.device("cpu"); body = pre.ParametricModel(str(pre.SMPL), device=cpu); T_ = lambda x: x.transpose(-1, -2); I6 = torch.eye(3).expand(6, 3, 3)
MODELS = {"tc": ([SHORT[r] for r in S6], "amass"), "tcfix": ([SHORT[r] for r in S6], "amass"), "dip": ([SHORT[r] for r in JT], "dip")}


def tri(v, n=4):
    """Triangular smoothing over +-(n-1) frames (what a second difference over +-n frames does to an acceleration)."""
    w = torch.tensor([n - abs(j) for j in range(-n + 1, n)], dtype=v.dtype) / n ** 2; x = v.reshape(len(v), -1).t().unsqueeze(1)
    return torch.nn.functional.conv1d(torch.nn.functional.pad(x, (n - 1, n - 1), mode="replicate"), w.view(1, 1, -1)).squeeze(1).t().reshape(v.shape)


def spearman(x, y):
    rx = torch.argsort(torch.argsort(x)).double(); ry = torch.argsort(torch.argsort(y)).double(); rx -= rx.mean(); ry -= ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-12))


def load(key):
    if key == "nymeria":                                          # measured Xsens trackers that are IN the training data, for reference: 12 recordings at even spacing
        fs = sorted(glob.glob(str(DATA / "nymeria_xdir" / "*.pt"))); fs = [fs[i * len(fs) // 12] for i in range(12)]; out = []
        for f in fs:
            d = torch.load(f)
            for i in range(len(d["pose"])):
                out.append((f"{Path(f).stem}/{d['names'][i]}", d["acc"][i].float()[:36000], d["ori"][i].float()[:36000], d["pose"][i].float()[:36000], d["shape"][i].float(), Path(f).stem[:24]))
        return out
    return [(n, acc, ori, pose, None, subject_of(key, n)) for n, acc, ori, pose in load_seqs(key)]


for key in a.sets.split(","):
    seqs = load(key); S = len(seqs); subj = [s[5] for s in seqs]; subs = sorted(set(subj)); rows = []; mom = []; frame = []
    for name, acc, ori, pose, shape, sj in seqs:
        bone, vert = pre.fk_sensors(body, pose, shape, None, cpu); sacc = pre.syn_acc(vert); Mt = T_(bone) @ ori; Mq = proj(Mt.double().sum(0)).float(); mom.append(Mt.double().sum(0))
        res = ang(Mt, Mq.expand_as(Mt)); w = rotvec(ori @ T_(Mq) @ T_(bone)).double(); wc = w - w.mean(0)                 # residual in the world frame (y is up)
        X = torch.fft.fft(wc, dim=0); f = torch.fft.fftfreq(len(w), 1 / 60.0).abs(); pw = (X.abs() ** 2).sum(-1); slow = pw[f < 0.2].sum(0) / pw.sum(0).clamp_min(1e-12)
        rel = lambda o: T_(o[:, 5:]) @ o[:, :5]; relerr = ang(rel(ori), rel(bone)); relerr_c = ang(rel(ori @ T_(Mq)), rel(bone))
        am = acc[:, :5] - acc[:, 5:]; asy = sacc[:, :5] - sacc[:, 5:]; ams = tri(am); rms = lambda v: v.pow(2).sum(-1).mean(0).sqrt()
        cc = lambda u, v: (u * v).sum((0, 2)) / (u.pow(2).sum((0, 2)) * v.pow(2).sum((0, 2))).sqrt().clamp_min(1e-12)
        lagc = torch.stack([cc(ams[12 + k:len(am) - 12 + k], asy[12:len(am) - 12]) for k in range(-8, 9)]) if len(am) > 60 else torch.zeros(17, 5)
        rows.append(dict(name=name, subject=sj, frames=len(acc), const=ang(Mq, I6).tolist(), resid=res.mean(0).tolist(), resid_rms=res.pow(2).mean(0).sqrt().tolist(),
                         yaw_share=(w[..., 1].pow(2).mean(0) / w.pow(2).sum(-1).mean(0).clamp_min(1e-12)).tolist(), slow_share=slow.tolist(), rel_err=relerr.mean(0).tolist(), rel_err_const_removed=relerr_c.mean(0).tolist(),
                         acc_meas=rms(am).tolist(), acc_meas_smooth=rms(ams).tolist(), acc_syn=rms(asy).tolist(), acc_diff=rms(am - asy).tolist(), acc_diff_smooth=rms(ams - asy).tolist(), acc_corr=cc(ams, asy).tolist(),
                         acc_pelvis=float(acc[:, 5].pow(2).sum(-1).mean().sqrt()), lag_frames=(lagc.argmax(0) - 8).tolist(), lag_corr=lagc.max(0).values.tolist()))
        frame.append(dict(relerr=relerr.mean(1), relerr_c=relerr_c.mean(1), accd=(ams - asy).norm(dim=-1).mean(1), accm=am.norm(dim=-1).mean(1), pose=pose))
    Msub = {s: proj(sum(m for m, q in zip(mom, subj) if q == s)).float() for s in subs}
    for r, m in zip(rows, mom):
        r["const_vs_subject"] = ang(proj(m).float(), Msub[r["subject"]]).tolist()
    W = torch.tensor([r["frames"] for r in rows], dtype=torch.float); wm = lambda k: ((torch.tensor([r[k] for r in rows]) * W[:, None]).sum(0) / W.sum()).tolist()
    agg = {k: wm(k) for k in ("const", "resid", "yaw_share", "slow_share", "rel_err", "rel_err_const_removed", "acc_meas", "acc_meas_smooth", "acc_syn", "acc_diff", "acc_diff_smooth", "acc_corr", "const_vs_subject", "lag_corr")}
    agg["subject_const"] = {s: ang(Msub[s], I6).tolist() for s in subs} if len(subs) <= 12 else {}; agg["subject_const_rotvec"] = {s: rotvec(Msub[s]).tolist() for s in subs} if len(subs) <= 12 else {}
    f6 = lambda v: " ".join(f"{x:6.2f}" for x in v)
    print(f"\n==================== {key}: {S} sequences, {int(W.sum())} frames; frame-weighted means over sequences; sensors: " + ", ".join(SENSORS))
    print(f"  sensor against its label bone: constant per sequence (deg)      {f6(agg['const'])}")
    print(f"     that constant against the subject's constant (deg)           {f6(agg['const_vs_subject'])}")
    print(f"     residual around the sequence constant, mean angle (deg)      {f6(agg['resid'])}")
    print(f"     share of the residual that is heading (about the vertical)   {f6(agg['yaw_share'])}")
    print(f"     share of the residual slower than 0.2 Hz                     {f6(agg['slow_share'])}")
    print(f"  leaf relative to the pelvis sensor, as the model sees it (deg)  {f6(agg['rel_err'])}   with the sequence constants removed {f6(agg['rel_err_const_removed'])}")
    print(f"  leaf-minus-pelvis acceleration RMS (m/s^2): measured {f6(agg['acc_meas'])} | measured, smoothed {f6(agg['acc_meas_smooth'])} | synthetic from the label {f6(agg['acc_syn'])}")
    print(f"     difference {f6(agg['acc_diff'])} | difference, measured smoothed {f6(agg['acc_diff_smooth'])} | correlation {f6(agg['acc_corr'])} | at the best lag {f6(agg['lag_corr'])}")
    lags = torch.tensor([r["lag_frames"] for r in rows]).float(); print(f"     lag of best correlation (frames; measured later than the label = +): median {f6(lags.median(0).values.tolist())}, range {int(lags.min())} .. {int(lags.max())}")
    for s in agg["subject_const"]:
        print(f"  subject {s}: constant per sensor (deg) {f6(agg['subject_const'][s])} | as rotation vectors in the sensor frame: " + "  ".join("[" + ",".join(f"{x:+5.1f}" for x in v) + "]" for v in agg["subject_const_rotvec"][s]))
    out = {"sequences": rows, "mean": agg}
    if key in MODELS:                                             # per 2 s window: what goes with the models' error
        ms, tok = MODELS[key]; pk = "tc" if key == "tcfix" else key; nm = [s[0] for s in seqs]
        P = [[six.r6d_to_mat(p.view(-1, 15, 6)) for p in cut_pred(key, nm, torch.load(OUT / "preds" / f"{m}__{pk}__{tok}.pt")["pred"])] for m in ms if (OUT / "preds" / f"{m}__{pk}__{tok}.pt").exists()]
        cols = {k: [] for k in ("sip", "hips", "shoulders", "speed", "acc size", "input orientation error", "... constant removed", "acceleration mismatch", "knee flexion", "elbow flexion", "seq")}
        for i, (name, acc, ori, pose, shape, sj) in enumerate(seqs):
            G = six.r6d_to_mat(six.target_of(pose).view(-1, 15, 6)); e = sum(ang(p[i], G) for p in P) / len(P); n = len(G) // 120
            if n == 0:
                continue
            sp = torch.zeros(len(G)); sp[1:] = ang(G[1:, SIP15], G[:-1, SIP15]).mean(1) * 60; w = lambda v: v[:n * 120].reshape(n, 120, *v.shape[1:]).flatten(1).mean(1)
            for k, v in (("sip", e[:, SIP15].mean(1)), ("hips", e[:, SIP15[:2]].mean(1)), ("shoulders", e[:, SIP15[2:]].mean(1)), ("speed", sp), ("acc size", frame[i]["accm"]), ("input orientation error", frame[i]["relerr"]),
                         ("... constant removed", frame[i]["relerr_c"]), ("acceleration mismatch", frame[i]["accd"]), ("knee flexion", ang(G[:, [0, 1]], G[:, [3, 4]]).mean(1)), ("elbow flexion", ang(G[:, [11, 12]], G[:, [13, 14]]).mean(1))):
                cols[k].append(w(v))
            cols["seq"].append(torch.full((n,), float(i)))
        cols = {k: torch.cat(v) for k, v in cols.items()}; out["window_spearman"] = {}
        print(f"  rank correlation over {len(cols['sip'])} windows of 2 s between the models' error and: (SIP | hips | shoulders)")
        for k in ("speed", "acc size", "input orientation error", "... constant removed", "acceleration mismatch", "knee flexion", "elbow flexion"):
            r = [spearman(cols[k], cols[t]) for t in ("sip", "hips", "shoulders")]; out["window_spearman"][k] = r; print(f"     {k:28s} {r[0]:+.2f} | {r[1]:+.2f} | {r[2]:+.2f}")
        # per sequence: rank correlation of SIP with the input statistics
        seq_sip = torch.tensor([float(cols["sip"][cols["seq"] == i].mean()) if (cols["seq"] == i).any() else float("nan") for i in range(S)]); ok = ~torch.isnan(seq_sip); out["sequence_spearman"] = {}
        for k, v in (("sensor constant, mean of the six", torch.tensor([sum(r["const"]) / 6 for r in rows])), ("sensor residual, mean of the six", torch.tensor([sum(r["resid"]) / 6 for r in rows])),
                     ("leaf-vs-pelvis orientation error", torch.tensor([sum(r["rel_err"]) / 5 for r in rows])), ("acceleration mismatch (smoothed)", torch.tensor([sum(r["acc_diff_smooth"]) / 5 for r in rows])),
                     ("acceleration size", torch.tensor([sum(r["acc_meas"]) / 5 for r in rows]))):
            out["sequence_spearman"][k] = spearman(v[ok], seq_sip[ok]); print(f"  per sequence ({int(ok.sum())}): rank correlation of SIP with {k:36s} {out['sequence_spearman'][k]:+.2f}")
    (OUT / f"instats_{key}.json").write_text(json.dumps(out, indent=1))
print("ERR INSTATS DONE", flush=True)
