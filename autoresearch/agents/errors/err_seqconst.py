"""Team "errors": are the per-recording constant offsets on DIP-IMU test a property of the recordings (labels / content) or of the model?
The same constants (prediction ~ label @ B, per recording and SIP joint) are fitted for two model families that share no DIP-specific
training: the joint-trained models (know DIP-IMU train) and the unadapted ones (never saw DIP-IMU).  If the recordings' offsets agree
between the families once each family's own mean is taken out, they belong to the recordings.  Also: how far apart are the constants of
(a) two parts of one recording number (01_a / 01_b / 01_c), (b) different recording numbers of one subject, (c) different subjects.
  runcpu.sh $B/agents/errors/err_seqconst.py"""
import itertools, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from err_common import *                                          # noqa: F401,F403
torch.set_grad_enabled(False); T_ = lambda x: x.transpose(-1, -2); out = {}
for key, fams in (("dip", {"joint-trained": ([SHORT[r] for r in JT], "dip"), "unadapted": ([SHORT[r] for r in S6], "amass")}), ("tcfix", {"unadapted": ([SHORT[r] for r in S6], "amass"), "joint-trained (amass vector)": ([SHORT[r] for r in JT], "amass")})):
    seqs = load_seqs(key); names = [s[0].split("/", 1)[1] for s in seqs]; G = [six.r6d_to_mat(six.target_of(s[3]).view(-1, 15, 6))[:, SIP15] for s in seqs]; S = len(G); RV = {}; BB = {}
    for fam, (ms, tok) in fams.items():
        Bs = []
        for m in ms:
            d = torch.load(OUT / "preds" / f"{m}__{'tc' if key == 'tcfix' else key}__{tok}.pt"); P = [six.r6d_to_mat(p.view(-1, 15, 6))[:, SIP15] for p in cut_pred(key, d["names"], d["pred"])]
            Bs.append(torch.stack([proj((T_(g) @ p).double().sum(0)) for p, g in zip(P, G)]))
        B = proj(sum(Bs)); BB[fam] = B; RV[fam] = rotvec(B.float())                                # (S,4,3)
    f1, f2 = list(fams); a = RV[f1] - RV[f1].mean(0); b = RV[f2] - RV[f2].mean(0)
    r_all = float((a * b).sum() / (a.norm() * b.norm())); r_h = float((a[:, :2] * b[:, :2]).sum() / (a[:, :2].norm() * b[:, :2].norm())); r_s = float((a[:, 2:] * b[:, 2:]).sum() / (a[:, 2:].norm() * b[:, 2:].norm()))
    rms = lambda v: float(v.pow(2).sum(-1).mean().sqrt())
    print(f"\n== {key}: per-recording constants at the SIP joints, {S} recordings")
    print(f"  size around the family's own mean (RMS deg per joint): {f1} {rms(a):.2f} (hips {rms(a[:, :2]):.2f}, shoulders {rms(a[:, 2:]):.2f}); {f2} {rms(b):.2f} (hips {rms(b[:, :2]):.2f}, shoulders {rms(b[:, 2:]):.2f})")
    print(f"  correlation of the recordings' offsets between the two families: all {r_all:+.2f}, hips {r_h:+.2f}, shoulders {r_s:+.2f}")
    out[key] = {"families": [f1, f2], "rms": [rms(a), rms(b)], "corr_all": r_all, "corr_hips": r_h, "corr_shoulders": r_s, "rotvec": {f: {n: RV[f][i].tolist() for i, n in enumerate(names)} for f in fams}}
    fam = f1; subj = [subject_of(key, s[0]) for s in seqs]; rec = [n.split("/")[-1][:2] if key == "dip" else n.split("_")[1].rstrip("0123456789") for n in names]; grp = {"same subject, same recording number / activity": [], "same subject, different recording number / activity": [], "different subjects": []}
    for i, j in itertools.combinations(range(S), 2):
        d = float(ang(BB[fam][i].float(), BB[fam][j].float()).mean())
        grp["different subjects" if subj[i] != subj[j] else ("same subject, same recording number / activity" if rec[i] == rec[j] else "same subject, different recording number / activity")].append(d)
    print(f"  distance between two recordings' constants ({fam}; mean over the four SIP joints, deg): " + "; ".join(f"{k}: {sum(v) / len(v):.2f} ({len(v)} pairs)" for k, v in grp.items() if v)); out[key]["distance"] = {k: sum(v) / len(v) for k, v in grp.items() if v}
    print("  recording | " + " | ".join(f"{f}: L hip, R hip, L shoulder, R shoulder (rotation vectors, bone frame, deg)" for f in fams))
    for i, n in enumerate(names):
        print(f"    {n:18s} | " + " | ".join("  ".join("[" + ",".join(f"{x:+5.1f}" for x in v) + "]" for v in RV[f][i].tolist()) for f in fams))
(OUT / "seqconst.json").write_text(json.dumps(out, indent=1)); print("ERR SEQCONST DONE")
