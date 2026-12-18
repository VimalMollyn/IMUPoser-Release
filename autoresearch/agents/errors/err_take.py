"""Team "errors": a closer look at single takes (default: TotalCapture s5_freestyle3, SIP 39.6): error over time, a wide scan of the time
shift between prediction and label, and sensor-against-label-bone disagreement over time.  CPU.
  runcpu.sh $B/agents/errors/err_take.py [--take s5_freestyle3] [--model s6_384BE_s1] [--set tc]"""
import argparse, importlib.util, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from err_common import *                                          # noqa: F401,F403
sp = importlib.util.spec_from_file_location("pre", str(REPO / "scripts/1. Preprocessing/six_imu_preprocess.py")); pre = importlib.util.module_from_spec(sp); sp.loader.exec_module(pre)
ap = argparse.ArgumentParser(); ap.add_argument("--take", default="s5_freestyle3"); ap.add_argument("--model", default="s6_384BE_s1"); ap.add_argument("--set", default="tc"); ap.add_argument("--token", default="amass")
ap.add_argument("--maxlag", type=int, default=240); a = ap.parse_args(); torch.set_grad_enabled(False); T_ = lambda x: x.transpose(-1, -2)
seqs = load_seqs(a.set); i = [k for k, s in enumerate(seqs) if s[0].endswith(a.take)][0]; name, acc, ori, pose = seqs[i]
P = six.r6d_to_mat(torch.load(OUT / "preds" / f"{a.model}__{a.set}__{a.token}.pt")["pred"][i].view(-1, 15, 6)); G = six.r6d_to_mat(six.target_of(pose).view(-1, 15, 6)); n = len(G)
body = pre.ParametricModel(str(pre.SMPL), device=torch.device("cpu")); bone, vert = pre.fk_sensors(body, pose, None, None, torch.device("cpu")); sacc = pre.syn_acc(vert)
e = ang(P, G); sip = e[:, SIP15].mean(1); sb = ang(ori, bone); out = {"take": name, "frames": n, "sip": float(sip.mean())}
print(f"{name}: {n} frames, SIP {float(sip.mean()):.2f}")
print("  per 5 s block: SIP | sensor against label bone, deg (" + ", ".join(SENSORS) + ") | measured / synthetic leaf-minus-pelvis acceleration RMS"); out["blocks"] = []
am = acc[:, :5] - acc[:, 5:]; asy = sacc[:, :5] - sacc[:, 5:]
for s in range(0, n, 300):
    b = slice(s, min(s + 300, n)); row = [float(sip[b].mean())] + sb[b].mean(0).tolist() + [float(am[b].pow(2).sum(-1).mean().sqrt()), float(asy[b].pow(2).sum(-1).mean().sqrt())]; out["blocks"].append(row)
    print(f"    {s / 60:6.1f} s  {row[0]:6.2f} | " + " ".join(f"{v:6.1f}" for v in row[1:7]) + f" | {row[7]:5.2f} / {row[8]:5.2f}")
# wide time-shift scans: prediction against label, and measured against label-synthesised orientation / acceleration
L = a.maxlag; ks = list(range(-L, L + 1, 2)); cur = []; curo = []; cura = []
for k in ks:
    cur.append(float(ang(P[L + k:n - L + k, SIP15], G[L:n - L, SIP15]).mean())); curo.append(float(ang(ori[L + k:n - L + k], bone[L:n - L]).mean()))
    u, v = am[L + k:n - L + k], asy[L:n - L]; cura.append(float((u * v).sum() / (u.pow(2).sum() * v.pow(2).sum()).sqrt()))
kb = ks[min(range(len(ks)), key=lambda j: cur[j])]; ko = ks[min(range(len(ks)), key=lambda j: curo[j])]; ka = ks[max(range(len(ks)), key=lambda j: cura[j])]
out["lag"] = {"sip_best_shift": kb, "sip_at_best": min(cur), "sip_at_0": cur[ks.index(0)], "ori_best_shift": ko, "ori_at_best": min(curo), "ori_at_0": curo[ks.index(0)], "acc_best_shift": ka, "acc_corr_at_best": max(cura), "acc_corr_at_0": cura[ks.index(0)]}
print(f"  time shift scan (+-{L} frames; shift = signal taken that many frames LATER than the label):")
print(f"    prediction vs label: SIP {cur[ks.index(0)]:.2f} at 0, best {min(cur):.2f} at {kb:+d} frames")
print(f"    sensor orientation vs label bone (mean of six): {curo[ks.index(0)]:.2f} deg at 0, best {min(curo):.2f} at {ko:+d} frames")
print(f"    measured vs synthetic acceleration correlation: {cura[ks.index(0)]:.2f} at 0, best {max(cura):.2f} at {ka:+d} frames")
(OUT / f"take_{a.take}_{a.model}.json").write_text(json.dumps(out, indent=1))
