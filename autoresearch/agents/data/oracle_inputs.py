"""Team DATA, analysis 1: what in the INPUT of the two real test sets costs SIP (inference only, CPU).

For a frozen checkpoint the test inputs are replaced step by step by what the synthetic training sensors would have been
for the same labelled motion:
  real          as recorded
  subjconst     sensor orientation times one constant per subject and sensor (chordal mean of sensor-to-label-bone rotation;
                fitted with labels, model-free): removes constant mounting / calibration offsets
  seqconst      the same, one constant per take
  oracle_ori    sensor orientations := label bone orientations (also removes the time-varying part)
  oracle_<part> only forearms / lower legs / head / pelvis replaced
  syn_acc       leaf accelerations relative to the pelvis := synthesised from the label pose exactly as in training
                (vertex second difference over +-4 frames); pelvis acceleration stays as measured (files have no translation)
  smooth_acc    measured accelerations low-passed with the triangular kernel a +-4 frame second difference implies
  zero_acc      all accelerations zero
  oracle_both   oracle_ori + syn_acc
Every variant uses the labels (a diagnostic of headroom, never a method).  Per-frame errors and the SIP joints' predicted and
labelled rotations of the 'real' variant are saved for the other analyses.

  python oracle_inputs.py --ckpt <run>/best.pt --token amass --test tc --tag pre     [--variants real,oracle_ori,...]
"""
import argparse, json, time
import numpy as np
import torch
from common import *                                             # noqa: F401,F403
from imuposer import math as M
from imuposer.smpl.parametricModel import ParametricModel

SAVE_J = [1, 2, 16, 17, 13, 14, 4, 5, 18, 19, 9, 3, 6, 12, 15]


def tri_smooth(a, n=4):
    """Convolve (T,6,3) with the triangular kernel of half-width n frames (what the +-n second difference does to the true acceleration)."""
    k = torch.tensor([n - abs(i) for i in range(-n + 1, n)], dtype=torch.float32); k = k / k.sum()
    x = a.permute(1, 2, 0).reshape(-1, 1, len(a)); x = torch.nn.functional.pad(x, (n - 1, n - 1), mode="replicate")
    return torch.nn.functional.conv1d(x, k.view(1, 1, -1)).reshape(6, 3, len(a)).permute(2, 0, 1)


def mount_const(ori, bone):
    """Chordal mean of bone^T ori over frames, per sensor: (T,6,3,3) x2 -> (6,3,3)."""
    return proj((bone.transpose(-1, -2) @ ori).sum(0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--token", default="amass"); ap.add_argument("--test", default="tc")
    ap.add_argument("--tag", required=True); ap.add_argument("--variants", default="real,subjconst,seqconst,oracle_ori,oracle_forearms,oracle_legs,oracle_head,oracle_pelvis,syn_acc,smooth_acc,zero_acc,oracle_both")
    ap.add_argument("--file", default="", help="another six60 file instead of a test set (e.g. amass/TotalCapture.pt)")
    a = ap.parse_args(); dev = torch.device("cpu")
    ck = torch.load(a.ckpt, map_location="cpu"); cfg = ck["cfg"]; model = S.build(cfg, cfg["T"]); model.load_state_dict(ck["state_dict"]); model.eval()
    g = S.GROUPS.index(a.token) if cfg.get("tok") else None; T = cfg["T"]; ev = S.Evaluator(dev); body = ParametricModel(str(S.SMPL))
    path = a.file if a.file.startswith("/") else D + "/" + (a.file or S.TEST_SETS[a.test])        # --file: a six60 file, or a glob of files anywhere
    import glob as _g
    d = load_many(sorted(_g.glob(path))); n = len(d["pose"]); names = d["names"]; subj = [subject_of(str(x)) for x in names]
    bones, syn = [], []
    for i in range(n):                                            # label bones and label-synthesised accelerations of every take
        pose = d["pose"][i].float(); Rl = M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(-1, 24, 3, 3); G = S.global_rot(Rl)
        bones.append(G[:, SENS_J]); _, v = P.fk_sensors(body, pose, None, None, dev); syn.append(P.syn_acc(v))
    Cs = {}                                                       # subject constants
    for s in sorted(set(subj)):
        ii = [i for i in range(n) if subj[i] == s]
        Cs[s] = proj(torch.stack([(bones[i].transpose(-1, -2) @ d["ori"][i].float()).sum(0) for i in ii]).sum(0))
    res = {}; t0 = time.time(); keep = {}
    for var in a.variants.split(","):
        tot = {}; per = {}
        for i in range(n):
            acc = d["acc"][i].float().clone(); ori = d["ori"][i].float().clone(); pose = d["pose"][i].float(); bn = bones[i]
            if var == "subjconst":
                ori = ori @ Cs[subj[i]].transpose(-1, -2)
            elif var == "seqconst":
                ori = ori @ mount_const(ori, bn).transpose(-1, -2)
            elif var in ("oracle_ori", "oracle_both"):
                ori = bn.clone()
            elif var.startswith("oracle_"):
                k = {"forearms": [0, 1], "legs": [2, 3], "head": [4], "pelvis": [5]}[var[7:]]; ori[:, k] = bn[:, k]
            if var in ("syn_acc", "oracle_both"):
                acc = torch.cat([syn[i][:, :5] - syn[i][:, 5:] + acc[:, 5:], acc[:, 5:]], 1)
            elif var == "smooth_acc":
                acc = tri_smooth(acc)
            elif var == "zero_acc":
                acc = torch.zeros_like(acc)
            x = S.normalize_input(acc, ori); p = S.predict(model, x, T, T // 4, dev, g=g)
            r = ev.seq(p, ori[:, 5], pose, False)
            for grp in ("all", subj[i]):
                t = per.setdefault(grp, {"n": 0, "sip": 0.0, "ang": 0.0, "pos": 0.0})
                for k in t:
                    t[k] += r[k]
            if var == "real":                                     # per-frame detail for the other analyses
                Tn = len(p); Pl = S.full_local(S.r6d_to_mat(p.view(Tn, 15, 6)), ori[:, 5]); Tl = M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(Tn, 24, 3, 3).clone()
                Pl[:, S.IGNORED] = torch.eye(3); Tl[:, S.IGNORED] = torch.eye(3); Gp = S.global_rot(Pl); Gt = S.global_rot(Tl); e = S.angle_deg(Gp, Gt)
                keep.setdefault("err", []).append(e.numpy().astype(np.float16)); keep.setdefault("Gp", []).append(Gp[:, SAVE_J].numpy().astype(np.float16))
                keep.setdefault("Gt", []).append(Gt[:, SAVE_J].numpy().astype(np.float16)); keep.setdefault("len", []).append(Tn)
        res[var] = {k: {"frames": v["n"], "sip": v["sip"] / v["n"], "ang": v["ang"] / v["n"], "pos_cm": 100 * v["pos"] / v["n"]} for k, v in per.items()}
        o = res[var]["all"]; print(f"{a.tag} {var:16s} SIP {o['sip']:.2f} ang {o['ang']:.2f} pos {o['pos_cm']:.2f} | " +
                                   " ".join(f"{k} {v['sip']:.2f}" for k, v in sorted(res[var].items()) if k != "all") + f" ({time.time() - t0:.0f}s)", flush=True)
    json.dump({"ckpt": a.ckpt, "token": a.token, "file": path, "res": res}, open(f"{OUT}/oracle_{a.tag}.json", "w"), indent=1)
    if keep:
        np.savez(f"{OUT}/pred_{a.tag}.npz", err=np.concatenate(keep["err"]), Gp=np.concatenate(keep["Gp"]), Gt=np.concatenate(keep["Gt"]), lens=np.array(keep["len"]),
                 names=np.array([str(x) for x in names]), joints=np.array(SAVE_J))
    print("ORACLE DONE", a.tag, flush=True)


if __name__ == "__main__":
    main()
