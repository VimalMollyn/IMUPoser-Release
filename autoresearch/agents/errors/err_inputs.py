"""Team "errors", input side: what does each imperfection of the real sensor data cost, measured THROUGH the frozen model?
The sensor inputs of a test file are replaced, one piece at a time, by what the training data's synthetic sensors would have been
for the same labels, and the model is scored again.  Everything here uses the test labels to build inputs: diagnostic ceilings, not methods.

  ori   bone_<sensor> / bone_arms / bone_legs / bone_all : that sensor's orientation := the label's bone orientation
        const_seq / const_subj / const_cv / const_loso    : only a constant rotation per sensor removed (ori @ M^T; M = mean of bone^T ori over the
                                                            sequence / the subject / the subject's OTHER sequences / the OTHER subjects)
        dyn_seq                                            : the opposite: bone @ M_seq (constant kept, frame-to-frame sensor error removed)
  acc   synrel : leaf-minus-pelvis accelerations := synthetic ones from the label (independent of root translation); pelvis acceleration as measured
        acc0 / accrel0 / accpel0 : all / leaf-relative / pelvis accelerations set to zero (how much the model leans on them)
  ideal = bone_all + synrel

  run5.sh $B/agents/errors/err_inputs.py --model s6_384BE_s1 --set tc [--variants a,b,...] [--save ideal,bone_all]
Output: inputs_<model>__<set>.json (per variant: SIP / angular, per subject, per SIP joint) and optional predictions preds/<model>__<set>__<variant>.pt."""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from err_common import *                                          # noqa: F401,F403
M = six.M
sp = importlib.util.spec_from_file_location("pre", str(REPO / "scripts/1. Preprocessing/six_imu_preprocess.py")); pre = importlib.util.module_from_spec(sp); sp.loader.exec_module(pre)

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--set", required=True); ap.add_argument("--variants", default=""); ap.add_argument("--save", default="")
ap.add_argument("--token", default=""); a = ap.parse_args()
dev = device(); run = {v: k for k, v in SHORT.items()}[a.model]; which = "last" if run.startswith("jt_") else "best"
tok = a.token or ("dip" if (run.startswith("jt_") and a.set in ("dip", "diptrain")) else "amass")
model, cfg = load_model(run, which, dev); T = cfg["T"]; g = six.GROUPS.index(tok) if cfg.get("tok") else None
body = pre.ParametricModel(str(pre.SMPL), device=dev)
if a.set == "tcsyn":                                              # synthetic file: keep the body shapes, to check the substitution code (must reproduce the base score)
    d = torch.load(DATA / FILES["tcsyn"]); seqs = [(f"TotalCapture/{n}", d["acc"][i].float(), d["ori"][i].float(), d["pose"][i].float()) for i, n in enumerate(d["names"])]; shapes = [s.float() for s in d["shape"]]
else:
    seqs = load_seqs(a.set); shapes = [None] * len(seqs)
subj = [subject_of(a.set, s[0]) for s in seqs]; S = sorted(set(subj))

# per sequence: label bones of the six sensors, synthetic accelerations of the six sensor points with the root joint held at the origin,
# and the moment of bone^T ori per sensor (for the constant rotations)
bones, saccs, moms, Gs, skins, mixes = [], [], [], [], [], []
Wskin = body._skinning_weights[pre.VI.to(dev)].cpu()              # (6,24): how the skin at each sensor point follows the bones (pelvis point: 0.59 root + 0.38 spine1; forearm: 0.84 elbow + 0.15 wrist)
for (name, acc, ori, pose), sh in zip(seqs, shapes):
    bone, vert = pre.fk_sensors(body, pose, sh, None, dev); bones.append(bone); saccs.append(pre.syn_acc(vert))
    Gall = six.global_rot(M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(-1, 24, 3, 3)); skins.append(proj(torch.einsum("sk,tkij->tsij", Wskin, Gall))); mixes.append(Gall[:, [0, 3]])
    moms.append((bone.transpose(-1, -2) @ ori).double().sum(0)); Gs.append(six.r6d_to_mat(six.target_of(pose).view(-1, 15, 6)))
mom_s = {s: sum(m for m, q in zip(moms, subj) if q == s) for s in S}; mom_all = sum(moms)
Mseq = [proj(m).float() for m in moms]; Msub = {s: proj(mom_s[s]).float() for s in S}
Mcv = [proj(mom_s[q] - m).float() for m, q in zip(moms, subj)]; Mloso = {s: proj(mom_all - mom_s[s]).float() for s in S}
SID = {"Lfa": [0], "Rfa": [1], "Lll": [2], "Rll": [3], "head": [4], "pelvis": [5], "arms": [0, 1], "legs": [2, 3], "leaves": [0, 1, 2, 3, 4], "all": [0, 1, 2, 3, 4, 5]}


def variant(v, i):
    _, acc, ori, _ = seqs[i]; bone, sacc = bones[i], saccs[i]; acc, ori = acc.clone(), ori.clone()
    for part in v.split("+"):
        if part == "base":
            pass
        elif part == "ideal":
            ori = bone.clone(); acc[:, :5] = (sacc[:, :5] - sacc[:, 5:]) + acc[:, 5:]
        elif part.startswith("bone_"):
            k = SID[part[5:]]; ori[:, k] = bone[:, k]
        elif part.startswith("skin_"):                             # the label's SKIN orientation at the sensor point (blend of the bones by the body model's skinning weights) instead of the bone
            k = SID[part[5:]]; ori[:, k] = skins[i][:, k]
        elif part.startswith("pelvmix"):                           # pelvis sensor := blend of the label's root and spine1 rotations, weight of spine1 in percent (pelvmix38 ~ the skin)
            al = float(part[7:]) / 100; ori[:, 5] = proj((1 - al) * mixes[i][:, 0] + al * mixes[i][:, 1])
        elif part == "const_seq":
            ori = ori @ Mseq[i].transpose(-1, -2)
        elif part == "const_subj":
            ori = ori @ Msub[subj[i]].transpose(-1, -2)
        elif part == "const_cv":
            ori = ori @ Mcv[i].transpose(-1, -2)
        elif part == "const_loso":
            ori = ori @ Mloso[subj[i]].transpose(-1, -2)
        elif part == "dyn_seq":
            ori = bone @ Mseq[i]
        elif part == "dyn_subj":
            ori = bone @ Msub[subj[i]]
        elif part.split("_")[0] in ("cseq", "csubj", "ccv", "closo", "dseq", "dsubj"):          # the same on a subset of the sensors, e.g. csubj_pelvis, dseq_arms
            kind, k = part.split("_")[0], SID[part.split("_", 1)[1]]; Mk = {"cseq": Mseq[i], "csubj": Msub[subj[i]], "ccv": Mcv[i], "closo": Mloso[subj[i]], "dseq": Mseq[i], "dsubj": Msub[subj[i]]}[kind]
            ori[:, k] = (bone[:, k] @ Mk[k]) if kind[0] == "d" else (ori[:, k] @ Mk[k].transpose(-1, -2))
        elif part == "synrel":
            acc[:, :5] = (sacc[:, :5] - sacc[:, 5:]) + acc[:, 5:]
        elif part == "acc0":
            acc = torch.zeros_like(acc)
        elif part == "accrel0":
            acc[:, :5] = acc[:, 5:].expand(-1, 5, -1).clone()
        elif part == "accpel0":
            acc[:, :5] = acc[:, :5] - acc[:, 5:]; acc[:, 5] = 0
        elif part.startswith("synrel_"):                           # synthetic leaf-minus-pelvis acceleration for a subset of the leaf sensors
            k = [q for q in SID[part[7:]] if q < 5]; acc[:, k] = (sacc[:, k] - sacc[:, 5:]) + acc[:, 5:]
        elif part == "accsmooth":                                  # measured accelerations smoothed like the synthetic ones (triangle over +-3 frames)
            w = torch.tensor([4 - abs(j) for j in range(-3, 4)], dtype=acc.dtype) / 16; x_ = acc.reshape(len(acc), -1).t().unsqueeze(1)
            acc = torch.nn.functional.conv1d(torch.nn.functional.pad(x_, (3, 3), mode="replicate"), w.view(1, 1, -1)).squeeze(1).t().reshape(acc.shape)
        else:
            raise SystemExit(f"unknown variant part {part}")
    return acc, ori


default = ["base", "bone_all", "synrel", "ideal", "bone_Lfa", "bone_Rfa", "bone_Lll", "bone_Rll", "bone_head", "bone_pelvis", "bone_arms", "bone_legs", "bone_leaves",
           "const_seq", "const_subj", "const_cv", "const_loso", "dyn_seq", "dyn_subj", "acc0", "accrel0", "accpel0", "ideal+acc0", "ideal+accpel0"]
vs = a.variants.split(",") if a.variants else default; save = set(a.save.split(",")) if a.save else set(); res = {}
outp = OUT / f"inputs_{a.model}__{a.set}.json"; res = json.loads(outp.read_text()) if outp.exists() else {}
for v in vs:
    t0 = time.time(); tot = {s: torch.zeros(7, dtype=torch.float64) for s in S}; preds = []
    for i, (name, _, _, pose) in enumerate(seqs):
        acc, ori = variant(v, i); p = six.predict(model, six.normalize_input(acc, ori), T, T // 4, dev, g=g).cpu(); P = six.r6d_to_mat(p.view(-1, 15, 6))
        e = ang(P, Gs[i]); sip = e[:, SIP15].mean(1); an = (e * W24).sum(1) / 24
        tot[subj[i]] += torch.tensor([float(len(P)), float(sip.double().sum()), float(an.double().sum()), *e[:, SIP15].double().sum(0).tolist()], dtype=torch.float64)
        if v in save:
            preds.append(p)
    al = sum(tot.values()); f = lambda t: {"frames": int(t[0]), "sip": float(t[1] / t[0]), "ang": float(t[2] / t[0]), "sip_joints": [float(x / t[0]) for x in t[3:]]}
    res[v] = {"all": f(al), "subjects": {s: f(tot[s]) for s in S}}
    print(f"{a.model} {a.set} [{tok}] {v:16s}: sip {res[v]['all']['sip']:.3f} ang {res[v]['all']['ang']:.3f} | hips {res[v]['all']['sip_joints'][0]:.2f} {res[v]['all']['sip_joints'][1]:.2f} shoulders {res[v]['all']['sip_joints'][2]:.2f} {res[v]['all']['sip_joints'][3]:.2f} | "
          + " ".join(f"{s} {res[v]['subjects'][s]['sip']:.2f}" for s in S) + f" ({time.time() - t0:.0f}s)", flush=True)
    if v in save:
        torch.save({"run": run, "which": which, "key": a.set, "token": tok, "variant": v, "names": [s[0] for s in seqs], "pred": preds}, OUT / "preds" / f"{a.model}__{a.set}__{v.replace('+', '_')}.pt")
    outp.write_text(json.dumps(res, indent=1))
res["_consts_deg"] = {"subject": {s: rotvec(Msub[s]).tolist() for s in S}, "loso": {s: rotvec(Mloso[s]).tolist() for s in S},
                      "sequence_size": {seqs[i][0]: ang(Mseq[i], torch.eye(3).expand(6, 3, 3)).tolist() for i in range(len(seqs))}}
outp.write_text(json.dumps(res, indent=1)); print("ERR INPUTS DONE", flush=True)
