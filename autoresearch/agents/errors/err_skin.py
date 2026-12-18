"""Team "errors": does a real sensor follow its BONE (what the synthetic training sensors assume) or the SKIN at its mounting point (the
body model's own blend of neighbouring bones: pelvis point 0.59 root + 0.38 spine1, forearm point 0.84 elbow + 0.15 wrist)?
Model-free, with the test labels.  For each sensor and subject: the best constant rotation between the sensor and a candidate
(bone / skin / a blend with weight a of the next bone), then the mean angle that is left.  CPU.
  runcpu.sh $B/agents/errors/err_skin.py [--sets tcfix,dip]"""
import argparse, importlib.util, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from err_common import *                                          # noqa: F401,F403
sp = importlib.util.spec_from_file_location("pre", str(REPO / "scripts/1. Preprocessing/six_imu_preprocess.py")); pre = importlib.util.module_from_spec(sp); sp.loader.exec_module(pre)
ap = argparse.ArgumentParser(); ap.add_argument("--sets", default="tcfix,dip"); a = ap.parse_args(); torch.set_grad_enabled(False); T_ = lambda x: x.transpose(-1, -2)
body = pre.ParametricModel(str(pre.SMPL), device=torch.device("cpu")); W = body._skinning_weights[pre.VI]; out = {}
NEXT = {0: (18, 20), 1: (19, 21), 2: (4, 1), 3: (5, 2), 4: (15, 12), 5: (0, 3)}          # sensor: (its bone, the neighbour the skin also follows)
for key in a.sets.split(","):
    seqs = load_seqs(key); subj = [subject_of(key, s[0]) for s in seqs]; subs = sorted(set(subj)); out[key] = {}
    G = [six.global_rot(six.M.axis_angle_to_rotation_matrix(s[3].reshape(-1, 3)).view(-1, 24, 3, 3)) for s in seqs]
    def resid(cand, scope):
        """cand: per sequence (T,6,3,3).  Mean angle (deg) per sensor after the best constant per subject / per sequence (ori ~ cand @ M)."""
        mom = [(T_(c) @ s[2]).double().sum(0) for c, s in zip(cand, seqs)]; tot = torch.zeros(6); n = 0
        for i, (c, s) in enumerate(zip(cand, seqs)):
            Mq = proj(sum(m for m, q in zip(mom, subj) if q == subj[i]) if scope == "subject" else mom[i]).float(); tot += ang(s[2], c @ Mq).sum(0); n += len(c)
        return (tot / n).tolist()
    bone = [g[:, JI] for g in G]; skin = [proj(torch.einsum("sk,tkij->tsij", W, g)) for g in G]
    print(f"\n== {key}: mean angle between a sensor and a candidate built from the labels, after the best constant; sensors: " + ", ".join(SENSORS))
    for scope in ("subject", "sequence"):
        rb, rs = resid(bone, scope), resid(skin, scope); out[key][scope] = {"bone": rb, "skin": rs}
        print(f"  constant per {scope:8s}: bone " + " ".join(f"{v:5.2f}" for v in rb) + "   | skin " + " ".join(f"{v:5.2f}" for v in rs))
    print("  blend of the sensor's bone with its neighbour (weight of the neighbour), constant per subject:"); out[key]["blend"] = {}
    for al in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        cand = [torch.stack([proj((1 - al) * g[:, NEXT[s][0]] + al * g[:, NEXT[s][1]]) for s in range(6)], 1) for g in G]; r = resid(cand, "subject"); out[key]["blend"][al] = r
        print(f"    {al:.1f}: " + " ".join(f"{v:5.2f}" for v in r))
(OUT / "skin.json").write_text(json.dumps(out, indent=1)); print("ERR SKIN DONE")
