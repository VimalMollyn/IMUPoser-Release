"""Robustness to the calibration of the test sensors: existing pretraining checkpoints (no adaptation, AMASS token) on TotalCapture
with the OFFICIAL calibration (PNP / GlobalPose's public test file; sensors 12.1 deg from the labelled bones) next to their logged
score on the DIP calibration (our file; 9.5 deg).  PNP / GlobalPose report both; they lose 0.4 deg between the two."""
import sys, json, glob, importlib.util, torch
from pathlib import Path
repo, gp, ckdir, out = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("six", repo + "/scripts/2. Train/six_imu.py"); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
torch.set_num_threads(8); dev = torch.device("cpu"); ev = six.Evaluator(dev); g = torch.tensor([0, -9.8, 0])
d = torch.load(f"{gp}/totalcapture_officalib.pt", map_location="cpu", weights_only=True); seqs = []
for i in range(len(d["pose"])):
    R = d["RIM"][i].transpose(1, 2).matmul(d["RIS"][i]).matmul(d["RSB"][i]); a = d["RIM"][i].transpose(1, 2).matmul(d["RIS"][i]).matmul(d["aS"][i].unsqueeze(-1)).squeeze(-1) + g
    seqs.append((str(d["name"][i]), a.float(), R.float(), d["pose"][i].reshape(-1, 24, 3).float()))
res = {}
for run in sorted(glob.glob(f"{ckdir}/s6_d256x6*/best.pt")):
    name = Path(run).parent.name; fin = json.load(open(Path(run).parent / "final.json")); c = torch.load(run, map_location="cpu"); cfg = c["cfg"]
    model = six.build(cfg, cfg["T"]); model.load_state_dict(c["state_dict"]); model.eval(); gi = six.GROUPS.index("amass") if cfg.get("tok") else None; per = []
    for nm, acc, ori, pose in seqs:
        r = ev.seq(six.predict(model, six.normalize_input(acc, ori), cfg["T"], cfg["T"] // 2, dev, g=gi), ori[:, 5], pose, False); per.append((r["n"], r["sip"], r["ang"], r["pos"]))
    N = sum(q[0] for q in per); sip, ang, pos = (sum(q[k] for q in per) / N for k in (1, 2, 3)); sm = sum(q[1] / q[0] for q in per) / len(per)
    res[name] = dict(official=dict(sip=sip, ang=ang, pos=100 * pos, seqmean_sip=sm), dipcalib=fin["tc"], mount=fin.get("mount"), sim=fin.get("sim"), sim_k=fin.get("sim_k"))
    print(f"{name:50s} DIP calibration (logged) sip {fin['tc']['sip']:.2f} ang {fin['tc']['ang']:.2f} | official calibration sip {sip:.2f} ang {ang:.2f} pos {100 * pos:.2f} (sequence-mean sip {sm:.2f}) | loss {sip - fin['tc']['sip']:+.2f}", flush=True)
json.dump(res, open(out, "w")); print("CALIB ROBUST DONE", flush=True)
