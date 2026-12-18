"""CPU check of how the scoring protocol moves our numbers: frame-pooled (ours) against the mean of per-sequence errors (official
TransPose / PIP / PNP / GlobalPose code), DIP-IMU test with 18 (TransPose / PIP / ours) against 19 sequences (PNP / GlobalPose
files), and TotalCapture with the DIP calibration (ours = theirs) against the official calibration (PNP / GlobalPose files)."""
import sys, json, importlib.util, torch
from pathlib import Path
repo, gp, ours, ck, out = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("six", repo + "/scripts/2. Train/six_imu.py"); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
torch.set_num_threads(8); dev = torch.device("cpu"); ev = six.Evaluator(dev); g = torch.tensor([0, -9.8, 0])

def theirs(f):
    d = torch.load(f"{gp}/{f}", map_location="cpu", weights_only=True); seqs = []
    for i in range(len(d["pose"])):
        RIM, RIS, RSB = d["RIM"][i], d["RIS"][i], d["RSB"][i]; R = RIM.transpose(1, 2).matmul(RIS).matmul(RSB)
        a = RIM.transpose(1, 2).matmul(RIS).matmul(d["aS"][i].unsqueeze(-1)).squeeze(-1) + g
        seqs.append((str(d["name"][i]), a.float(), R.float(), d["pose"][i].reshape(-1, 24, 3).float()))
    return seqs

sets = {"dip18_ours": six.load_files([f"{ours}/dip_test.pt"]), "tc_dipcalib_ours": six.load_files([f"{ours}/totalcapture.pt"]),
        "dip19_theirs": theirs("dipimu.pt"), "tc_officalib_theirs": theirs("totalcapture_officalib.pt")}
res = {}
for spec_ in ck.split(","):
    name, path, tok_dip, tok_tc = spec_.split("=")[0], spec_.split("=")[1].split(":")[0], *spec_.split("=")[1].split(":")[1:]
    c = torch.load(path, map_location="cpu"); cfg = c["cfg"]; model = six.build(cfg, cfg["T"]); model.load_state_dict(c["state_dict"]); model.eval()
    for sn, seqs in sets.items():
        gi = six.GROUPS.index(tok_dip if sn.startswith("dip") else tok_tc) if cfg.get("tok") else None; per = []
        for nm, acc, ori, pose in seqs:
            x = six.normalize_input(acc, ori); p = six.predict(model, x, cfg["T"], cfg["T"] // 4, dev, g=gi); r = ev.seq(p, ori[:, 5], pose, False)
            per.append(dict(name=nm, n=r["n"], sip=r["sip"] / r["n"], ang=r["ang"] / r["n"], pos=100 * r["pos"] / r["n"]))
        N = sum(q["n"] for q in per)
        pooled = {k: sum(q[k] * q["n"] for q in per) / N for k in ("sip", "ang", "pos")}; seqmean = {k: sum(q[k] for q in per) / len(per) for k in ("sip", "ang", "pos")}
        res[f"{name}|{sn}"] = dict(pooled=pooled, seqmean=seqmean, per=per, frames=N, nseq=len(per))
        print(f"{name:46s} {sn:20s} {len(per):2d} seq {N:6d} fr | frame-pooled sip {pooled['sip']:.2f} ang {pooled['ang']:.2f} pos {pooled['pos']:.2f} | sequence-mean sip {seqmean['sip']:.2f} ang {seqmean['ang']:.2f} pos {seqmean['pos']:.2f}", flush=True)
        if sn == "dip19_theirs":
            q = per[-1]; r18 = per[:-1]; print(f"{'':46s}   s10_05 alone: sip {q['sip']:.2f} ang {q['ang']:.2f} pos {q['pos']:.2f} | their 18 others, sequence-mean sip {sum(v['sip'] for v in r18) / 18:.2f}", flush=True)
Path(out).write_text(json.dumps(res)); print("PROTOCOL EVAL DONE", flush=True)
