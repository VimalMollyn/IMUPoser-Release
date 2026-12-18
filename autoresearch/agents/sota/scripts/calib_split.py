"""Which channel carries the loss on TotalCapture's official calibration?  Same frozen model, four inputs: ours (DIP calibration)
orientation / acceleration crossed with the official-calibration orientation / acceleration of PNP / GlobalPose's public file."""
import sys, json, importlib.util, torch
repo, gp, ours, path, out = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("six", repo + "/scripts/2. Train/six_imu.py"); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
torch.set_num_threads(8); dev = torch.device("cpu"); ev = six.Evaluator(dev); g = torch.tensor([0, -9.8, 0])
d = torch.load(f"{gp}/totalcapture_officalib.pt", map_location="cpu", weights_only=True); o = torch.load(f"{ours}/totalcapture.pt", map_location="cpu", weights_only=False)
c = torch.load(path, map_location="cpu"); cfg = c["cfg"]; model = six.build(cfg, cfg["T"]); model.load_state_dict(c["state_dict"]); model.eval(); gi = six.GROUPS.index("amass")
tot = {}
for i in range(45):
    Ro = d["RIM"][i].transpose(1, 2).matmul(d["RIS"][i]).matmul(d["RSB"][i]).float(); ao = (d["RIM"][i].transpose(1, 2).matmul(d["RIS"][i]).matmul(d["aS"][i].unsqueeze(-1)).squeeze(-1) + g).float()
    n = min(len(Ro), len(o["pose"][i])); Ro, ao = Ro[:n], ao[:n]; Rd, ad, pose = o["ori"][i][:n].float(), o["acc"][i][:n].float(), o["pose"][i][:n].float()
    ab = ao + (ad.mean(0, keepdim=True) - ao.mean(0, keepdim=True))            # official acceleration with the per-take mean of ours (bias removed as in our file)
    for vn, (a, R) in {"ori DIP-calib, acc DIP-calib (ours)": (ad, Rd), "ori DIP-calib, acc official": (ao, Rd), "ori official, acc DIP-calib": (ad, Ro), "ori official, acc official": (ao, Ro),
                       "ori official, acc official with take mean removed": (ab, Ro)}.items():
        r = ev.seq(six.predict(model, six.normalize_input(a, R), cfg["T"], cfg["T"] // 2, dev, g=gi), R[:, 5], pose, False); t = tot.setdefault(vn, [0, 0.0, 0.0, 0.0])
        t[0] += r["n"]; t[1] += r["sip"]; t[2] += r["ang"]; t[3] += r["pos"]
res = {k: dict(sip=v[1] / v[0], ang=v[2] / v[0], pos=100 * v[3] / v[0]) for k, v in tot.items()}
for k, v in res.items(): print(f"{k:52s} sip {v['sip']:.2f} ang {v['ang']:.2f} pos {v['pos']:.2f}", flush=True)
json.dump(res, open(out, "w")); print("CALIB SPLIT DONE", flush=True)
