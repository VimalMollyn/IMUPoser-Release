"""What the dataset token is worth at test time: the joint-trained model asked with the right token, the other set's token, and the
mean of the two (a stand-in for a model that is not told which test set it is on, as in the published protocol)."""
import sys, json, importlib.util, torch
repo, ours, path, out = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("six", repo + "/scripts/2. Train/six_imu.py"); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
torch.set_num_threads(8); dev = torch.device("cpu"); ev = six.Evaluator(dev)
c = torch.load(path, map_location="cpu"); cfg = c["cfg"]; model = six.build(cfg, cfg["T"]); model.load_state_dict(c["state_dict"]); model.eval()
gd, ga, gm = six.GROUPS.index("dip"), six.GROUPS.index("amass"), six.GROUPS.index("spare2")
with torch.no_grad(): model.tok.weight[gm] = 0.5 * (model.tok.weight[gd] + model.tok.weight[ga])
sets = {"dip": six.load_files([f"{ours}/dip_test.pt"]), "tc": six.load_files([f"{ours}/totalcapture.pt"])}; res = {}
for sn, seqs in sets.items():
    for tn, gi in (("dip token", gd), ("amass token", ga), ("mean of the two tokens", gm)):
        tot = [0, 0.0, 0.0, 0.0]
        for nm, acc, ori, pose in seqs:
            r = ev.seq(six.predict(model, six.normalize_input(acc, ori), cfg["T"], cfg["T"] // 2, dev, g=gi), ori[:, 5], pose, False); tot[0] += r["n"]; tot[1] += r["sip"]; tot[2] += r["ang"]; tot[3] += r["pos"]
        res[f"{sn}|{tn}"] = dict(sip=tot[1] / tot[0], ang=tot[2] / tot[0], pos=100 * tot[3] / tot[0])
        print(f"{sn:4s} {tn:24s} sip {tot[1] / tot[0]:.2f} ang {tot[2] / tot[0]:.2f} pos {100 * tot[3] / tot[0]:.2f}", flush=True)
json.dump(res, open(out, "w")); print("TOKEN SWAP DONE", flush=True)
