"""TotalCapture with take s5_freestyle3 scored against its labels shifted by 44 frames (the offset that aligns its sensors with its
labels), next to the standard scoring.  Per-sequence numbers of the other 44 takes are taken from protocol_eval.json."""
import sys, json, importlib.util, torch
repo, ours, pj, ck, out = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("six", repo + "/scripts/2. Train/six_imu.py"); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
torch.set_num_threads(4); dev = torch.device("cpu"); ev = six.Evaluator(dev); res = json.load(open(pj)); o = torch.load(f"{ours}/totalcapture.pt", weights_only=False)
i = o["names"].index("s5_freestyle3"); acc, ori, pose = o["acc"][i].float(), o["ori"][i].float(), o["pose"][i].float(); K = 44; outd = {}
for spec_ in ck.split(","):
    name, path = spec_.split("="); c = torch.load(path, map_location="cpu"); cfg = c["cfg"]; model = six.build(cfg, cfg["T"]); model.load_state_dict(c["state_dict"]); model.eval()
    p = six.predict(model, six.normalize_input(acc, ori), cfg["T"], cfg["T"] // 4, dev, g=six.GROUPS.index("amass"))
    r0 = ev.seq(p, ori[:, 5], pose, False); r1 = ev.seq(p[:len(p) - K], ori[:len(p) - K, 5], pose[K:], False)
    per = res[f"{name}|tc_dipcalib_ours"]["per"]; assert per[i]["name"].endswith("s5_freestyle3") and abs(per[i]["sip"] - r0["sip"] / r0["n"]) < 0.05
    N = sum(q["n"] for q in per); pooled = sum(q["sip"] * q["n"] for q in per) / N; sm = sum(q["sip"] for q in per) / 45
    s1 = r1["sip"] / r1["n"]; pooled_fix = (sum(q["sip"] * q["n"] for q in per) - per[i]["sip"] * per[i]["n"] + s1 * r1["n"]) / (N - per[i]["n"] + r1["n"]); sm_fix = (sum(q["sip"] for q in per) - per[i]["sip"] + s1) / 45
    pooled_drop = (sum(q["sip"] * q["n"] for q in per) - per[i]["sip"] * per[i]["n"]) / (N - per[i]["n"]); sm_drop = (sum(q["sip"] for q in per) - per[i]["sip"]) / 44
    outd[name] = dict(take_as_is=per[i]["sip"], take_realigned=s1, take_realigned_ang=r1["ang"] / r1["n"], pooled=pooled, pooled_realigned=pooled_fix, pooled_without=pooled_drop, seqmean=sm, seqmean_realigned=sm_fix, seqmean_without=sm_drop)
    print(f"{name:18s} take as is {per[i]['sip']:.2f} -> realigned {s1:.2f} | TotalCapture pooled {pooled:.2f} -> {pooled_fix:.2f} (take dropped: {pooled_drop:.2f}) | sequence-mean {sm:.2f} -> {sm_fix:.2f} (dropped: {sm_drop:.2f})", flush=True)
json.dump(outd, open(out, "w"))
