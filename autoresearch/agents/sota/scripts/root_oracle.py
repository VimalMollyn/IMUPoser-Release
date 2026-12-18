"""Label-using ceilings (measurements of headroom, not methods) for the idea behind GlobalPose's gravity refinement: how much of
our error is the pelvis SENSOR standing in for the labelled root frame.  Variants of the test input, same frozen model:
  A as recorded | B pelvis orientation := labelled root | C pelvis tilt := labelled root's tilt (heading kept; GlobalPose's 2 DoF)
  D pelvis orientation corrected by one constant rotation per sequence | E all six sensor orientations := labelled bones."""
import sys, json, importlib.util, torch
repo, ours, ck, out = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("six", repo + "/scripts/2. Train/six_imu.py"); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
M = six.M; torch.set_num_threads(8); dev = torch.device("cpu"); ev = six.Evaluator(dev); JI = [18, 19, 4, 5, 15, 0]; ey = torch.tensor([0., 1., 0.])

def from_to(a, b):                                   # minimal rotation taking unit vectors a to b, (T,3) -> (T,3,3)
    v = torch.cross(a, b, dim=-1); s = v.norm(dim=-1, keepdim=True).clamp_min(1e-8); c = (a * b).sum(-1, keepdim=True)
    return six._rodrigues(v / s * torch.atan2(s, c))

def proj(Mx):
    U, _, Vh = torch.linalg.svd(Mx); U = U.clone(); U[..., 2] = U[..., 2] * torch.det(U @ Vh).unsqueeze(-1); return U @ Vh

def variants(acc, ori, pose):
    G = six.global_rot(M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(-1, 24, 3, 3)); Rl, Rs = G[:, 0], ori[:, 5]
    v = {"A_as_recorded": ori}
    o = ori.clone(); o[:, 5] = Rl; v["B_root_label"] = o
    F = from_to(Rs.transpose(1, 2) @ ey, Rl.transpose(1, 2) @ ey); o = ori.clone(); o[:, 5] = Rs @ F.transpose(1, 2); v["C_root_tilt_label"] = o
    off = proj((Rs.transpose(1, 2) @ Rl).mean(0)); o = ori.clone(); o[:, 5] = Rs @ off; v["D_root_const_per_seq"] = o
    v["E_all_sensors_label_bones"] = G[:, JI].clone()
    st = dict(root_off=float(six.angle_deg(Rs, Rl).sum()), root_off_after_const=float(six.angle_deg(Rs @ off, Rl).sum()),
              tilt_off=float(torch.rad2deg(torch.acos(((Rs.transpose(1, 2) @ ey) * (Rl.transpose(1, 2) @ ey)).sum(-1).clamp(-1, 1))).sum()), n=len(Rs))
    return v, st

sets = {"dip": six.load_files([f"{ours}/dip_test.pt"]), "tc": six.load_files([f"{ours}/totalcapture.pt"])}; res = {}
for spec_ in ck.split(","):
    name, rest = spec_.split("="); path, tok_dip, tok_tc, which = rest.split(":")
    c = torch.load(path, map_location="cpu"); cfg = c["cfg"]; model = six.build(cfg, cfg["T"]); model.load_state_dict(c["state_dict"]); model.eval()
    for sn in which.split("+"):
        gi = six.GROUPS.index(tok_dip if sn == "dip" else tok_tc); tot = {}; stt = {}
        for nm, acc, ori, pose in sets[sn]:
            vs, st = variants(acc, ori, pose)
            for k, v in st.items(): stt[k] = stt.get(k, 0.0) + v
            for vn, o in vs.items():
                p = six.predict(model, six.normalize_input(acc, o), cfg["T"], cfg["T"] // 2, dev, g=gi); r = ev.seq(p, o[:, 5], pose, False)
                t = tot.setdefault(vn, {"n": 0, "sip": 0.0, "ang": 0.0, "pos": 0.0, "seq": []})
                for k in ("n", "sip", "ang", "pos"): t[k] += r[k]
                t["seq"].append(r["sip"] / r["n"])
        print(f"== {name} on {sn}: pelvis sensor vs labelled root {stt['root_off'] / stt['n']:.2f} deg (tilt part {stt['tilt_off'] / stt['n']:.2f}); after one constant rotation per sequence {stt['root_off_after_const'] / stt['n']:.2f} deg", flush=True)
        for vn, t in tot.items():
            print(f"   {vn:28s} frame-pooled sip {t['sip'] / t['n']:.2f} ang {t['ang'] / t['n']:.2f} pos {100 * t['pos'] / t['n']:.2f} | sequence-mean sip {sum(t['seq']) / len(t['seq']):.2f}", flush=True)
            res[f"{name}|{sn}|{vn}"] = dict(sip=t["sip"] / t["n"], ang=t["ang"] / t["n"], pos=100 * t["pos"] / t["n"], seqmean_sip=sum(t["seq"]) / len(t["seq"]))
        res[f"{name}|{sn}|stats"] = {k: v / stt["n"] for k, v in stt.items() if k != "n"}
json.dump(res, open(out, "w")); print("ROOT ORACLE DONE", flush=True)
