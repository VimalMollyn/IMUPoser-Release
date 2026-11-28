r"""Evaluate IMUPoser generalist checkpoints (untuned / reward-tuned / loss-tuned) on real recordings, broken out by the
number of devices (1, 2, 3): every one of the 24 device combinations is run, then averaged within its device count.

Metrics (IMUPoser's official convention: root, ankles, feet, wrists, hands set to identity in prediction and label):
  joint cm   mean joint position error          SIP deg   global rotation error of hips and shoulders
  angle deg  global rotation error, all joints   jitter    mean |3rd time difference| of the predicted joints, 10^2 m/s^3
and the rewards themselves, computed on the same predictions:
  pck@k      fraction of joints within k cm      exp      exp(-E / tau), E = mean Huber_delta(distance)
  taihri     lam * exp + (1 - lam) * pck@kappa   imu deg  mean angle between the predicted global orientation of the
                                                          device-carrying bones (full pose, root included) and the measured one
  motion     mean joint speed of the prediction divided by that of the labels (1 = as much movement as the labels;
             below 1 = a damped, hedged prediction)
Controls by name suffix: <name>@noacc removes the accelerations from the input, <name>@smooth<k> box-smooths the
output over k frames, <name>@mean reads a mixture model out as its mean.
  python eval_reward_tune.py --ckpts "base=<ckpt> pck_rl=<ckpt> ..." --files "<dir>/dip_test.pt <dir>/imuposer_test8.pt" --out <json>"""
import argparse, json, os, re
from pathlib import Path
import torch
from imuposer.config import Config, amass_combos
from imuposer.models.utils import get_model
from imuposer.models.gen_poser import GenPoser
from imuposer.smpl.parametricModel import ParametricModel
from imuposer.math.angular import r6d_to_rotation_matrix
from imuposer.datasets import miscalib

REPO = Path(__file__).resolve().parents[2]
IGNORED = [0, 7, 8, 10, 11, 20, 21, 22, 23]; SIP = [1, 2, 16, 17]; IMU_J = [18, 19, 1, 2, 15]; FPS = 25.0
COMBOS = [c for c in amass_combos if c != "global"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True); ap.add_argument("--files", required=True); ap.add_argument("--out", default="")
    ap.add_argument("--kappa", type=float, default=0.10); ap.add_argument("--delta", type=float, default=0.10); ap.add_argument("--tau", type=float, default=0.01); ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--device", default="0")
    ap.add_argument("--combos", default="", help="space separated device combinations to run (default: all 24)")
    ap.add_argument("--corrupt", default="", help="remove the calibration (datasets/miscalib.py), e.g. mount=30,head=180,drift=1 (deg, deg, deg/s); per device, same for every model")
    ap.add_argument("--corrupt_seed", type=int, default=0)
    a = ap.parse_args()
    combos = a.combos.split() if a.combos else COMBOS; cor = miscalib.parse(a.corrupt) if a.corrupt else None
    config = Config(model="GlobalModelIMUPoser", project_root_dir=str(REPO), joints_set=amass_combos["global"], normalize="no_translation",
                    r6d=True, loss_type="mse", use_joint_loss=True, device=a.device, mkdir=False)
    dev = config.device; bm = ParametricModel(config.og_smpl_model_path, device=dev); I3 = torch.eye(3, device=dev)
    ang = lambda A, B: torch.rad2deg(torch.acos((((A * B).sum((-1, -2)) - 1) / 2).clamp(-1, 1)))
    res = {}
    for f in a.files.split():
        data = torch.load(f, weights_only=False); fn = Path(f).stem
        accs = [d.view(-1, 6, 3)[:, :5].float() for d in data["acc"]]; oris = [d.view(-1, 6, 3, 3)[:, :5].float() for d in data["ori"]]
        gts = [d.view(-1, 24, 3, 3).float() for d in data["pose"]]
        if cor:                                              # every device of a recording gets its own heading / drift / mount
            for i in range(len(accs)):
                g = torch.Generator().manual_seed(a.corrupt_seed * 100003 + i)
                accs[i], oris[i] = miscalib.miscalibrate(accs[i], oris[i], list(range(5)), FPS, gen=g, **cor)[:2]
        gtj = []; gjit = 0.0; gn = 0; gspd = 0.0; gsn = 0
        with torch.no_grad():
            for gt in gts:                                   # label joints once
                t = gt.to(dev).clone(); t[:, IGNORED] = I3; gg, jg = bm.forward_kinematics(t)[:2]; gtj.append((gg, jg))
                if len(jg) > 1: gspd += float(((jg[1:] - jg[:-1]) * FPS).norm(dim=-1).mean(1).sum()); gsn += len(jg) - 1
                if len(jg) > 3: gjit += float(((jg[3:] - 3 * jg[2:-1] + 3 * jg[1:-2] - jg[:-3]) * FPS ** 3).norm(dim=-1).mean(1).sum()) / 100; gn += len(jg) - 3
        print(f"\n===== {fn}: {len(gts)} recordings, {sum(len(g) for g in gts)} frames; label jitter {gjit / max(gn, 1):.2f}")
        gspd /= max(gsn, 1)
        print(f"{'model':22s} dev  joint cm    SIP  angle  jitter  pck@5 pck@10    exp taihri  imu deg  motion")
        for kv in a.ckpts.split():
            name, path = kv.split("=", 1); ck = torch.load(path, map_location="cpu", weights_only=False)
            if "gen_state_dict" in ck:                       # mixture model: name@mean reads out the mixture mean, default the committed mode
                g = GenPoser(K=ck["K"]); g.load_state_dict(ck["gen_state_dict"]); g = g.eval().to(dev); how = "mean" if name.endswith("@mean") else "mode"
                fwd = lambda inp, n, g=g, how=how: g.decode(g(inp.unsqueeze(0), [n]), how)
            else:
                model = get_model(config); model.load_state_dict(ck["state_dict"], strict=False); model = model.eval().to(dev)
                fwd = lambda inp, n, model=model: model(inp.unsqueeze(0), [n])[0, :, :144]
            per = {}
            with torch.no_grad():
                for cid in combos:
                    idx = amass_combos[cid]; S = dict(je=0.0, sip=0.0, ang=0.0, jit=0.0, p5=0.0, p10=0.0, ex=0.0, imu=0.0, spd=0.0, n=0, nj=0, ns=0, jp=torch.zeros(24, device=dev))
                    for acc, ori, gt, (gg, jg) in zip(accs, oris, gts, gtj):
                        n = len(acc); ca = torch.zeros_like(acc); co = torch.zeros_like(ori); ca[:, idx] = acc[:, idx] / config.acc_scale; co[:, idx] = ori[:, idx]
                        inp = torch.cat([ca.reshape(n, -1), co.reshape(n, -1)], 1).to(dev)
                        if "@noacc" in name: inp[:, :15] = 0.0                      # control: accelerations removed
                        r6 = fwd(inp, n)
                        ms = re.search(r"@smooth(\d+)", name)
                        if ms:                                                      # control: box-smoothed output over k frames
                            k = int(ms.group(1)); sidx = (torch.arange(n, device=dev)[:, None] + torch.arange(-(k // 2), k - k // 2, device=dev)[None]).clamp(0, n - 1); r6 = r6[sidx].mean(1)
                        R = r6d_to_rotation_matrix(r6.reshape(-1, 6)).view(n, 24, 3, 3)
                        gfull = bm.forward_kinematics(R)[0][:, IMU_J][:, idx]            # device bones, full pose (root included)
                        S["imu"] += float(ang(gfull, co[:, idx].to(dev)).mean(1).sum())
                        Rr = R.clone(); Rr[:, IGNORED] = I3; gp, jp = bm.forward_kinematics(Rr)[:2]
                        d = (jp - jg).norm(dim=-1); g = ang(gp, gg); S["jp"] += d.sum(0)
                        S["je"] += float(d.mean(1).sum()) * 100; S["sip"] += float(g[:, SIP].mean(1).sum()); S["ang"] += float(g.mean(1).sum())
                        S["p5"] += float((d < 0.05).float().mean(1).sum()); S["p10"] += float((d < a.kappa).float().mean(1).sum())
                        E = torch.where(d <= a.delta, 0.5 * d * d, a.delta * (d - 0.5 * a.delta)).mean(1); S["ex"] += float(torch.exp(-E / a.tau).sum()); S["n"] += n
                        if n > 1: S["spd"] += float(((jp[1:] - jp[:-1]) * FPS).norm(dim=-1).mean(1).sum()); S["ns"] += n - 1
                        if n > 3: S["jit"] += float(((jp[3:] - 3 * jp[2:-1] + 3 * jp[1:-2] - jp[:-3]) * FPS ** 3).norm(dim=-1).mean(1).sum()) / 100; S["nj"] += n - 3
                    per[cid] = {k: S[k] / S["n"] for k in ("je", "sip", "ang", "p5", "p10", "ex", "imu")} | {"jit": S["jit"] / max(S["nj"], 1), "motion": S["spd"] / max(S["ns"], 1) / max(gspd, 1e-9)}
                    per[cid]["taihri"] = a.lam * per[cid]["ex"] + (1 - a.lam) * per[cid]["p10"]; per[cid]["jpe_cm"] = (S["jp"] / S["n"] * 100).tolist()
            res.setdefault(fn, {})[name] = per
            for k in (1, 2, 3):
                cs = [c for c in combos if len(amass_combos[c]) == k]
                if not cs: continue
                m = {q: sum(per[c][q] for c in cs) / len(cs) for q in per[cs[0]] if q != "jpe_cm"}
                print(f"{name:22s}  {k}   {m['je']:7.3f} {m['sip']:6.2f} {m['ang']:6.2f} {m['jit']:7.2f} {m['p5']:6.3f} {m['p10']:6.3f} {m['ex']:6.3f} {m['taihri']:6.3f} {m['imu']:7.2f} {m['motion']:7.3f}", flush=True)
            if a.out: json.dump(res, open(a.out, "w"))
    print("EVAL DONE")


if __name__ == "__main__":
    main()
