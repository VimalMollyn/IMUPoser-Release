"""6-IMU study, check: score a trained model on TotalCapture with one fixed twist (degrees, about the forearm's long axis, the same on
both arms) multiplied on the right of the two forearm sensors' orientations.  No fitting: the angle is given.
  python six_twist_scan.py --ckpt <run>/best.pt --data <six60> --twists 0,5,8,10,12,15 [--token amass] [--out file.json]"""
import argparse, importlib.util, json, math
from pathlib import Path
import torch
spec = importlib.util.spec_from_file_location("six", str(Path(__file__).resolve().parents[1] / "2. Train" / "six_imu.py")); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True); ap.add_argument("--twists", default="0,5,8,10,12,15"); ap.add_argument("--token", default="amass")
ap.add_argument("--set", default="tc"); ap.add_argument("--out", default=""); a = ap.parse_args()
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if dev.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.2, 0)
ck = torch.load(a.ckpt, map_location="cpu"); cfg = ck["cfg"]; T = cfg["T"]; model = six.build(cfg).to(dev); model.load_state_dict(ck["state_dict"]); model.eval()
g = six.GROUPS.index(a.token) if cfg.get("tok") else None; ev = six.Evaluator(dev); seqs = six.load_files([str(Path(a.data) / six.TEST_SETS[a.set])]); res = {}
for tw in [float(v) for v in a.twists.split(",")]:
    c, s = math.cos(math.radians(tw)), math.sin(math.radians(tw)); R = torch.eye(3).repeat(6, 1, 1); R[0] = R[1] = torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]])
    r = ev.dataset(model, [(n, acc, ori @ R, pose) for n, acc, ori, pose in seqs], T, T // 4, mesh=False, g=g); res[tw] = {k: r[k] for k in ("sip", "ang", "pos_cm", "jitter")}
    print(f"forearm twist {tw:+.0f} deg: sip {r['sip']:.2f} ang {r['ang']:.2f} pos {r['pos_cm']:.2f}", flush=True)
if a.out:
    Path(a.out).write_text(json.dumps({"ckpt": a.ckpt, "set": a.set, "twists": res}))
print("SIX TWIST SCAN DONE", flush=True)
