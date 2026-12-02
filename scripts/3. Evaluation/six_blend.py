"""6-IMU study: how the overlapping windows are combined at test time, on a finished checkpoint (no training).
The evaluator of six_imu.py averages the windows that cover a frame with equal weights (stride T/4).  Frames near a window's
edge have little context on one side, and every window boundary can leave a small step in the output.  This script scores
the same checkpoint with other strides and with Hann weights (a frame counts most where it is in the middle of a window),
and prints the jitter of the labels themselves for reference.
  python six_blend.py --ckpt <run>/best.pt --data <six60 dir> [--sets dip,tc,val] [--variants uniform:30,hann:30,hann:15]"""
import argparse, glob, importlib.util, json, math, sys
from pathlib import Path
import torch
spec = importlib.util.spec_from_file_location("six", str(Path(__file__).resolve().parents[1] / "2. Train" / "six_imu.py")); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True); ap.add_argument("--sets", default="dip,tc,val")
ap.add_argument("--variants", default="uniform:30,uniform:15,uniform:60,hann:30,hann:15,hann:8"); a = ap.parse_args()
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
ck = torch.load(a.ckpt, map_location="cpu"); cfg = ck["cfg"]; model = six.build(cfg).to(dev); model.load_state_dict(ck["state_dict"]); model.eval(); T = cfg["T"]


@torch.no_grad()
def predict(x, stride, kind, bs=256):
    n = len(x)
    if n < T:
        x = torch.cat([x, x[-1:].expand(T - n, -1)])
    st = list(range(0, len(x) - T + 1, stride))
    if st[-1] != len(x) - T:
        st.append(len(x) - T)
    w = torch.ones(T, 1, device=dev) if kind == "uniform" else (torch.sin(math.pi * (torch.arange(T, device=dev) + 0.5) / T) ** 2).unsqueeze(1)
    acc = torch.zeros(len(x), 90, device=dev); cnt = torch.zeros(len(x), 1, device=dev)
    for b in range(0, len(st), bs):
        p = model(torch.stack([x[s:s + T] for s in st[b:b + bs]]).to(dev))
        for k, s in enumerate(st[b:b + bs]):
            acc[s:s + T] += w * p[k]; cnt[s:s + T] += w
    return (acc / cnt)[:n]


ev = six.Evaluator(dev); sets = {}
for k in a.sets.split(","):
    sets[k] = six.val_sequences(a.data, "amass/*.pt") if k == "val" else six.load_files([str(Path(a.data) / six.TEST_SETS[k])])
def score(seqs, fn):
    tot = {"n": 0, "njit": 0, "sip": 0.0, "ang": 0.0, "pos": 0.0, "mesh": 0.0, "jit": 0.0}
    for _, acc, ori, pose in seqs:
        r = ev.seq(fn(acc, ori, pose), ori[:, 5], pose, False)
        for q in tot:
            tot[q] += r[q]
    n = max(tot["n"], 1); return tot["sip"] / n, tot["ang"] / n, 100 * tot["pos"] / n, tot["jit"] / max(tot["njit"], 1) / 100
print("variant | " + " | ".join(f"{k}: SIP / angular / positional cm / jitter" for k in sets), flush=True)
print("labels (jitter of the ground truth) | " + " | ".join("- / - / - / %.2f" % score(s, lambda acc, ori, pose: six.target_of(pose).to(dev))[3] for s in sets.values()), flush=True)
for v in a.variants.split(","):
    kind, stride = v.split(":"); stride = int(stride)
    print(f"{kind}, stride {stride} | " + " | ".join("%.2f / %.2f / %.2f / %.2f" % score(s, lambda acc, ori, pose: predict(six.normalize_input(acc, ori), stride, kind)) for s in sets.values()), flush=True)
