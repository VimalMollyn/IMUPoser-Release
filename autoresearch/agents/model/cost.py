"""Relative cost of one optimisation step and of one evaluation pass with each option, at the screening size (d 256 x 6 layers,
4.8 M parameters), on the CPU (8 threads).  Not a training run: 4 timed steps per option on real batches of 64 windows, no weights kept.

  python cost.py <modified six_imu.py> <data dir>
"""
import importlib.util, glob, sys, time
from pathlib import Path
import numpy as np
import torch

spec = importlib.util.spec_from_file_location("six_new", sys.argv[1]); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
data = sys.argv[2]; torch.set_num_threads(8)
files = sorted(glob.glob(str(Path(data) / "amass/*.pt")) + glob.glob(str(Path(data) / "nymeria_x*/*.pt"))); idx = six.index_of(files)
W = six.Windows(files, idx, 120, [six.group_of(f, data) for f in files], sens=[six.sensor_of(f, data) for f in files])
base = dict(d=256, layers=6, heads=4, ff=1024, drop=0.1, T=120, tok=8); seq = torch.from_numpy(np.asarray(W.mm[0][0][:3000]).astype(np.float32))
rows = []
for name, extra, K in (("baseline", {}, 1), ("--ctx 4", dict(ctx=4, ctx_at=2), 4), ("--stok 1", dict(stok=1), 1), ("--loss geo", dict(loss="geo"), 1)):
    torch.manual_seed(1); m = six.build(dict(base, **extra)); opt = torch.optim.AdamW(m.parameters(), lr=3e-4); rng = np.random.default_rng(1); ts, td = [], []
    for i in range(6):
        t0 = time.time(); x, y, g = W.batch(64, rng, K); t1 = time.time()
        if "stok" not in extra:
            g = g % six.NG
        opt.zero_grad(); m.loss(x, y, g).backward(); opt.step(); ts.append(time.time() - t1); td.append(t1 - t0)
    m.eval(); t0 = time.time(); six.predict(m, seq, 120, 30, torch.device("cpu"), g=0); te = time.time() - t0
    rows.append((name, sum(p.numel() for p in m.parameters()), np.median(ts[2:]), np.median(td[2:]), te))
for name, n, t, d, e in rows:
    print(f"{name:10s} parameters {n:8d}  step {t:6.2f} s ({t / rows[0][2]:.2f}x)  batch read {1000 * d:5.1f} ms  evaluation of 3,000 frames {e:5.2f} s ({e / rows[0][4]:.2f}x)")
print("COST DONE")
