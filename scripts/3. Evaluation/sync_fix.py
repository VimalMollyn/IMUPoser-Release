"""Diagnostic (uses ground truth for ONE integer per recording / sensor): remove the time offset between the IMU streams
and the ground-truth pose that sync_diag.py measures (angular-speed cross-correlation, frames at 25 fps), and score again.
  common  every sensor shifted by the recording's median lag over lw/rw/rp  -> only re-aligns labels and inputs
  each    every sensor shifted by its own lag                               -> also aligns the sensors with each other
Shifts replicate the edge sample, so every file keeps its frames and the scores stay comparable.
  python sync_fix.py <processed dir> <split> <sync_diag json> [max |lag|, default 12]"""
import sys, json, numpy as np, torch
dd, split, sj = sys.argv[1:4]; cap = int(sys.argv[4]) if len(sys.argv) > 4 else 12
rows = {r["name"]: r for r in json.load(open(sj))}; d = torch.load(f"{dd}/{split}.pt")
SL = {"lw": 0, "rw": 1, "lp": 2, "rp": 3, "head": 4}; USED = ("lw", "rw", "rp")
out = {"common": ([], []), "each": ([], [])}; stats = []
for n, (ori, acc) in enumerate(zip(d["ori"], d["acc"])):
    L = len(ori); r = rows.get(d["names"][n]); t = torch.arange(L)
    lags = {s: int(r[s][0]) for s in SL if r and r[s] and abs(r[s][0]) <= cap}
    used = [lags[s] for s in USED if s in lags]; com = int(np.round(np.median(used))) if used else 0
    stats.append((com, [lags.get(s, com) - com for s in USED]))
    for mode in out:
        idx = (t + com).clamp(0, L - 1); o, a = ori[idx].clone(), acc[idx].clone()      # every slot by the common lag
        if mode == "each":
            for s, c in SL.items():
                idx = (t + lags.get(s, com)).clamp(0, L - 1); o[:, c] = ori[idx, c]; a[:, c] = acc[idx, c]
        out[mode][0].append(o); out[mode][1].append(a)
for mode, (oo, aa) in out.items():
    new = dict(d); new["ori"] = oo; new["acc"] = aa; torch.save(new, f"{dd}/{split}_sync{mode}.pt")
c = np.array([s[0] for s in stats]); e = np.array([s[1] for s in stats])
print(f"{split}: {len(c)} recordings; common lag mean |k| {np.abs(c).mean():.2f} frames, zero in {int((c == 0).sum())}; "
      f"own-lag difference from common, mean |.|: lw {np.abs(e[:, 0]).mean():.2f} rw {np.abs(e[:, 1]).mean():.2f} rp {np.abs(e[:, 2]).mean():.2f}")
