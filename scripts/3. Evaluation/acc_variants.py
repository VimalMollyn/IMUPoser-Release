"""Test-time preprocessing of the real accelerations (no labels): are they on the scale / as smooth as the synthetic
accelerations the models were trained on?  Writes <name>_acc<tag>.pt for each tag:
  s<f>   accelerations multiplied by f           (s0 = accelerations removed)
  g<f>   Gaussian low-pass along time, sigma f frames (25 fps)
  python acc_variants.py <processed dir> <name> "s0 s0.5 s0.75 s1.25 s1.5 g0.5 g1 g2" """
import sys, numpy as np, torch
dd, name = sys.argv[1], sys.argv[2]; d = torch.load(f"{dd}/{name}.pt")
def smooth(a, sig):
    r = int(np.ceil(3 * sig)); w = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float64) / sig) ** 2); w /= w.sum()
    L = len(a); idx = (torch.arange(L).view(-1, 1) + torch.arange(-r, r + 1).view(1, -1)).clamp(0, L - 1)
    return (a.double()[idx] * w.view(1, -1, 1, 1)).sum(1).to(a.dtype)
for tag in sys.argv[3].split():
    f = float(tag[1:]); new = dict(d)
    new["acc"] = [a * f for a in d["acc"]] if tag[0] == "s" else [smooth(a, f) for a in d["acc"]]
    torch.save(new, f"{dd}/{name}_acc{tag}.pt"); print("wrote", f"{name}_acc{tag}.pt")
