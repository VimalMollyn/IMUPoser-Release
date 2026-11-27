"""Signal statistics of two packed shards on the SAME clips (matched by sample id): kinematic RoMo vs physics RoMo."""
import sys, json, os
import numpy as np
root = sys.argv[1]; A, B = sys.argv[2], sys.argv[3]
def load(name):
    d = f"{root}/{name}"; m = json.load(open(f"{d}/meta.json")); idx = json.load(open(f"{d}/romo_index.json"))["rows"]
    n = m["n_frames"]; acc = np.memmap(f"{d}/acc.f32", np.float32, "r"); ori = np.memmap(f"{d}/ori.f32", np.float32, "r")
    ns = acc.size // (n * 3); acc = acc.reshape(n, ns, 3); ori = ori.reshape(n, ns, 3, 3)
    off = np.concatenate([[0], np.cumsum(m["seq_lens"])])
    return {r[0]: (acc[off[i]:off[i + 1]], ori[off[i]:off[i + 1]], r) for i, r in enumerate(idx)}, ns
a, ns = load(A); b, _ = load(B)
common = [k for k in b if k in a]
print(f"{A}: {len(a)} clips | {B}: {len(b)} clips | common {len(common)} | sensors {ns}")
def ang(Rm): return np.degrees(np.arccos(np.clip((np.trace(Rm, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
def stats(S, ids):
    mags, hf_num, hf_den, av, aacc = [], 0.0, 0.0, [], []
    for k in common:
        acc, ori, _ = S[k]
        if len(acc) < 30: continue
        x = np.asarray(acc[2:-2, ids]); mags.append(np.linalg.norm(x, axis=-1).ravel())
        X = np.abs(np.fft.rfft(x - x.mean(0, keepdims=True), axis=0)) ** 2; f = np.fft.rfftfreq(x.shape[0], 1 / 25)
        hf_num += X[f > 6].sum(); hf_den += X[f > 0].sum()
        o = np.asarray(ori[2:-2, ids]); d = np.swapaxes(o[:-1], -1, -2) @ o[1:]; dd = np.swapaxes(d[:-1], -1, -2) @ d[1:]
        av.append(ang(d).ravel() * 25); aacc.append(ang(dd).ravel() * 625)
    m = np.concatenate(mags)
    return dict(acc_med=np.median(m), acc_p95=np.quantile(m, 0.95), static=float((m < 0.5).mean()), hf6=hf_num / hf_den, angvel=np.concatenate(av).mean(), angacc=np.concatenate(aacc).mean())
print(f"{'sensors':8s} {'source':10s} {'acc_med':>8s} {'acc_p95':>8s} {'<0.5':>6s} {'hf>6Hz':>7s} {'angvel':>7s} {'angacc':>8s}")
for g, ids in (("wrists", [0, 1]), ("thighs", [2, 3]), ("head", [4]), ("pelvis", [5])):
    for lab, S in (("kinematic", a), ("physics", b)):
        s = stats(S, ids); print(f"{g:8s} {lab:10s} {s['acc_med']:8.2f} {s['acc_p95']:8.2f} {s['static']:6.2f} {s['hf6']:7.3f} {s['angvel']:7.1f} {s['angacc']:8.0f}")
# which clips did the tracker lose? by category
lost = [a[k][2] for k in a if k not in b]; kept = [b[k][2] for k in b]
from collections import Counter
cl, ck = Counter(r[1] for r in lost), Counter(r[1] for r in kept)
tot = {c: cl[c] + ck[c] for c in set(cl) | set(ck)}
print("loss rate by category (n >= 25):", {c: f"{cl[c] / tot[c]:.0%} of {tot[c]}" for c in sorted(tot, key=lambda c: -tot[c]) if tot[c] >= 25})
mp = np.array([r[-1] for r in kept]); print("tracking error of kept clips (mm): median", np.median(mp), "p90", np.quantile(mp, 0.9), "max", mp.max())
