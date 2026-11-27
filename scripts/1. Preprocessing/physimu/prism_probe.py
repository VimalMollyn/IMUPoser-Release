"""PRISM: how close are mocap-derived (kinematic) IMU signals to the REAL sensors, per body site? Uses the dataset's own
imu_gt (sensor acceleration / orientation from the mocap fit) against imu (real sensor, world frame), at 100 fps and at our
25 fps training format (linear resample + 5-tap average). Wrists are Apple Watches; frames flagged as synthesized are excluded."""
import sys, glob, pickle, numpy as np
root = sys.argv[1]; maxn = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
PARTS = ["L_Wrist", "R_Wrist", "Head", "Pelvis", "L_Knee", "R_Knee", "L_Foot", "R_Foot"]
def to25(x, fps=100):
    idx = np.arange(0, len(x), fps / 25.0); lo = np.floor(idx).astype(int); hi = np.minimum(lo + 1, len(x) - 1); w = (idx - lo).reshape(-1, *([1] * (x.ndim - 1)))
    y = x[lo] * (1 - w) + x[hi] * w
    k = np.ones(5) / 5
    return np.stack([np.convolve(y[:, i], k, mode="same") for i in range(y.shape[1])], 1) if x.ndim == 2 else y
def ang(A, B): return np.degrees(np.arccos(np.clip((np.einsum("...ij,...ij->...", A, B) - 1) / 2, -1, 1)))
def hf(z, fps):
    X = np.abs(np.fft.rfft(z - z.mean(0, keepdims=True), axis=0)) ** 2; f = np.fft.rfftfreq(len(z), 1.0 / fps); return X[f > 6].sum() / X[f > 0].sum()
acc = {p: dict(c100=[], r100=[], c25=[], r25=[], mr=[], mg=[], mraw=[], hr=[], hg=[], ori=[], n=0) for p in PARTS}
files = sorted(glob.glob(f"{root}/subj*/*.pkl"))[:maxn]; ntake = 0; names = {}
for f in files:
    d = pickle.load(open(f, "rb")); syn = d["info"]["data_info"].get("synth_imu_frames") or {}
    names[d["info"]["data_info"]["trial_name"].split()[0]] = names.get(d["info"]["data_info"]["trial_name"].split()[0], 0) + 1
    F = d["smpl_params"]["poses"].shape[0]; ntake += 1
    for p in PARTS:
        bad = np.zeros(F, bool)
        for k, v in syn.items():
            if k in p or p in str(k):
                v = np.asarray(v).astype(int).ravel(); bad[v[v < F]] = True
        if bad.mean() > 0.02: continue
        r, g, raw = d["imu"][p]["acc_world_filt"], d["imu_gt"][p]["acc_world"], d["imu"][p].get("acc_world_raw", d["imu"][p]["acc_world_filt"])
        if not (np.isfinite(r).all() and np.isfinite(g).all()): continue
        s = slice(50, F - 50); a = acc[p]; a["n"] += 1
        a["c100"].append(np.corrcoef(r[s].ravel(), g[s].ravel())[0, 1]); a["r100"].append(np.sqrt(((r[s] - g[s]) ** 2).sum(-1).mean()))
        r25, g25 = to25(r), to25(g); s2 = slice(13, len(r25) - 13)
        a["c25"].append(np.corrcoef(r25[s2].ravel(), g25[s2].ravel())[0, 1]); a["r25"].append(np.sqrt(((r25[s2] - g25[s2]) ** 2).sum(-1).mean()))
        a["mr"].append(np.median(np.linalg.norm(r25[s2], axis=-1))); a["mg"].append(np.median(np.linalg.norm(g25[s2], axis=-1))); a["mraw"].append(np.median(np.linalg.norm(raw[s], axis=-1)))
        a["hr"].append(hf(r25[s2], 25)); a["hg"].append(hf(g25[s2], 25))
        a["ori"].append(ang(d["imu"][p]["ori_world"][s][::10], d["imu_gt"][p]["ori_world"][s][::10]).mean())
print(f"{ntake} takes; activities: {dict(sorted(names.items(), key=lambda kv: -kv[1]))}")
print("synth_imu_frames keys example:", list((pickle.load(open(files[0], 'rb'))['info']['data_info'].get('synth_imu_frames') or {}).keys()))
print(f"{'site':8s} {'takes':>5s} | 100fps corr  rmse | 25fps corr  rmse | |acc| med real / mocap (25fps)  raw100 | hf>6Hz real / mocap | ori err deg")
for p in PARTS:
    a = acc[p]; m = lambda k: float(np.mean(a[k])) if a[k] else float("nan")
    print(f"{p:8s} {a['n']:5d} |      {m('c100'):.3f} {m('r100'):5.2f} |     {m('c25'):.3f} {m('r25'):5.2f} |      {m('mr'):5.2f} / {m('mg'):5.2f}              {m('mraw'):5.2f} |     {m('hr'):.3f} / {m('hg'):.3f} | {m('ori'):6.2f}")
