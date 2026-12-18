"""Team DATA, analysis 2: what the model sees, per data set (model-free, from the training caches; CPU).

Per set (and per subject for DIP-IMU / TotalCapture), on random contiguous chunks of 240 frames:
  acc      rms of the model's acceleration inputs per sensor (leaves relative to the pelvis, pelvis itself), m/s^2;
           share of that power above ~6 Hz (first-difference energy), i.e. how much fast content the signal has
  mount    sensor-to-label-bone rotation M = bone^T sensor (both relative to the pelvis sensor / label root): size of the
           per-chunk constant (deg), its twist about the limb axis (x arms, y legs), and the residual left after removing
           the chunk's own constant (deg, median over frames) = the time-varying disagreement between sensor and label
  pelvis   tilt of the pelvis sensor against gravity (deg, mean) and the mean direction of 'up' in the pelvis frame
  pose     chordal-mean orientation of the SIP bones (upper legs, upper arms) relative to the root, and the mean angle to
           that mean (spread); pairwise angles between the sets' means say how far apart conventions + content are
Writes $B/agents/data/dom_stats.json and prints tables.

  python dom_stats.py [--frames 400000]
"""
import argparse, json
import numpy as np
import torch
from common import *                                             # noqa: F401,F403

RIDX = {j: RED.index(j) for j in RED}
SIPN = {1: "L hip", 2: "R hip", 16: "L shoulder", 17: "R shoulder", 13: "L collar", 14: "R collar", 9: "spine3"}


def hf_share(a):
    """a (K,T,6,3): share of signal power above ~6 Hz at 60 fps, per sensor, from a 4-tap comparison:
    power of (a - moving average over 5 frames) / power of a."""
    k = torch.ones(1, 1, 5) / 5; K, T = a.shape[:2]; x = a.permute(0, 2, 3, 1).reshape(-1, 1, T)
    lo = torch.nn.functional.conv1d(x, k).reshape(K, 6, 3, T - 4).permute(0, 3, 1, 2); hi = a[:, 2:-2] - lo
    return (hi.pow(2).sum(-1).mean((0, 1)) / a[:, 2:-2].pow(2).sum(-1).mean((0, 1)).clamp_min(1e-9))


def stats(x, y):
    """x (K,T,72), y (K,T,90) -> dict of numbers."""
    acc, ori = split_x(torch.as_tensor(x)); G = y_rot(y); out = {}
    out["acc_rms"] = acc.pow(2).sum(-1).mean((0, 1)).sqrt().tolist(); out["acc_hf_share"] = hf_share(acc).tolist()
    out["acc_p99"] = [float(torch.quantile(acc[:, ::7, s].norm(dim=-1).flatten()[:2000000], 0.99)) for s in range(6)]
    # mounting: leaves only (sensor and bone both relative to pelvis sensor / label root; the pelvis pair itself is not in x / y)
    bone = G[:, :, [RIDX[18], RIDX[19], RIDX[4], RIDX[5], RIDX[15]]]; Mt = bone.transpose(-1, -2) @ ori[:, :, :5]
    Mc = proj(Mt.sum(1)); res = ang(Mc.unsqueeze(1).transpose(-1, -2) @ Mt)        # (K,T,5)
    rv = rotvec(Mc)                                                # (K,5,3) per-chunk constants
    out["mount_const_deg"] = ang(Mc).mean(0).tolist(); out["mount_const_p90"] = torch.quantile(ang(Mc), 0.9, 0).tolist()
    out["mount_twist_mean"] = [float(rv[:, 0, 0].mean()), float(rv[:, 1, 0].mean()), float(rv[:, 2, 1].mean()), float(rv[:, 3, 1].mean()), float(rv[:, 4, 1].mean())]
    out["mount_rotvec_mean"] = rv.mean(0).tolist()
    out["mount_resid_med"] = res.flatten(0, 1).median(0).values.tolist(); out["mount_resid_p90"] = torch.quantile(res.flatten(0, 1)[::3], 0.9, 0).tolist()
    root = ori[:, :, 5]; up = root[..., 1, :]                      # world up in the pelvis frame = second row
    out["pelvis_tilt_mean"] = float(torch.rad2deg(torch.acos(up[..., 1].clamp(-1, 1))).mean()); out["pelvis_up_mean"] = up.mean((0, 1)).tolist()
    out["pose_mean"] = {}; out["pose_spread"] = {}
    for j, nm in SIPN.items():
        R = G[:, :, RIDX[j]].flatten(0, 1); m = proj(R.sum(0)); out["pose_mean"][nm] = m.tolist(); out["pose_spread"][nm] = float(ang(m.T @ R[::5]).mean())
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frames", type=int, default=400000); ap.add_argument("--chunk", type=int, default=240); a = ap.parse_args()
    rng = np.random.default_rng(0); res = {}
    for name, files in SETS.items():
        if not files:
            continue
        if name in ("dip_train", "dip_test", "totalcapture", "amass_TC"):       # everything, in consecutive chunks, and per subject
            x, y, names, lens = get(files[0]); off = np.concatenate([[0], np.cumsum(lens)]); xs, ys, tg = [], [], []
            for i, n in enumerate(lens):
                for s in range(0, n - a.chunk + 1, a.chunk):
                    xs.append(np.asarray(x[off[i] + s:off[i] + s + a.chunk], np.float32)); ys.append(np.asarray(y[off[i] + s:off[i] + s + a.chunk], np.float32)); tg.append(subject_of(names[i]))
            xs, ys = np.stack(xs), np.stack(ys); res[name] = stats(xs, ys); res[name]["frames"] = int(xs.shape[0] * a.chunk)
            for sj in sorted(set(tg)):
                k = np.array([t == sj for t in tg]); res[f"{name}:{sj}"] = stats(xs[k], ys[k]); res[f"{name}:{sj}"]["frames"] = int(k.sum() * a.chunk)
        else:
            xs, ys, _ = sample_chunks(files, a.frames, a.chunk, rng); res[name] = stats(xs, ys); res[name]["frames"] = int(xs.shape[0] * a.chunk)
        r = res[name]
        print(f"{name:16s} frames {r['frames']:8d} | acc rms " + " ".join(f"{v:5.2f}" for v in r["acc_rms"]) + " | hf " + " ".join(f"{v:.3f}" for v in r["acc_hf_share"]) +
              " | mount const " + " ".join(f"{v:4.1f}" for v in r["mount_const_deg"]) + " | resid " + " ".join(f"{v:4.1f}" for v in r["mount_resid_med"]) +
              f" | pelvis tilt {r['pelvis_tilt_mean']:.1f}", flush=True)
    json.dump(res, open(f"{OUT}/dom_stats.json", "w"))
    # distances between the sets' mean SIP-bone orientations
    keys = [k for k in res if ":" not in k]; print("\nangle (deg) between sets' mean bone orientation, relative to the root: " + ", ".join(SIPN.values()))
    for ref in ("dip_test", "totalcapture"):
        for k in keys:
            print(f"  {ref:13s} vs {k:16s} " + " ".join(f"{float(ang(torch.tensor(res[ref]['pose_mean'][nm]).T @ torch.tensor(res[k]['pose_mean'][nm]))):5.1f}" for nm in SIPN.values()) +
                  "   spread " + " ".join(f"{res[k]['pose_spread'][nm]:5.1f}" for nm in SIPN.values()))
    print("per subject:")
    for k in res:
        if ":" in k:
            r = res[k]; print(f"  {k:22s} acc rms " + " ".join(f"{v:5.2f}" for v in r["acc_rms"]) + " | twist " + " ".join(f"{v:5.1f}" for v in r["mount_twist_mean"]) +
                              " | resid " + " ".join(f"{v:4.1f}" for v in r["mount_resid_med"]) + f" | tilt {r['pelvis_tilt_mean']:.1f} up " + " ".join(f"{v:+.2f}" for v in r["pelvis_up_mean"]))
    print("DOM STATS DONE", flush=True)


if __name__ == "__main__":
    main()
