r"""Audit the packed training shards for one-frame label spikes.

The original 60 -> 25 fps step interpolates AXIS-ANGLE vectors linearly.  When a joint's axis-angle wraps between two
source frames (the vector flips by 2 pi although the rotation barely moves) the interpolated frame is a rotation that
is off by (fraction x 360) = 72 or 144 deg for that one joint: a one-frame spike in the label, while the virtual sensor
orientation stored next to it stays smooth.  resample_pose_aa (synth_imu.py) fixed this for the datasets converted
later; this script measures what is left in the shards, family by family.

A spike at frame t of joint j:  angle(R[t-1], R[t]) >= --jump and angle(R[t], R[t+1]) >= --jump while
angle(R[t-1], R[t+1]) <= --stay (the joint is back where it was), inside one sequence.
Cross-check: frames where the forward kinematics of the stored pose disagree with the stored virtual-sensor
orientation (wrists, pockets, head ride on joints 18, 19, 1, 2, 15) by more than 30 deg.

  uv run python "scripts/1. Preprocessing/pose_spike_audit.py" [--families "CMU,KIT,Nymeria_,EMBODY_,BONESSEL_"] [--folders 4]
"""
import argparse, collections, json, os, re
from pathlib import Path
import numpy as np, torch
from imuposer.math import angular as M

PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
NAMES = "pelvis lhip rhip spine1 lknee rknee spine2 lankle rankle spine3 lfoot rfoot neck lcollar rcollar head lshoulder rshoulder lelbow relbow lwrist rwrist lhand rhand".split()
SENS = [18, 19, 1, 2, 15]


def ang(A, B): return torch.acos((((A * B).sum((-1, -2)) - 1) / 2).clamp(-1, 1))


def spikes(R, seq_lens, jump, stay):
    """R (n, J, 3, 3) -> bool (n, J): one-frame spikes, never across a sequence boundary."""
    n = R.shape[0]; bad = torch.zeros(R.shape[:2], dtype=torch.bool)
    if n < 3: return bad
    a1 = ang(R[:-1], R[1:]); a2 = ang(R[:-2], R[2:]); bad[1:-1] = (a1[:-1] >= jump) & (a1[1:] >= jump) & (a2 <= stay)
    ends = torch.as_tensor(np.cumsum(seq_lens)) - 1; starts = torch.cat([torch.zeros(1, dtype=torch.long), ends[:-1] + 1])
    bad[ends.clamp(max=n - 1)] = False; bad[starts.clamp(max=n - 1)] = False
    return bad


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--families", default=""); ap.add_argument("--folders", type=int, default=4); ap.add_argument("--jump", type=float, default=1.0)
    ap.add_argument("--stay", type=float, default=0.6); ap.add_argument("--window", type=int, default=125); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); SH = Path(os.environ.get("IMUPOSER_SHARD_DIR", "/home/vimal/imuposer_data/shards_processed_imuposer_25fps")); rng = np.random.default_rng(a.seed)
    allf = sorted(p for p in SH.iterdir() if (p / "meta.json").exists()); fams = collections.defaultdict(list)
    for p in allf: fams[re.sub(r"_\d+$", "", p.name) if re.search(r"_\d+$", p.name) else p.name].append(p)
    want = [x for x in a.families.split(",") if x]
    print(f"{'family':24s} {'folders':>7s} {'hours':>6s} {'spike frames':>13s} {'clips hit':>10s} {'windows hit':>12s} {'FK vs sensor >30deg':>20s}   joints (spike frames)")
    for fam in sorted(fams):
        if want and not any(fam.startswith(w) for w in want): continue
        fs = fams[fam]; fs = [fs[i] for i in sorted(rng.choice(len(fs), size=min(a.folders, len(fs)), replace=False))]
        F = nb = clips = chit = wins = whit = mis = 0; byj = collections.Counter()
        for f in fs:
            m = json.load(open(f / "meta.json")); n = m["n_frames"]; lens = m["seq_lens"]
            aa = torch.from_numpy(np.array(np.memmap(f / "pose_aa.f32", dtype=np.float32, mode="r", shape=(n, 24, 3))))
            R = M.axis_angle_to_rotation_matrix(aa.reshape(-1, 3)).reshape(n, 24, 3, 3); bad = spikes(R, lens, a.jump, a.stay); anyb = bad.any(1)
            F += n; nb += int(anyb.sum()); off = 0
            for j in torch.nonzero(bad.sum(0)).flatten().tolist(): byj[j] += int(bad[:, j].sum())
            for L in lens:
                b = anyb[off:off + L]; clips += 1; chit += int(b.any()); off += L
                if L >= a.window:
                    c = torch.cumsum(torch.cat([torch.zeros(1), b.float()]), 0); k = torch.arange(0, L - a.window + 1, a.window // 2)
                    wins += len(k); whit += int(((c[k + a.window] - c[k]) > 0).sum())
            if "ori" in m["fields"]:
                O = torch.from_numpy(np.array(np.memmap(f / "ori.f32", dtype=np.float32, mode="r", shape=(n, 5, 3, 3)))); G = [None] * 24
                for j in range(20): G[j] = R[:, j] if PAR[j] < 0 else G[PAR[j]] @ R[:, j]
                mis += int(torch.stack([ang(G[b], O[:, s]) > 0.52 for s, b in enumerate(SENS)], 1).any(1).sum())
        top = ", ".join(f"{NAMES[j]} {c}" for j, c in byj.most_common(5))
        print(f"{fam:24s} {len(fs):7d} {F / 25 / 3600:6.1f} {nb:8d} {nb / max(F, 1) * 100:5.3f}% {chit / max(clips, 1) * 100:9.2f}% {whit / max(wins, 1) * 100:11.2f}% {mis / max(F, 1) * 100:19.3f}%   {top}", flush=True)


if __name__ == "__main__":
    main()
