"""Shared helpers of team DATA's CPU analyses on fig3 (read-only on everything outside $B/agents/data).
Run every script as:  source $B/env.sh; cd $REPO; CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 nice -n 10 uv run python $B/agents/data/<script>.py
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np
import torch

B = "/mnt/mx500-2/vimal_imuposer"; REPO = B + "/IMUPoser-Release"; D = B + "/imuposer_data/six60"; CK = B + "/imuposer_data/ckpt_six"
OUT = B + "/agents/data"
sys.path.insert(0, REPO + "/scripts/2. Train"); sys.path.insert(0, REPO + "/scripts/1. Preprocessing")
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
import six_imu as S                                              # noqa: E402
import six_imu_preprocess as P                                   # noqa: E402

SENS = ["L forearm", "R forearm", "L lower leg", "R lower leg", "head", "pelvis"]
SENS_J = [18, 19, 4, 5, 15, 0]
RED = S.REDUCED
# training sets of the baseline recipe (AMASS without TotalCapture) and the others on disk
AMASS_NOTC = [f for f in sorted(glob.glob(D + "/amass/*.pt")) if Path(f).name != "TotalCapture.pt"]
SETS = {
    "amass": AMASS_NOTC,
    "nymeria_xdir": sorted(glob.glob(D + "/nymeria_xdir/*.pt")),
    "nymeria_xdsyn": sorted(glob.glob(D + "/nymeria_xdsyn/*.pt")),
    "bones": sorted(glob.glob(D + "/bones/*.pt")),
    "embody": sorted(glob.glob(D + "/embody/*.pt")),
    "romo": sorted(glob.glob(D + "/romo/*.pt")),
    "xsens_andy": sorted(glob.glob(D + "/xsens_andy/*.pt")),
    "xsens_virginia": sorted(glob.glob(D + "/xsens_virginia/*.pt")),
    "xsens_emokine": sorted(glob.glob(D + "/xsens_emokine/*.pt")),
    "amass_TC": [D + "/amass/TotalCapture.pt"],
    "dip_train": [D + "/dip_train.pt"],
    "dip_test": [D + "/dip_test.pt"],
    "totalcapture": [D + "/totalcapture.pt"],
}


def cache(path):
    """Read-only view of a data file's caches: x (N,72) float16, y (N,90) float16, names, lens.  Never builds one."""
    ci = path + ".idx.json"
    if not os.path.exists(ci):
        return None
    idx = json.loads(open(ci).read()); N = sum(idx["lens"])
    return np.memmap(path + ".x.f16", dtype=np.float16, mode="r", shape=(N, 72)), np.memmap(path + ".y.f16", dtype=np.float16, mode="r", shape=(N, 90)), idx["names"], idx["lens"]


def test_cache(path):
    """DIP-IMU test and TotalCapture have no cache files (never trained on): build x, y in memory from the .pt file."""
    d = torch.load(path); xs, ys, names, lens = [], [], [], []
    for i in range(len(d["pose"])):
        xs.append(S.normalize_input(d["acc"][i].float(), d["ori"][i].float()).numpy()); ys.append(S.target_of(d["pose"][i].float()).numpy())
        names.append(f"{Path(path).stem}/{d['names'][i]}"); lens.append(len(d["pose"][i]))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32), names, lens


def get(path):
    c = cache(path)
    return c if c is not None else test_cache(path)


def sample_chunks(files, n_frames, chunk, rng, min_len=None):
    """Random contiguous chunks of `chunk` frames from the caches of `files`, about n_frames in total.
    Returns x (K,chunk,72) float32, y (K,chunk,90) float32, tag list (file stem / sequence name)."""
    K = max(1, n_frames // chunk); xs, ys, tags = [], [], []; per_file = {}
    order = rng.permutation(len(files)); want = np.zeros(len(files), int)
    for k in range(K):
        want[order[k % len(files)]] += 1
    for fi in np.nonzero(want)[0]:
        c = get(files[fi])
        x, y, names, lens = c; off = np.concatenate([[0], np.cumsum(lens)]); ok = [i for i, n in enumerate(lens) if n >= chunk]
        if not ok:
            continue
        w = np.array([lens[i] - chunk + 1 for i in ok], float); w /= w.sum()
        for _ in range(want[fi]):
            i = ok[rng.choice(len(ok), p=w)]; s = off[i] + rng.integers(0, lens[i] - chunk + 1)
            xs.append(np.asarray(x[s:s + chunk], np.float32)); ys.append(np.asarray(y[s:s + chunk], np.float32)); tags.append(names[i])
    return np.stack(xs), np.stack(ys), tags


def split_x(x):
    """x (...,72) -> acc (...,6,3) m/s^2 (leaves relative to the pelvis, in the pelvis frame; last = pelvis), ori (...,6,3,3)
    (leaves relative to the pelvis sensor; last = pelvis sensor, global)."""
    return x[..., :18].reshape(*x.shape[:-1], 6, 3) * S.ACC_SCALE, x[..., 18:].reshape(*x.shape[:-1], 6, 3, 3)


def y_rot(y):
    """y (...,90) -> root-relative global rotations of the 15 reduced joints (...,15,3,3)."""
    t = torch.as_tensor(y).float()
    return S.r6d_to_mat(t.reshape(*t.shape[:-1], 15, 6))


def ang(R):
    return torch.rad2deg(torch.acos(((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))


def proj(Sm):
    """Chordal mean: nearest rotation to a (summed) 3x3 matrix."""
    U, _, Vt = torch.linalg.svd(Sm); d = torch.det(U @ Vt)
    return U @ torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1)) @ Vt


def rotvec(R):
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1) / 2
    s = v.norm(dim=-1, keepdim=True).clamp(min=1e-9); th = torch.atan2(s, ((R.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1) / 2))
    return torch.rad2deg(v / s * th)


def subject_of(name):
    """Subject key of a sequence name of the two test sets / DIP-IMU train / AMASS TotalCapture (s_09, s1, ...)."""
    for part in str(name).split("/"):
        if part.startswith("s_") and part[2:4].isdigit():
            return part[:4]
        if part.startswith("subj") and part[4:].isdigit():
            return part
        if len(part) > 1 and part[0] == "s" and part[1].isdigit():
            return part.split("_")[0]
    return str(name)


def load_many(files):
    """Several six60 files as one dict of per-sequence lists."""
    out = None
    for f in files:
        d = torch.load(f)
        if out is None:
            out = {k: (list(v) if isinstance(v, list) else v) for k, v in d.items()}
        else:
            for k, v in d.items():
                if isinstance(v, list):
                    out[k] += list(v)
    return out
