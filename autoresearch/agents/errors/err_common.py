"""Team "errors" (error anatomy of the 6-IMU models): shared pieces.  Reads the study's code and data, writes only under $B/agents/errors."""
import importlib.util, json, os, sys
from pathlib import Path
import torch

B = os.environ.get("B", "/mnt/mx500-2/vimal_imuposer")
REPO = Path(os.environ.get("REPO", B + "/IMUPoser-Release"))
DATA = Path(B) / "imuposer_data" / "six60"
CKPT = Path(B) / "imuposer_data" / "ckpt_six"
OUT = Path(os.environ.get("ERR_DIR", B + "/agents/errors"))
spec = importlib.util.spec_from_file_location("six", str(REPO / "scripts/2. Train/six_imu.py")); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)

# the study's best checkpoints.  jt_* = joint training with DIP-IMU train (final.json is the LAST step, DIP-IMU asked with the "dip" vector,
# TotalCapture with "amass"); s6_* = not adapted (final.json is the best-validation checkpoint, everything asked with "amass").
JT = ["jt_d512x8_noTC_AXdirBER_tok_mounttw10_90k", "jt_d512x8_noTC_AXdirBER_tok_mounttw10_90k_s2", "jt_d768x8_noTC_AXdirBER_tok_mounttw10_90k",
      "jt_d768x8_noTC_AXdirBER_tok_mounttw10_90k_s2", "jt_d384x6_noTC_AXdirBE_tok_mounttw10_360k"]
S6 = ["s6_d384x6_noTC_AXdirBE_tok_mounttw10_180k", "s6_d384x6_noTC_AXdirBE_tok_mounttw10_180k_s2", "s6_d384x6_noTC_AXdirBER_tok_mounttw10_180k_s2",
      "s6_d512x8_noTC_AXdirBER_tok_mounttw10_90k"]
SHORT = {JT[0]: "jt512_s1", JT[1]: "jt512_s2", JT[2]: "jt768_s1", JT[3]: "jt768_s2", JT[4]: "jt384_360k",
         S6[0]: "s6_384BE_s1", S6[1]: "s6_384BE_s2", S6[2]: "s6_384BER_s2", S6[3]: "s6_512BER_s1"}
FILES = {"dip": "dip_test.pt", "tc": "totalcapture.pt", "diptrain": "dip_train.pt", "tcsyn": "amass/TotalCapture.pt", "val": "val_275970d5.pt"}
NAMES15 = ["lhip", "rhip", "spine1", "lknee", "rknee", "spine2", "spine3", "neck", "lcollar", "rcollar", "head", "lshoulder", "rshoulder", "lelbow", "relbow"]
SIP15 = [0, 1, 11, 12]                                            # positions of the SIP joints (1, 2, 16, 17) among the 15 predicted joints
W24 = torch.ones(15); W24[[3, 4, 13, 14]] = 3.0                   # angular error over 24 joints: ankles / feet inherit the knees, wrists / hands the elbows, root = 0
JI = [18, 19, 4, 5, 15, 0]                                        # bone of each sensor: forearms, lower legs, head, pelvis
SENSORS = ["L forearm", "R forearm", "L lower leg", "R lower leg", "head", "pelvis"]


def device():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("ERR_MEMFRAC", "0.2")), 0)
    else:
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    return dev


# TotalCapture take s5_freestyle3: in the raw file the IMU streams are 44 frames SHORTER than the pose stream, and they belong to its END
# (IMU frame i <-> pose frame i + 44; err_take.py: sensors against label bones 55.6 deg as aligned by every published preprocessing, 13.0 deg
# at 44 frames).  TransPose's preprocessing (and ours) cuts the longer stream at the end, which leaves this take 0.73 s out of step.
# Key "tcfix" = the same file with that one take re-aligned.  "tc" stays the published protocol.
TCFIX = {"totalcapture/s5_freestyle3": 44}


def cut_pred(key, names, preds):
    """Predictions made on the file as published ("tc"), cut to match load_seqs("tcfix")."""
    return [p[:len(p) - TCFIX[n]] if (key == "tcfix" and n in TCFIX) else p for n, p in zip(names, preds)]


def load_seqs(key):
    """[(name, acc (T,6,3), ori (T,6,3,3), pose (T,24,3))] of one of FILES."""
    if key == "tcfix":
        return [(n, acc[:len(acc) - TCFIX[n]], ori[:len(ori) - TCFIX[n]], pose[TCFIX[n]:]) if n in TCFIX else (n, acc, ori, pose) for n, acc, ori, pose in six.load_files([str(DATA / FILES["tc"])])]
    p = DATA / FILES[key]
    if key == "val":
        return [(n, a.float(), o.float(), q.float()) for n, a, o, q in torch.load(p)]
    return six.load_files([str(p)])


def subject_of(key, name):
    n = name.split("/", 1)[1] if "/" in name else name
    if key in ("dip", "diptrain"):
        return n.split("/")[0]                                    # s_09
    if key in ("tc", "tcfix"):
        return n.split("_")[0]                                    # s1
    if key == "tcsyn":
        return n.split("/")[1] if n.count("/") >= 1 else n        # TotalCapture/s1/acting1_poses.npz
    return n.split("/")[0]


def activity_of(key, name):
    n = name.split("/", 1)[1] if "/" in name else name
    if key in ("dip", "diptrain"):
        return n.split("/")[1][:2]                                # 01 .. 05
    if key in ("tc", "tcfix"):
        return n.split("_")[1].rstrip("0123456789")               # acting / freestyle / rom / walking
    return "-"


def load_model(run, which, dev):
    ck = torch.load(CKPT / run / f"{which}.pt", map_location="cpu"); cfg = ck["cfg"]; model = six.build(cfg, cfg["T"]).to(dev); model.load_state_dict(ck["state_dict"]); model.eval()
    return model, cfg


def proj(Mx):
    """Nearest rotation to each 3x3 matrix."""
    U, _, Vh = torch.linalg.svd(Mx); U = U.clone(); U[..., 2] = U[..., 2] * torch.det(U @ Vh).unsqueeze(-1)
    return U @ Vh


def ang(A, Bm):
    """Angle in degrees between rotation matrices (...,3,3)."""
    return torch.rad2deg(torch.acos((((A * Bm).sum((-1, -2)) - 1) / 2).clamp(-1, 1)))


def rotvec(R):
    """Rotation matrices (...,3,3) -> rotation vectors in degrees (...,3)."""
    c = ((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1) / 2).clamp(-1, 1); th = torch.acos(c)
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    k = torch.where(th.abs() < 1e-6, torch.full_like(th, 0.5), th / (2 * torch.sin(th).clamp_min(1e-9)))
    return torch.rad2deg(v * k.unsqueeze(-1))


def sip_ang(P, G):
    """(T,15,3,3) predicted and labelled root-relative global rotations -> per-frame SIP error and 24-joint angular error (deg)."""
    e = ang(P, G)
    return e[:, SIP15].mean(1), (e * W24.to(e)).sum(1) / 24.0
