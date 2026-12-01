"""6-IMU data in the TransPose / PIP / DIP layout at 60 fps: left forearm, right forearm, left lower leg, right lower leg,
head, pelvis.  Follows TransPose's preprocess.py (vertex / joint masks, AMASS frame alignment, NaN filling for DIP-IMU,
sensor order and acceleration-bias removal for TotalCapture).

  amass   raw AMASS folders             -> <out>/amass/<set>.pt   synthetic IMUs from SMPL vertices
  dip     raw DIP_IMU (s_01 ... s_10)   -> <out>/dip_train.pt (s_01-s_08), <out>/dip_test.pt (s_09, s_10)   real Xsens
  tc      TotalCapture_60FPS_Original   -> <out>/totalcapture.pt   (the DIP authors' real-IMU version, 45 takes)

Every file is a dict of per-sequence lists: acc (T,6,3) m/s^2 in the global frame, ori (T,6,3,3) global sensor
orientation, pose (T,24,3) axis-angle, tran (T,3), shape (10,), names.  fps = 60.

  python six_imu_preprocess.py amass --raw <raw amass root> --out <out dir> [--sets CMU,KIT,...] [--device cuda:0]
  python six_imu_preprocess.py dip   --raw <DIP_IMU dir>    --out <out dir>
  python six_imu_preprocess.py tc    --raw <TotalCapture_60FPS_Original dir> --out <out dir>
"""
import argparse, glob, os, pickle, sys
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from imuposer import math as M                                   # noqa: E402
from imuposer.smpl.parametricModel import ParametricModel        # noqa: E402

VI = torch.tensor([1961, 5424, 1176, 4662, 411, 3021])           # TransPose vi_mask
JI = torch.tensor([18, 19, 4, 5, 15, 0])                         # TransPose ji_mask
SMPL = REPO / "src/imuposer/smpl/basicmodel_m_lbs_10_207_0_v1.0.0_np.pkl"
TRANSPOSE_SETS = ["ACCAD", "BioMotionLab_NTroje", "BMLhandball", "BMLmovi", "CMU", "DanceDB", "DFaust_67", "EKUT", "Eyes_Japan_Dataset",
                  "HUMAN4D", "HumanEva", "KIT", "MPI_HDM05", "MPI_Limits", "MPI_mosh", "SFU", "SSM_synced", "TCD_handMocap", "TotalCapture",
                  "Transitions_mocap"]


def syn_acc(v, smooth_n=4):
    """Accelerations from positions at 60 fps (TransPose / PIP: central difference over +-smooth_n frames)."""
    acc = torch.zeros_like(v)
    if len(v) < 3:
        return acc
    acc[1:-1] = (v[:-2] + v[2:] - 2 * v[1:-1]) * 3600
    n = smooth_n
    if len(v) > 2 * n:
        acc[n:-n] = (v[:-2 * n] + v[2 * n:] - 2 * v[n:-n]) * 3600 / n ** 2
    return acc


def fk_sensors(body, pose_aa, shape, tran, dev, chunk=3000):
    """Global orientation of the six sensor bones and positions of the six sensor vertices for one sequence."""
    rots, verts = [], []
    for s in range(0, len(pose_aa), chunk):
        p = M.axis_angle_to_rotation_matrix(pose_aa[s:s + chunk].reshape(-1, 3).to(dev)).view(-1, 24, 3, 3)
        grot, _, vert = body.forward_kinematics(p, None if shape is None else shape.to(dev), None if tran is None else tran[s:s + chunk].to(dev), calc_mesh=True)
        rots.append(grot[:, JI.to(dev)].cpu()); verts.append(vert[:, VI.to(dev)].cpu())
    return torch.cat(rots), torch.cat(verts)


def to60(pose, tran, fr):
    """(N, J*3) axis-angle and (N, 3) translation at fr fps -> 60 fps."""
    if fr in (60, 59):
        return pose, tran
    if fr % 60 == 0:
        return pose[::fr // 60], tran[::fr // 60]
    from imuposer.datasets.synth_imu import interp_pose_aa
    n = pose.shape[0]; idx = np.arange(0, n, fr / 60.0); lo = np.floor(idx).astype(np.int64); hi = np.minimum(lo + 1, n - 1); w = (idx - lo).astype(np.float32)
    p = interp_pose_aa(pose.reshape(n, -1, 3), lo, hi, idx - lo).reshape(len(idx), -1)
    return p.astype(np.float32), (tran[lo] * (1 - w[:, None]) + tran[hi] * w[:, None]).astype(np.float32)


def do_amass(a):
    dev = torch.device(a.device); body = ParametricModel(str(SMPL), device=dev)
    out = Path(a.out) / "amass"; out.mkdir(parents=True, exist_ok=True)
    rot = torch.tensor([[[1, 0, 0], [0, 0, 1], [0, -1, 0.]]])                         # AMASS z-up -> DIP y-up
    for ds in (a.sets.split(",") if a.sets else TRANSPOSE_SETS):
        if (out / f"{ds}.pt").exists():
            print("skip", ds, flush=True); continue
        files = sorted(glob.glob(os.path.join(a.raw, ds, "**", "*_poses.npz"), recursive=True) + glob.glob(os.path.join(a.raw, ds, "**", "*_stageii.npz"), recursive=True))
        D = dict(acc=[], ori=[], pose=[], tran=[], shape=[], names=[], fps=60); frames = 0
        for f in files:
            try:
                c = np.load(f)
                fr = round(float(c["mocap_framerate" if "mocap_framerate" in c else "mocap_frame_rate"]))
                pose, tran = to60(c["poses"].astype(np.float32), c["trans"].astype(np.float32), fr); betas = c["betas"][:10].astype(np.float32)
            except Exception as e:
                print("  unreadable", f, e, flush=True); continue
            if len(pose) <= 12:
                continue
            nj = pose.shape[1] // 3; pose = torch.from_numpy(pose).view(-1, nj, 3)
            if nj == 52:
                pose[:, 23] = pose[:, 37]                                             # right hand of SMPL+H, as TransPose
            pose = pose[:, :24].clone()
            if nj != 52:
                pose[:, 22:24] = 0
            tran = rot.matmul(torch.from_numpy(tran).unsqueeze(-1)).view(-1, 3)
            pose[:, 0] = M.rotation_matrix_to_axis_angle(rot.matmul(M.axis_angle_to_rotation_matrix(pose[:, 0])))
            shape = torch.from_numpy(betas) if nj == 52 else torch.zeros(10)        # SMPL-X betas do not apply to the SMPL body: mean shape
            ori, vert = fk_sensors(body, pose, shape, tran, dev)
            D["acc"].append(syn_acc(vert)); D["ori"].append(ori); D["pose"].append(pose); D["tran"].append(tran); D["shape"].append(shape)
            D["names"].append(os.path.relpath(f, a.raw)); frames += len(pose)
        if not D["pose"]:
            print("no usable files for", ds, flush=True); continue
        torch.save(D, out / f"{ds}.pt"); print(f"{ds}: {len(D['pose'])} sequences, {frames / 216000:.2f} h -> {out / (ds + '.pt')}", flush=True)
    print("AMASS DONE", flush=True)


def do_dip(a):
    mask = [7, 8, 11, 12, 0, 2]                                                        # TransPose imu_mask
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for split, subs in (("train", [f"s_{i:02d}" for i in range(1, 9)]), ("test", ["s_09", "s_10"])):
        D = dict(acc=[], ori=[], pose=[], tran=[], shape=[], names=[], fps=60); frames = 0
        for s in subs:
            for mn in sorted(os.listdir(os.path.join(a.raw, s))):
                d = pickle.load(open(os.path.join(a.raw, s, mn), "rb"), encoding="latin1")
                acc = torch.from_numpy(d["imu_acc"][:, mask]).float(); ori = torch.from_numpy(d["imu_ori"][:, mask]).float(); pose = torch.from_numpy(d["gt"]).float()
                for _ in range(4):                                                     # fill NaN with nearest neighbours
                    acc[1:].masked_scatter_(torch.isnan(acc[1:]), acc[:-1][torch.isnan(acc[1:])]); ori[1:].masked_scatter_(torch.isnan(ori[1:]), ori[:-1][torch.isnan(ori[1:])])
                    acc[:-1].masked_scatter_(torch.isnan(acc[:-1]), acc[1:][torch.isnan(acc[:-1])]); ori[:-1].masked_scatter_(torch.isnan(ori[:-1]), ori[1:][torch.isnan(ori[:-1])])
                acc, ori, pose = acc[6:-6], ori[6:-6], pose[6:-6]
                if torch.isnan(acc).any() or torch.isnan(ori).any() or torch.isnan(pose).any():
                    print(f"  DIP-IMU {s}/{mn}: too many NaN, discarded", flush=True); continue
                D["acc"].append(acc.clone()); D["ori"].append(ori.clone()); D["pose"].append(pose.view(-1, 24, 3).clone()); D["tran"].append(torch.zeros(len(pose), 3))
                D["shape"].append(torch.zeros(10)); D["names"].append(f"{s}/{mn}"); frames += len(pose)
        torch.save(D, out / f"dip_{split}.pt"); print(f"dip_{split}: {len(D['pose'])} sequences, {frames / 216000:.2f} h", flush=True)
    print("DIP DONE", flush=True)


def do_tc(a):
    dev = torch.device(a.device); body = ParametricModel(str(SMPL), device=dev)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D = dict(acc=[], ori=[], pose=[], tran=[], shape=[], names=[], fps=60); frames = 0; order = torch.tensor([2, 3, 0, 1, 4, 5])
    for fn in sorted(os.listdir(a.raw)):
        if not fn.endswith(".pkl"):
            continue
        d = pickle.load(open(os.path.join(a.raw, fn), "rb"), encoding="latin1")
        ori = torch.from_numpy(d["ori"]).float()[:, order]; acc = torch.from_numpy(d["acc"]).float()[:, order]; pose = torch.from_numpy(d["gt"]).float().view(-1, 24, 3)
        n = min(len(acc), len(pose)); acc, ori, pose = acc[:n], ori[:n], pose[:n]       # acc / ori and the pose differ by a frame in the files
        _, vert = fk_sensors(body, pose, None, None, dev)                               # no translation in these files: bias from the root-fixed body
        acc = acc + (syn_acc(vert).mean(0, keepdim=True) - acc.mean(0, keepdim=True))  # remove the per-axis acceleration bias
        D["acc"].append(acc); D["ori"].append(ori); D["pose"].append(pose); D["tran"].append(torch.zeros(n, 3)); D["shape"].append(torch.zeros(10))
        D["names"].append(fn[:-4]); frames += n
    torch.save(D, out / "totalcapture.pt"); print(f"totalcapture: {len(D['pose'])} takes, {frames / 216000:.2f} h", flush=True)
    print("TC DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["amass", "dip", "tc"]); ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default=""); ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    {"amass": do_amass, "dip": do_dip, "tc": do_tc}[a.what](a)
