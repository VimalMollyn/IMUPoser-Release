"""6-IMU data in the TransPose / PIP / DIP layout at 60 fps: left forearm, right forearm, left lower leg, right lower leg,
head, pelvis.  Follows TransPose's preprocess.py (vertex / joint masks, AMASS frame alignment, NaN filling for DIP-IMU,
sensor order and acceleration-bias removal for TotalCapture).

  amass   raw AMASS folders             -> <out>/amass/<set>.pt   synthetic IMUs from SMPL vertices
  dip     raw DIP_IMU (s_01 ... s_10)   -> <out>/dip_train.pt (s_01-s_08), <out>/dip_test.pt (s_09, s_10)   real Xsens
  tc      TotalCapture_60FPS_Original   -> <out>/totalcapture.pt   (the DIP authors' real-IMU version, 45 takes)
  nymeria50  50 fps Nymeria copies      -> <out>/nymeria/Nymeria_*.pt   (spikes repaired, optional label-convention fix, 50 -> 60 fps)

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


def fk_sensors(body, pose_aa, shape, tran, dev, chunk=20000):
    """Global orientation of the six sensor bones and positions of the six sensor vertices for one sequence.  Linear-blend
    skinning of only those six vertices (the same numbers as the full mesh of ParametricModel.forward_kinematics, which
    uses no pose blend shapes)."""
    rots, verts = [], []; ji, vi = JI.to(dev), VI.to(dev)
    j, v = body.get_zero_pose_joint_and_vertex(None if shape is None else shape.to(dev)); j, v = j.view(-1, 24, 3)[:1], v.view(-1, v.shape[-2], 3)[:1]
    bone = body.joint_position_to_bone_vector(j); Wv = body._skinning_weights[vi]; v6 = M.append_one(v[:, vi], dim=-1).unsqueeze(-1)
    for s in range(0, len(pose_aa), chunk):
        p = M.axis_angle_to_rotation_matrix(pose_aa[s:s + chunk].reshape(-1, 3).to(dev)).view(-1, 24, 3, 3); n = p.shape[0]
        Tg = body.forward_kinematics_T(M.transformation_matrix(p, bone.expand(n, -1, -1))); grot, _ = M.decode_transformation_matrix(Tg)
        Tg[..., -1:] -= torch.matmul(Tg, M.append_zero(j.expand(n, -1, -1), dim=-1).unsqueeze(-1))
        Tv = torch.tensordot(Tg, Wv, dims=([1], [1])).permute(0, 3, 1, 2); x = torch.matmul(Tv, v6.expand(n, -1, -1, -1)).squeeze(-1)[..., :3]
        if tran is not None:
            x = x + tran[s:s + chunk].to(dev).view(-1, 1, 3)
        rots.append(grot[:, ji].cpu()); verts.append(x.cpu())
    return torch.cat(rots), torch.cat(verts)


def fk_sensors_mesh(body, pose_aa, shape, tran, dev, chunk=3000):
    """Reference: the same through the full 6890-vertex mesh (used once to check fk_sensors)."""
    rots, verts = [], []
    for s in range(0, len(pose_aa), chunk):
        p = M.axis_angle_to_rotation_matrix(pose_aa[s:s + chunk].reshape(-1, 3).to(dev)).view(-1, 24, 3, 3)
        grot, _, vert = body.forward_kinematics(p, None if shape is None else shape.to(dev), None if tran is None else tran[s:s + chunk].to(dev), calc_mesh=True)
        rots.append(grot[:, JI.to(dev)].cpu()); verts.append(vert[:, VI.to(dev)].cpu())
    return torch.cat(rots), torch.cat(verts)


_HOOK = {}


def six60_hook(name, group, out, names):
    """Called from the other datasets' converters (embody_convert.py, romo_convert.py, bones_seed_convert.py) when the
    environment has SIX60_OUT=<six60 dir>: `out` is the 60 fps dict of synth_imu.synthesize_sequences (pose (T,24,3) axis-angle
    and tran (T,3) in the y-up DIP frame, after the converter's own filters).  The six sensors of the TransPose layout are
    synthesised from those poses and written to <SIX60_OUT>/<group>/<name>.pt.  SIX60_FIX=<LABEL_FIX json>:<key> first brings
    the labels to the AMASS convention (per-joint constants, wrist-twist share)."""
    dst = Path(os.environ["SIX60_OUT"]) / group; dst.mkdir(parents=True, exist_ok=True)
    if "body" not in _HOOK:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"); _HOOK["dev"] = dev; _HOOK["body"] = ParametricModel(str(SMPL), device=dev)
        fx = os.environ.get("SIX60_FIX", ""); _HOOK["fix"] = label_fix_of(*fx.rsplit(":", 1)) if fx else None
    dev, body, fix = _HOOK["dev"], _HOOK["body"], _HOOK["fix"]
    D = dict(acc=[], ori=[], pose=[], tran=[], shape=[], names=[], fps=60); frames = 0
    for i, pose in enumerate(out["pose"]):
        pose = pose.float().view(-1, 24, 3); tran = out["tran"][i].float()
        if fix is not None:
            P = M.axis_angle_to_rotation_matrix(pose.reshape(-1, 3)).view(-1, 24, 3, 3)
            if fix[2] is not None:
                from imuposer.datasets.globalModelDataset import move_wrist_twist
                P, _ = move_wrist_twist(P, torch.eye(3).repeat(len(P), 5, 1, 1), fix[2][1], fix[2][0])
            pose = M.rotation_matrix_to_axis_angle((fix[1] @ P @ fix[0]).reshape(-1, 3, 3)).view(-1, 24, 3)
        ori, vert = fk_sensors(body, pose, None, tran, dev)
        D["acc"].append(syn_acc(vert)); D["ori"].append(ori); D["pose"].append(pose); D["tran"].append(tran); D["shape"].append(torch.zeros(10))
        D["names"].append(str(names[i])); frames += len(pose)
    tmp = dst / f"{name}.pt.tmp{os.getpid()}"; torch.save(D, tmp); os.replace(tmp, dst / f"{name}.pt")
    return frames / 216000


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


def label_fix_of(path, key):
    """Constants that bring a dataset's SMPL labels to the AMASS convention (LABEL_FIX json of convention_probe.py):
    (C (24,3,3), C_parent^T (24,3,3), wrist-twist spec or None)."""
    import json
    v = json.load(open(path))[key]; C = torch.tensor(v["C"], dtype=torch.float32); par = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
    CpT = torch.stack([torch.eye(3) if q < 0 else C[q].T for q in par]); wt = v.get("wrist_twist")
    return C, CpT, ((float(wt["f"]), torch.tensor(wt["axis"], dtype=torch.float32)) if wt else None)


def resample_rot(P, tran, src, dev, dst=60):
    """(T,24,3,3) local rotations and (T,3) translation at src fps -> dst fps: neighbouring rotation matrices are blended
    and projected back onto SO(3) (never the axis-angle vectors), translation is interpolated linearly."""
    T = P.shape[0]; t = torch.arange(0, T - 1, src / dst, dtype=torch.float64); lo = t.floor().long().clamp(max=T - 2); w = (t - lo).float()
    out = []
    for s in range(0, len(lo), 20000):
        l, ww = lo[s:s + 20000].to(dev), w[s:s + 20000].to(dev).view(-1, 1, 1, 1); Pd = P.to(dev) if s == 0 else Pd
        U, _, Vh = torch.linalg.svd((Pd[l] * (1 - ww) + Pd[l + 1] * ww).double()); U = U.clone(); U[..., 2] = U[..., 2] * torch.det(U @ Vh).unsqueeze(-1)
        out.append((U @ Vh).float().cpu())
    wv = w.view(-1, 1)
    return torch.cat(out), tran[lo] * (1 - wv) + tran[lo + 1] * wv


def do_nymeria50(a):
    """Nymeria from the 50 fps copies of the earlier pipeline (pose as rotation matrices, translation, betas; the 240 fps
    originals are not on disk and their download links have expired).  One-frame spikes of those copies are repaired
    (despike_pose), labels are brought to the AMASS convention when --label_fix is given, then everything is resampled to
    60 fps and the six sensors are synthesised from the SMPL surface like AMASS."""
    from imuposer.datasets.globalModelDataset import despike_pose
    dev = torch.device(a.device); body = ParametricModel(str(SMPL), device=dev)
    out = Path(a.out) / a.name; out.mkdir(parents=True, exist_ok=True); fix = label_fix_of(a.label_fix, a.fix_key) if a.label_fix else None; tot = 0.0
    for f in sorted(glob.glob(os.path.join(a.raw, "Nymeria_*.pt"))):
        o = out / Path(f).name
        if o.exists():
            continue
        d = torch.load(f); D = dict(acc=[], ori=[], pose=[], tran=[], shape=[], names=[], fps=60); frames = 0; fixed = 0
        for i in range(len(d["pose"])):
            P = d["pose"][i].float().view(-1, 24, 3, 3); tran = d["tran"][i].float(); shape = d["shape"][i].float()
            if len(P) < 30 or not torch.isfinite(P).all() or not torch.isfinite(tran).all():
                continue
            Q = despike_pose(P); fixed += int((Q != P).any(-1).any(-1).sum()); P = Q
            if fix is not None:
                P = fix[1] @ P @ fix[0]
            P, tran = resample_rot(P, tran, 50, dev)
            pose = M.rotation_matrix_to_axis_angle(P.reshape(-1, 3, 3)).view(-1, 24, 3)
            ori, vert = fk_sensors(body, pose, shape, tran, dev)
            D["acc"].append(syn_acc(vert)); D["ori"].append(ori); D["pose"].append(pose); D["tran"].append(tran); D["shape"].append(shape)
            D["names"].append(f"{Path(f).stem}/{i}"); frames += len(pose)
        torch.save(D, o); tot += frames / 216000
        print(f"{Path(f).name}: {len(D['pose'])} sequences, {frames / 216000:.2f} h, {fixed} joint-frames repaired (total {tot:.1f} h)", flush=True)
    print("NYMERIA DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["amass", "dip", "tc", "nymeria50"]); ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="nymeria", help="sub-folder of --out for the converted set"); ap.add_argument("--label_fix", default="", help="LABEL_FIX json (AMASS-convention constants)")
    ap.add_argument("--fix_key", default="nymeria")
    ap.add_argument("--sets", default=""); ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    {"amass": do_amass, "dip": do_dip, "tc": do_tc, "nymeria50": do_nymeria50}[a.what](a)
