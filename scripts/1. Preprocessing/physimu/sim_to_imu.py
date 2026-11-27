"""Physics rollout (PHC / Isaac Gym rigid-body states at 60 Hz) -> SMPL pose + translation in our DIP y-up convention ->
OUR virtual-IMU pipeline (synthesize_sequences + amass_dir_to_25fps), then compare with the kinematic virtual IMU of the
same clip.   python sim_to_imu.py <repo root> <clip.npz> <label=dump.npz> [<label=dump.npz> ...]"""
import sys, json
import numpy as np, torch
from scipy.spatial.transform import Rotation as sRot
from imuposer.config import Config
from imuposer.smpl.parametricModel import ParametricModel
from imuposer.datasets.synth_imu import synthesize_sequences, amass_dir_to_25fps, _skeleton
from imuposer.datasets.soma_retarget import imu_from_pose

MJ = ['Pelvis', 'L_Hip', 'L_Knee', 'L_Ankle', 'L_Toe', 'R_Hip', 'R_Knee', 'R_Ankle', 'R_Toe', 'Torso', 'Spine', 'Chest', 'Neck', 'Head',
      'L_Thorax', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand', 'R_Thorax', 'R_Shoulder', 'R_Elbow', 'R_Wrist', 'R_Hand']
SM = ["Pelvis", "L_Hip", "R_Hip", "Torso", "L_Knee", "R_Knee", "Spine", "L_Ankle", "R_Ankle", "Chest", "L_Toe", "R_Toe", "Neck", "L_Thorax",
      "R_Thorax", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist", "L_Hand", "R_Hand"]
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
AR = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.]])              # simulator z-up -> DIP y-up
IDX = [MJ.index(n) for n in SM]
SENS = ["l wrist", "r wrist", "l thigh", "r thigh", "head", "pelvis"]
FPS = 25


def sim_to_smpl(rb):
    """rb (T,24,13) [pos, quat xyzw, vel, angvel], simulator body order, z-up -> axis-angle (T,24,3) SMPL order + joint pos (T,24,3), y-up."""
    T = rb.shape[0]
    pos = rb[:, IDX, :3] @ AR.T
    Rg = (sRot.from_quat(rb[:, IDX, 3:7].reshape(-1, 4)) * sRot.from_quat([0.5, 0.5, 0.5, 0.5])).as_matrix().reshape(T, 24, 3, 3)
    Rg = AR @ Rg
    Rl = Rg.copy()
    for j in range(1, 24):
        Rl[:, j] = np.swapaxes(Rg[:, PAR[j]], -1, -2) @ Rg[:, j]
    return sRot.from_matrix(Rl.reshape(-1, 3, 3)).as_rotvec().reshape(T, 24, 3).astype(np.float32), pos.astype(np.float32)


def ang_deg(Ra, Rb):
    tr = np.einsum("...ij,...ij->...", Ra, Rb)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def stats(acc, ori, ids):
    """acc (T,6,3), ori (T,6,3,3) at 25 fps -> signal measures over the sensors `ids` (same definitions as romo_probe.seq_row)."""
    a = acc[2:-2, ids]; n = np.linalg.norm(a, axis=-1)
    X = np.abs(np.fft.rfft(a - a.mean(0, keepdims=True), axis=0)) ** 2; f = np.fft.rfftfreq(a.shape[0], 1.0 / FPS)
    o = ori[2:-2, ids]; d = np.swapaxes(o[:-1], -1, -2) @ o[1:]; dd = np.swapaxes(d[:-1], -1, -2) @ d[1:]
    eye = np.eye(3)
    return dict(acc_med=float(np.median(n)), acc_p95=float(np.quantile(n, 0.95)), acc_max=float(n.max()),
                jerk=float(np.linalg.norm(a[1:] - a[:-1], axis=-1).mean() * FPS), hf6=float(X[f > 6].sum() / max(X[f > 0].sum(), 1e-12)),
                angvel=float(ang_deg(d, eye).mean() * FPS), angacc=float(ang_deg(dd, eye).mean() * FPS * FPS))


def main():
    root, clip_p = sys.argv[1], sys.argv[2]
    dev = torch.device("cpu"); torch.set_num_threads(4)
    cfg = Config(project_root_dir=root, device="cpu", mkdir=False)
    bm = ParametricModel(cfg.og_smpl_model_path, device=dev); skel = _skeleton(bm, dev)
    c = np.load(clip_p, allow_pickle=True)
    kin = dict(acc25=c["acc25"], ori25=c["ori25"], vacc60=c["vacc60"], joint60=c["joint60"])
    res = {"kinematic": {g: stats(kin["acc25"], kin["ori25"], ids) for g, ids in (("wrists", [0, 1]), ("thighs", [2, 3]), ("pelvis", [5]))}}
    out_npz = {}
    for spec in sys.argv[3:]:
        lab, p = spec.split("=", 1)
        d = np.load(p, allow_pickle=True)
        prog = d["progress"]; end = int(np.nonzero(np.diff(prog) < 0)[0][0]) + 1 if (np.diff(prog) < 0).any() else len(prog)
        rb = d["rb"][:end]
        aa, pos = sim_to_smpl(rb)
        # root translation: our FK puts the root joint at a pose-independent rest position p0; tran = simulated pelvis - p0
        P0, _, _ = imu_from_pose(skel, torch.from_numpy(aa), torch.zeros(aa.shape[0], 3), 60.0)
        tran = torch.from_numpy(pos[:, 0]) - P0[:, 0]
        P, _, _ = imu_from_pose(skel, torch.from_numpy(aa), tran, 60.0)
        fk_err = float((P - torch.from_numpy(pos)).norm(dim=-1).mean() * 1000)       # our skeleton + converted rotations vs simulated body positions
        # reference check: PHC's reference body positions (30 Hz) vs our kinematic joints, root-relative
        gt = d["gt_pos"][:, IDX] @ AR.T; kj = kin["joint60"][::2][:gt.shape[0]]
        n = min(len(gt), len(kj)); ref_err = float(np.linalg.norm((gt[:n] - gt[:n, :1]) - (kj[:n] - kj[:n, :1]), axis=-1).mean() * 1000)
        pr = d["pred_pos"][:, IDX] @ AR.T
        mpjpe_g = float(np.linalg.norm(pr[:n] - gt[:n], axis=-1).mean() * 1000)
        # the first recorded state is one physics step after the reference start: prepend it once so index k ~ kinematic frame k
        aa1 = np.concatenate([aa[:1], aa]); tr1 = torch.cat([tran[:1], tran])
        o = synthesize_sequences([(torch.from_numpy(aa1), tr1, torch.zeros(10))], bm, dev)
        f25 = amass_dir_to_25fps(o, device=None)
        acc25, ori25, vacc60 = f25["acc"][0].numpy(), f25["ori"][0].numpy(), o["vacc"][0].numpy()
        m = min(len(acc25), len(kin["acc25"]))
        sim = {g: stats(acc25, ori25, ids) for g, ids in (("wrists", [0, 1]), ("thighs", [2, 3]), ("pelvis", [5]))}
        cmp_ = {}
        for si, sn in enumerate(SENS):
            a, b = kin["acc25"][2:m - 2, si], acc25[2:m - 2, si]
            best = max(((float(np.corrcoef(a[max(0, -l):len(a) - max(0, l)].ravel(), b[max(0, l):len(b) - max(0, -l)].ravel())[0, 1]), l) for l in range(-3, 4)))
            cmp_[sn] = dict(acc_corr=round(best[0], 3), lag25=best[1], acc_rms_diff=round(float(np.sqrt(((a - b) ** 2).sum(-1).mean())), 2),
                            ori_diff_deg=round(float(ang_deg(kin["ori25"][2:m - 2, si], ori25[2:m - 2, si]).mean()), 2))
        res[lab] = dict(frames60=int(end), fk_consistency_mm=round(fk_err, 2), ref_vs_ours_mm=round(ref_err, 2), tracking_mpjpe_mm=round(mpjpe_g, 1), **sim, vs_kinematic=cmp_,
                        vacc60_wrist_p95=float(np.quantile(np.linalg.norm(vacc60[2:-2, :2], axis=-1), 0.95)), vacc60_max=float(np.linalg.norm(vacc60[2:-2, :5], axis=-1).max()))
        out_npz.update({f"{lab}_aa60": aa1, f"{lab}_tr60": tr1.numpy(), f"{lab}_acc25": acc25, f"{lab}_ori25": ori25, f"{lab}_vacc60": vacc60, f"{lab}_rb": rb})
    res["kinematic"]["vacc60_wrist_p95"] = float(np.quantile(np.linalg.norm(kin["vacc60"][2:-2, :2], axis=-1), 0.95))
    res["kinematic"]["vacc60_max"] = float(np.linalg.norm(kin["vacc60"][2:-2, :5], axis=-1).max())
    np.savez_compressed(clip_p.replace(".npz", "_physics_imu.npz"), kin_acc25=kin["acc25"], kin_ori25=kin["ori25"], kin_vacc60=kin["vacc60"], **out_npz)
    def r(x):
        return {k: r(v) for k, v in x.items()} if isinstance(x, dict) else (round(x, 3) if isinstance(x, float) else x)
    print(json.dumps(r(res), indent=1))


if __name__ == "__main__":
    main()
