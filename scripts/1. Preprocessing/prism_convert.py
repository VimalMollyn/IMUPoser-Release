r"""
PRISM (GRIP, CVPR 2026; https://github.com/RyosukeHori/PRISM) -> our 25 fps format, twice:
  PRISM_00000   wrists = the REAL Apple Watch signals (where the take has them), pockets + head virtual
  PRISMV_00000  the same takes with every sensor virtual (our usual synthesis from the mocap fit)
so "control + PRISM_" against "control + PRISMV_" isolates what the real watch signal adds over 3.7 h more mocap, and the
two .pt files (prism_real.pt / prism_virtual.pt, same layout as imuposer_test8.pt) measure the real-vs-virtual watch gap
of a trained model directly.

PRISM: 150 takes, 6 subjects, 100 fps, z-up; smpl_params (poses 72, trans), imu[site] (real sensor: acc_world_filt =
gravity-free world-frame acceleration, ori_world), imu_gt[site] (mocap-derived), info.data_info.synth_imu_frames =
frames whose watch signal the authors synthesized (sensor dropouts). No thigh / pocket sensor.

Per take:
  pose / translation 100 -> 60 fps (matrix-space interpolation), z-up -> DIP y-up, betas = 0, hands identity,
  synthesize_sequences (unchanged virtual-IMU step) -> every sensor virtual.
  A wrist is taken from the real watch when <= --max_synth of its frames are author-synthesized and the signal is finite:
    acceleration: acc_world_filt rotated into the DIP frame, 100 -> 60 fps on the same index grid;
    orientation:  ori_world rotated into the DIP frame, then TWO constant rotations per take and wrist, fitted by
                  alternating least squares:  R_forearm(t) ~ R_w  R_real(t)  R_m
                  R_m = sensor-to-bone mounting offset; R_w = the tilt of the watch's world frame against the mocap
                  world (about 11 deg on average, mostly not heading). Measured on 23 take-wrists: sensor-side constant
                  only leaves 12.1 deg, both leave 5.4 deg (fit started in closed form, see fit_lr); fitted on the first half of a take it gives 5.9 deg on the
                  second half, so it really is constant; and R_w, fitted on orientation alone, halves the acceleration
                  error when applied to the acceleration (RMSE 1.46 -> 0.74 m/s^2, corr 0.97 -> 0.99). A live system
                  gets the same two rotations from its calibration pose.
    acceleration: R_w applied as well (same world frame).
    A wrist whose residual stays above --max_resid degrees (watch slipped / bad take) falls back to the virtual signal.
  Then the standard 60 -> 25 fps conversion (amass_dir_to_25fps) for both variants.

  uv run python "scripts/1. Preprocessing/prism_convert.py" --root <.../PRISM/data/PRISM> [--gpu 0] [--limit 5]
"""
import argparse, glob, json, os, pickle, time
from pathlib import Path
import numpy as np
import torch

from imuposer.config import Config
from imuposer.smpl.parametricModel import ParametricModel
from imuposer import math as M
from imuposer.datasets.synth_imu import (synthesize_sequences, amass_dir_to_25fps, resample_linear, resample_pose_aa,
                                         zup_to_dip, AMASS_ROT)
from imuposer.datasets.shards import pack_pt

SHARD_ROOT = Path(os.environ.get("IMUPOSER_SHARD_DIR", "/home/vimal/imuposer_data/shards_processed_imuposer_25fps"))
PT_DIR = Path(os.environ.get("IMUPOSER_DATA_DIR", "/home/vimal/imuposer_data")) / "processed_imuposer_25fps"
WRIST = {"L_Wrist": 0, "R_Wrist": 1}          # PRISM site -> our sensor column (lw, rw, lp, rp, head)
SRC_FPS = 100.0


def proj_so3(Mx):
    U, _, Vt = np.linalg.svd(Mx)
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt


def _relvec(Rs, deltas=(10, 22, 40, 80)):
    from scipy.spatial.transform import Rotation as sRot
    return np.concatenate([sRot.from_matrix(Rs[dl:] @ np.swapaxes(Rs[:-dl], -1, -2)).as_rotvec() for dl in deltas if len(Rs) > dl + 2])


def fit_lr(raw, bone, it=40):
    """bone(t) ~ Rw raw(t) Rm on (T,3,3) stacks. Alternating least squares gets stuck in local minima on rich motion when
    started from the identity, so it is started from several candidates and the best fit is kept: the closed-form world
    rotation from RELATIVE rotations (bone_t bone_s^T = Rw raw_t raw_s^T Rw^T, so their rotation vectors are related by
    Rw alone), the identity, and the three 180-degree flips."""
    from scipy.spatial.transform import Rotation as sRot
    vr, vb = _relvec(raw), _relvec(bone); a = np.linalg.norm(vb, axis=1)
    ok = (a > np.radians(8)) & (a < np.radians(150)) & (np.linalg.norm(vr, axis=1) > np.radians(8))
    cands = ([proj_so3(vb[ok].T @ vr[ok])] if ok.sum() >= 20 else []) + [np.eye(3)] + [sRot.from_euler(ax, 180, degrees=True).as_matrix() for ax in "xyz"]
    best = None
    for Rw in cands:
        for _ in range(it):
            Rm = proj_so3(np.einsum("tji,tjk->ik", Rw @ raw, bone))
            Rw = proj_so3(np.einsum("tij,tkj->ik", bone, raw @ Rm))
        Rm = proj_so3(np.einsum("tji,tjk->ik", Rw @ raw, bone))
        e = float(ang(Rw @ raw @ Rm, bone).mean())
        if best is None or e < best[0]:
            best = (e, Rw, Rm)
    return best[1], best[2]


def ang(A, B):
    return np.degrees(np.arccos(np.clip((np.einsum("...ij,...ij->...", A, B) - 1) / 2, -1, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help=".../PRISM/data/PRISM (subj*/<take>.pkl)")
    ap.add_argument("--max_synth", type=float, default=0.02, help="largest share of author-synthesized frames for a wrist to count as real")
    ap.add_argument("--max_resid", type=float, default=15.0, help="largest mean orientation residual (deg) after calibration for a wrist to count as real")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu", default="")
    a = ap.parse_args()
    torch.set_num_threads(8)
    dev = torch.device(f"cuda:{a.gpu}" if a.gpu != "" else "cpu")
    cfg = Config(project_root_dir=str(Path(__file__).resolve().parents[2]), device=(a.gpu or "cpu"), mkdir=False)
    bm = ParametricModel(cfg.og_smpl_model_path, device=dev)
    AR = AMASS_ROT.numpy().astype(np.float64)

    files = sorted(glob.glob(f"{a.root}/subj*/*.pkl"))
    if a.limit:
        files = files[:a.limit]
    t0 = time.time(); seqs, real, rows = [], [], []
    for f in files:
        d = pickle.load(open(f, "rb"))
        aa = torch.from_numpy(np.asarray(d["smpl_params"]["poses"], np.float32)).view(-1, 24, 3)
        tr = torch.from_numpy(np.asarray(d["smpl_params"]["trans"], np.float32))
        F = aa.shape[0]
        if F < 200 or not (torch.isfinite(aa).all() and torch.isfinite(tr).all()):
            continue
        aa60 = resample_pose_aa(aa, SRC_FPS, 60.0); tr60 = resample_linear(tr, SRC_FPS, 60.0)
        aa60, tr60 = zup_to_dip(aa60, tr60)
        aa60[:, 22:] = 0                                       # hands: identity, like every other dataset
        seqs.append((aa60.float(), tr60.float(), torch.zeros(10)))
        syn = d["info"]["data_info"].get("synth_imu_frames") or {}
        r = {}
        for site, col in WRIST.items():
            bad = np.zeros(F, bool)
            for k, v in syn.items():
                if str(k) in site or site in str(k):
                    v = np.asarray(v).astype(int).ravel(); bad[v[v < F]] = True
            acc, ori = np.asarray(d["imu"][site]["acc_world_filt"], np.float64), np.asarray(d["imu"][site]["ori_world"], np.float64)
            if bad.mean() > a.max_synth or not (np.isfinite(acc).all() and np.isfinite(ori).all()):
                continue
            r[col] = (resample_linear((acc @ AR.T).astype(np.float32), SRC_FPS, 60.0),
                      resample_linear((AR @ ori).astype(np.float32), SRC_FPS, 60.0))
        real.append(r)
        rows.append([Path(f).parent.name, Path(f).stem, str(d["info"]["data_info"].get("trial_name", "")), F])
    out = synthesize_sequences(seqs, bm, dev)
    assert len(out["pose"]) == len(seqs), "synthesis dropped a take: the index would misalign"
    del seqs
    virt = amass_dir_to_25fps(out, device=(dev if dev.type == "cuda" else None))

    stats = {0: [], 1: []}; n_resid = 0
    used = []
    for i, r in enumerate(real):
        vacc, vrot = out["vacc"][i].clone(), out["vrot"][i].clone()
        flags = [0, 0]; info = []
        for col, (acc60, ori60) in r.items():
            T = min(vacc.shape[0], acc60.shape[0])
            assert abs(vacc.shape[0] - acc60.shape[0]) <= 1, (vacc.shape, acc60.shape)
            bone = vrot[:T, col].numpy().astype(np.float64); raw = ori60[:T].astype(np.float64)
            Rw, Rm = fit_lr(raw, bone)
            cal = Rw @ raw @ Rm
            e_raw, e_cal = float(ang(raw, bone).mean()), float(ang(cal, bone).mean())
            if e_cal > a.max_resid:
                n_resid += 1; info += [round(e_raw, 1), round(e_cal, 1), -1]; continue
            va, ra = vacc[:T, col].numpy(), (acc60[:T].astype(np.float64) @ Rw.T).astype(np.float32)
            sm = lambda x: np.stack([np.convolve(x[:, k], np.ones(12) / 12, mode="same") for k in range(3)], 1)[30:-30]   # 0.2 s box, as the 25 fps format
            c = float(np.corrcoef(sm(va).ravel(), sm(ra).ravel())[0, 1])
            rm = float(np.sqrt(((sm(va) - sm(ra)) ** 2).sum(-1).mean()))
            vrot[:T, col] = torch.from_numpy(cal).float(); vacc[:T, col] = torch.from_numpy(ra).float()
            flags[col] = 1; stats[col].append((e_raw, e_cal, c, rm)); info += [round(e_raw, 1), round(e_cal, 1), round(c, 3)]
        out["vacc"][i], out["vrot"][i] = vacc, vrot
        rows[i] += flags + info; used.append(flags)
    realf = amass_dir_to_25fps(out, device=(dev if dev.type == "cuda" else None))

    cols = ["subject", "take", "trial_name", "frames_100fps", "lw_real", "rw_real", "per candidate wrist: ori offset raw deg, after calibration deg, acc corr (-1 = over the residual limit, virtual used)"]
    PT_DIR.mkdir(parents=True, exist_ok=True)
    sfx = f"_limit{a.limit}" if a.limit else ""
    for name, pt, fd in (("PRISM_00000", "prism_real", realf), ("PRISMV_00000", "prism_virtual", virt)):
        torch.save(fd, PT_DIR / f"{pt}{sfx}.pt")
        if not a.limit:
            pack_pt(PT_DIR / f"{pt}.pt", SHARD_ROOT / name, verbose=False)
            (SHARD_ROOT / name / "prism_index.json").write_text(json.dumps({"columns": cols, "rows": rows}))
    h = sum(x.shape[0] for x in virt["pose"]) / 25 / 3600
    hr = [sum(virt["pose"][i].shape[0] for i, u in enumerate(used) if u[c]) / 25 / 3600 for c in (0, 1)]
    both = sum(virt["pose"][i].shape[0] for i, u in enumerate(used) if u[0] and u[1]) / 25 / 3600
    print(f"{len(rows)} takes, {h:.2f} h; real left watch {len(stats[0])} takes / {hr[0]:.2f} h, real right watch {len(stats[1])} takes / {hr[1]:.2f} h, both {both:.2f} h; "
          f"{n_resid} take-wrists over the residual limit; {time.time() - t0:.0f}s")
    for col, nm in ((0, "left"), (1, "right")):
        s = np.array(stats[col])
        if len(s):
            print(f"  {nm} watch: orientation offset to the forearm bone {s[:, 0].mean():.1f} deg raw -> {s[:, 1].mean():.1f} deg after the two per-take constants "
                  f"(median {np.median(s[:, 1]):.1f}, worst kept take {s[:, 1].max():.1f}); acceleration vs virtual (0.2 s box) corr {s[:, 2].mean():.3f}, RMSE {s[:, 3].mean():.2f} m/s^2")
    for nm, fd in (("real", realf), ("virtual", virt)):
        wr = torch.cat([x[2:-2, :2].norm(dim=-1).flatten() for x in fd["acc"]])
        print(f"  {nm}: wrist |acc| median {float(wr.median()):.2f} m/s^2, max {float(wr.max()):.0f}")


if __name__ == "__main__":
    main()
