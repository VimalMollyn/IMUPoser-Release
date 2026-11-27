r"""
RoMo through a physics tracker -> ROMOPHYS_<split>_<nnnnn> training shards (same format as ROMO_*).

WHY. RoMo is video-estimated (GVHMR) motion: its synthetic IMU is too weak and lacks contact dynamics (NEWDATA_RESULTS
section 18/22). A pretrained physics tracker (PHC+, Isaac Gym) re-performs each clip with a simulated SMPL body that has to
balance and step with contact forces only; this script turns the recorded simulation back into SMPL pose + translation and
runs OUR unchanged virtual-IMU pipeline on it, so every (IMU, pose) pair is self-consistent and physically valid.

INPUT. The batch_*.npz files written by the PHC recorder (scripts/1. Preprocessing/physimu/patch_phc_v2.py):
  rb (S, N, 24, 7) body position + quaternion (xyzw) after every physics step (60 Hz, simulator body order, z-up),
  progress (S, N) control-step counter per env (drops to 0 when the env restarts its motion), terminated (N) = the tracker
  lost the reference (> 0.5 m), keys (N) RoMo sample ids, mpjpe (N).
Clips the tracker lost are dropped. The kept motion is low-passed (zero-phase Butterworth, --fc Hz, default 8) to remove
the PD controller's wobble (measured against real Xsens IMU on TotalCapture: unfiltered rollouts carry 9-14 % of their
25 fps acceleration power above 6 Hz, real sensors < 4 %; 8 Hz brings it to 2-5 % and keeps the restored signal strength).
The unfiltered 60 fps pose/translation is also saved (--raw_out) so another cutoff needs no new simulation.

  uv run python "scripts/1. Preprocessing/romophys_convert.py" --dump_dir <dir> --name ROMOPHYS_train_00007 \
      --index <shard root>/ROMO_train_00007/romo_index.json [--fc 8] [--raw_out <file.npz>] [--gpu 0]
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as sRot

from imuposer.config import Config
from imuposer.smpl.parametricModel import ParametricModel
from imuposer import math as M
from imuposer.datasets.synth_imu import synthesize_sequences, amass_dir_to_25fps, _skeleton, _project_so3
from imuposer.datasets.soma_retarget import imu_from_pose
from imuposer.datasets.shards import pack_pt

SHARD_ROOT = Path(os.environ.get("IMUPOSER_SHARD_DIR", "/home/vimal/imuposer_data/shards_processed_imuposer_25fps"))
MJ = ['Pelvis', 'L_Hip', 'L_Knee', 'L_Ankle', 'L_Toe', 'R_Hip', 'R_Knee', 'R_Ankle', 'R_Toe', 'Torso', 'Spine', 'Chest', 'Neck', 'Head',
      'L_Thorax', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand', 'R_Thorax', 'R_Shoulder', 'R_Elbow', 'R_Wrist', 'R_Hand']
SM = ["Pelvis", "L_Hip", "R_Hip", "Torso", "L_Knee", "R_Knee", "Spine", "L_Ankle", "R_Ankle", "Chest", "L_Toe", "R_Toe", "Neck", "L_Thorax",
      "R_Thorax", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist", "L_Hand", "R_Hand"]
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
AR = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.]])              # simulator z-up -> DIP y-up
IDX = [MJ.index(n) for n in SM]
Q0 = sRot.from_quat([0.5, 0.5, 0.5, 0.5])                        # simulator body frame -> SMPL joint frame (PHC "upright start")


def sim_to_rot(rb):
    """rb (T,24,7) [pos, quat xyzw], simulator body order, z-up -> local rotation matrices (T,24,3,3) in SMPL order and the
    pelvis position (T,3), both in the DIP y-up frame. (Verified: FK of our skeleton with these rotations reproduces the
    simulated body positions to 0.1 mm.)"""
    T = rb.shape[0]
    Rg = AR @ (sRot.from_quat(rb[:, IDX, 3:7].reshape(-1, 4)) * Q0).as_matrix().reshape(T, 24, 3, 3)
    Rl = Rg.copy()
    for j in range(1, 24):
        Rl[:, j] = np.swapaxes(Rg[:, PAR[j]], -1, -2) @ Rg[:, j]
    return Rl.astype(np.float32), (rb[:, 0, :3] @ AR.T).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump_dir", required=True)
    ap.add_argument("--name", required=True, help="output dataset name, e.g. ROMOPHYS_train_00007")
    ap.add_argument("--index", required=True, help="romo_index.json of the kinematic shard (sample id -> taxonomy)")
    ap.add_argument("--fc", type=float, default=8.0, help="low-pass cutoff in Hz for the simulated motion (0 = none)")
    ap.add_argument("--max_acc", type=float, default=120.0, help="same spike guard as romo_convert.py (0 = off)")
    ap.add_argument("--max_mpjpe", type=float, default=0.0, help="drop clips whose mean tracking error exceeds this (mm; 0 = keep all successes)")
    ap.add_argument("--raw_out", default="")
    ap.add_argument("--gpu", default="")
    a = ap.parse_args()
    torch.set_num_threads(4)
    dev = torch.device(f"cuda:{a.gpu}" if a.gpu != "" else "cpu")
    cfg = Config(project_root_dir=str(Path(__file__).resolve().parents[2]), device=(a.gpu or "cpu"), mkdir=False)
    bm = ParametricModel(cfg.og_smpl_model_path, device=dev); skel = _skeleton(bm, dev)
    p0 = imu_from_pose(skel, torch.zeros(16, 24, 3, device=dev), torch.zeros(16, 3, device=dev), 60.0)[0][0, 0].cpu().numpy()   # root joint rest position
    tax = {r[0]: r[1:] for r in json.load(open(a.index))["rows"]}
    if a.fc > 0:
        bb, ab = butter(2, a.fc / 30.0)

    t0 = time.time(); buf, info, raw, seen = [], [], [], set()
    n_fail = n_short = n_err = 0
    for f in sorted(Path(a.dump_dir).glob("batch_*.npz")):
        d = np.load(f, allow_pickle=True)
        rb, prog, term, keys, mp = d["rb"], d["progress"], d["terminated"], d["keys"], d["mpjpe"]
        for i, k in enumerate(keys):
            k = str(k)
            if k in seen:                                   # the last batch wraps around to earlier motions
                continue
            seen.add(k)
            if term[i]:
                n_fail += 1; continue
            if a.max_mpjpe > 0 and mp[i] * 1000 > a.max_mpjpe:
                n_err += 1; continue
            dp = np.nonzero(np.diff(prog[:, i]) < 0)[0]
            end = int(dp[0]) + 1 if len(dp) else prog.shape[0]
            if end < 40:                                    # < 0.67 s (the filter needs some support; romo_convert drops < 1 s anyway)
                n_short += 1; continue
            R, pel = sim_to_rot(rb[:end, i])
            aa_raw = M.rotation_matrix_to_axis_angle(torch.from_numpy(R).reshape(-1, 3, 3)).view(-1, 24, 3)
            tr_raw = torch.from_numpy(pel - p0)
            if a.raw_out:
                raw.append((k, aa_raw.numpy().astype(np.float16), tr_raw.numpy()))
            if a.fc > 0:
                R = _project_so3(torch.from_numpy(filtfilt(bb, ab, R, axis=0).copy()).float()).numpy()
                tr = torch.from_numpy(filtfilt(bb, ab, pel - p0, axis=0).copy()).float()
                aa = M.rotation_matrix_to_axis_angle(torch.from_numpy(R).reshape(-1, 3, 3)).view(-1, 24, 3)
            else:
                aa, tr = aa_raw, tr_raw
            aa = aa.clone(); aa[:, 22:] = 0                 # hands: identity, like every other dataset
            buf.append((aa.float(), tr.float(), torch.zeros(10)))
            info.append([k] + list(tax.get(k, ["", "", ""])) + [round(float(mp[i]) * 1000, 1)])
    n_in = len(seen)
    assert buf, "no clip survived"
    out = synthesize_sequences(buf, bm, dev)
    assert len(out["pose"]) == len(buf), "synthesis dropped sequences: index would misalign"
    del buf
    n_spike = 0
    if a.max_acc > 0:
        keep = [i for i, v in enumerate(out["vacc"]) if float(v[2:-2, :5].norm(dim=-1).max()) <= a.max_acc]
        n_spike = len(info) - len(keep)
        out = {k: [v[i] for i in keep] for k, v in out.items()}; info = [info[i] for i in keep]
    fdata = amass_dir_to_25fps(out, device=(dev if dev.type == "cuda" else None))
    out_dir = SHARD_ROOT / a.name
    tmp = SHARD_ROOT / f"_tmp_{a.name}.pt"
    torch.save(fdata, tmp); pack_pt(tmp, out_dir, verbose=False); tmp.unlink()
    (out_dir / "romo_index.json").write_text(json.dumps({"columns": ["sample_id", "category", "subcategory", "atomic_action", "track_mpjpe_mm"], "rows": info}))
    if a.raw_out:
        kept = {r[0] for r in info}; raw = [r for r in raw if r[0] in kept]
        Path(a.raw_out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.raw_out, keys=np.array([r[0] for r in raw]), lens=np.array([r[1].shape[0] for r in raw]),
                            aa60=np.concatenate([r[1] for r in raw]), tr60=np.concatenate([r[2] for r in raw]), fps=60.0)
    h = sum(x.shape[0] for x in fdata["pose"]) / 25 / 3600
    wr = torch.cat([x[2:-2, :2].norm(dim=-1).flatten() for x in fdata["acc"]])
    print(f"{a.name}: {len(info)}/{n_in} clips kept ({n_fail} lost by the tracker, {n_err} over the error limit, {n_short} too short, {n_spike} spike-dropped), "
          f"{h:.2f} h, wrist |acc| median {float(wr.median()):.2f} m/s^2, mean tracking error {np.mean([r[-1] for r in info]):.0f} mm, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
