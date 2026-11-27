"""TotalCapture ground-truth clip: mocap (AMASS, SMPL pose + translation, 60 fps) + REAL Xsens IMU (DIP authors' release,
60 fps, calibrated to the bone frames, gravity removed) for the same take. Output clip npz in the same format as the RoMo
clip (y-up DIP frame) + the kinematic virtual IMU from OUR pipeline + the real IMU.
  python tc_prepare.py <repo root> <subject, e.g. s1> <take, e.g. walking1> <out.npz> [start_s] [dur_s]"""
import sys, pickle
import numpy as np, torch
from imuposer.config import Config
from imuposer.smpl.parametricModel import ParametricModel
from imuposer import math as M
from imuposer.datasets.synth_imu import synthesize_sequences, amass_dir_to_25fps, zup_to_dip, _resample60, _smooth_avg

root, subj, take, out = sys.argv[1:5]
t0 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
dur = float(sys.argv[6]) if len(sys.argv) > 6 else 1e9
dev = torch.device("cpu"); torch.set_num_threads(4)
cfg = Config(project_root_dir=root, device="cpu", mkdir=False)
bm = ParametricModel(cfg.og_smpl_model_path, device=dev)
real = pickle.load(open(f"/media/vimal/T7_2TB/CHI23/IMUPoser/data/raw/TotalCapture_60FPS_Original/{subj}_{take}.pkl", "rb"), encoding="latin1")
order = [2, 3, 0, 1, 4, 5]                                   # -> l forearm, r forearm, l shank, r shank, head, pelvis (TransPose order)
racc = torch.from_numpy(real["acc"]).float()[:, order]; rori = torch.from_numpy(real["ori"]).float()[:, order]
rgt = torch.from_numpy(real["gt"]).float().view(-1, 24, 3)
am = np.load(f"/media/vimal/T7_2TB/CHI23/data/TotalCapture/{subj}/{take}_poses.npz")
assert float(am["mocap_framerate"]) == 60.0
T = min(am["poses"].shape[0], racc.shape[0])
aa = torch.from_numpy(np.concatenate([am["poses"][:T, :66], np.zeros((T, 6))], 1)).float().view(T, 24, 3)
tr = torch.from_numpy(am["trans"][:T]).float()
aa, tr = zup_to_dip(aa, tr)                                  # AMASS z-up -> DIP y-up (our pipeline's frame)
racc, rori, rgt = racc[:T], rori[:T], rgt[:T]
# sanity: the DIP release's gt pose vs the AMASS pose for the same frames (body joints, degrees) and the best lag
Ra = M.axis_angle_to_rotation_matrix(aa[:, 1:22].reshape(-1, 3)).view(T, 21, 3, 3)
Rg = M.axis_angle_to_rotation_matrix(rgt[:, 1:22].reshape(-1, 3)).view(T, 21, 3, 3)
def angd(A, B):
    return torch.rad2deg(torch.acos((((A.transpose(-1, -2) @ B).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))
lags = {l: float(angd(Ra[max(0, l):T - max(0, -l)][::5], Rg[max(0, -l):T - max(0, l)][::5]).mean()) for l in range(-6, 7)}
best = min(lags, key=lags.get)
Rroot = float(angd(M.axis_angle_to_rotation_matrix(aa[:, 0]), M.axis_angle_to_rotation_matrix(rgt[:, 0])).mean())
print(f"frames {T} | body-pose diff AMASS vs DIP-gt at lag 0: {lags[0]:.2f} deg, best lag {best}: {lags[best]:.2f} deg | root orientation diff {Rroot:.2f} deg", flush=True)
s, e = int(t0 * 60), min(T, int((t0 + dur) * 60))
aa, tr, racc, rori, rgt = aa[s:e], tr[s:e], racc[s:e], rori[s:e], rgt[s:e]
o = synthesize_sequences([(aa, tr, torch.zeros(10))], bm, dev)
f25 = amass_dir_to_25fps(o, device=None)
np.savez(out, sid=f"totalcapture_{subj}_{take}", fps=60.0, aa30=aa.numpy(), tr30=tr.numpy(), aa60=aa.numpy(), tr60=tr.numpy(),
         joint60=o["joint"][0].numpy(), vrot60=o["vrot"][0].numpy(), vacc60=o["vacc"][0].numpy(), acc25=f25["acc"][0].numpy(), ori25=f25["ori"][0].numpy(),
         real_acc60=racc.numpy(), real_ori60=rori.numpy(), real_acc25=_smooth_avg(_resample60(racc, 25), s=5).numpy(), real_ori25=_resample60(rori, 25).numpy(),
         real_gt60=rgt.numpy())
print("saved", out, "frames", e - s, "| real acc |a| median wrists", float(racc[:, :2].norm(dim=-1).median()), "| kinematic", float(o["vacc"][0][:, :2].norm(dim=-1).median()))
