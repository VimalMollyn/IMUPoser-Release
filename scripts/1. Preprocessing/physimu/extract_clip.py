"""Extract one RoMo clip + our current (kinematic) virtual IMU for it. Output: clip.npz (30 fps source, 60 fps resample,
joints, 60 fps sensor rot/acc, 25 fps training-format acc/ori)."""
import sys
from pathlib import Path
import numpy as np, torch, pyarrow.parquet as pq
from imuposer.config import Config
from imuposer.smpl.parametricModel import ParametricModel
from imuposer.datasets.synth_imu import resample_linear, resample_pose_aa, synthesize_sequences, amass_dir_to_25fps

fp, root, sid, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
dev = torch.device("cpu"); torch.set_num_threads(4)
cfg = Config(project_root_dir=root, device="cpu", mkdir=False)
bm = ParametricModel(cfg.og_smpl_model_path, device=dev)
pf = pq.ParquetFile(fp); found = None
for g in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(g); ids = t.column("sample_id").to_pylist()
    if sid in ids:
        j = ids.index(sid)
        col = lambda n, w: t.column(n)[j].values.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, w)
        found = dict(go=col("smpl_global_orient", 3), bp=col("smpl_body_pose", 63), tr=col("smpl_transl", 3), betas=col("smpl_betas", 10),
                     caps=[t.column(f"caption_l{i}")[j].as_py() for i in range(5)], fps=float(t.column("fps")[j].as_py()),
                     tax=[t.column(c)[j].as_py() for c in ("taxonomy_category", "taxonomy_subcategory", "taxonomy_atomic_action")])
        break
assert found, "clip not found"
T = found["go"].shape[0]
aa30 = np.concatenate([found["go"][:, None], found["bp"].reshape(T, 21, 3), np.zeros((T, 2, 3), np.float32)], 1)
aa60 = resample_pose_aa(torch.from_numpy(aa30), 30.0, 60.0); tr60 = resample_linear(torch.from_numpy(found["tr"]), 30.0, 60.0)
o = synthesize_sequences([(aa60, tr60, torch.zeros(10))], bm, dev)
f25 = amass_dir_to_25fps(o, device=None)
np.savez(out, sid=sid, fps=found["fps"], aa30=aa30, tr30=found["tr"], betas=found["betas"][0], aa60=aa60.numpy(), tr60=tr60.numpy(),
         joint60=o["joint"][0].numpy(), vrot60=o["vrot"][0].numpy(), vacc60=o["vacc"][0].numpy(),
         acc25=f25["acc"][0].numpy(), ori25=f25["ori"][0].numpy(), caps=np.array(found["caps"], dtype=object), tax=np.array(found["tax"], dtype=object))
print("saved", out, "| T30", T, "fps", found["fps"], "| captions:", found["caps"], "| tax:", found["tax"])
print("betas:", np.round(found["betas"][0], 2))
j = o["joint"][0]; print("joint60", tuple(j.shape), "pelvis y range", float(j[:, 0, 1].min()), float(j[:, 0, 1].max()), "min foot y", float(j[:, [7, 8, 10, 11], 1].min()))
a = f25["acc"][0]; print("acc25", tuple(a.shape), "wrist |acc| median", float(a[:, :2].norm(dim=-1).median()), "p95", float(torch.quantile(a[:, :2].norm(dim=-1).flatten(), 0.95)))
