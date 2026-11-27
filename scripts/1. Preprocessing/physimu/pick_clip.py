"""Pick ONE RoMo clip for the physics-tracking test: upright, feet on the floor, energetic arms, 6-10 s, no glitches."""
import sys, json
from pathlib import Path
import numpy as np, torch, pyarrow.parquet as pq
from imuposer.config import Config
from imuposer.smpl.parametricModel import ParametricModel
from imuposer import math as M
from imuposer.datasets.synth_imu import resample_linear, resample_pose_aa, _skeleton
from imuposer.datasets.soma_retarget import imu_from_pose

fp = Path(sys.argv[1]); root = sys.argv[2]
dev = torch.device("cpu"); torch.set_num_threads(4)
cfg = Config(project_root_dir=root, device="cpu", mkdir=False)
bm = ParametricModel(cfg.og_smpl_model_path, device=dev); skel = _skeleton(bm, dev)
pf = pq.ParquetFile(fp)
print("schema:", [f.name for f in pf.schema_arrow], flush=True)
def col(t, name, j, w):
    return t.column(name)[j].values.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, w)
rows = []
for g in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(g)
    names = t.column_names
    capcol = [c for c in names if "caption" in c.lower()]
    for j in range(t.num_rows):
        go, bp, tr = col(t, "smpl_global_orient", j, 3), col(t, "smpl_body_pose", j, 63), col(t, "smpl_transl", j, 3)
        T = go.shape[0]
        if not (180 <= T <= 300): continue                      # 6-10 s at 30 fps
        aa = torch.from_numpy(np.concatenate([go[:, None], bp.reshape(T, 21, 3), np.zeros((T, 2, 3), np.float32)], 1))
        aa60 = resample_pose_aa(aa, 30.0, 60.0); tr60 = resample_linear(torch.from_numpy(tr), 30.0, 60.0)
        P, vrot, vacc = imu_from_pose(skel, aa60, tr60, 60.0)     # joints (T,24,3), sensor rot, sensor acc (60 fps)
        up = M.axis_angle_to_rotation_matrix(aa60[:, 0])[:, 1, 1]
        feet = P[:, [7, 8, 10, 11], 1]                           # ankles + feet heights (y-up)
        floor = float(torch.quantile(feet.min(1).values, 0.05))
        pel = P[:, 0, 1] - floor
        an = vacc[:, :2].norm(dim=-1)                            # wrists
        amax = float(vacc[:, :5].norm(dim=-1).max())
        low_foot = feet.min(1).values - floor                    # lowest foot point per frame
        # foot sliding: horizontal speed of the lower ankle
        ank = P[:, [7, 8]]; lowi = ank[:, :, 1].argmin(1)
        lowpos = ank[torch.arange(ank.shape[0]), lowi][:, [0, 2]]
        same = lowi[1:] == lowi[:-1]
        slide = float(((lowpos[1:] - lowpos[:-1]).norm(dim=-1) * 60)[same].median()) if same.any() else 9.
        rows.append(dict(g=g, j=j, sid=t.column("sample_id")[j].as_py(), T=T, cat=t.column("taxonomy_category")[j].as_py(),
                         sub=t.column("taxonomy_subcategory")[j].as_py(), act=t.column("taxonomy_atomic_action")[j].as_py(),
                         up_min=float(up.min()), pel_min=float(pel.min()), pel_max=float(pel.max()),
                         air=float((low_foot > 0.12).float().mean()), w_acc_med=float(an.median()), w_acc95=float(torch.quantile(an.flatten(), 0.95)),
                         amax=amax, slide=slide, travel=float((tr60[-1] - tr60[0])[[0, 2]].norm()),
                         cap=(str(t.column(capcol[0])[j].as_py())[:150] if capcol else "")))
print(len(rows), "clips of 6-10 s", flush=True)
ok = [r for r in rows if r["up_min"] > 0.85 and r["pel_min"] > 0.70 and r["pel_max"] < 1.15 and r["air"] < 0.03 and r["amax"] < 60 and r["slide"] < 0.25]
ok.sort(key=lambda r: -r["w_acc95"])
print(len(ok), "upright / grounded / glitch-free", flush=True)
for r in ok[:25]:
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}))
