"""Team DATA: write a set's label-convention constants (target_fix.json of six_probe.py: one rotation B_j per predicted joint, label
G_j -> G_j B_j relative to the root) INTO the pose labels of its files, so that training targets and evaluation labels are the same
(six_eval_files.py scores against the poses in the files and does not read target_fix.json).  Sensors are not touched.

  python bake_fix.py <target_fix.json> <folder> [<folder> ...]      (rewrites every *.pt of the folders; removes target_fix.json there)
"""
import glob, json, os, sys
import torch
from common import *                                             # noqa: F401,F403
from imuposer import math as M

Bf = torch.tensor(json.load(open(sys.argv[1]))["B"], dtype=torch.float32)            # (15,3,3) in the order of REDUCED
print("constants (deg) per predicted joint:", [round(float(a), 1) for a in ang(Bf)])
for folder in sys.argv[2:]:
    for f in sorted(glob.glob(folder + "/*.pt")):
        d = torch.load(f)
        for i in range(len(d["pose"])):
            Rl = M.axis_angle_to_rotation_matrix(d["pose"][i].float().reshape(-1, 3)).view(-1, 24, 3, 3); G = S.global_rot(Rl); G2 = G.clone()
            G2[:, RED] = G[:, :1] @ ((G[:, :1].transpose(-1, -2) @ G[:, RED]) @ Bf)   # root-relative rotation times the constant
            L = Rl.clone()
            for j in range(1, 24):
                L[:, j] = G2[:, S.PAR[j]].transpose(-1, -2) @ G2[:, j]
            chk = S.target_of(M.rotation_matrix_to_axis_angle(L.reshape(-1, 3, 3)).view(-1, 24, 3)); ref = S.mat_to_r6d(S.r6d_to_mat(S.target_of(d["pose"][i].float()).view(-1, 15, 6)) @ Bf).flatten(1)
            assert float((chk - ref).abs().max()) < 2e-3, float((chk - ref).abs().max())
            d["pose"][i] = M.rotation_matrix_to_axis_angle(L.reshape(-1, 3, 3)).view(-1, 24, 3)
        tmp = f + ".tmp"; torch.save(d, tmp); os.replace(tmp, f); print("baked", f)
    for e in ("target_fix.json",):
        if os.path.exists(folder + "/" + e):
            os.remove(folder + "/" + e)
print("BAKE DONE")
