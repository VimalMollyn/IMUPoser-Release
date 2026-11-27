"""Our clip npz files (y-up DIP frame) -> AMASS-style .npz (z-up, poses (T,156), trans, mocap_framerate) + a ProtoMotions
motion-config YAML, for data/scripts/convert_amass_to_motionlib.py.
  python pm_prepare.py <amass_root out dir> <yaml out> <name=clip.npz> [...]"""
import sys, os
import numpy as np, yaml
from scipy.spatial.transform import Rotation as sRot
root, yml = sys.argv[1], sys.argv[2]
RZ = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])            # y-up (DIP) -> z-up (AMASS / simulator)
motions = []
for i, spec in enumerate(sys.argv[3:]):
    name, p = spec.split("=", 1)
    d = np.load(p, allow_pickle=True)
    aa = d["aa30"].astype(np.float64).copy(); tr = d["tr30"].astype(np.float64).copy(); fps = float(d["fps"])
    aa[:, 0] = (sRot.from_matrix(RZ) * sRot.from_rotvec(aa[:, 0])).as_rotvec(); tr = tr @ RZ.T
    T = aa.shape[0]; poses = np.zeros((T, 156)); poses[:, :66] = aa[:, :22].reshape(T, 66)
    os.makedirs(f"{root}/Clips/c", exist_ok=True)
    np.savez(f"{root}/Clips/c/{name}_poses.npz", poses=poses, trans=tr, mocap_framerate=fps, betas=np.zeros(16), gender="neutral")
    motions.append(dict(file=f"Clips/c/{name}_poses.motion", fps=fps, idx=i, weight=1.0, sub_motions=[dict(timings=dict(start=0.0, end=float(T / fps)))]))
    print(name, "frames", T, "fps", fps, "dur", round(T / fps, 2))
yaml.safe_dump(dict(motions=motions), open(yml, "w"), default_flow_style=False)
print("wrote", yml)
