"""One SMPL clip (y-up DIP frame, 30 fps, SMPL joint order) -> PHC motion pickle. Adapted from PHC's
scripts/data_process/convert_data_smpl.py (neutral body, betas = 0, upright start). Run from the PHC repo root.
  python convert_clip.py <clip.npz with aa30 (T,24,3), tr30 (T,3)> <out.pkl> <key>"""
import sys, os
import numpy as np, torch, joblib
from scipy.spatial.transform import Rotation as sRot
sys.path.append(os.getcwd())
from smpl_sim.smpllib.smpl_joint_names import SMPL_MUJOCO_NAMES, SMPL_BONE_ORDER_NAMES as joint_names
from smpl_sim.smpllib.smpl_local_robot import SMPL_Robot as LocalRobot
from poselib.poselib.skeleton.skeleton3d import SkeletonTree, SkeletonState

clip, out, key = sys.argv[1:4]
d = np.load(clip, allow_pickle=True)
aa = d["aa30"].astype(np.float64).copy(); tr = d["tr30"].astype(np.float64).copy(); fps = float(d["fps"])
B = aa.shape[0]
RZ = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])            # y-up (DIP) -> z-up (simulator)
aa[:, 0] = (sRot.from_matrix(RZ) * sRot.from_rotvec(aa[:, 0])).as_rotvec()
tr = tr @ RZ.T
aa[:, 22:] = 0                                                  # hands: identity (as in our IMU pipeline)
pose_aa = aa.reshape(B, 72)

smpl_2_mujoco = [joint_names.index(q) for q in SMPL_MUJOCO_NAMES if q in joint_names]
# same robot config as PHC's current scripts/data_process/convert_amass_data.py, with upright start (what the released models use)
robot_cfg = {"mesh": False, "rel_joint_lm": True, "upright_start": True, "remove_toe": False, "real_weight": True,
             "real_weight_porpotion_capsules": True, "real_weight_porpotion_boxes": True, "replace_feet": True, "masterfoot": False,
             "big_ankle": True, "freeze_hand": False, "box_body": False, "master_range": 50, "body_params": {}, "joint_params": {},
             "geom_params": {}, "actuator_params": {}, "model": "smpl"}
robot = LocalRobot(robot_cfg)
beta = np.zeros(16)
robot.load_from_skeleton(betas=torch.from_numpy(beta[None,]), gender=[0], objs_info=None)
xml = f"/tmp/smpl_humanoid_{os.getpid()}.xml" if not os.environ.get("P") else os.path.join(os.environ["P"], "work", "smpl_humanoid_conv.xml")
robot.write_xml(xml)
tree = SkeletonTree.from_mjcf(xml)

pose_aa_mj = pose_aa.reshape(B, 24, 3)[:, smpl_2_mujoco]
pose_quat = sRot.from_rotvec(pose_aa_mj.reshape(-1, 3)).as_quat().reshape(B, 24, 4)
root_trans_offset = torch.from_numpy(tr) + tree.local_translation[0]
st = SkeletonState.from_rotation_and_root_translation(tree, torch.from_numpy(pose_quat), root_trans_offset, is_local=True)
pose_quat_global = (sRot.from_quat(st.global_rotation.reshape(-1, 4).numpy()) * sRot.from_quat([0.5, 0.5, 0.5, 0.5]).inv()).as_quat().reshape(B, -1, 4)
st2 = SkeletonState.from_rotation_and_root_translation(tree, torch.from_numpy(pose_quat_global), root_trans_offset, is_local=False)
motion = dict(pose_quat_global=pose_quat_global, pose_quat=st2.local_rotation.numpy(), trans_orig=tr, root_trans_offset=root_trans_offset,
              beta=beta, gender="neutral", pose_aa=pose_aa, fps=fps)
joblib.dump({key: motion}, out)
print("wrote", out, "| frames", B, "fps", fps, "| root z range", float(root_trans_offset[:, 2].min()), float(root_trans_offset[:, 2].max()),
      "| tree nodes", tree.node_names[:6], "...")
