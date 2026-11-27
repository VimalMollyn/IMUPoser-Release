"""One RoMo parquet shard -> PHC motion pickle (neutral body, upright start), for exactly the clips our kinematic converter
kept (the shard's romo_index.json), so the physics arm and the kinematic arm hold the same clips. Run from the PHC repo root.
  python romo_to_phc.py <parquet> <romo_index.json> <out.pkl> [max_clips]"""
import sys, os, json, time
import numpy as np, torch, joblib, pyarrow.parquet as pq
from scipy.spatial.transform import Rotation as sRot
sys.path.append(os.getcwd())
from smpl_sim.smpllib.smpl_joint_names import SMPL_MUJOCO_NAMES, SMPL_BONE_ORDER_NAMES as joint_names
from smpl_sim.smpllib.smpl_local_robot import SMPL_Robot as LocalRobot
from poselib.poselib.skeleton.skeleton3d import SkeletonTree, SkeletonState

fp, idx_p, out = sys.argv[1:4]; max_clips = int(sys.argv[4]) if len(sys.argv) > 4 else 0
keep = [r[0] for r in json.load(open(idx_p))["rows"]]
if max_clips: keep = keep[:max_clips]
keepset = set(keep)
smpl_2_mujoco = [joint_names.index(q) for q in SMPL_MUJOCO_NAMES if q in joint_names]
robot_cfg = {"mesh": False, "rel_joint_lm": True, "upright_start": True, "remove_toe": False, "real_weight": True,
             "real_weight_porpotion_capsules": True, "real_weight_porpotion_boxes": True, "replace_feet": True, "masterfoot": False,
             "big_ankle": True, "freeze_hand": False, "box_body": False, "master_range": 50, "body_params": {}, "joint_params": {},
             "geom_params": {}, "actuator_params": {}, "model": "smpl"}
robot = LocalRobot(robot_cfg); beta = np.zeros(16)
robot.load_from_skeleton(betas=torch.from_numpy(beta[None,]), gender=[0], objs_info=None)
xml = os.path.join(os.environ["P"], "work", f"smpl_humanoid_conv_{os.getpid()}.xml"); robot.write_xml(xml)
tree = SkeletonTree.from_mjcf(xml); os.remove(xml)
RZ = sRot.from_matrix(np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])); RZm = RZ.as_matrix()
Q0inv = sRot.from_quat([0.5, 0.5, 0.5, 0.5]).inv()
t0 = time.time(); res = {}
pf = pq.ParquetFile(fp)
for g in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(g, columns=["sample_id", "smpl_global_orient", "smpl_body_pose", "smpl_transl"])
    ids = t.column("sample_id").to_pylist()
    for j, sid in enumerate(ids):
        if sid not in keepset: continue
        col = lambda n, w: t.column(n)[j].values.flatten().to_numpy(zero_copy_only=False).astype(np.float64).reshape(-1, w)
        go, bp, tr = col("smpl_global_orient", 3), col("smpl_body_pose", 63), col("smpl_transl", 3)
        B = go.shape[0]
        aa = np.concatenate([go[:, None], bp.reshape(B, 21, 3), np.zeros((B, 2, 3))], 1)
        aa[:, 0] = (RZ * sRot.from_rotvec(aa[:, 0])).as_rotvec(); tr = tr @ RZm.T          # y-up -> z-up
        pose_quat = sRot.from_rotvec(aa[:, smpl_2_mujoco].reshape(-1, 3)).as_quat().reshape(B, 24, 4)
        rto = torch.from_numpy(tr) + tree.local_translation[0]
        st = SkeletonState.from_rotation_and_root_translation(tree, torch.from_numpy(pose_quat), rto, is_local=True)
        pqg = (sRot.from_quat(st.global_rotation.reshape(-1, 4).numpy()) * Q0inv).as_quat().reshape(B, -1, 4)
        st2 = SkeletonState.from_rotation_and_root_translation(tree, torch.from_numpy(pqg), rto, is_local=False)
        res[sid] = dict(pose_quat_global=pqg, pose_quat=st2.local_rotation.numpy(), trans_orig=tr, root_trans_offset=rto, beta=beta, gender="neutral",
                        pose_aa=aa.reshape(B, 72), fps=30.0)
res = {k: res[k] for k in keep if k in res}                    # index order
joblib.dump(res, out)
print(f"wrote {out}: {len(res)}/{len(keep)} clips, {sum(v['pose_aa'].shape[0] for v in res.values()) / 30 / 3600:.2f} h, {time.time() - t0:.0f}s", flush=True)
