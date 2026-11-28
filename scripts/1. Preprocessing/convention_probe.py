r"""Do two training sets label the same body pose with the same SMPL rotations -- and if not, by which constant?
(Training data only; no test labels are needed for the fit.)

WHY.  A body segment (upper arm, thigh, pelvis ...) is rigid, so two correct labellings of it can differ only by a
constant rotation in the segment's own frame: G' = G C.  SMPL parameters that come from another body model or pipeline
(SMPL-X tracking, an Xsens retarget, a video estimator) carry such constants, because the skeletons' rest poses and
joint placements differ.  Mixed into training they teach the model a blend of conventions: on the report split a model
trained on control + Embody 3D (SMPL-X used as SMPL) predicts the shoulders with a 12-15 deg constant offset from the
labels (controls 7-10) and loses 0.9 deg SIP, all of it in that constant.

HOW.  People stand upright with their arms hanging for a large share of any everyday recording, so the MOST COMMON
orientation of each segment, relative to gravity and to the pelvis's heading, is the same physical orientation in every
dataset.  For every joint j:  A_j = F^T G_j  (G_j global rotation, F = yaw-only heading of the pelvis), the main mode of
the bone's direction (searched from the reference set's mode, shrinking cap), the mean rotation M_j of the frames near
it, and  C_j = M_j(source)^T M_j(reference)  so that  G_j C_j  follows the reference convention.

  probe   table per source: angle between its mode and the reference's (direction; rotation = with the twist), support
  fit     write the constants:  {"<name>": {"match": "<regex on shard names>", "C": 24 x 3 x 3, "deg": [...]}} into a
          json that the loader applies when LABEL_FIX=<json> (globalModelDataset.py): pose  R'_j = C_parent^T R_j C_j,
          R'_0 = R_0 C_0, sensor orientation  ori' = ori C_bone.  Joints whose constant is below the per-joint floor
          (THR: what content alone does between AMASS subsets) are left alone; left / right pairs are decided together.
  rootrel real recordings with labels (their world frame is not gravity-aligned): the same modes relative to the
          pelvis, to see which training convention a label set follows.  Use the selection split only.

  hinge   an independent check that does not rely on a common pose: knees and elbows flex about an axis that is fixed in
          the thigh / upper arm (parent side) and in the shin / forearm (child side).  A label constant C rotates that
          axis as seen in the segment's frame (parent side: C_parent a, child side: C_joint a), so the axis found in a
          source should sit on the reference's axis only after the fitted constant is applied (--fix <json>).

          The same axes are printed for real labels (--real) to see which convention they follow.
  fit --twist hinge   (version 2 of the constants) the common pose fixes a limb's twist badly, because how people
          hold a relaxed arm differs between datasets: on Embody the version-1 constant moved the elbow axis AWAY from
          AMASS's (12-14 -> 18 deg).  So for thighs, shins, upper arms and forearms the constant is built from the
          flexion axis (C a_ref = a_src: twist and carrying angle) and only the remaining rotation about that axis
          comes from the common pose; collars keep the direction part only (their twist cannot be observed).

  python convention_probe.py probe [--n 300]
  python convention_probe.py fit --src "embody=EMBODY_" "nymeria=Nymeria_" --out autoresearch/label_fix.json
  python convention_probe.py rootrel --real <evaluator .pt>"""
import argparse, os, re, json
from pathlib import Path
import numpy as np, torch
from scipy.spatial.transform import Rotation as R
from imuposer.datasets.shards import ShardStore

SH = Path(os.environ.get("IMUPOSER_SHARD_DIR", "/home/vimal/imuposer_data/shards_processed_imuposer_25fps"))
W = 250
CURATED = "CMU,BioMotionLab_NTroje,BMLmovi,KIT,EKUT,Transitions_mocap,HumanEva,SFU,HUMAN4D,SSM_synced,MPI_mosh,MPI_Limits".split(",")
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
CHILD = {0: 3, 1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 10, 8: 11, 9: 12, 12: 15, 13: 16, 14: 17, 16: 18, 17: 19, 18: 20, 19: 21}   # joint -> child that gives its bone direction
NAMES = "pelvis lhip rhip spine1 lknee rknee spine2 lankle rankle spine3 lfoot rfoot neck lcollar rcollar head lshoulder rshoulder lelbow relbow lwrist rwrist".split()
JOINTS = [0, 1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 16, 17, 18, 19]          # segments with a usable bone direction (feet, head, hands left alone)
# A constant is applied when the mode's DIRECTION differs by at least dir deg or its ROTATION (direction + twist) by at
# least rot deg.  The floors are what content alone does between AMASS subsets (BioMotionLab walking, CMU vs the
# curated twelve): pelvis / spine <= 1.4 deg; legs 3-5; collars up to 5.5; upper arms 5 (rotation 10); forearms 6 (14).
THR = {0: (4, 4), 3: (4, 4), 6: (4, 4), 9: (4, 4), 12: (6, 8), 1: (7, 9), 2: (7, 9), 4: (7, 12), 5: (7, 12), 13: (8, 9), 14: (8, 9), 16: (8, 14), 17: (8, 14), 18: (8, 18), 19: (8, 18)}
MIRROR = {1: 2, 2: 1, 4: 5, 5: 4, 13: 14, 14: 13, 16: 17, 17: 16, 18: 19, 19: 18}      # left / right pairs are decided together


def ls(pat): return sorted(p.name for p in SH.iterdir() if re.match(pat, p.name) and (p / "meta.json").exists())


def shard_poses(names, n, rng):
    stores = [ShardStore(SH / x) for x in names]; cand = []
    for si, st in enumerate(stores):
        off = 0
        for L in st.seq_lens:
            if L >= W: cand.append((si, off, L))
            off += L
    if not cand: return None
    wts = np.array([c[2] for c in cand], float); wts /= wts.sum(); out = []
    for i in rng.choice(len(cand), size=n, p=wts):
        si, off, L = cand[i]; s = off + int(rng.integers(0, L - W + 1)); out.append(stores[si].read("pose_aa", s, W).numpy().reshape(W, -1, 3)[::5, :24])
    return np.concatenate(out).astype(np.float64)


def real_poses(path):
    d = torch.load(path, weights_only=False)
    return np.concatenate([R.from_matrix(p.view(-1, 3, 3)[: (len(p.view(-1, 24, 3, 3)) // 5) * 5 * 24].numpy().astype(np.float64)).as_rotvec().reshape(-1, 24, 3)[::5] for p in d["pose"]])


def proj(M):
    U, _, Vt = np.linalg.svd(M); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); return U @ D @ Vt


def ang(Ra, Rb): return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def frames(aa, rootrel=False):
    """-> A (N,24,3,3): every joint's rotation relative to gravity and the pelvis heading (or to the pelvis), upright frames only"""
    Rl = R.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(len(aa), 24, 3, 3); G = Rl.copy()
    for j in range(1, 24): G[:, j] = G[:, PAR[j]] @ Rl[:, j]
    if rootrel: return np.swapaxes(G[:, :1], -1, -2) @ G, 1.0
    up = (G[:, 9, 1, 1] > np.cos(np.radians(30))) & (G[:, 0, 1, 1] > np.cos(np.radians(30))); G = G[up]
    f = G[:, 0, :, 2].copy(); f[:, 1] = 0; f /= np.linalg.norm(f, axis=1, keepdims=True); th = np.arctan2(f[:, 0], f[:, 2])       # pelvis forward (z) on the ground
    F = np.zeros((len(G), 3, 3)); F[:, 1, 1] = 1; F[:, 0, 0] = np.cos(th); F[:, 0, 2] = np.sin(th); F[:, 2, 0] = -np.sin(th); F[:, 2, 2] = np.cos(th)
    return np.swapaxes(F, -1, -2)[:, None] @ G, float(up.mean())


def modes(A, skel, start=None):
    """per joint: main mode of the bone direction (from `start` if given, else from the mean) and the mean rotation near it"""
    out = {}
    for j in JOINTS:
        d0 = skel[CHILD[j]] / np.linalg.norm(skel[CHILD[j]]) if j else np.array([0.0, 1.0, 0.0]); d = A[:, j] @ d0
        if start is None:
            m = d.mean(0); m /= np.linalg.norm(m)
            for frac in (0.6, 0.4, 0.3, 0.3, 0.3, 0.3):
                cs = d @ m; m = d[cs >= np.quantile(cs, 1 - frac)].mean(0); m /= np.linalg.norm(m)
        else:
            m = np.array(start[j]["mode"])
        for cap in (40, 30, 25, 20, 15, 15, 15):                       # local density peak near the starting direction
            k = d @ m > np.cos(np.radians(cap))
            if k.sum() < 20: break
            m = d[k].mean(0); m /= np.linalg.norm(m)
        k = d @ m > np.cos(np.radians(15))
        out[j] = dict(mode=m.tolist(), support=float(k.mean()), rot=proj(A[k, j].mean(0)).tolist() if k.sum() >= 20 else np.eye(3).tolist())
    return out


HINGE = [4, 5, 18, 19]
HSEG = {1: (4, "parent"), 2: (5, "parent"), 4: (4, "child"), 5: (5, "child"), 16: (18, "parent"), 17: (19, "parent"), 18: (18, "child"), 19: (19, "child")}   # segment -> (hinge joint, side)


def rot_between(u, v):
    ax = np.cross(u, v); sn = np.linalg.norm(ax)
    return np.eye(3) if sn < 1e-9 else R.from_rotvec(ax / sn * np.arctan2(sn, float(u @ v))).as_matrix()


def hinge_constant(C0, b, a_ref, a_src):
    """C with C a_ref = a_src exactly; the rotation about a_src that is left free is set so that C b is as close as
    possible to C0 b (the bone direction the common pose asks for).  -> C, angle between C b and C0 b"""
    if (C0 @ a_ref) @ a_src < 0: a_src = -a_src
    Q = rot_between(a_ref, a_src); v, t = Q @ b, C0 @ b
    psi = np.arctan2(a_src @ np.cross(v, t), (v - (a_src @ v) * a_src) @ (t - (a_src @ t) * a_src))
    C = R.from_rotvec(a_src * psi).as_matrix() @ Q
    return C, float(np.degrees(np.arccos(np.clip((C @ b) @ t, -1, 1))))


def hinge_axes(aa, rng, npairs=200000):
    """flexion axis of knees and elbows in the parent's and in the joint's own frame (principal axis of the relative
    rotation between random pairs of frames that differ by 20-150 deg), and how hinge-like the joint is (share, 1 = pure)"""
    out = {}; i1 = rng.integers(0, len(aa), npairs); i2 = rng.integers(0, len(aa), npairs)
    for j in HINGE:
        Rj = R.from_rotvec(aa[:, j]).as_matrix(); A, B = Rj[i1], Rj[i2]; out[j] = {}
        for side, D in (("parent", A @ np.swapaxes(B, -1, -2)), ("child", np.swapaxes(B, -1, -2) @ A)):
            w = R.from_matrix(D).as_rotvec(); n = np.linalg.norm(w, axis=1); k = (n > np.radians(20)) & (n < np.radians(150)); u = w[k] / n[k, None]
            ev, V = np.linalg.eigh(u.T @ u / max(len(u), 1)); out[j][side] = dict(axis=V[:, -1], share=float(ev[-1]), pairs=int(k.sum()))
    return out


def wrist_twist(aa, f, skel):
    """move the fraction f of the wrist joints' twist about the forearm into the elbows (see move_wrist_twist in the loader)"""
    from imuposer.datasets.globalModelDataset import move_wrist_twist
    P = torch.from_numpy(R.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(len(aa), 24, 3, 3)).float()
    P, _ = move_wrist_twist(P, None, torch.tensor(np.stack([skel[20] / np.linalg.norm(skel[20]), skel[21] / np.linalg.norm(skel[21])]), dtype=torch.float32), f)
    return R.from_matrix(P.numpy().astype(np.float64).reshape(-1, 3, 3)).as_rotvec().reshape(len(aa), 24, 3)


def skeleton():
    from imuposer.config import Config
    from imuposer.smpl.parametricModel import ParametricModel
    cfg = Config(project_root_dir=str(Path(__file__).resolve().parents[2]), device="cpu", mkdir=False); bm = ParametricModel(cfg.og_smpl_model_path, device=torch.device("cpu"))
    j0 = bm.forward_kinematics(torch.eye(3).expand(1, 24, 3, 3))[1][0].numpy(); skel = np.zeros((24, 3))
    for j in range(1, 24): skel[j] = j0[j] - j0[PAR[j]]
    return skel


def table(name, r, ref, extra=""):
    print(f"\n== {name}{extra}\n   {'joint':10s}  mode direction               support | vs reference: direction  rotation")
    for j in JOINTS:
        m, m0 = np.array(r[j]["mode"]), np.array(ref[j]["mode"])
        print(f"   {NAMES[j]:10s}  [{m[0]:+.3f} {m[1]:+.3f} {m[2]:+.3f}]   {100 * r[j]['support']:5.1f}%  |          {np.degrees(np.arccos(np.clip(m @ m0, -1, 1))):6.2f}    {ang(np.array(ref[j]['rot']), np.array(r[j]['rot'])):6.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["probe", "fit", "rootrel", "hinge"]); ap.add_argument("--fix", default="", help="hinge: label-fix json whose constants are checked")
    ap.add_argument("--wrist_twist", type=float, default=0.0, help="fit: first move this fraction of the wrist joints' forearm twist into the elbows (BONES-SEED: 0.5); stored in the json and applied by the loader")
    ap.add_argument("--twist", default="pose", choices=["pose", "hinge"], help="fit: where a limb's twist comes from (hinge = version 2)")
    ap.add_argument("--n", type=int, default=300); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="")
    ap.add_argument("--src", nargs="*", default=["embody=EMBODY_", "embody_loco=EMBODY_LOCOMOTION_", "nymeria=Nymeria_", "romo=ROMO_train_", "amass_walk=BioMotionLab_NTroje$", "amass_cmu=CMU$"])
    ap.add_argument("--only", default="", help="comma-separated joint names: apply constants to these only"); ap.add_argument("--real", default=""); ap.add_argument("--max_shards", type=int, default=40)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed); skel = skeleton(); rr = a.mode == "rootrel"
    if a.mode == "hinge":
        fix = json.load(open(a.fix)) if a.fix else {}; dg = lambda u, v: float(np.degrees(np.arccos(np.clip(abs(u @ v), 0, 1))))
        ref = hinge_axes(shard_poses([x for x in CURATED if (SH / x / "meta.json").exists()], a.n, rng), rng)
        print("flexion axis of knees / elbows, angle (deg) to the AMASS curated-12 axis: as labelled -> after the fitted constant   [hinge share]")
        if a.real:
            h = hinge_axes(real_poses(a.real), rng); print(f"== REAL labels {Path(a.real).stem}\n   " + "\n   ".join(f"{NAMES[j]} in {NAMES[cj]:9s} {dg(h[j][sd]['axis'], ref[j][sd]['axis']):5.1f}  [{h[j][sd]['share']:.2f}, ref {ref[j][sd]['share']:.2f}; {h[j][sd]['pairs']} pairs]" for j in HINGE for sd, cj in (("parent", PAR[j]), ("child", j))), flush=True)
        for kv in a.src:
            name, pat = kv.split("=", 1); names = ls(pat)
            if not names: print(f"== {name}: no shards match {pat}"); continue
            aa = shard_poses(names[:: max(1, len(names) // a.max_shards)], a.n, rng)
            if aa is None: continue
            if name in fix and fix[name].get("wrist_twist"): aa = wrist_twist(aa, fix[name]["wrist_twist"]["f"], skel)
            h = hinge_axes(aa, rng); C = np.array(fix[name]["C"]) if name in fix else np.tile(np.eye(3), (24, 1, 1)); row = []
            for j in HINGE:
                for side, cj in (("parent", PAR[j]), ("child", j)):
                    u, v = h[j][side]["axis"], ref[j][side]["axis"]; row.append(f"{NAMES[j]} in {NAMES[cj]:9s} {dg(u, v):5.1f} -> {dg(u, C[cj] @ v):5.1f}  [{h[j][side]['share']:.2f}, ref {ref[j][side]['share']:.2f}]")
            print(f"== {name} ({pat}){'' if name in fix else '  (no constants in --fix)'}\n   " + "\n   ".join(row), flush=True)
        return
    aa0 = shard_poses([x for x in CURATED if (SH / x / "meta.json").exists()], a.n, rng); A, upr = frames(aa0, rr); ref = modes(A, skel)
    href = hinge_axes(aa0, rng) if a.twist == "hinge" else None
    if a.twist == "hinge": THR.update({1: (7, 7), 2: (7, 7), 18: (8, 10), 19: (8, 10)})      # version 2 is steadier on thighs and forearms (AMASS subsets <= 5.2 deg), and they carry the sensors
    table("AMASS curated-12 (reference)", ref, ref, f": {len(A)} frames used ({100 * upr:.0f}% upright)")
    res = {}
    if rr and a.real:
        Ar, _ = frames(real_poses(a.real), True); r = modes(Ar, skel, ref); table(f"REAL labels {Path(a.real).stem}", r, ref, f": {len(Ar)} frames")
    for kv in a.src:
        name, pat = kv.split("=", 1); names = ls(pat)
        if not names: print(f"\n== {name}: no shards match {pat}"); continue
        names = names[:: max(1, len(names) // a.max_shards)]; aa = shard_poses(names, a.n, rng)
        if aa is None: print(f"\n== {name}: no sequence of {W} frames in {pat}"); continue
        if a.wrist_twist > 0: aa = wrist_twist(aa, a.wrist_twist, skel)
        A, upr = frames(aa, rr); r = modes(A, skel, ref)
        table(name, r, ref, f" ({pat}, {len(names)} shards): {len(A)} frames used ({100 * upr:.0f}% upright)")
        C = np.tile(np.eye(3), (24, 1, 1)); deg, ddeg, want = [0.0] * 24, [0.0] * 24, {}
        Cj = {j: np.array(r[j]["rot"]).T @ np.array(ref[j]["rot"]) for j in JOINTS}; note = []
        if a.twist == "hinge":                                         # version 2: limbs from the flexion axis, collars direction only
            hs = hinge_axes(aa, rng)
            for j, (hj, side) in HSEG.items():
                b = skel[CHILD[j]] / np.linalg.norm(skel[CHILD[j]]); C2, miss = hinge_constant(Cj[j], b, href[hj][side]["axis"], hs[hj][side]["axis"])
                note.append(f"{NAMES[j]} {ang(np.eye(3), C2):.1f} (pose version {ang(np.eye(3), Cj[j]):.1f}, apart {ang(Cj[j], C2):.1f}, bone direction off the pose's by {miss:.1f})"); Cj[j] = C2
            for j in (13, 14):
                b = skel[CHILD[j]] / np.linalg.norm(skel[CHILD[j]]); Cj[j] = rot_between(b, Cj[j] @ b)
        for j in JOINTS:
            deg[j] = ang(np.eye(3), Cj[j]); ddeg[j] = float(np.degrees(np.arccos(np.clip(np.array(r[j]["mode"]) @ np.array(ref[j]["mode"]), -1, 1))))
            want[j] = (ddeg[j] >= THR[j][0] or deg[j] >= THR[j][1]) and r[j]["support"] >= 0.15 and deg[j] <= 60      # above 60 deg the "mode" is another pose, not a convention
        only = set(a.only.split(",")) if a.only else None
        for j in JOINTS:
            if (want[j] or want.get(MIRROR.get(j, j), False)) and r[j]["support"] >= 0.15 and deg[j] <= 60 and (only is None or NAMES[j] in only): C[j] = Cj[j]
        if note: print("   limbs from the flexion axis (deg): " + "; ".join(note))
        res[name] = dict(match=pat, C=C.tolist(), deg=deg, dir_deg=ddeg, applied=[NAMES[j] for j in JOINTS if not np.allclose(C[j], np.eye(3))], n_frames=int(len(A)))
        if a.wrist_twist > 0: res[name]["wrist_twist"] = dict(f=a.wrist_twist, axis=[(skel[j] / np.linalg.norm(skel[j])).tolist() for j in (20, 21)])
        print(f"   constants (deg): " + "  ".join(f"{NAMES[j]} {deg[j]:.1f}{'*' if not np.allclose(C[j], np.eye(3)) else ''}" for j in JOINTS) + "     (* = applied)")
        if a.mode == "fit" and a.out:                                  # written after every source, so a long list can be read while it runs
            old = json.load(open(a.out)) if Path(a.out).exists() else {}; old.update(res); json.dump(old, open(a.out, "w"))
    if a.mode == "fit" and a.out: print("wrote", a.out, list(json.load(open(a.out))))


if __name__ == "__main__":
    main()
