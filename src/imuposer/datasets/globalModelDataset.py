import os, re, json
import numpy as np
import torch
import imuposer.datasets.miscalib as _miscalib
from torch.utils.data import Dataset
from imuposer import math
from imuposer.config import Config, amass_combos
from imuposer.datasets.shards import ensure_packed, ShardStore, shard_root_for


def move_wrist_twist(P, ori, axes, f):
    """Labels retargeted from a rig with forearm twist bones (BONES-SEED) carry ALL rotation about the forearm's long axis
    in the wrist joint (elbow twist spread 1 deg; AMASS 20 at the elbow and 20 at the wrist), so a virtual wrist sensor,
    which rides on the elbow joint's frame, never pronates. Move the fraction f of the wrist joint's twist into the elbow:
    R_elbow <- R_elbow T, R_wrist <- T^T R_wrist (the hand's global orientation and all joint positions are unchanged) and
    the wrist sensors ori <- ori T.   P (L,24,3,3) local rotations, ori (L,5,3,3) or None, axes (2,3) forearm axes."""
    for e, w, slot, b in ((18, 20, 0, axes[0]), (19, 21, 1, axes[1])):
        Rw = P[:, w]; b = b.to(P.dtype)                                   # twist angle = 2 atan2(v.b, w) of the quaternion, straight from the matrix
        th = 2 * torch.atan2(torch.stack([Rw[:, 2, 1] - Rw[:, 1, 2], Rw[:, 0, 2] - Rw[:, 2, 0], Rw[:, 1, 0] - Rw[:, 0, 1]], 1) @ b, 1 + Rw[:, 0, 0] + Rw[:, 1, 1] + Rw[:, 2, 2])
        T = math.axis_angle_to_rotation_matrix((b.unsqueeze(0) * (f * th).unsqueeze(1)).contiguous()).reshape(-1, 3, 3).to(P.dtype)
        P[:, e] = P[:, e] @ T; P[:, w] = T.transpose(1, 2) @ P[:, w]
        if ori is not None: ori[:, slot] = ori[:, slot] @ T
    return P, ori


def despike_pose(P, jump=1.0, stay=0.6):
    """One-frame label spikes.  The original 60 -> 25 fps step interpolates axis-angle VECTORS; when a joint's axis-angle
    wraps between two source frames the interpolated frame is a rotation off by 72 or 144 deg for that joint and that frame
    only (pose_spike_audit.py: 0.04-0.26 % of AMASS frames, almost all at the root; 0.44 % of the BONES-SEED subset, at
    elbows and wrists).  A frame whose joint jumps by >= jump rad from the previous frame and by >= jump rad to the next
    while the two neighbours are within stay rad of each other is replaced by the neighbours' mean rotation.
    P (L,24,3,3) local rotations -> same shape (a copy only when something is repaired)."""
    if P.shape[0] < 3: return P
    ang = lambda A, B: torch.acos((((A * B).sum((-1, -2)) - 1) / 2).clamp(-1, 1))
    a1 = ang(P[:-1], P[1:]); bad = (a1[:-1] >= jump) & (a1[1:] >= jump)
    if not bad.any(): return P
    bad &= ang(P[:-2], P[2:]) <= stay
    if not bad.any(): return P
    t, j = torch.nonzero(bad, as_tuple=True); U, _, Vh = torch.linalg.svd((P[t, j] + P[t + 2, j]).double())
    U = U.clone(); U[:, :, 2] = U[:, :, 2] * torch.det(U @ Vh).unsqueeze(-1)
    P = P.clone(); P[t + 1, j] = (U @ Vh).to(P.dtype)
    return P


def despike_sensors(ori, acc, pad=2):
    """Same one-frame test on the virtual sensor orientations ori (L,S,3,3).  A flipped frame is replaced by its neighbours'
    mean rotation and that sensor's acceleration acc (L,S,3) from pad frames before to pad frames after is redrawn as a
    straight line between the clean frames either side (the 5-tap smoothing spread the outlier over those frames)."""
    fixed = despike_pose(ori)
    if fixed is ori: return ori, acc
    L = ori.shape[0]; t, s = torch.nonzero((ori - fixed).abs().amax((-1, -2)) > 1e-4, as_tuple=True); acc = acc.clone()
    for ti, si in zip(t.tolist(), s.tolist()):
        a, b = ti - pad - 1, ti + pad + 1
        if a < 0 or b >= L: continue
        w = torch.linspace(0, 1, b - a + 1, dtype=acc.dtype)[1:-1].unsqueeze(1)
        acc[a + 1:b, si] = acc[a, si] * (1 - w) + acc[b, si] * w
    return fixed, acc


def _kmeans(x, k, iters=25, seed=0):
    r"""Tiny Lloyd k-means (torch). x: (N,D) -> labels (N,). Deterministic init from a fixed stride."""
    n = x.shape[0]
    g = torch.Generator().manual_seed(seed)
    c = x[torch.randperm(n, generator=g)[:k]].clone()
    labels = torch.zeros(n, dtype=torch.long)
    for _ in range(iters):
        d = torch.cdist(x, c)                     # N,k
        labels = d.argmin(1)
        for j in range(k):
            m = labels == j
            if m.any():
                c[j] = x[m].mean(0)
    return labels

_ACC_CLAMP = float(os.environ.get("ACC_CLAMP", "0") or 0)
# LABEL_SPIKE_FIX=1: repair one-frame label spikes left by the axis-angle resampling (despike_pose). Off by default so
# that earlier runs stay reproducible.
_SPIKE_FIX = os.environ.get("LABEL_SPIKE_FIX", "0") not in ("", "0")


class GlobalModelDataset(Dataset):
    r"""
    Each training sample is a (window, IMU-combo) pair: every windowed sequence is
    paired with all entries in ``amass_combos`` (zeroing out the IMUs not in the combo).

    To avoid holding ~25x the dataset in RAM, the base windows are stored once and the
    combo masking is applied lazily in ``__getitem__`` instead of being materialized up
    front. ``idx`` maps to ``(window_idx, combo_idx)`` via integer div/mod.
    """
    def __init__(self, split="train", config:Config=None, data_files=None, apply_fraction=False):
        super().__init__()
        # apply_fraction: honour DATASET_FRACTION (unique-data subsampling) — only the TRAINING dataset passes True;
        # the validation / test datasets (also built with split="train") must stay complete for selection.
        self.apply_fraction = apply_fraction

        # load the data
        self.train = split
        self.config = config
        # train on all IMU combos (generalist) unless a single combo is pinned
        # (config.train_combo, e.g. "lw_rp_h") -> specialist for that sensor set
        _tc = getattr(config, "train_combo", None)
        self.combos = [amass_combos[_tc]] if _tc else list(amass_combos.values())
        # explicit list of .pt filenames to load (used to keep validation drawn
        # only from the original datasets); None -> auto-discover all non-dip files
        self.data_files = data_files
        # IMU input augmentation (domain randomization) — applied ONLY to the present
        # sensors, ONLY when self.augment is set (get_dataset turns it on for the train
        # set, never val/test). Magnitudes from env so experiments can sweep them.
        self.augment = False
        # output frame rate (25 default; 50 for the 50Hz variant). Drives window length + drift-time.
        self.fps = float(os.environ.get("IMUPOSER_FPS", "25"))
        self.aug_acc_std = float(os.environ.get("AUG_ACC_STD", "0"))
        self.aug_ori_std = float(os.environ.get("AUG_ORI_STD", "0"))
        # accelerometer realism (scaled units, i.e. m/s^2 / acc_scale): per-sensor constant BIAS and
        # per-axis SCALE-factor error (constant over the window), the imperfections our perfect kinematic
        # accel lacks. AUG_ACC_BIAS ~0.02 (~0.6 m/s^2), AUG_ACC_SCALE ~0.03 (3% gain error).
        self.aug_acc_bias = float(os.environ.get("AUG_ACC_BIAS", "0"))
        self.aug_acc_scale = float(os.environ.get("AUG_ACC_SCALE", "0"))
        # GlobalPose-style per-sensor calibration / mounting rotation error (radians,
        # per-axis std; constant over a window). Real IMUs are mis-mounted/mis-calibrated
        # vs the body segment, which our perfect FK orientation lacks. GlobalPose uses
        # ~0.1*sqrt(pi/8) ≈ 0.063 rad (~3.6 deg/axis).
        self.aug_calib = float(os.environ.get("AUG_CALIB_RAD", "0"))
        # MOUNTING offset (radians, per-axis std; constant over a window): the sensor sits rotated ON the segment, so its
        # orientation is bone @ Rm^T (a rotation on the RIGHT), unlike AUG_CALIB_RAD above, which rotates on the LEFT (a
        # world-side error). Measured on the collected IMUPoser recordings (tools/mount_diag.py, selection participants
        # P1-2, constants fitted against the ground truth): a constant mount offset per recording of median 22 deg at
        # the wrists and 17 deg at the pocket explains the real-vs-bone orientation gap (23-25 deg -> 5-7 deg), and
        # removing it lowers zero-shot SIP by 1.0-1.6 deg. Median |offset| of an isotropic Gaussian = 1.54 std, so
        # AUG_MOUNT_RAD=0.25 ~ median 22 deg. AUG_MOUNT_RAD_SLOTS="3=0.19" overrides single sensor slots (0 lw, 1 rw,
        # 2 lp, 3 rp, 4 head).
        self.aug_mount = float(os.environ.get("AUG_MOUNT_RAD", "0"))
        # A watch sits at the DISTAL end of the forearm, so it turns with part of what SMPL assigns to the wrist joint, while
        # the virtual sensor is given the elbow joint's orientation. On the IMUPoser selection participants the real watch
        # follows 0.25-0.4 of the wrist joint's twist about the forearm axis (mount_twist.py). AUG_WRIST_TWIST="lo,hi":
        # per window and wrist, ori <- ori @ Rx(f * twist_x(local wrist rotation)) with f ~ U(lo, hi).
        _wt = [float(x) for x in os.environ.get("AUG_WRIST_TWIST", "").split(",") if x.strip()]
        self.aug_wrist_twist = (_wt[0], _wt[-1]) if _wt else None
        self.aug_mount_slots = {int(k): float(v) for k, v in (kv.split("=") for kv in os.environ.get("AUG_MOUNT_RAD_SLOTS", "").split(",") if "=" in kv)}
        # GlobalPose-style orientation DRIFT: real IMU orientation comes from gyro
        # integration and drifts over time. Model it as a per-sensor constant angular-
        # velocity bias (rad/s) integrated over the window -> a time-growing rotation.
        self.aug_drift = float(os.environ.get("AUG_DRIFT_RAD_S", "0"))
        # GlobalPose-style realistic gyro-integration orientation: real IMU orientation = integral of a
        # NOISY gyro (random-walk bias + white noise), giving a sqrt-time random-walk DRIFT (esp. yaw) that
        # our perfect-FK orientation and the crude constant-bias drift both lack. AUG_GYRO_RW = bias
        # random-walk rate (rad/s/sqrt(s)); AUG_GYRO_N = white gyro noise (rad/s). Vectorized via cumsum.
        self.aug_gyro_rw = float(os.environ.get("AUG_GYRO_RW", "0"))
        self.aug_gyro_n = float(os.environ.get("AUG_GYRO_N", "0"))
        self.aug_gyro_yawonly = bool(os.environ.get("AUG_GYRO_YAWONLY"))  # ESKF tilt-correction: drift yaw only
        # random global HEADING (world-yaw) augmentation: AMASS sequences are often heading-canonicalized,
        # so the model can overfit to a narrow heading distribution while real DIP has arbitrary headings.
        # Rotate the whole window (global sensor acc+ori AND the global root orientation) by a random yaw
        # about world-up (Y). The body motion is identical, only re-headed -> forces heading invariance.
        # The metric is root-relative so this never changes the target's score, only the input distribution.
        self.aug_yaw = bool(os.environ.get("AUG_YAW"))
        # LOOSE-sensor augmentation (a phone in a pocket shifts/rotates vs a tightly-worn watch, breaking
        # the fixed device-to-bone assumption our static T-pose calibration makes). Motivated by
        # Loose-Inertial-Poser (CVPR'24) + TIC (SIGGRAPH'25). AUG_LOOSE_SENSORS lists the loose slot
        # indices (0=lw,1=rw,2=lp,3=rp,4=h; e.g. "3" for a right-pocket phone); those sensors get, on top
        # of the global aug above: a heavier per-window calibration offset (AUG_LOOSE_CALIB_RAD), heavier
        # drift (AUG_LOOSE_DRIFT_RAD_S), extra accel jostle (AUG_LOOSE_ACC_STD, scaled units), and a
        # mid-window "re-seating" step change in orientation (AUG_LOOSE_RESEAT_RAD) modelling the phone
        # re-settling. Zeros -> the loose sensor just uses the global magnitudes.
        _loose = os.environ.get("AUG_LOOSE_SENSORS", "")
        self.loose_sensors = set(int(x) for x in _loose.split(",") if x != "") if _loose else set()
        self.aug_loose_calib = float(os.environ.get("AUG_LOOSE_CALIB_RAD", "0"))
        self.aug_loose_drift = float(os.environ.get("AUG_LOOSE_DRIFT_RAD_S", "0"))
        self.aug_loose_acc_std = float(os.environ.get("AUG_LOOSE_ACC_STD", "0"))
        self.aug_loose_reseat = float(os.environ.get("AUG_LOOSE_RESEAT_RAD", "0"))
        # CALIBRATION REMOVED (datasets/miscalib.py): AUG_MISCALIB="mount=30,head=180,drift=1" gives every present device its own
        # heading (deg, about world-up, applied to orientation AND acceleration), heading drift (deg/s) and mounting rotation
        # (deg) -- what a consumer device looks like with no calibration pose. The label's root heading follows the world
        # frame of ONE device (MISCALIB_ANCHOR, slot index; default the first present one), since no absolute heading is
        # left to predict. Random per item on the training set (self.augment, or miscalib_random set by a tuning script);
        # MISCALIB_VAL=1 applies it to validation too, fixed per item.
        _mc = os.environ.get("AUG_MISCALIB", "")
        self.miscalib = _miscalib.parse(_mc) if _mc else None
        self.miscalib_anchor = int(os.environ.get("MISCALIB_ANCHOR", "-1")); self.miscalib_val = bool(os.environ.get("MISCALIB_VAL")); self.miscalib_random = False
        self.data = self.load_data()

    def load_data(self):
        # an explicit file list (the canonical split) always wins; otherwise fall
        # back to auto-discovery (all non-dip for train, dip_test for test)
        if self.data_files is not None:
            data_files = list(self.data_files)
        elif self.train == "train":
            data_files = sorted(x.name for x in self.config.processed_imu_poser_25fps.iterdir() if "dip" not in x.name)
        else:
            data_files = ["dip_test.pt"]

        # silently skip any requested file that isn't present (e.g. dip_test.pt
        # when DIP-IMU hasn't been regenerated yet); a shard-only dataset (packed, .pt deleted) counts as present
        _sr = shard_root_for(self.config.processed_imu_poser_25fps)
        data_files = [f for f in data_files
                      if (self.config.processed_imu_poser_25fps / f).exists() or (_sr / f[:-3] / "meta.json").exists()]

        # base windows, stored once (combo masking happens lazily in __getitem__)
        acc_windows = []
        ori_windows = []
        pose_windows = []
        joint_windows = []
        tran_windows = []
        _aux = getattr(self.config, "aux_target", None)
        need_joint = _aux == "joint"
        need_tran = _aux == "tran"
        need_act = _aux == "activity"

        # window length in frames = 5 s at the OUTPUT fps (max_sample_len=300 is the 60fps reference).
        # IMUPOSER_FPS lets a 50Hz model use 250-frame windows; default 25 preserves the 125-frame window.
        window_length = int(self.config.max_sample_len * self.fps // 60)

        # STREAMING (default): windows are sliced lazily out of memory-mapped shards on disk
        # (see imuposer/datasets/shards.py) instead of being materialised in RAM. Same windowing,
        # same samples; RAM stays flat however many hours of data are on disk. IMUPOSER_STREAM=0
        # restores the original all-in-RAM lists (used to verify equivalence).
        self.stream = os.environ.get("IMUPOSER_STREAM", "1") not in ("0", "", "false", "False")
        if self.stream:
            self._load_stream(data_files, window_length, need_act)
            return

        for fname in data_files:
            fdata = torch.load(self.config.processed_imu_poser_25fps / fname, weights_only=False)

            for i in range(len(fdata["acc"])):
                # inputs
                facc = fdata["acc"][i]
                fori = fdata["ori"][i]

                # load all the data
                glb_acc = facc.view(-1, 6, 3)[:, [0, 1, 2, 3, 4]] / self.config.acc_scale
                glb_ori = fori.view(-1, 6, 3, 3)[:, [0, 1, 2, 3, 4]]

                acc = glb_acc           # N, 5, 3
                ori = glb_ori           # N, 5, 3, 3

                # outputs
                fpose = fdata["pose"][i]
                fpose = fpose.reshape(fpose.shape[0], -1)

                # clip the data into windows (25 is the data sampling rate)
                acc_windows.extend(torch.split(acc, window_length))
                ori_windows.extend(torch.split(ori, window_length))
                pose_windows.extend(torch.split(fpose, window_length))
                if need_joint:
                    joint_windows.extend(torch.split(fdata["joint"][i].view(-1, 24, 3), window_length))
                if need_tran:
                    tran_windows.extend(torch.split(fdata["tran"][i].view(-1, 3), window_length))

        self.acc_windows = acc_windows
        self.ori_windows = ori_windows
        self.pose_windows = pose_windows
        self.joint_windows = joint_windows
        self.tran_windows = tran_windows
        self.num_windows = len(pose_windows)
        self.num_combos = len(self.combos)

        # pseudo-ACTIVITY labels: cluster windows by mean pose (no real activity labels exist).
        # K from ACT_K (default 16). One label per window; used to supervise the activity head.
        if need_act:
            K = int(os.environ.get("ACT_K", "16"))
            feats = torch.stack([pw.float().mean(0).flatten() for pw in pose_windows])  # (Nwin, 216)
            self.activity_labels = _kmeans(feats, K)
            self.n_activities = K

    # ---- streaming backend -------------------------------------------------------------------
    def _load_stream(self, data_files, window_length, need_act):
        data_dir = self.config.processed_imu_poser_25fps
        shard_root = shard_root_for(data_dir)
        # DATASET_REPEAT="FORMHOI_=3,Nymeria_=2,MM_=0.5": per-dataset sampling weight by file-name prefix.
        # >1 repeats that dataset's windows (sampled more often per epoch), <1 keeps a deterministic fraction.
        # Lets a data mix emphasise DIP-like motion without discarding the rest. Default 1 for everything.
        _rep = {}
        for kv in (os.environ.get("DATASET_REPEAT", "") if self.apply_fraction else "").split(","):   # training set only
            if "=" in kv:
                k, v = kv.split("="); _rep[k.strip()] = float(v)
        def _repeat_for(name):
            for k, v in _rep.items():
                if name.startswith(k):
                    return v
            return 1.0
        # DATASET_FRACTION=f (0<f<=1): keep a deterministic f of the SEQUENCES of every dataset (unique-data axis of
        # a scaling law) and repeat their windows 1/f times so an epoch has the same number of optimizer steps as
        # the full data (fixed compute, less unique motion). The "[stream] ... h" line reports the kept hours.
        frac = float(os.environ.get("DATASET_FRACTION", "1")) if self.apply_fraction else 1.0
        assert 0 < frac <= 1, f"DATASET_FRACTION must be in (0, 1], got {frac}"
        # DATASET_KEEP=<json>: {"<dataset name>": [kept sequence indices], ...} (training set only). Datasets not
        # listed are used whole. Lets a data-selection rule (e.g. DIP-likeness of the synthetic IMU) pick sequences
        # without copying shards. Reported in the "[stream] ... h" line through the kept hours.
        keep = {}
        if self.apply_fraction and os.environ.get("DATASET_KEEP"):
            import json as _json
            keep = {k: set(v) for k, v in _json.load(open(os.environ["DATASET_KEEP"])).items()}
        # Integer repeats duplicate windows (each drawn exactly k times per epoch, deterministic like the plain
        # loader). A FRACTIONAL repeat (DATASET_REPEAT=MM_=0.5) must not freeze one fixed half of the windows: it
        # becomes a per-window sampling weight for a WeightedRandomSampler (see IMUPoserDataModule), so every
        # window stays in the pool and is drawn with probability proportional to its weight, re-drawn each epoch.
        weighted = any(abs(v - round(v)) > 1e-9 for v in _rep.values())
        wts = []
        self.stores = []
        starts, lens, sids = [], [], []
        j = 0
        kept_frames = 0
        dropped_frames = 0
        for fname in data_files:
            sd = ensure_packed(data_dir / fname, shard_root)
            st = ShardStore(sd)
            sid = len(self.stores)
            self.stores.append(st)
            rep = _repeat_for(fname[:-3]) / frac
            kset = keep.get(fname[:-3])
            b = 0
            k = 0
            for si, L in enumerate(st.seq_lens):
                j += 1
                if (frac < 1 and (j * 0.6180339887) % 1.0 >= frac) or (kset is not None and si not in kset):
                    b += L
                    dropped_frames += L
                    continue
                kept_frames += L
                # identical windowing to torch.split(seq, window_length): full windows + a shorter tail
                for s in range(0, L, window_length):
                    k += 1
                    if weighted:
                        starts.append(b + s); lens.append(min(window_length, L - s)); sids.append(sid); wts.append(rep)
                        continue
                    n_copies = int(rep) + (1 if (rep - int(rep)) > 0 and (k * 0.6180339887) % 1.0 < (rep - int(rep)) else 0)
                    for _ in range(n_copies):
                        starts.append(b + s)
                        lens.append(min(window_length, L - s))
                        sids.append(sid)
                b += L
        self.sampler_weights = np.asarray(wts, dtype=np.float64) if weighted else None
        if _rep:
            print(f"[stream] DATASET_REPEAT applied: {_rep}" + (f" as sampling weights ({len(wts)} windows in the pool, "
                  f"{int(round(sum(wts)))} draws per epoch)" if weighted else " as window repeats"), flush=True)
        if frac < 1:
            print(f"[stream] DATASET_FRACTION={frac:g}: kept {kept_frames / self.fps / 3600:.1f} h of unique motion "
                  f"({j} sequences -> windows repeated x{1 / frac:g})", flush=True)
        if keep:
            print(f"[stream] DATASET_KEEP: {len(keep)} datasets filtered, dropped {dropped_frames / self.fps / 3600:.1f} h, "
                  f"kept {kept_frames / self.fps / 3600:.1f} h", flush=True)
        self.win_start = np.asarray(starts, dtype=np.int64)
        self.win_len = np.asarray(lens, dtype=np.int32)
        self.win_store = np.asarray(sids, dtype=np.int32)
        self.acc_windows = self.ori_windows = self.pose_windows = None
        self.joint_windows = self.tran_windows = None
        self.num_windows = len(starts)
        self.num_combos = len(self.combos)
        total_h = (kept_frames if (frac < 1 or keep) else sum(st.n_frames for st in self.stores)) / self.fps / 3600
        print(f"[stream] {len(self.stores)} files, {self.num_windows} windows, {total_h:.1f} h @ {self.fps:g} fps "
              f"(memmap shards in {shard_root})", flush=True)
        if need_act:
            K = int(os.environ.get("ACT_K", "16"))
            feats = torch.stack([self._stream_window(i)[2].float().mean(0) for i in range(self.num_windows)])
            self.activity_labels = _kmeans(feats, K)
            self.n_activities = K

    def _stream_window(self, window_idx):
        """-> (acc (W,5,3) scaled, ori (W,5,3,3), pose (W,216) rotation matrices flattened, store, start, len)."""
        st = self.stores[int(self.win_store[window_idx])]
        s, L = int(self.win_start[window_idx]), int(self.win_len[window_idx])
        acc = st.read("acc", s, L)
        # ACC_CLAMP=<m/s^2>: cap the synthetic acceleration at a real sensor's range (a 16 g IMU saturates at ~157).
        # Synthetic accel from mocap has outliers of 200-2000 m/s^2 (Nymeria: 0.09 % of frames, MotionMillion a few)
        # that real data never shows (DIP max 50) and that destabilise the larger models. Off by default.
        if _ACC_CLAMP > 0:
            acc = acc.clamp_(-_ACC_CLAMP, _ACC_CLAMP)
        acc = acc / self.config.acc_scale
        ori = st.read("ori", s, L)
        aa = st.read("pose_aa", s, L)
        pose = math.axis_angle_to_rotation_matrix(aa.reshape(-1, 3)).reshape(L, -1)
        if _SPIKE_FIX:
            pose = despike_pose(pose.reshape(L, 24, 3, 3)).reshape(L, -1)
            # some sets (Nymeria) were interpolated in axis-angle BEFORE the sensors were synthesized: there the virtual
            # sensor flips for one frame too and the acceleration around it is an outlier of hundreds of m/s^2
            ori, acc = despike_sensors(ori, acc)
        fx = self._label_fix(int(self.win_store[window_idx]), st)
        if fx is not None:
            # LABEL_FIX: bring this dataset's SMPL labels to the reference (AMASS) convention. Every segment's global
            # rotation gets a constant rotation in its own frame, G'_j = G_j C_j, so the local rotations become
            # C_parent^T R_j C_j (root: R_0 C_0) and a virtual sensor on bone b reads ori C_b. Accelerations are kept.
            C, CpT, Cs, tw = fx
            P = pose.reshape(L, 24, 3, 3).to(C.dtype); o = ori.to(C.dtype)
            if tw is not None: P, o = move_wrist_twist(P, o.clone(), tw[1], tw[0])       # before the constants, which were fitted after it
            pose = (CpT @ P @ C).reshape(L, -1).to(pose.dtype)
            ori = (o @ Cs).to(ori.dtype)
        return acc, ori, pose, st, s, L

    def _label_fix(self, sid, st):
        """LABEL_FIX=<json from scripts/1. Preprocessing/convention_probe.py fit>: {name: {"match": regex on the shard
        folder name, "C": 24 x 3 x 3, optional "wrist_twist": {"f": fraction, "axis": [left, right]}}}. Returns (C, C_parent^T,
        C of the five sensor bones, wrist-twist spec or None) for this store, or None."""
        cache = getattr(self, "_label_fix_cache", None)
        if cache is None:
            cache = self._label_fix_cache = {}
            path = os.environ.get("LABEL_FIX", "")
            self._label_fix_spec = json.load(open(path)) if path else {}
            _wi = torch.utils.data.get_worker_info()
            if path and (_wi is None or _wi.id == 0): print(f"[stream] LABEL_FIX={path}: " + ", ".join(f"{k} ({v['match']}: {' '.join(v.get('applied', []))})" for k, v in self._label_fix_spec.items()), flush=True)
        if not self._label_fix_spec: return None
        if sid not in cache:
            cache[sid] = None
            for v in self._label_fix_spec.values():
                if re.match(v["match"], st.dir.name):
                    C = torch.tensor(v["C"], dtype=torch.float32); par = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
                    CpT = torch.stack([torch.eye(3) if q < 0 else C[q].T for q in par])
                    wt = v.get("wrist_twist"); tw = (float(wt["f"]), torch.tensor(wt["axis"], dtype=torch.float32)) if wt else None
                    cache[sid] = (C, CpT, C[[18, 19, 1, 2, 15]], tw); break
        return cache[sid]

    def __getitem__(self, idx):
        window_idx = idx // self.num_combos
        combo = self.combos[idx % self.num_combos]

        if self.stream:
            acc, ori, _pose_src, _st, _s, _L = self._stream_window(window_idx)
        else:
            acc = self.acc_windows[window_idx]      # W, 5, 3
            ori = self.ori_windows[window_idx]      # W, 5, 3, 3
            _pose_src = self.pose_windows[window_idx]

        # random global heading: rotate every sensor's global acc+ori (and, below, the root) by one
        # random world-yaw about up (Y). Computed once per window so the body stays rigid, only re-headed.
        _Yyaw = None
        if self.augment and self.aug_yaw:
            _th = (torch.rand(()) * 2.0 - 1.0) * torch.pi
            _c, _s = torch.cos(_th), torch.sin(_th)
            _Yyaw = torch.tensor([[_c, 0.0, _s], [0.0, 1.0, 0.0], [-_s, 0.0, _c]])
            acc = torch.einsum('ij,wsj->wsi', _Yyaw, acc)
            ori = torch.einsum('ij,wsjk->wsik', _Yyaw, ori)

        # zero out the IMUs not present in this combo
        _combo_acc = torch.zeros_like(acc)
        _combo_ori = torch.zeros_like(ori)
        _combo_acc[:, combo] = acc[:, combo]
        _combo_ori[:, combo] = ori[:, combo]

        _Hroot = None
        if self.miscalib and (self.augment or self.miscalib_random or self.miscalib_val):
            _g = None if (self.augment or self.miscalib_random) else torch.Generator().manual_seed(1000003 + int(idx))
            _cl = [int(c) for c in combo]
            _combo_acc, _combo_ori, _, _psi = _miscalib.miscalibrate(_combo_acc, _combo_ori, _cl, self.fps, gen=_g, **self.miscalib)
            _Hroot = _miscalib._ry(_psi[_cl.index(self.miscalib_anchor) if self.miscalib_anchor in _cl else 0])   # (W, 3, 3)

        # domain randomization: perturb the PRESENT sensors only (absent stay zero)
        if self.augment:
            if self.aug_wrist_twist is not None:
                _Rl = _pose_src.reshape(_pose_src.shape[0], -1, 3, 3)
                for c, jw in ((0, 20), (1, 21)):
                    if c not in combo:
                        continue
                    Rw_ = _Rl[:, jw]
                    th = 2.0 * torch.atan2(Rw_[:, 2, 1] - Rw_[:, 1, 2], 1.0 + Rw_[:, 0, 0] + Rw_[:, 1, 1] + Rw_[:, 2, 2])
                    th = th * (self.aug_wrist_twist[0] + torch.rand(()) * (self.aug_wrist_twist[1] - self.aug_wrist_twist[0]))
                    Rx = torch.zeros(th.shape[0], 3, 3, dtype=_combo_ori.dtype)
                    Rx[:, 0, 0] = 1.0; Rx[:, 1, 1] = torch.cos(th); Rx[:, 2, 2] = torch.cos(th)
                    Rx[:, 1, 2] = -torch.sin(th); Rx[:, 2, 1] = torch.sin(th)
                    _combo_ori[:, c] = torch.matmul(_combo_ori[:, c], Rx)
            # GlobalPose-style calibration/mounting error: rotate each present sensor's
            # orientation by a random rotation, constant over the window (per-sensor).
            if self.aug_calib > 0 or (self.loose_sensors and self.aug_loose_calib > 0):
                for c in combo:
                    mag = self.aug_loose_calib if (c in self.loose_sensors and self.aug_loose_calib > 0) else self.aug_calib
                    if mag <= 0:
                        continue
                    aa = torch.randn(3) * mag                                  # axis-angle (rad)
                    Rc = math.axis_angle_to_rotation_matrix(aa.unsqueeze(0))[0]  # 3x3
                    _combo_ori[:, c] = torch.matmul(Rc, _combo_ori[:, c])      # (W,3,3)
            # mounting offset: rotate each present sensor's orientation on the RIGHT (sensor-to-bone), constant over the window
            if self.aug_mount > 0 or self.aug_mount_slots:
                for c in combo:
                    mag = self.aug_mount_slots.get(int(c), self.aug_mount)
                    if mag <= 0:
                        continue
                    aa = torch.randn(3) * mag
                    Rm = math.axis_angle_to_rotation_matrix(aa.unsqueeze(0))[0]
                    _combo_ori[:, c] = torch.matmul(_combo_ori[:, c], Rm)
            # orientation drift: per-sensor constant angular-velocity bias integrated over time
            if self.aug_drift > 0 or (self.loose_sensors and self.aug_loose_drift > 0):
                W = _combo_ori.shape[0]
                t = (torch.arange(W, dtype=torch.float32) / self.fps).unsqueeze(1)  # seconds, (W,1)
                for c in combo:
                    mag = self.aug_loose_drift if (c in self.loose_sensors and self.aug_loose_drift > 0) else self.aug_drift
                    if mag <= 0:
                        continue
                    bias = torch.randn(3) * mag                                # rad/s
                    Rd = math.axis_angle_to_rotation_matrix(bias.unsqueeze(0) * t)  # (W,3,3)
                    _combo_ori[:, c] = torch.matmul(Rd, _combo_ori[:, c])
            # loose "re-seating": the pocket phone re-settles at a random time -> a step change in its
            # calibration from that frame onward (models the phone shifting during use).
            if self.loose_sensors and self.aug_loose_reseat > 0:
                W = _combo_ori.shape[0]
                for c in combo:
                    if c not in self.loose_sensors:
                        continue
                    t0 = int(torch.randint(1, max(W, 2), (1,)).item())
                    aa = torch.randn(3) * self.aug_loose_reseat
                    Rr = math.axis_angle_to_rotation_matrix(aa.unsqueeze(0))[0]
                    _combo_ori[t0:, c] = torch.matmul(Rr, _combo_ori[t0:, c])
            # GlobalPose-style realistic gyro-integration drift: random-walk bias + white gyro noise,
            # integrated -> sqrt-time random-walk orientation error (the real-IMU drift; richer than the
            # constant-bias model above). Vectorized: accumulated rotation-vector via cumsum (small-error
            # approx ignores non-commutativity, fine at these magnitudes).
            if self.aug_gyro_rw > 0 or self.aug_gyro_n > 0:
                W = _combo_ori.shape[0]
                dt = 1.0 / self.fps
                for c in combo:
                    bias = torch.cumsum(torch.randn(W, 3) * self.aug_gyro_rw * (dt ** 0.5), dim=0)  # rad/s
                    noise = torch.randn(W, 3) * self.aug_gyro_n                                      # rad/s
                    d = torch.cumsum((bias + noise) * dt, dim=0)               # accumulated drift rot-vec (W,3)
                    if self.aug_gyro_yawonly:
                        # ESKF/accelerometer tilt-correction: real IMUs correct pitch/roll via gravity,
                        # leaving only YAW (world-up = Y axis) to drift. Keep only the up-axis component.
                        d = d * torch.tensor([0., 1., 0.])
                    D = math.axis_angle_to_rotation_matrix(d)                  # (W,3,3)
                    _combo_ori[:, c] = torch.matmul(D, _combo_ori[:, c])
            # accelerometer bias (constant per sensor) + per-axis scale-factor error (constant per sensor)
            if self.aug_acc_bias > 0 or self.aug_acc_scale > 0:
                for c in combo:
                    if self.aug_acc_scale > 0:
                        _combo_acc[:, c] = _combo_acc[:, c] * (1 + torch.randn(3) * self.aug_acc_scale)
                    if self.aug_acc_bias > 0:
                        _combo_acc[:, c] = _combo_acc[:, c] + torch.randn(3) * self.aug_acc_bias
            if self.aug_acc_std > 0:
                _combo_acc[:, combo] += torch.randn_like(_combo_acc[:, combo]) * self.aug_acc_std
            # extra accel jostle on loose sensors (a phone bounces in the pocket independently of the limb)
            if self.loose_sensors and self.aug_loose_acc_std > 0:
                for c in combo:
                    if c in self.loose_sensors:
                        _combo_acc[:, c] += torch.randn_like(_combo_acc[:, c]) * self.aug_loose_acc_std
            if self.aug_ori_std > 0:
                _combo_ori[:, combo] += torch.randn_like(_combo_ori[:, combo]) * self.aug_ori_std

        _input = torch.cat([_combo_acc.flatten(1), _combo_ori.flatten(1)], dim=1).float()

        _pose = _pose_src.float()
        if _Yyaw is not None:
            # pose_windows are stored FLATTENED (W, 216); reshape to (W,24,3,3) to rotate ONLY the global
            # root orientation (joint 0). Joints 1-23 are parent-relative (local) and unchanged by a world
            # rotation. Keeps the target consistent with the re-headed input.
            _p = _pose.view(-1, 24, 3, 3).clone()
            _p[:, 0] = torch.einsum('ij,wjk->wik', _Yyaw, _p[:, 0])
            _pose = _p.view(_pose.shape[0], -1)
        if _Hroot is not None:                                # root heading expressed in the anchor device's own world frame
            _p = _pose.view(-1, 24, 3, 3).clone(); _p[:, 0] = torch.matmul(_Hroot.to(_p.dtype), _p[:, 0]); _pose = _p.view(_pose.shape[0], -1)
        if self.config.r6d == True:
            _output = math.rotation_matrix_to_r6d(_pose).reshape(-1, 24, 6)[:, self.config.pred_joints_set].reshape(-1, 6 * len(self.config.pred_joints_set))
        else:
            _output = _pose

        # auxiliary target, appended AFTER the pose target (sliced back out by the
        # staged/recon models). Pose stays first so eval_dip.py [...,:144] is unaffected.
        aux = getattr(self.config, "aux_target", None)
        if aux == "imu":
            # full CLEAN 5-IMU set (reconstruct the absent sensors + denoise present)
            full_imu = torch.cat([acc.flatten(1), ori.flatten(1)], dim=1).float()
            _output = torch.cat([_output, full_imu], dim=1)
        elif aux == "joint":
            jp = (_st.read("joint", _s, _L) if self.stream else self.joint_windows[window_idx]).float()  # W, 24, 3
            jp = (jp - jp[:, :1]).reshape(jp.shape[0], -1)      # root-relative, W, 72
            _output = torch.cat([_output, jp], dim=1)
        elif aux == "tran":
            tr = (_st.read("tran", _s, _L) if self.stream else self.tran_windows[window_idx]).float()  # W, 3 (root translation)
            # per-frame root VELOCITY (m/frame) — learnable from IMU (single-integrate accel), unlike
            # absolute position which has no global reference. TransPose-style translation target.
            vel = torch.zeros_like(tr)
            vel[1:] = tr[1:] - tr[:-1]
            _output = torch.cat([_output, vel], dim=1)
        elif aux == "activity":
            # per-window pseudo-activity label, broadcast over frames as one extra column
            lab = float(self.activity_labels[window_idx])
            _output = torch.cat([_output, _output.new_full((_output.shape[0], 1), lab)], dim=1)
        elif aux == "tokens":
            # precomputed TokenHMR pose tokens (scripts/1. Preprocessing/precompute_tokens.py -> <shard>/tokens.i16, int16
            # (n_frames, n_tok)); appended as float columns, read back as integer class ids by TokenIMUPoser
            assert self.stream, "AUX_TARGET=tokens needs the streaming shard loader"
            tk = getattr(_st, "_tokens", None)
            if tk is None:
                import numpy as _np
                p = _st.dir / "tokens.i16"
                n_tok = p.stat().st_size // (2 * _st.n_frames)
                tk = _np.memmap(p, dtype=_np.int16, mode="r", shape=(_st.n_frames, n_tok))
                _st._tokens = tk
            import numpy as _np
            ids = torch.from_numpy(_np.array(tk[_s:_s + _L], dtype=_np.float32))
            _output = torch.cat([_output, ids], dim=1)

        return _input, _output

    def __len__(self):
        return self.num_windows * self.num_combos
