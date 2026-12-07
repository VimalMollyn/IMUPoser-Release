"""Nymeria with the suit's MEASURED Xsens trackers as the six sensors (run on fig3), from the files of nymeria_real_fetch.py
(<raw>/xsens/<sequence>.npz: 17 trackers at 240 Hz and the suit's skeleton at 60 Hz; <raw>/smpl/<sequence>.npz: the SMPL fit).

  sensors  the trackers on the two forearms, the two lower legs, the head and the pelvis, at 60 fps (every fourth frame;
           packet-loss gaps that the suit's software filled wrongly are repaired first, see repair()):
           orientation   R_sensor(t) D_s in the suit's world turned y-up, D_s one constant rotation per tracker and
                         sequence (how the tracker sits on its bone) fitted against the label bones.  This is the
                         calibration every real system does, with the labels in place of a calibration pose.
           acceleration  the suit's free acceleration (global frame, gravity removed), averaged over four 240 Hz samples
                         centred on each frame.  No further smoothing (as DIP-IMU's real data).
  labels   two versions, both then brought to the AMASS convention with the constants of the synthetic Nymeria set (--label_fix):
           fit   the dataset's SMPL fit (matched to tracker frames by timestamp, see align()).  It follows the suit's skeleton only loosely:
                 trackers sit 12-20 deg (median) from its bones, against 6 deg on TotalCapture and 1-2 deg on DIP-IMU.
           dir   straight from the suit's skeleton, as DIP-IMU's labels were made: every SMPL joint turns as its Xsens segment
                 does from the T-pose, plus one constant per joint and sequence that puts it on the SMPL fit's convention.
           The suit's world and the SMPL fit's world drift against each other in heading; nothing here depends on heading.

Writes, in the layout of the other six60 sets (acc, ori, pose, tran, shape, names, fps):
  <out>/nymeria_xsens/<sequence>.pt   measured sensors, SMPL-fit labels
  <out>/nymeria_xsyn/<sequence>.pt    sensors synthesised from the SMPL-fit labels (the control: same clips, same labels)
  <out>/nymeria_xdir/<sequence>.pt    measured sensors, labels from the suit's skeleton
  <out>/nymeria_xdsyn/<sequence>.pt   sensors synthesised from the suit-skeleton labels (the control of xdir)
  <out>/nymeria_xsens/_stats/<sequence>.json   fit quality

  python nymeria_xsens_convert.py --raw <nymeria_real dir> --out <six60 dir> --label_fix <json> [--check N] [--follow <fetch log>] [--part i/n]"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import six_imu_preprocess as P                                   # noqa: E402
M = P.M

NAMES = ["left forearm", "right forearm", "left lower leg", "right lower leg", "head", "pelvis"]
SENSOR = [9, 5, 15, 12, 2, 0]                                     # of the 17 trackers: LeftForeArm, RightForeArm, LeftLowerLeg, RightLowerLeg, Head, Pelvis
A = torch.tensor([[1, 0, 0], [0, 0, 1], [0, -1, 0.]])
CBAR = None                                                       # --bar_const: mean per-joint constants instead of the per-sequence fit             # the z-up world of the files -> the y-up world of the other sets


def q2m(q):
    """(..., 4) wxyz -> (..., 3, 3)."""
    q = q / q.norm(dim=-1, keepdim=True); w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def proj(S):
    U, _, Vt = torch.linalg.svd(S); d = torch.det(U @ Vt)
    return U @ torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1)) @ Vt


def ang(R):
    return torch.rad2deg(torch.acos(((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))


def rotvec(R):
    """(..., 3, 3) -> rotation vector (..., 3) (small and medium angles)."""
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1) / 2
    s = v.norm(dim=-1, keepdim=True).clamp(min=1e-9); th = torch.atan2(s, ((R.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True) - 1) / 2))
    return v / s * th


def fit(Rb, Rs, lag=30, iters=20):
    """Rb, Rs (T, S, 3, 3) -> G, D (S, 3, 3), residual angles (T, S), with Rb ~ G Rs D.
    Start: the turn of a bone between two instants is the turn of its tracker seen from the other world, whatever D is
    (Rb(t+k) Rb(t)^T = G Rs(t+k) Rs(t)^T G^T), so G maps the trackers' rotation vectors onto the bones'."""
    vb = rotvec(Rb[lag:] @ Rb[:-lag].transpose(-1, -2)); vs = rotvec(Rs[lag:] @ Rs[:-lag].transpose(-1, -2))
    G = proj((vb.unsqueeze(-1) @ vs.unsqueeze(-2)).sum((0, 1)))
    for _ in range(iters):
        D = proj(((G @ Rs).transpose(-1, -2) @ Rb).sum(0))
        G = proj((Rb @ (Rs @ D).transpose(-1, -2)).sum((0, 1)))
    D = proj(((G @ Rs).transpose(-1, -2) @ Rb).sum(0))
    return G, D, ang(Rb.transpose(-1, -2) @ G @ Rs @ D)


PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
# Xsens segment of each SMPL joint (23 segments: Pelvis L5 L3 T12 T8 Neck Head RShoulder RUpperArm RForeArm RHand LShoulder LUpperArm
# LForeArm LHand RUpperLeg RLowerLeg RFoot RToe LUpperLeg LLowerLeg LFoot LToe); the two SMPL hand joints follow the hand segment
SEG_OF_JOINT = [0, 19, 15, 1, 20, 16, 2, 21, 17, 4, 22, 18, 5, 11, 7, 6, 12, 8, 13, 9, 14, 10, 14, 10]
XB = torch.tensor([[0, 1, 0], [0, 0, 1], [1, 0, 0.]])             # Xsens axes (x forward, y left, z up) -> SMPL axes (x left, y up, z forward)


def Ry(psi):
    c, s = torch.cos(psi), torch.sin(psi); z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([c, z, s, z, o, z, -s, z, c], -1).view(*psi.shape, 3, 3)


def fit_heading(Rb, Rs, win=60, iters=12):
    """Rb, Rs (T, S, 3, 3) in two y-up worlds whose headings drift against each other (the labels are in the glasses'
    world, the suit keeps its own): Rb ~ H(t) Rs D_s with H(t) a turn about the vertical common to all columns and smooth
    over `win` frames, D_s one constant per column.  Returns D, H (T, 3, 3), residual angles (T, S)."""
    n = min(len(Rb), 1200); _, D, _ = fit(Rb[:n], Rs[:n]); k = torch.ones(1, 1, win, dtype=Rb.dtype) / win
    sm = lambda v: torch.nn.functional.conv1d(torch.nn.functional.pad(v.view(1, 1, -1), (win // 2, win - 1 - win // 2), mode="replicate"), k).view(-1)
    for _ in range(iters):
        E = Rb @ (Rs @ D).transpose(-1, -2)
        H = Ry(torch.atan2(sm((E[..., 0, 2] - E[..., 2, 0]).sum(1)), sm((E[..., 0, 0] + E[..., 2, 2]).sum(1))))
        D = proj(((H.unsqueeze(1) @ Rs).transpose(-1, -2) @ Rb).sum(0))
    return D, H, ang(Rb.transpose(-1, -2) @ H.unsqueeze(1) @ Rs @ D)


def global_of(Pl):
    """(T, 24, 3, 3) local -> global rotations."""
    G = [Pl[:, 0]]
    for i in range(1, 24):
        G.append(G[PARENT[i]] @ Pl[:, i])
    return torch.stack(G, 1)


def local_of(G):
    return torch.stack([G[:, 0]] + [G[:, PARENT[i]].transpose(-1, -2) @ G[:, i] for i in range(1, 24)], 1)


def repair(q, fa):
    """Packet-loss gaps: the suit's software fills a gap by blending the samples before and after it linearly; when the two
    quaternions have opposite signs the blend runs through zero (norm 1 -> 0 -> 1 over about 12 frames) and the free
    acceleration computed from it is wrong (-g at the middle).  Such runs are refilled from their good neighbours: quaternions
    blended on the same hemisphere and normalised, accelerations interpolated.  q (T,S,4), fa (T,S,3) -> repaired, bad share (S,)."""
    T = len(q); good = (np.linalg.norm(q, axis=-1) - 1).__abs__() < 1e-3; i = np.arange(T); share = 1 - good.mean(0)
    for k in range(q.shape[1]):
        g = good[:, k]
        if g.all() or not g.any():
            continue
        prev = np.maximum.accumulate(np.where(g, i, -1)); nxt = np.minimum.accumulate(np.where(g, i, T)[::-1])[::-1]
        b = np.where(~g)[0]; pb, nb = prev[b], nxt[b]; pb = np.where(pb < 0, nb, pb); nb = np.where(nb >= T, pb, nb)
        w = np.where(nb > pb, (b - pb) / np.maximum(nb - pb, 1), 0.0)[:, None].astype(np.float32)
        q0, q1 = q[pb, k], q[nb, k]; q1 = np.where((q0 * q1).sum(-1, keepdims=True) < 0, -q1, q1); qq = q0 * (1 - w) + q1 * w
        q[b, k] = qq / np.linalg.norm(qq, axis=-1, keepdims=True); fa[b, k] = fa[pb, k] * (1 - w) + fa[nb, k] * w
    return q, fa, share


def align(tx, ts, f):
    """Label frame of each tracker frame f, by timestamp.  The suit samples at a steady 240 Hz, but its timestamps carry
    clock-sync jitter and the odd garbage value, and either stream can miss a few frames, so: tracker time is its frame
    number plus a slowly varying clock offset (block medians, interpolated), the nearest label frame is looked up, and the
    index offset is median-filtered over half a second so that it only changes where frames are really missing.
    Returns label index per f, a mask of the frames that have a label, and the median remaining time gap (us)."""
    i = np.arange(len(tx)); dt = 1e6 / 240; r = tx - i * dt; nb = max(len(tx) // 240, 2); e = np.linspace(0, len(tx), nb + 1).astype(int)
    tc = np.interp(i, (e[:-1] + e[1:]) / 2, np.array([np.median(r[a:b]) for a, b in zip(e[:-1], e[1:])])) + i * dt
    jj = np.clip(np.searchsorted(ts, tc[f]), 1, len(ts) - 1); jj = np.where(np.abs(ts[jj - 1] - tc[f]) < np.abs(ts[jj] - tc[f]), jj - 1, jj)
    w = 31; m = np.pad(f - jj, (w // 2, w // 2), mode="edge"); j = f - np.median(np.lib.stride_tricks.sliding_window_view(m, w), axis=1).round().astype(np.int64)
    gap = np.abs(ts[np.clip(j, 0, len(ts) - 1)] - tc[f]); ok = (j >= 0) & (j < len(ts)) & (gap < 8000)
    return j, ok, (float(np.median(gap[ok])) if ok.any() else 1e9)


def tri(x, n=4):
    """Triangular smoothing of half-width n frames: what the wide central difference of the synthetic acceleration does."""
    k = torch.tensor([(n - abs(i)) / n ** 2 for i in range(-n, n + 1)], dtype=x.dtype, device=x.device).view(1, 1, -1)
    return torch.nn.functional.conv1d(x.reshape(len(x), -1).T.unsqueeze(1), k, padding=n).squeeze(1).T.reshape(x.shape)


def corr(a, b):
    a = a - a.mean(0); b = b - b.mean(0)
    return float((a * b).sum() / (a.pow(2).sum().sqrt() * b.pow(2).sum().sqrt()).clamp(min=1e-9))


def convert(name, raw, body, fix, dev):
    x = np.load(raw / "xsens" / f"{name}.npz"); s = np.load(raw / "smpl" / f"{name}.npz")
    tx, ts = x["timestamps_us"].astype(np.float64), s["timestamps"].astype(np.float64); N = len(ts)
    if N < 2400 or len(tx) < 2400:
        return None, {"skip": "short", "frames_smpl": int(N), "frames_xsens": int(len(tx))}
    if (np.diff(ts) <= 0).any():
        return None, {"skip": "label timestamps not increasing"}
    f = x["segment_index"]; j, ok, err = align(tx, ts, f); keep = ok & (f >= 2) & (f <= len(tx) - 3)   # 60 fps: the frames the skeleton was kept at
    w = np.where(keep)[0]; nolabel = float(1 - keep[w[0]:w[-1] + 1].mean()) if len(w) else 1.0     # share of frames inside the labelled span that have no label
    f = f[keep]; j = j[keep]; k = int(np.median(f - j)) if len(f) else 0
    if len(f) < 600:
        return None, {"skip": "less than 10 s of frames with a label", "median_gap_us": err}
    q = x["sensor_qWXYZ"].reshape(len(tx), 17, 4)[:, SENSOR].copy(); fa = x["sensor_freeAcceleration"].reshape(len(tx), 17, 3)[:, SENSOR].copy()
    if not (np.isfinite(q).all() and np.isfinite(fa).all()):
        return None, {"skip": "non-finite tracker data"}
    q, fa, bad = repair(q, fa)
    if bad.max() > 0.1:
        return None, {"skip": "a tracker has more than 10 % invalid frames", "bad_pct": [float(v * 100) for v in bad]}
    shape = torch.from_numpy(s["betas"][0]).float(); W = XB.double()
    # trackers in the suit's world turned y-up; acceleration averaged over four 240 Hz samples centred on the frame
    Rs = W @ q2m(torch.from_numpy(q[f]).double()); fd = torch.from_numpy(fa).double()
    acc = (((0.5 * fd[f - 2] + fd[f - 1] + fd[f] + fd[f + 1] + 0.5 * fd[f + 2]) / 4) @ W.T).float()
    # labels A: the dataset's SMPL fit
    aa = torch.from_numpy(np.concatenate([s["global_orient"], s["body_pose"]], 1)[j]).float().to(dev).view(-1, 24, 3)
    Pa = M.axis_angle_to_rotation_matrix(aa.reshape(-1, 3)).view(-1, 24, 3, 3).cpu(); Pa[:, 0] = A @ Pa[:, 0]; Ga = global_of(Pa.double())
    # labels B: straight from the suit's skeleton (as DIP-IMU's labels were made from its trackers): every SMPL joint turns as
    # its Xsens segment does from the T-pose; one constant per joint and sequence then puts them on the SMPL fit's convention
    # (so that on average they agree with labels A, while frame by frame they follow the suit).
    Rg = q2m(torch.from_numpy(x["segment_qWXYZ"][keep]).double().view(-1, 23, 4)); Tp = q2m(torch.from_numpy(x["tpose_segment_qWXYZ"]).double().view(23, 4))
    Gd = (W @ Rg @ Tp.transpose(-1, -2) @ W.T)[:, SEG_OF_JOINT]
    Cj, Hl, rl = fit_heading(Ga, Gd); Gb = Gd @ (Cj if CBAR is None else CBAR); Pb = local_of(Gb).float(); Pb[:, 22:] = Pa[:, 22:]      # CBAR: one constant for everybody (--bar_const)
    Hl32 = Hl.float()
    if fix is not None:
        Pa = fix[1] @ Pa @ fix[0]; Pb = fix[1] @ Pb @ fix[0]
    trans = {"fit": torch.from_numpy(s["transl"][j]).float() @ A.T,                                # the SMPL fit's root, in its own world
             "dir": torch.from_numpy(x["segment_tXYZ"][keep][:, :3]).float() @ XB.T}                 # the suit's pelvis, in the suit's world (as the dir labels)
    out = {}; st = {"frames": int(len(f)), "hours": len(f) / 216000, "k": k, "k_range": [int((f - j).min()), int((f - j).max())], "median_gap_us": err, "no_label_pct": nolabel * 100, "bad_pct": [float(v * 100) for v in bad],
                    "label_const_deg": [float(v) for v in ang(Cj)], "label_gap_median": [float(v) for v in rl.median(0).values], "acc_rms_real": [float(v) for v in acc.pow(2).sum(-1).mean(0).sqrt()],
                    "acc_free_mean": [float(v) for v in fd.mean((0, 1))]}
    for tag, Pl in (("fit", Pa), ("dir", Pb)):
        pose = M.rotation_matrix_to_axis_angle(Pl.reshape(-1, 3, 3)).view(-1, 24, 3); tran = trans[tag]
        Rb, vert = P.fk_sensors(body, pose, shape, tran, dev)                                    # label bones (T, 6, 3, 3), sensor vertices (T, 6, 3)
        D, H, res = fit_heading(Rb.double(), Rs); ori = (Rs @ D).float(); D_ = dict(pose=[pose], tran=[tran], shape=[shape], names=[name], fps=60)
        out[tag] = dict(acc=[acc], ori=[ori], **D_)
        rel = ang((Rb[:, 5:].transpose(-1, -2) @ Rb[:, :5]).transpose(-1, -2) @ (ori[:, 5:].transpose(-1, -2) @ ori[:, :5]))
        st[tag] = {"offset_deg": [float(v) for v in ang(D)], "res_median": [float(v) for v in res.median(0).values], "res_p90": [float(v) for v in res.quantile(0.9, dim=0)],
                   "rel_pelvis_median": [float(v) for v in rel.median(0).values], "heading_range_deg": float(torch.rad2deg(torch.atan2(H[:, 0, 2], H[:, 0, 0])).max() - torch.rad2deg(torch.atan2(H[:, 0, 2], H[:, 0, 0])).min())}
        if tag == "fit":                                                                         # the control: sensors synthesised from the same labels
            acc_syn = P.syn_acc(vert); out["syn"] = dict(acc=[acc_syn], ori=[Rb], **D_)
            asm = tri((H.unsqueeze(1) @ acc.double().unsqueeze(-1)).squeeze(-1)); lags = {l: corr(asm[20 + l:len(asm) - 20 + l].flatten(1), acc_syn[20:-20].double().flatten(1)) for l in range(-4, 5)}
            st["acc_corr"] = [corr(asm[20:-20, i], acc_syn[20:-20, i].double()) for i in range(6)]; st["acc_rms_real_smoothed"] = [float(v) for v in asm.pow(2).sum(-1).mean(0).sqrt()]
            st["acc_rms_syn"] = [float(v) for v in acc_syn.pow(2).sum(-1).mean(0).sqrt()]; st["best_lag_frames"] = int(max(lags, key=lags.get)); st["lag_corr"] = {str(l): round(v, 4) for l, v in lags.items()}
        else:                                                                                    # the control of the dir labels: sensors synthesised from them (same world as the trackers)
            acc_d = P.syn_acc(vert); out["dsyn"] = dict(acc=[acc_d], ori=[Rb], **D_); asm = tri(acc.double())
            st["acc_corr_dir"] = [corr(asm[20:-20, i], acc_d[20:-20, i].double()) for i in range(6)]; st["acc_rms_syn_dir"] = [float(v) for v in acc_d.pow(2).sum(-1).mean(0).sqrt()]
    return out, st


def save(obj, path):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}"); torch.save(obj, tmp); os.replace(tmp, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True); ap.add_argument("--label_fix", default=""); ap.add_argument("--fix_key", default="nymeria")
    ap.add_argument("--check", type=int, default=0, help="print the fit quality of the first N sequences and write nothing"); ap.add_argument("--follow", default="", help="fetch log: keep converting until it says the xsens stage is done")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--bar_const", default="", help="json of xsens_mvnx_convert.py consts: write only <out>/nymeria_xbar, the measured set whose labels use the mean per-joint constants "
                    "(as the public Xsens sets have to) instead of the constants fitted per sequence; only for the sequences kept in nymeria_xdir")
    a = ap.parse_args()
    if a.bar_const:
        CBAR = torch.tensor(json.loads(Path(a.bar_const).read_text())["C"], dtype=torch.float64)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"); raw, out = Path(a.raw), Path(a.out); body = P.ParametricModel(str(P.SMPL), device=dev)
    fix = P.label_fix_of(a.label_fix, a.fix_key) if a.label_fix else None; pi, pn = (int(v) for v in a.part.split("/"))
    SETS = {"fit": "nymeria_xsens", "syn": "nymeria_xsyn", "dir": "nymeria_xdir", "dsyn": "nymeria_xdsyn"} if CBAR is None else {"dir": "nymeria_xbar"}
    SD = out / ("nymeria_xsens" if CBAR is None else "nymeria_xbar") / "_stats"
    for d in (("nymeria_xsens/_stats", "nymeria_xsyn", "nymeria_xdir", "nymeria_xdsyn") if CBAR is None else ("nymeria_xbar/_stats",)):
        (out / d).mkdir(parents=True, exist_ok=True)
    done = 0; hours = 0.0; t0 = time.time()
    while True:
        over = bool(a.follow) and Path(a.follow).exists() and "STAGE xsens DONE" in Path(a.follow).read_text(errors="replace")
        names = sorted(f.stem for f in (raw / "xsens").glob("*.npz") if (raw / "smpl" / f.name).exists()); names = [n for n in names if int.from_bytes(n.encode()[-6:], "big") % pn == pi]
        if CBAR is not None:
            names = [n for n in names if (out / "nymeria_xdir" / f"{n}.pt").exists()]
        todo = [n for n in names if not (SD / f"{n}.json").exists()]
        if a.check:
            todo = names[:a.check]
        for n in todo:
            try:
                res, st = convert(n, raw, body, fix, dev)
            except Exception as e:
                res, st = None, {"skip": f"{type(e).__name__}: {e}"[:300]}
            if a.check:
                rnd = lambda v: [round(u, 2) for u in v] if isinstance(v, list) else ({k2: rnd(v2) for k2, v2 in v.items()} if isinstance(v, dict) else (round(v, 3) if isinstance(v, float) else v))
                print(n, json.dumps(rnd(st)), flush=True); continue
            if res is not None:
                # the SMPL-fit sets need the fit's frames matched to the trackers': where the timestamps are too broken for that the
                # measured acceleration no longer follows the one synthesised from the fit, and only the suit-skeleton sets are written
                st["fit_ok"] = bool(np.mean(st["acc_corr"]) > 0.3)
                for tag, folder in SETS.items():
                    if st["fit_ok"] or tag in ("dir", "dsyn"):
                        save(res[tag], out / folder / f"{n}.pt")
                done += 1; hours += st["hours"]
            (SD / f"{n}.json").write_text(json.dumps(st))
            print(f"{n}: " + (f"skipped ({st['skip']})" if res is None else f"{st['hours'] * 60:.1f} min, tracker vs label bone (median deg): SMPL fit {np.mean(st['fit']['res_median']):.1f}, suit skeleton {np.mean(st['dir']['res_median']):.1f}, acc corr fit {np.mean(st['acc_corr']):.2f} skeleton {np.mean(st['acc_corr_dir']):.2f}" + ("" if st["fit_ok"] else " (fit sets not written)"))
                  + f" | {done} written, {hours:.1f} h, {(time.time() - t0) / max(done, 1):.1f} s each", flush=True)
        if a.check or not a.follow or (over and not todo):
            break
        time.sleep(60)
    print("NYMERIA XSENS CONVERT DONE", flush=True)
