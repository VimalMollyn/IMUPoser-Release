r"""RoMo-SMPL probe: is it useful as IMU-synthesis training data, and how does it compare with MotionGV/Nymeria?

  A. metadata of the given parquet shards: clip durations (-> total hours), taxonomy mix, captions, betas
  B. a RoMo sample pushed through OUR synthesis path (30 fps SMPL -> 60 fps -> 6 virtual IMUs -> 25 fps)
  C. the same per-sequence diagnostics as diplike_select.py (dist / div / acc95 / static) + spike fraction, wrist
     jerk, forearm twist and wrist articulation, for RoMo and for reference sets read from the packed shards

  uv run --with pyarrow python -I romo_probe.py --parquet <train shard> [--meta_parquet <more shards>] --out <stem>
"""
import argparse, csv, json, random, time
from pathlib import Path
import numpy as np
import torch
import pyarrow.parquet as pq
import pyarrow.compute as pc

from imuposer.config import Config
from imuposer.smpl.parametricModel import ParametricModel
from imuposer import math as M
from imuposer.math.angular import axis_angle_to_rotation_matrix
from imuposer.datasets.synth_imu import synthesize_sequences, amass_dir_to_25fps, resample_linear, resample_pose_aa, _skeleton
from imuposer.datasets.soma_retarget import imu_from_pose

FPS = 25
SH = Path("/home/vimal/imuposer_data/shards_processed_imuposer_25fps")
EVAL = Path("/home/vimal/imuposer_data/processed_imuposer_25fps/imuposer_all.pt")
ARM = [18, 19, 20, 21]          # L/R elbow, L/R wrist (SMPL-24)


def chordal_mean(R):            # (N,J,3,3) -> (J,3,3)   (same as diplike_select._chordal_mean)
    Mm = R.mean(0)
    U, _, Vt = torch.linalg.svd(Mm)
    d = torch.sign(torch.det(U @ Vt))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    return U @ D @ Vt


def ang(Ra, Rb):                # degrees
    tr = (Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.rad2deg(torch.acos(((tr - 1) / 2).clamp(-1, 1)))


def twist_x(R):                 # (...,3,3) -> twist angle (rad) about the bone (x) axis: 2*atan2(qx, qw)
    tr = R.diagonal(dim1=-2, dim2=-1).sum(-1)
    return 2 * torch.atan2(R[..., 2, 1] - R[..., 1, 2], 1 + tr)


def circ_std_deg(a):            # (L,K) rad -> (K,) deg, std of the wrapped deviation from the circular mean
    mu = torch.atan2(torch.sin(a).mean(0), torch.cos(a).mean(0))
    d = torch.atan2(torch.sin(a - mu), torch.cos(a - mu))
    return torch.rad2deg(d.std(0))


WIN = 100                       # 4 s at 25 fps: every within-sequence measure uses one random window of this length


def seq_row(R, acc, ref_dip, ref_imu, ori=None, rng=None, wrists=(0, 1), full_acc=True):
    """R (L,24,3,3) local rotmats (device), acc (L,>=5,3) / ori (L,>=5,3,3) at 25 fps or None -> dict of diagnostics.
    Sequences shorter than WIN return None; longer ones are cropped to one random WIN-frame window."""
    L = R.shape[0]
    if L < WIN:
        return None
    s0 = rng.randrange(0, L - WIN + 1) if rng is not None else 0
    R = R[s0:s0 + WIN]
    acc = acc[s0:s0 + WIN] if acc is not None else None
    ori = ori[s0:s0 + WIN] if ori is not None else None
    Rn = R[:, 1:]
    mean = chordal_mean(Rn)
    tw = circ_std_deg(twist_x(R[:, ARM]))
    Rw = R[:, 20:22]
    eye = torch.eye(3, device=R.device)
    row = dict(frames=R.shape[0],
               dist_dip=ang(mean, ref_dip).mean().item(), dist_imu=ang(mean, ref_imu).mean().item(),
               div=ang(Rn, mean.unsqueeze(0)).mean().item(),
               elbow_twist=tw[:2].mean().item(), wrist_twist=tw[2:].mean().item(),
               wrist_div=ang(Rw, chordal_mean(Rw).unsqueeze(0)).mean().item(),
               wrist_mag=ang(Rw, eye).mean().item())
    if acc is not None:
        a = torch.as_tensor(np.asarray(acc), dtype=torch.float32)
        if full_acc:                                             # the diplike_select definitions (5 worn sensors)
            n = a[:, :5].norm(dim=-1).amax(1)
            row.update(acc95=float(torch.quantile(n, 0.95)), static=float((n < 0.5).float().mean()),
                       spike50=float((n > 50).float().mean()))
        w = a[:, list(wrists)]                                   # (WIN,2,3) wrist sensors only
        wn = w.norm(dim=-1)
        X = torch.fft.rfft(w - w.mean(0, keepdim=True), dim=0).abs() ** 2
        f = torch.fft.rfftfreq(WIN, 1.0 / FPS)
        row.update(w_acc_med=float(wn.median()), w_acc95=float(torch.quantile(wn.flatten(), 0.95)),
                   w_jerk=float((w[1:] - w[:-1]).norm(dim=-1).mean() * FPS),
                   w_acc_hf=float(X[f > 6].sum() / X[f > 0].sum().clamp_min(1e-12)))
    if ori is not None:
        o = torch.as_tensor(np.asarray(ori), dtype=torch.float32)[:, list(wrists)]      # (WIN,2,3,3)
        d = o[:-1].transpose(-1, -2) @ o[1:]
        dd = d[:-1].transpose(-1, -2) @ d[1:]
        row.update(w_angvel=float(ang(d, torch.eye(3)).mean() * FPS), w_angacc=float(ang(dd, torch.eye(3)).mean() * FPS * FPS))
    return row


def shard_seqs(dirs, n_dirs, n_per, rng, min_len=50):
    for d in rng.sample(dirs, min(n_dirs, len(dirs))):
        meta = json.loads((d / "meta.json").read_text())
        F, lens = meta["n_frames"], meta["seq_lens"]
        offs = np.concatenate([[0], np.cumsum(lens)])
        pose = np.memmap(d / "pose_aa.f32", dtype=np.float32, mode="r", shape=(F, 24, 3))
        acc = np.memmap(d / "acc.f32", dtype=np.float32, mode="r", shape=(F, 5, 3))
        ori = np.memmap(d / "ori.f32", dtype=np.float32, mode="r", shape=(F, 5, 3, 3))
        idx = [i for i, L in enumerate(lens) if L >= min_len]
        for si in rng.sample(idx, min(n_per, len(idx))):
            b, L = int(offs[si]), int(lens[si])
            L = min(L, 3000)                                    # cap very long (Nymeria) sequences at 2 min
            yield np.array(pose[b:b + L], copy=True), np.array(acc[b:b + L], copy=True), np.array(ori[b:b + L], copy=True)


def ref_mean_from(rows_means, lens, dev):                       # weighted mean of per-seq means -> SO(3) (as the tool)
    w = torch.tensor(lens, dtype=torch.float32, device=dev)
    Ms = torch.stack(rows_means)
    return chordal_mean((Ms * (w / w.sum()).view(-1, 1, 1, 1)) * len(rows_means))


def list_col(tbl, name, j, width):
    v = tbl.column(name)[j].values                               # ListArray of frames
    return v.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, width)


def summarize(rows, keys):
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r and np.isfinite(r[k])])
        out[k] = float(np.median(v)) if len(v) else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, help="shard used for the synthesis sample (B)")
    ap.add_argument("--meta_parquet", default="", help="comma list of extra shards for the metadata pass (A)")
    ap.add_argument("--n", type=int, default=1500, help="RoMo clips to synthesize")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed); t0 = time.time()
    dev = torch.device("cuda:0")
    torch.set_num_threads(4)

    # ---------------- A. metadata ----------------
    paths = [a.parquet] + [p for p in a.meta_parquet.split(",") if p]
    meta_rows = []
    for p in paths:
        pf = pq.ParquetFile(p)
        if p == a.parquet:
            print(f"[schema] {pf.schema_arrow}\n[file] rows {pf.metadata.num_rows}, row groups {pf.metadata.num_row_groups}", flush=True)
        for g in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(g, columns=["sample_id", "split", "fps", "smpl_transl", "taxonomy_category",
                                              "taxonomy_subcategory", "taxonomy_atomic_action", "caption_l0", "caption_l2"])
            T = pc.list_value_length(t.column("smpl_transl")).to_pylist()
            cols = {c: t.column(c).to_pylist() for c in t.column_names if c != "smpl_transl"}
            for i in range(t.num_rows):
                meta_rows.append(dict(T=T[i], **{c: cols[c][i] for c in cols}))
    dur = np.array([r["T"] / float(r["fps"] or 30) for r in meta_rows])
    fpss = sorted({r["fps"] for r in meta_rows})
    print(f"\n=== A. METADATA ({len(meta_rows)} clips from {len(paths)} shard(s)) ===")
    print(f"fps values: {fpss}")
    print(f"duration s: mean {dur.mean():.2f} | median {np.median(dur):.2f} | p5 {np.quantile(dur,.05):.2f} | p95 {np.quantile(dur,.95):.2f} | min {dur.min():.2f} | max {dur.max():.2f}")
    print(f"hours in these shards: {dur.sum()/3600:.2f} -> extrapolated to 813,931 clips: {dur.mean()*813931/3600:.0f} h")
    for lo, hi in [(0, 2), (2, 4), (4, 6), (6, 10), (10, 20), (20, 1e9)]:
        m = (dur >= lo) & (dur < hi)
        print(f"   {lo:>3}-{hi if hi < 1e8 else 'inf':<4} s: {m.mean()*100:5.1f} % of clips, {dur[m].sum()/dur.sum()*100:5.1f} % of time")
    for lvl in ("taxonomy_category", "taxonomy_subcategory"):
        agg = {}
        for r, d in zip(meta_rows, dur):
            k = r[lvl]; c = agg.setdefault(k, [0, 0.0]); c[0] += 1; c[1] += d
        print(f"\n{lvl}: {len(agg)} distinct")
        for k, (n, s) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:(40 if lvl.endswith('category') and not lvl.endswith('subcategory') else 45)]:
            print(f"   {str(k)[:58]:58s} {n:6d} clips {s/dur.sum()*100:5.1f} % of time")
    print(f"\ntaxonomy_atomic_action: {len({r['taxonomy_atomic_action'] for r in meta_rows})} distinct")
    print("sample captions:")
    for r in rng.sample(meta_rows, 8):
        print(f"   [{r['taxonomy_category']} / {r['taxonomy_subcategory']} / {r['taxonomy_atomic_action']}] l0={r['caption_l0']!r} | l2={str(r['caption_l2'])[:150]!r}")

    # ---------------- references ----------------
    cfg = Config(project_root_dir=str(Path("/media/vimal/T7_2TB/CHI23/IMUPoser-Release/.claude/worktrees/newdata")), device="0", mkdir=False)
    bm = ParametricModel(cfg.og_smpl_model_path, device=dev)

    def to_R(aa):               # (L,24,3) numpy -> (L,24,3,3) device
        p = torch.from_numpy(aa).to(dev)
        return axis_angle_to_rotation_matrix(p.reshape(-1, 3)).view(-1, 24, 3, 3)

    dip = list(shard_seqs([SH / "dip_train"], 1, 10 ** 6, rng, min_len=1))
    ref_dip = ref_mean_from([chordal_mean(to_R(p)[:, 1:]) for p, _, _ in dip], [p.shape[0] for p, _, _ in dip], dev)
    ev = torch.load(EVAL, weights_only=False)
    ev_R = [x.float().to(dev) for x in ev["pose"]]
    ref_imu = ref_mean_from([chordal_mean(R[:, 1:]) for R in ev_R], [R.shape[0] for R in ev_R], dev)
    print(f"\n[refs] DIP-train mean pose vs IMUPoser-dataset mean pose: {ang(ref_dip, ref_imu).mean().item():.1f} deg apart", flush=True)

    groups = {}
    def keep(rows): return [r for r in rows if r is not None]
    ea = torch.cat([x.float()[:, [0, 1, 3]].norm(dim=-1) for x in ev["acc"]])
    print(f"[test set REAL IMU] |acc| lw/rw/rp: median {ea.median(0).values.numpy().round(2)}, p95 {torch.quantile(ea[::5], .95, dim=0).numpy().round(2)} m/s^2 "
          f"(sequence length median {np.median([x.shape[0] for x in ev['pose']]):.0f} frames)")
    # 3 windows per test recording (they average 25 s); wrist metrics from the REAL watch signals
    groups["IMUPoser TEST SET (REAL IMU + MoSh pose)"] = keep([seq_row(R, a_, ref_dip, ref_imu, ori=o_, rng=rng, full_acc=False)
                                                       for R, a_, o_ in zip(ev_R, ev["acc"], ev["ori"]) for _ in range(3)])
    groups["DIP-train"] = keep([seq_row(to_R(p), acc, ref_dip, ref_imu, ori=o, rng=rng) for p, acc, o in dip for _ in range(8)])
    for label, pref, nd, npd in [("Nymeria (XSens, in control)", "Nymeria_", 24, 20), ("AMASS CMU (in control)", "CMU", 1, 400),
                                 ("MotionMillion mocap (MM_)", "MM_", 24, 20), ("MotionGV filtered (MGV_)", "MGV_", 30, 16),
                                 ("MotionGV raw (MGVRAW_)", "MGVRAW_", 30, 16)]:
        dirs = sorted(d for d in SH.iterdir() if d.is_dir() and (d.name.startswith(pref) if pref.endswith("_") else d.name == pref) and (d / "meta.json").exists())
        hours = sum(json.loads((d / "meta.json").read_text())["n_frames"] for d in dirs) / FPS / 3600
        rows = keep([seq_row(to_R(p), acc, ref_dip, ref_imu, ori=o, rng=rng) for p, acc, o in shard_seqs(dirs, nd, npd, rng, min_len=WIN)])
        groups[f"{label} [{hours:.0f} h]"] = rows
        print(f"[ref] {label}: {len(dirs)} shard dirs, {hours:.0f} h, sampled {len(rows)} seqs ({time.time()-t0:.0f}s)", flush=True)

    # ---------------- B. RoMo sample through our synthesis path ----------------
    pf = pq.ParquetFile(a.parquet)
    clips = []
    for g in range(pf.metadata.num_row_groups):
        clips += [(g, j) for j in range(pf.metadata.row_group(g).num_rows)]
    rng.shuffle(clips); clips = sorted(clips[:a.n])
    seqs, info, nbad, betas_stats = [], [], 0, []
    cur_g, t = -1, None
    for g, j in clips:
        if g != cur_g:
            t = pf.read_row_group(g); cur_g = g
        go = list_col(t, "smpl_global_orient", j, 3); bp = list_col(t, "smpl_body_pose", j, 63); tr = list_col(t, "smpl_transl", j, 3)
        be = list_col(t, "smpl_betas", j, 10) if len(t.column("smpl_betas")[j].values) else np.zeros((1, 10), np.float32)
        T = go.shape[0]
        if T < 30 or bp.shape[0] != T or tr.shape[0] != T or not (np.isfinite(go).all() and np.isfinite(bp).all() and np.isfinite(tr).all()):
            nbad += 1; continue
        betas_stats.append((be.shape[0], float(np.abs(be).mean()), float(be.std(0).mean()) if be.shape[0] > 1 else 0.0, be.mean(0)))
        aa = np.concatenate([go[:, None], bp.reshape(T, 21, 3), np.zeros((T, 2, 3), np.float32)], 1)
        seqs.append((torch.from_numpy(aa), torch.from_numpy(tr)))
        info.append(dict(sample_id=t.column("sample_id")[j].as_py(), cat=t.column("taxonomy_category")[j].as_py(),
                         sub=t.column("taxonomy_subcategory")[j].as_py(), dur=T / 30.0))
    print(f"\n=== B. RoMo SYNTHESIS SAMPLE: {len(seqs)} clips ({nbad} rejected) ===")
    bT = np.array([b[0] for b in betas_stats]); bmean = np.stack([b[3] for b in betas_stats])
    print(f"betas: rows/clip median {np.median(bT):.0f} (per-frame if == T), |beta| mean {np.mean([b[1] for b in betas_stats]):.3f}, "
          f"within-clip std {np.mean([b[2] for b in betas_stats]):.4f}, across-clip std of beta[0..2] {bmean.std(0)[:3].round(3)}")

    # up axis: head-above-pelvis direction from FK joints of the raw (unrotated) sequences
    skel = _skeleton(bm, dev)
    ups, floors = [], []
    with torch.no_grad():
        for aa, tr in seqs[:300]:
            P, _, _ = imu_from_pose(skel, aa.to(dev), tr.to(dev), 30.0)
            u = P[:, 15] - P[:, 0]
            ups.append((u / u.norm(dim=-1, keepdim=True)).mean(0).cpu().numpy())
            floors.append(P[:, [10, 11]].amin(dim=(0, 1)).cpu().numpy())
    up = np.mean(ups, 0); floors = np.array(floors)
    print(f"mean head-above-pelvis direction (x,y,z): {up.round(3)} | per-clip lowest-foot coordinate: mean {floors.mean(0).round(3)}, std {floors.std(0).round(3)}")
    ax = int(np.argmax(np.abs(up))); sgn = float(np.sign(up[ax]))
    if ax == 1 and sgn > 0:
        Rfix = torch.eye(3)
    elif ax == 1:
        Rfix = torch.diag(torch.tensor([1., -1., -1.]))                    # y-down -> y-up (rotate 180 deg about x)
    elif ax == 2:
        Rfix = torch.tensor([[1, 0, 0], [0, 0, 1], [0, -1, 0.]]) if sgn > 0 else torch.tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])
    else:
        Rfix = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1.]]) if sgn > 0 else torch.tensor([[0, 1, 0], [-1, 0, 0], [0, 0, 1.]])
    print(f"up axis = {'+' if sgn > 0 else '-'}{'xyz'[ax]} -> rotation applied to reach y-up:\n{Rfix.numpy()}")

    buf = []
    for aa, tr in seqs:
        aa = aa.clone()
        if not torch.equal(Rfix, torch.eye(3)):
            aa[:, 0] = M.rotation_matrix_to_axis_angle(Rfix.unsqueeze(0).matmul(M.axis_angle_to_rotation_matrix(aa[:, 0])))
            tr = Rfix.matmul(tr.unsqueeze(-1)).squeeze(-1)
        aa60 = resample_pose_aa(aa.to(dev), 30.0, 60.0).cpu(); tr60 = resample_linear(tr, 30.0, 60.0)
        buf.append((aa60, tr60, torch.zeros(10)))
    out = synthesize_sequences(buf, bm, dev)
    a60 = torch.cat([v[:, :5].norm(dim=-1).amax(1) for v in out["vacc"]])
    print(f"60 fps raw synthetic |acc| (max over 5 sensors): median {a60.median():.2f}, p95 {torch.quantile(a60[::7], .95):.1f}, p99.9 {torch.quantile(a60[::7], .999):.0f}, "
          f"max {a60.max():.0f} m/s^2 | frames > 50: {(a60 > 50).float().mean()*100:.3f} % | clips with any frame > 120: {np.mean([float(v[:, :5].norm(dim=-1).max()) > 120 for v in out['vacc']])*100:.1f} %")
    fd = amass_dir_to_25fps(out, device=dev)
    rrows = []
    L25 = np.array([R.shape[0] for R in fd["pose"]])
    print(f"25 fps clip length: >= {WIN} frames: {np.mean(L25 >= WIN)*100:.1f} % of clips / {L25[L25 >= WIN].sum()/L25.sum()*100:.1f} % of time | "
          f">= 125 (full training window): {np.mean(L25 >= 125)*100:.1f} % of clips / {L25[L25 >= 125].sum()/L25.sum()*100:.1f} % of time")
    a25 = torch.cat([x[:, :5].norm(dim=-1).amax(1) for x in fd["acc"]])
    print(f"25 fps (training-format) |acc| max over 5 sensors: frames > 50 m/s^2 = {(a25 > 50).float().mean()*100:.3f} % (rule of thumb: < 0.2 %), max {a25.max():.0f}")
    for R, acc, o, inf in zip(fd["pose"], fd["acc"], fd["ori"], info):
        r = seq_row(R.to(dev), acc, ref_dip, ref_imu, ori=o, rng=rng)
        if r is None: continue
        r.update(inf); rrows.append(r)
    groups[f"RoMo-SMPL sample [{len(rrows)} clips]"] = rrows

    # ---------------- C. table ----------------
    keys = ["dist_imu", "dist_dip", "div", "acc95", "static", "w_acc_med", "w_acc95", "w_jerk", "w_acc_hf", "w_angvel", "w_angacc", "elbow_twist", "wrist_twist", "wrist_div"]
    print(f"\n=== C. MEDIANS OVER ONE RANDOM {WIN}-FRAME (4 s) WINDOW PER SEQUENCE (25 fps; same definitions for every row) ===")
    print(f"{'dataset':42s} {'n':>5s} " + " ".join(f"{k:>11s}" for k in keys))
    summ = {}
    for g, rows in groups.items():
        s = summarize(rows, keys); summ[g] = dict(n=len(rows), **s)
        print(f"{g[:42]:42s} {len(rows):5d} " + " ".join(f"{s[k]:11.3f}" for k in keys))
    print("\nRoMo by taxonomy category (median; sorted by distance to the IMUPoser test-set mean pose):")
    cats = {}
    for r in rrows: cats.setdefault(r["cat"], []).append(r)
    print(f"{'category':42s} {'n':>5s} " + " ".join(f"{k:>11s}" for k in keys))
    for c, rows in sorted(cats.items(), key=lambda kv: np.median([r['dist_imu'] for r in kv[1]])):
        if len(rows) < 8: continue
        s = summarize(rows, keys)
        print(f"{str(c)[:42]:42s} {len(rows):5d} " + " ".join(f"{s[k]:11.3f}" for k in keys))
    dl = [r for r in rrows if r["dist_dip"] <= 20 and r["acc95"] <= 22 and r["div"] >= 4]
    print(f"\nour DIP-like rule (dist_dip<=20, acc95<=22, div>=4) keeps {len(dl)}/{len(rrows)} clips = "
          f"{sum(r['frames'] for r in dl)/max(1,sum(r['frames'] for r in rrows))*100:.1f} % of RoMo time")
    with open(a.out + "_romo_clips.csv", "w", newline="") as f:
        cols = ["sample_id", "cat", "sub", "dur", "frames"] + keys
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rrows)
    Path(a.out + "_summary.json").write_text(json.dumps(summ, indent=1))
    print(f"\ndone in {time.time()-t0:.0f}s -> {a.out}_summary.json, {a.out}_romo_clips.csv")


if __name__ == "__main__":
    main()
