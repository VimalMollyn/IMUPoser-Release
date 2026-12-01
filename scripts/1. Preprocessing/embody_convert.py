r"""
Embody 3D (Meta Codec Avatars, github.com/facebookresearch/embody-3d, arXiv 2510.16258; 500 h of multi-camera
SMPL-X tracking, 439 participants, 30 fps) -> synthetic IMU -> 25 fps shard-only training datasets
EMBODY_<CATEGORY>_<nnn> (about 3 h each).

WHAT THE ARCHIVES HOLD (embody_3d__20251016__<CATEGORY>_smplx.zip, members stored uncompressed, float64 .npy):
  <group>/<sequence name>--<start>-<end>/<SUBJECT id>/<feature>/<sequence name>--<start>-<end>.npy  with features
  smplx_mesh_global_orient (T,3), smplx_mesh_body_pose (T,63) = SMPL-X body joints 1..21, smplx_mesh_transl (T,3),
  smplx_mesh_betas (T,300, constant), hand poses, and  missing (T): 1 = good tracking, 0 = do not use.
Only global_orient / body_pose / transl / missing are read, directly from the zip (no extraction).  Every subject of
a multi-person capture is its own sequence.  Frames flagged missing split a sequence; pieces shorter than
--min_frames are dropped.  Tracking glitches that are not flagged show up as acceleration spikes in the synthesized
sensors: --cut_pad seconds either side of every frame above --max_acc are cut and the rest of the sequence is kept.  SMPL-X body joints 1..21 are used as SMPL joints 1..21 (the convention already used for
AMASS SMPL-H and RoMo); hands (22, 23) are identity; betas are ignored (neutral body: the mesh-free synthesis needs
betas = 0).  The world frame is brought to DIP y-up by --up (see `probe`, which measures the up axis and the units).

  probe    print layout, shapes, units and the up axis of one archive
           uv run python embody_convert.py probe <zip>
  convert  uv run python embody_convert.py convert --zips <dir> --gpu 0 [--only LOCOMOTION] [--part 0/2] [--up z]
<shard>/embody_index.json keeps sequence name, subject, first frame (30 fps, within the sequence) and length per kept
piece, so text annotations (10 s chunks keyed by absolute frame) and DATASET_KEEP rules can be joined later.
"""
import argparse, io, json, os, re, sys, time, zipfile
from pathlib import Path
import numpy as np
import torch

SHARD_ROOT = Path(os.environ.get("IMUPOSER_SHARD_DIR", "/home/vimal/imuposer_data/shards_processed_imuposer_25fps"))
SRC_FPS = 30.0
FEATS = ("smplx_mesh_global_orient", "smplx_mesh_body_pose", "smplx_mesh_transl", "missing")
# rotation taking the dataset's world frame to DIP y-up, by the dataset's up axis
UPS = {"y": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "z": [[1, 0, 0], [0, 0, 1], [0, -1, 0]], "-y": [[1, 0, 0], [0, -1, 0], [0, 0, -1]], "-z": [[1, 0, 0], [0, 0, -1], [0, 1, 0]]}


def index_zip(z):
    """{(sequence dir, subject): {feature: member name}} for the features we read"""
    idx = {}
    for n in z.namelist():
        if not n.endswith(".npy"): continue
        p = n.split("/")
        if len(p) < 4 or p[-2] not in FEATS: continue
        idx.setdefault(("/".join(p[:-3]), p[-3]), {})[p[-2]] = n
    return idx


def load(z, name):
    with z.open(name) as f:
        return np.load(io.BytesIO(f.read()))


def segments(ok, min_len):
    """contiguous runs of True at least min_len long -> [(start, end)]"""
    out, s = [], None
    for i, v in enumerate(np.append(ok, False)):
        if v and s is None: s = i
        elif not v and s is not None:
            if i - s >= min_len: out.append((s, i))
            s = None
    return out


def rotvec_to_mat(v):
    from scipy.spatial.transform import Rotation as R
    return R.from_rotvec(v).as_matrix()


def probe(a):
    z = zipfile.ZipFile(a.zip); idx = index_zip(z); keys = sorted(idx)
    feats = sorted({f for v in idx.values() for f in v}); allf = sorted({n.split("/")[-2] for n in z.namelist() if n.endswith(".npy")})
    print(f"{Path(a.zip).name}: {len(z.namelist())} members, {len(keys)} (sequence, subject) pairs; features present: {allf}")
    print("groups:", sorted({k[0].split('/')[0] for k in keys}))
    ups, heights, tot, good, lens = [], [], 0, 0, []
    for k in keys[:: max(1, len(keys) // 60)]:
        m = idx[k]
        if not all(f in m for f in FEATS[:3]): print("  incomplete:", k, sorted(m)); continue
        go, bp, tr = (load(z, m[f]) for f in FEATS[:3]); ms = load(z, m["missing"]).reshape(-1) if "missing" in m else np.ones(len(go))
        if not lens: print(f"  example {k[0][-70:]} / {k[1]}: global_orient {go.shape} {go.dtype}, body_pose {bp.shape}, transl {tr.shape}, missing {ms.shape} {ms.dtype}")
        Rr = rotvec_to_mat(go[::30].reshape(-1, 3)); ups.append(Rr[:, :, 1].mean(0)); heights.append(tr[::30].mean(0)); tot += len(go); good += int((ms > 0.5).sum()); lens.append(len(go))
    ups, heights = np.array(ups), np.array(heights)
    print(f"  sampled {len(lens)} sequences, {tot / SRC_FPS / 3600:.2f} h, good-tracking share {good / max(tot, 1):.3f}, length (frames) median {int(np.median(lens))} max {max(lens)}")
    print(f"  root's own y axis in the world, mean over sequences: {ups.mean(0).round(2)}   (the up axis is the component near 1)")
    print(f"  translation mean {heights.mean(0).round(2)}, per-axis spread {heights.std(0).round(2)}   (pelvis height ~0.9-1.0 if metres and that axis is up)")
    n_tot = sum(1 for _ in keys); print(f"  all pairs: {n_tot}")


def convert(a):
    from imuposer.config import Config
    from imuposer.smpl.parametricModel import ParametricModel
    from imuposer.datasets.synth_imu import synthesize_sequences, amass_dir_to_25fps, resample_linear, resample_pose_aa
    from imuposer.datasets.shards import pack_pt
    torch.set_num_threads(4)
    dev = torch.device(f"cuda:{a.gpu}" if a.gpu != "cpu" else "cpu")
    cfg = Config(project_root_dir=str(Path(__file__).resolve().parents[2]), device=a.gpu, mkdir=False)
    bm = ParametricModel(cfg.og_smpl_model_path, device=dev)
    Q = np.array(UPS[a.up], np.float64); SHARD_ROOT.mkdir(parents=True, exist_ok=True); tmpd = SHARD_ROOT / "_tmp"; tmpd.mkdir(exist_ok=True)
    pi, pn = (int(x) for x in a.part.split("/"))
    for zp in sorted(Path(a.zips).glob("embody_3d__*_smplx.zip")):
        cat = re.search(r"__([A-Z]+)_smplx", zp.name).group(1)
        if a.only and cat not in a.only.split(","): continue
        z = zipfile.ZipFile(zp); idx = index_zip(z); keys = sorted(idx)
        # fixed assignment of (sequence, subject) pairs to shards of about --hours, so that parts can run in parallel
        shards, cur, cur_f = [], [], 0
        for k in keys:
            m = idx[k]
            if not all(f in m for f in FEATS[:3]): continue
            n = z.getinfo(m["smplx_mesh_global_orient"]).file_size // 24            # frames (float64 x 3) up to the npy header
            cur.append(k); cur_f += n
            if cur_f >= a.hours * 3600 * SRC_FPS: shards.append(cur); cur, cur_f = [], 0
        if cur: shards.append(cur)
        print(f"{cat}: {len(keys)} (sequence, subject) pairs -> {len(shards)} shards; part {a.part}", flush=True)
        for si, ks in enumerate(shards):
            if si % pn != pi: continue
            name = f"EMBODY_{cat}_{si:03d}"; out_dir = SHARD_ROOT / name; six = os.environ.get("SIX60_OUT", "")
            if ((Path(six) / "embody" / f"{name}.pt").exists() if six else (out_dir / "meta.json").exists()): print(f"skip {name} (exists)", flush=True); continue
            t0 = time.time(); buf, info, n_in, n_bad, f_in, f_good = [], [], 0, 0, 0, 0
            for k in ks:
                m = idx[k]; go, bp, tr = (load(z, m[f]).astype(np.float64) for f in FEATS[:3]); T = len(go); n_in += 1; f_in += T
                if bp.shape != (T, 63) or tr.shape != (T, 3) or go.shape != (T, 3): n_bad += 1; continue
                ok = np.isfinite(go).all(1) & np.isfinite(bp).all(1) & np.isfinite(tr).all(1)
                if "missing" in m:
                    ms = load(z, m["missing"]).reshape(-1)
                    if len(ms) == T: ok &= ms > 0.5
                for s, e in segments(ok, a.min_frames):
                    Rr = Q @ rotvec_to_mat(go[s:e])                                   # root into the DIP y-up frame
                    from scipy.spatial.transform import Rotation as R
                    aa = np.concatenate([R.from_matrix(Rr).as_rotvec()[:, None], bp[s:e].reshape(-1, 21, 3), np.zeros((e - s, 2, 3))], 1).astype(np.float32)
                    t60 = resample_linear(torch.from_numpy((tr[s:e] * a.unit) @ Q.T).float(), SRC_FPS, 60.0)
                    aa60 = resample_pose_aa(torch.from_numpy(aa).to(dev), SRC_FPS, 60.0).cpu()
                    buf.append((aa60, t60, torch.zeros(10))); info.append([k[0].split("/")[-1], k[1], int(s), int(e - s)]); f_good += e - s
            if not buf: print(f"EMPTY {name}", flush=True); continue
            from imuposer import math as M
            up = float(np.mean([M.axis_angle_to_rotation_matrix(p[::60, 0])[:, 1, 1].mean().item() for p, _, _ in buf[:300]]))
            assert up > 0.3, f"{name}: root up-axis y component {up:.2f} -- not y-up after --up {a.up}, refusing to convert"
            out = synthesize_sequences(buf, bm, dev); assert len(out["pose"]) == len(info), "synthesis dropped sequences: index would misalign"
            del buf
            n_seg = len(info); n_cut = 0; f60_in = sum(len(v) for v in out["vacc"])
            if a.max_acc > 0:
                # tracking glitches: cut --cut_pad seconds either side of every 60 fps frame whose synthesized sensor
                # |acc| exceeds --max_acc and keep the rest of the sequence (the sequences are minutes long, so dropping
                # a whole one for a single glitch frame, as the RoMo converter does for its 4 s clips, loses 10-25 %)
                new = {kk: [] for kk in out}; ninfo = []; pad, minl = int(a.cut_pad * 60), int(a.min_frames * 2)
                for i, v in enumerate(out["vacc"]):
                    bad = (v[:, :5].norm(dim=-1).amax(1) > a.max_acc).numpy(); T60 = len(bad)
                    if not bad.any():
                        for kk in out: new[kk].append(out[kk][i])
                        ninfo.append(info[i]); continue
                    n_cut += 1; ok = np.ones(T60, bool)
                    for t in np.flatnonzero(bad): ok[max(0, t - pad):t + pad + 1] = False
                    for s2, e2 in segments(ok, minl):
                        for kk in out: new[kk].append(out[kk][i][s2:e2] if out[kk][i].shape[0] == T60 else out[kk][i])
                        ninfo.append([info[i][0], info[i][1], info[i][2] + s2 // 2, (e2 - s2) // 2])
                out, info = new, ninfo
            if not out["pose"]: print(f"EMPTY {name} after the spike guard", flush=True); continue
            f60_out = sum(len(v) for v in out["vacc"])
            if six:                                                   # 6-IMU study: TransPose sensor layout at 60 fps instead of the 25 fps shards
                import six_imu_preprocess as S6
                h6 = S6.six60_hook(name, "embody", out, ["/".join(str(x) for x in r) for r in info])
                print(f"{name}: {len(info)} pieces from {n_in} sequences, {h6:.2f} h at 60 fps -> six60/embody ({n_cut} sequences had glitches cut, {time.time() - t0:.0f}s)", flush=True)
                del out; continue
            fdata = amass_dir_to_25fps(out, device=dev); a25 = torch.cat([x[:, :5].norm(dim=-1).amax(1) for x in fdata["acc"]])
            tmp_pt = tmpd / f"{name}.pt"; torch.save(fdata, tmp_pt); pack_pt(tmp_pt, out_dir, verbose=False); tmp_pt.unlink()
            (out_dir / "embody_index.json").write_text(json.dumps({"columns": ["sequence", "subject", "first_frame_30fps", "frames_30fps"], "rows": info}))
            h = sum(x.shape[0] for x in fdata["pose"]) / 25 / 3600
            print(f"{name}: {len(info)} pieces from {n_in} sequences ({n_bad} malformed, good-tracking share {f_good / max(f_in, 1):.3f}, {n_cut} sequences had glitches cut, {100 * f60_out / max(f60_in, 1):.1f} % of frames kept), "
                  f"{h:.2f} h, 25fps frames > 50 m/s^2 {(a25 > 50).float().mean() * 100:.3f} %, up {up:.2f}, {time.time() - t0:.0f}s", flush=True)
            del out, fdata
    print(f"EMBODY CONVERT DONE part {a.part}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe"); p.add_argument("zip")
    c = sub.add_parser("convert"); c.add_argument("--zips", required=True); c.add_argument("--gpu", default="0"); c.add_argument("--only", default="")
    c.add_argument("--part", default="0/1"); c.add_argument("--up", default="y", choices=list(UPS)); c.add_argument("--unit", type=float, default=1.0, help="multiply translations by this to get metres")
    c.add_argument("--hours", type=float, default=3.0); c.add_argument("--min_frames", type=int, default=90); c.add_argument("--max_acc", type=float, default=120.0); c.add_argument("--cut_pad", type=float, default=1.0, help="seconds cut either side of a glitch frame")
    a = ap.parse_args()
    probe(a) if a.cmd == "probe" else convert(a)
