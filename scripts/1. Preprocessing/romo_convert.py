r"""
RoMo-SMPL (CVPR'26, arXiv 2605.26241; in-the-wild video motion recovered with GVHMR, 30 fps) -> synthetic IMU ->
25 fps shard-only training datasets ROMO_<split>_<nnnnn> (one per parquet shard, ~3 h each).

WHAT THE PARQUET HOLDS (one row per clip, ~2,048 rows per file):
  smpl_global_orient (T,3) axis-angle root, smpl_body_pose (T,63) = SMPL joints 1..21, smpl_transl (T,3) = SMPL
  transl, smpl_betas (T,10) constant per clip, fps = 30, five captions and a 3-level taxonomy.
The world frame is ALREADY DIP-like y-up with a consistent floor (verified by romo_probe.py: mean head-above-pelvis
direction (0.01, 0.85, -0.15)), so no frame change and no 272-dim recovery (unlike MotionMillion). Hands (joints
22/23) are identity; betas are ignored (neutral body, like Nymeria and every other new dataset: the mesh-free
synthesis path needs betas = 0).

Video-estimated motion has tracking glitches: in the raw synthesis 0.66 % of 25 fps frames exceed 50 m/s^2 and
16 % of clips contain a 60 fps frame above 120 m/s^2, so --max_acc (default 120, the MotionGV convention) drops any
clip whose synthesized sensor |acc| exceeds it anywhere. No smoothing.

Shards are written to ROMO_SHARD_STORE on the big NVMe (the root disk cannot hold ~80 GB more) and symlinked into
the loader's shard root; <shard>/romo_index.json keeps sample_id + taxonomy per kept sequence (for DATASET_KEEP rules).

  uv run --with pyarrow python "scripts/1. Preprocessing/romo_convert.py" --gpu 0 [--part 0/3] [--limit_files 2]
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch
import pyarrow.parquet as pq

from imuposer.config import Config
from imuposer.smpl.parametricModel import ParametricModel
from imuposer import math as M
from imuposer.datasets.synth_imu import synthesize_sequences, amass_dir_to_25fps, resample_linear, resample_pose_aa
from imuposer.datasets.shards import pack_pt

SRC = Path(os.environ.get("ROMO_DIR", "/media/vimal/NVME990Pro/imuposer_data/raw/romo_smpl/data"))
STORE = Path(os.environ.get("ROMO_SHARD_STORE", "/media/vimal/NVME990Pro/imuposer_data/shards_romo"))
SHARD_ROOT = Path(os.environ.get("IMUPOSER_SHARD_DIR", "/home/vimal/imuposer_data/shards_processed_imuposer_25fps"))
SRC_FPS = 30.0
COLS = ["sample_id", "smpl_global_orient", "smpl_body_pose", "smpl_transl", "taxonomy_category",
        "taxonomy_subcategory", "taxonomy_atomic_action"]


def _col(tbl, name, j, width):
    v = tbl.column(name)[j].values                     # ListArray of frames
    return v.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, width)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--part", default="0/1", help="i/n: this process converts every n-th parquet file starting at i")
    ap.add_argument("--min_frames", type=int, default=30, help="drop clips shorter than this at 30 fps")
    ap.add_argument("--max_acc", type=float, default=120.0,
                    help="drop a clip whose synthesized sensor |acc| (60 fps, 5 worn sensors) exceeds this anywhere (0 = off)")
    ap.add_argument("--limit_files", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(2)
    dev = torch.device(f"cuda:{a.gpu}")
    cfg = Config(project_root_dir=str(Path(__file__).resolve().parents[2]), device=a.gpu, mkdir=False)
    bm = ParametricModel(cfg.og_smpl_model_path, device=dev)
    STORE.mkdir(parents=True, exist_ok=True); (STORE / "_tmp").mkdir(exist_ok=True); SHARD_ROOT.mkdir(parents=True, exist_ok=True)

    pi, pn = (int(x) for x in a.part.split("/"))
    files = sorted(SRC.glob("*.parquet"))[pi::pn]
    if a.limit_files:
        files = files[:a.limit_files]
    print(f"part {a.part}: {len(files)} parquet files, max_acc {a.max_acc}", flush=True)
    tot_h = tot_in = tot_kept = 0
    for fp in files:
        split, idx = fp.stem.split("-")
        name = f"ROMO_{split}_{idx}"
        link, out_dir = SHARD_ROOT / name, STORE / name
        six = os.environ.get("SIX60_OUT", "")
        if ((Path(six) / "romo" / f"{name}.pt").exists() if six else (link / "meta.json").exists()):
            print(f"skip {name} (exists)", flush=True); continue
        t0 = time.time(); buf, info, nbad = [], [], 0
        pf = pq.ParquetFile(fp)
        for g in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(g, columns=COLS)
            meta_cols = {c: t.column(c).to_pylist() for c in ("sample_id", "taxonomy_category", "taxonomy_subcategory", "taxonomy_atomic_action")}
            for j in range(t.num_rows):
                go, bp, tr = _col(t, "smpl_global_orient", j, 3), _col(t, "smpl_body_pose", j, 63), _col(t, "smpl_transl", j, 3)
                T = go.shape[0]
                if T < a.min_frames or bp.shape[0] != T or tr.shape[0] != T or not (np.isfinite(go).all() and np.isfinite(bp).all() and np.isfinite(tr).all()):
                    nbad += 1; continue
                aa = torch.from_numpy(np.concatenate([go[:, None], bp.reshape(T, 21, 3), np.zeros((T, 2, 3), np.float32)], 1))
                aa60 = resample_pose_aa(aa.to(dev), SRC_FPS, 60.0).cpu()          # rotations: matrix-space interpolation
                tr60 = resample_linear(torch.from_numpy(tr), SRC_FPS, 60.0)
                buf.append((aa60, tr60, torch.zeros(10)))
                info.append([meta_cols["sample_id"][j], meta_cols["taxonomy_category"][j],
                             meta_cols["taxonomy_subcategory"][j], meta_cols["taxonomy_atomic_action"][j]])
        n_in = len(buf)
        if not buf:
            print(f"EMPTY {name} ({nbad} bad)", flush=True); continue
        # frame guard: the root's up axis must stay y-up on average (a silent convention change would corrupt everything)
        up = float(np.mean([M.axis_angle_to_rotation_matrix(p[::30, 0])[:, 1, 1].mean().item() for p, _, _ in buf[:200]]))
        assert up > 0.3, f"{name}: root up-axis y component {up:.2f} -- not y-up, refusing to convert"
        out = synthesize_sequences(buf, bm, dev)
        assert len(out["pose"]) == n_in, "synthesis dropped sequences: index would misalign"
        del buf
        if a.max_acc > 0:
            keep = [i for i, v in enumerate(out["vacc"]) if float(v[:, :5].norm(dim=-1).max()) <= a.max_acc]
            out = {k: [v[i] for i in keep] for k, v in out.items()}
            info = [info[i] for i in keep]
        if not out["pose"]:
            print(f"EMPTY {name} after the spike guard", flush=True); continue
        if six:                                                       # 6-IMU study: TransPose sensor layout at 60 fps instead of the 25 fps shards
            import six_imu_preprocess as S6
            h6 = S6.six60_hook(name, "romo", out, [str(r[0]) for r in info])
            print(f"{name}: {len(info)} of {n_in} clips kept, {h6:.2f} h at 60 fps -> six60/romo ({time.time() - t0:.0f}s)", flush=True)
            del out; continue
        fdata = amass_dir_to_25fps(out, device=dev)
        a25 = torch.cat([x[:, :5].norm(dim=-1).amax(1) for x in fdata["acc"]])
        tmp_pt = STORE / "_tmp" / f"{name}.pt"
        torch.save(fdata, tmp_pt)
        pack_pt(tmp_pt, out_dir, verbose=False)
        tmp_pt.unlink()
        (out_dir / "romo_index.json").write_text(json.dumps({"columns": ["sample_id", "category", "subcategory", "atomic_action"], "rows": info}))
        if link.resolve() != out_dir.resolve():          # store == shard root (e.g. fig3): the shard dir is already in place
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(out_dir, link)
        h = sum(x.shape[0] for x in fdata["pose"]) / 25 / 3600
        tot_h += h; tot_in += n_in + nbad; tot_kept += len(info)
        print(f"{name}: {len(info)}/{n_in + nbad} clips kept ({nbad} invalid, {n_in - len(info)} spike-dropped), {h:.2f} h, "
              f"25fps frames > 50 m/s^2 {(a25 > 50).float().mean() * 100:.3f} %, up {up:.2f}, {time.time() - t0:.0f}s | part total {tot_h:.1f} h", flush=True)
        del out, fdata
    print(f"DONE part {a.part}: {tot_kept}/{tot_in} clips kept, {tot_h:.1f} h", flush=True)


if __name__ == "__main__":
    main()
