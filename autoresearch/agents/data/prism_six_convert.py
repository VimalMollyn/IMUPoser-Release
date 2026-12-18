"""Team DATA: PRISM (GRIP, CVPR 2026) as SIX-sensor data in the layout of the six60 sets, with its REAL sensors at all six positions.

PRISM (on fig3 under $B/datasets/PRISM since 26 Nov; 6 subjects, 150 takes, 3.74 h at 100 fps) carries real IMUs at eight sites
(L/R wrist = Apple Watch, L/R knee, head, pelvis, L/R foot) next to an SMPL fit of the motion capture.  The earlier converter
(scripts/1. Preprocessing/prism_convert.py) used only the two wrists, for the three-device layout at 25 fps.  Here the six sites of
the TransPose layout are taken: L_Wrist, R_Wrist, L_Knee, R_Knee, Head, Pelvis -> left / right forearm, left / right lower leg,
head, pelvis.  It is the only data on disk besides TotalCapture with real sensors AND labels from optical motion capture.

Per take:
  labels   poses / translation 100 -> 60 fps (rotation matrices blended and projected), z-up -> y-up, hands at rest; the dataset's betas
  sensors  ori_world and acc_world_filt (gravity-free, the sensor's own world) 100 -> 60 fps, then the calibration every real system
           does, with the labels in place of a calibration pose: per sensor two constants, sensor(t) ~ G bone(t) D
           (G = that sensor's world against the motion-capture world, D = how it sits on the bone);
           orientation := G^T sensor D^T, acceleration := G^T acceleration.  What is left after this is the time-varying
           disagreement between a real sensor and the labelled bone, which no synthetic set has.
  a take is dropped when a sensor is not finite or stays more than --max_resid degrees (mean) from its bone after calibration
Writes <out>/spare2_prism/PRISM_<subj>.pt (real sensors) and <out>/spare2_prismsyn/PRISM_<subj>.pt (the same clips with
sensors synthesised from the labels: the control), one file per subject so that subjects can be held out by glob, and
<out>/prism_six_stats.json.  The folder name gives the dataset vector: six_imu.py group_of() maps spare2_* to `spare2`.

  python prism_six_convert.py --root $B/datasets/PRISM/data/PRISM --out $B/agents/data/six60v
"""
import argparse, glob, json, os, pickle
from pathlib import Path
import numpy as np
import torch
from common import *                                             # noqa: F401,F403
from imuposer.datasets.synth_imu import resample_linear, resample_pose_aa, zup_to_dip
from imuposer.smpl.parametricModel import ParametricModel

SITES = ["L_Wrist", "R_Wrist", "L_Knee", "R_Knee", "Head", "Pelvis"]
AR = torch.tensor([[1, 0, 0], [0, 0, 1], [0, -1, 0.]])


def resample_rotmat(R, src, dst=60.0):
    """(N,3,3) -> the grid of resample_linear, blended and projected back onto SO(3)."""
    n = len(R); idx = torch.arange(0, n, src / dst); lo = idx.floor().long().clamp(max=n - 1); hi = idx.ceil().long().clamp(max=n - 1); w = (idx - lo).view(-1, 1, 1).float()
    return proj(R[lo] * (1 - w) + R[hi] * w)


def fit_gd(Rb, Rs, iters=40):
    """Rs ~ G Rb D on (T,3,3): several starts (relative-rotation solution, identity, the three half-turns), best kept."""
    best = None; lagv = []
    for lag in (6, 13, 24, 48):
        if len(Rb) > lag + 2:
            lagv.append((rotvec(Rs[lag:] @ Rs[:-lag].transpose(-1, -2)), rotvec(Rb[lag:] @ Rb[:-lag].transpose(-1, -2))))
    vs = torch.cat([a for a, _ in lagv]); vb = torch.cat([b for _, b in lagv]); ok = (vb.norm(dim=-1) > 8) & (vb.norm(dim=-1) < 150) & (vs.norm(dim=-1) > 8)
    cands = ([proj((vs[ok].unsqueeze(-1) @ vb[ok].unsqueeze(-2)).sum(0))] if int(ok.sum()) >= 20 else []) + [torch.eye(3)] + [torch.diag(torch.tensor(v)) for v in ([1., -1, -1], [-1., 1, -1], [-1., -1, 1])]
    for G in cands:
        for _ in range(iters):
            Dm = proj(((G @ Rb).transpose(-1, -2) @ Rs).sum(0)); G = proj((Rs @ (Rb @ Dm).transpose(-1, -2)).sum(0))
        Dm = proj(((G @ Rb).transpose(-1, -2) @ Rs).sum(0)); e = float(ang((G @ Rb @ Dm).transpose(-1, -2) @ Rs).mean())
        if best is None or e < best[0]:
            best = (e, G, Dm)
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=B + "/datasets/PRISM/data/PRISM"); ap.add_argument("--out", default=OUT + "/six60v")
    ap.add_argument("--max_resid", type=float, default=15.0); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    dev = torch.device("cpu"); body = ParametricModel(str(S.SMPL)); stats = []; kept = dropped = 0; hours = 0.0
    for sd in sorted(glob.glob(a.root + "/subj*")):
        subj = Path(sd).name; real = dict(acc=[], ori=[], pose=[], tran=[], shape=[], names=[], fps=60); syn = dict(acc=[], ori=[], pose=[], tran=[], shape=[], names=[], fps=60)
        files = sorted(glob.glob(sd + "/*.pkl")); files = files[:a.limit] if a.limit else files
        for f in files:
            d = pickle.load(open(f, "rb")); sp = d["smpl_params"]
            aa = torch.from_numpy(np.asarray(sp["poses"], np.float32)).view(-1, 24, 3); tr = torch.from_numpy((np.asarray(sp["trans"], np.float64) + np.asarray(sp["root_offset"], np.float64)).astype(np.float32))
            if len(aa) < 300 or not (torch.isfinite(aa).all() and torch.isfinite(tr).all()):
                dropped += 1; continue
            aa60 = resample_pose_aa(aa, 100.0, 60.0); tr60 = resample_linear(tr, 100.0, 60.0); aa60, tr60 = zup_to_dip(aa60, tr60); aa60[:, 22:] = 0
            betas = torch.from_numpy(np.asarray(sp["betas"], np.float32)[0][:10]); bone, vert = P.fk_sensors(body, aa60.float(), betas, tr60.float(), dev); sacc = P.syn_acc(vert)
            T = len(aa60); ori = torch.zeros(T, 6, 3, 3); acc = torch.zeros(T, 6, 3); row = {"subj": subj, "take": Path(f).stem, "trial": str(d["info"]["data_info"].get("trial_name", "")), "frames60": T,
                                                                                         "gender": str(sp.get("gender", "")), "height": float(d["info"]["subj_info"].get("height", 0)), "raw": [], "resid": [], "resid_right_only": [], "acc_corr": [], "acc_mean": [], "synth": []}
            good = True; synf = d["info"]["data_info"].get("synth_imu_frames") or {}
            for s, site in enumerate(SITES):
                o = torch.from_numpy(np.asarray(d["imu"][site]["ori_world"], np.float32)); ac = torch.from_numpy(np.asarray(d["imu"][site]["acc_world_filt"], np.float32))
                if not (torch.isfinite(o).all() and torch.isfinite(ac).all()):
                    good = False; break
                o60 = resample_rotmat(AR @ o, 100.0)[:T]; a60 = resample_linear(ac @ AR.T, 100.0, 60.0)[:T]
                if len(o60) < T:
                    good = False; break
                e, G, Dm = fit_gd(bone[:, s], o60); cal = G.T @ o60 @ Dm.T; ac_cal = a60 @ G
                Dr = proj((bone[:, s].transpose(-1, -2) @ o60).sum(0))
                row["raw"].append(float(ang(bone[:, s].transpose(-1, -2) @ o60).mean())); row["resid"].append(e); row["resid_right_only"].append(float(ang((bone[:, s] @ Dr).transpose(-1, -2) @ o60).mean()))
                k = torch.ones(1, 1, 9) / 9; sm = lambda v: torch.nn.functional.conv1d(v.t().unsqueeze(1), k).squeeze(1).t()
                row["acc_corr"].append(float(torch.corrcoef(torch.stack([sm(ac_cal).flatten(), sm(sacc[:, s]).flatten()]))[0, 1])); row["acc_mean"].append([round(float(v), 2) for v in ac_cal.mean(0)])
                row["synth"].append(len(synf.get(site, []) or []) / max(len(o), 1)); ori[:, s] = cal; acc[:, s] = ac_cal
                if e > a.max_resid:
                    good = False
            row["kept"] = bool(good); stats.append(row)
            if not good:
                dropped += 1; continue
            nm = f"{subj}/{Path(f).stem}/{row['trial'].replace(' ', '_')}"; kept += 1; hours += T / 216000
            for Dd, o_, a_ in ((real, ori, acc), (syn, bone, sacc)):
                Dd["acc"].append(a_.float().clone()); Dd["ori"].append(o_.float().clone()); Dd["pose"].append(aa60.float().clone()); Dd["tran"].append(tr60.float().clone()); Dd["shape"].append(betas.clone()); Dd["names"].append(nm)
        for folder, Dd in (("spare2_prism", real), ("spare2_prismsyn", syn)):
            if Dd["pose"]:
                dst = Path(a.out) / folder; dst.mkdir(parents=True, exist_ok=True); tmp = dst / f"PRISM_{subj}.pt.tmp"; torch.save(Dd, tmp); os.replace(tmp, dst / f"PRISM_{subj}.pt")
        print(f"{subj}: kept {len(real['pose'])} takes, {sum(len(p) for p in real['pose']) / 216000:.2f} h", flush=True)
    json.dump(stats, open(Path(a.out) / "prism_six_stats.json", "w")); K = [r for r in stats if r["kept"]]
    print(f"\nkept {kept} takes ({hours:.2f} h), dropped {dropped}")
    for k, lab in (("raw", "sensor vs label bone as recorded (mean deg)"), ("resid_right_only", "after a bone-side constant per take"), ("resid", "after both constants per take"), ("acc_corr", "acceleration vs label-synthesised (corr, 0.15 s box)"), ("synth", "share of author-synthesised frames")):
        v = np.array([r[k] for r in K]); print(f"  {lab:52s} " + " ".join(f"{x:6.2f}" for x in np.median(v, 0)) + "   (median over kept takes; " + ", ".join(SITES) + ")")
    D0 = [r for r in stats if not r["kept"] and r["resid"]]
    print("  dropped for residual:", [(r["subj"], r["take"], [round(x, 1) for x in r["resid"]]) for r in D0][:12])
    print("PRISM SIX DONE", flush=True)


if __name__ == "__main__":
    main()
