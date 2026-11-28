r"""Model-based check of a training set's label convention: what does a model trained on the reference data say about
this dataset's own virtual-sensor inputs, and how far are the dataset's labels from that, joint by joint?

A constant rotation between prediction and label (in the segment's own frame, P ~ G B) that the reference data does not
show is a label offset the model would have to un-learn or blend.  Unlike convention_probe.py this conditions on the
sensor input, so it also sees offsets that only exist where the pose is not pinned down by geometry (a straight arm's
twist), but it inherits the model's own errors: always compare with the same numbers on the reference data.

  sample  cut random stretches out of shard folders into an evaluator-format file (optionally through LABEL_FIX)
      python model_probe.py sample --match "^EMBODY_" --n 300 --len 375 --out emb_raw.pt [--fix label_fix_v2_embody.json]
  cmp     per-joint constant between saved predictions (offline_fit.py --save-pkl) and labels, several files side by side
      python model_probe.py cmp amass=pred_a.pkl embody=pred_e.pkl ... [--out residual.json]
          error | mean constant (deg) | robust constant (geodesic median, deg) and, for hips / collars / shoulders / elbows,
          the robust constant as a rotation vector in the segment frame.  --out writes the robust constants (24 x 3 x 3).
  compose multiply a LABEL_FIX file's constants by residual ones for the entries it matches (C <- C @ B)
      python model_probe.py compose --fix in.json --res residual.json --key embody --name Embody --out out.json [--joints 16,17]
"""
import argparse, json, os, pickle, re, sys
from pathlib import Path
import numpy as np, torch

PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
NAMES = "pelvis lhip rhip spine1 lknee rknee spine2 lankle rankle spine3 lfoot rfoot neck lcollar rcollar head lshoulder rshoulder lelbow relbow lwrist rwrist lhand rhand".split()
FIELDS = {"acc": (5, 3), "ori": (5, 3, 3), "pose_aa": (24, 3)}


def fk(Rl):
    out = [Rl[:, 0]]
    for j in range(1, 24): out.append(out[PAR[j]] @ Rl[:, j])
    return torch.stack(out, 1)


def ang(A, B): return torch.rad2deg(torch.acos((((A * B).sum((-1, -2)) - 1) / 2).clamp(-1, 1)))


def proj(M):
    U, _, Vt = torch.linalg.svd(M); s = torch.ones(M.shape[:-2] + (3,), dtype=M.dtype); s[..., 2] = torch.det(U @ Vt); return U @ torch.diag_embed(s) @ Vt


def rotvec(Rm):
    from scipy.spatial.transform import Rotation as R
    return np.degrees(R.from_matrix(Rm.numpy()).as_rotvec())


def median_rot(D, iters=30):
    """Geodesic L1 median of rotations D (N, 3, 3) by Weiszfeld steps on the chordal mean."""
    M = proj(D.mean(0))
    for _ in range(iters):
        w = 1.0 / ang(D, M.expand_as(D)).clamp(min=0.5); M = proj((D * w[:, None, None]).sum(0) / w.sum())
    return M


def sample(a):
    from imuposer.math import angular as math
    from imuposer.datasets.globalModelDataset import move_wrist_twist
    SH = Path(os.environ.get("IMUPOSER_SHARD_DIR", "/home/vimal/imuposer_data/shards_processed_imuposer_25fps")); rng = np.random.default_rng(a.seed)
    folders = sorted(p for p in SH.iterdir() if re.match(a.match, p.name) and (p / "meta.json").exists()); assert folders, f"no shard folder matches {a.match}"
    spec = json.load(open(a.fix)) if a.fix else {}; out = {"acc": [], "ori": [], "pose": [], "names": []}; per = max(1, a.n // len(folders) + 1); used = set()
    for f in folders:
        meta = json.load(open(f / "meta.json")); lens = np.asarray(meta["seq_lens"]); offs = np.concatenate([[0], np.cumsum(lens)[:-1]]); ok = np.where(lens >= a.min_len)[0]
        if not len(ok): continue
        mm = {k: np.memmap(f / f"{k}.f32", dtype=np.float32, mode="r", shape=(meta["n_frames"],) + s) for k, s in FIELDS.items()}; fx = None
        for v in spec.values():
            if re.match(v["match"], f.name):
                C = torch.tensor(v["C"], dtype=torch.float32); CpT = torch.stack([torch.eye(3) if q < 0 else C[q].T for q in PAR]); wt = v.get("wrist_twist")
                fx = (C, CpT, C[[18, 19, 1, 2, 15]], (float(wt["f"]), torch.tensor(wt["axis"], dtype=torch.float32)) if wt else None); used.add(f.name); break
        for i in rng.choice(ok, size=min(per, len(ok)), replace=False):
            L = int(min(lens[i], a.len)); s = int(offs[i] + rng.integers(0, lens[i] - L + 1))
            acc = torch.from_numpy(np.array(mm["acc"][s:s + L])); ori = torch.from_numpy(np.array(mm["ori"][s:s + L])); aa = torch.from_numpy(np.array(mm["pose_aa"][s:s + L]))
            if not (torch.isfinite(acc).all() and torch.isfinite(ori).all() and torch.isfinite(aa).all()): continue
            P = math.axis_angle_to_rotation_matrix(aa.reshape(-1, 3)).reshape(L, 24, 3, 3)
            if fx is not None:
                C, CpT, Cs, tw = fx
                if tw is not None: P, ori = move_wrist_twist(P, ori.clone(), tw[1], tw[0])
                P = CpT @ P @ C; ori = ori @ Cs
            a6 = torch.zeros(L, 6, 3); a6[:, :5] = acc; o6 = torch.eye(3).expand(L, 6, 3, 3).clone(); o6[:, :5] = ori
            out["acc"].append(a6); out["ori"].append(o6); out["pose"].append(P.float()); out["names"].append(f"{f.name}/{int(i)}")
    k = rng.permutation(len(out["names"]))[:a.n]
    for key in out: out[key] = [out[key][i] for i in k]
    torch.save(out, a.out); F = sum(len(x) for x in out["acc"])
    print(f"SAMPLE DONE {a.out}: {len(k)} stretches from {len(folders)} folders, {F / 25 / 60:.1f} min" + (f"; LABEL_FIX applied to {len(used)} folders" if a.fix else ""))


def cmp(a):
    res = {}; show = [1, 2, 13, 14, 16, 17, 18, 19]
    for kv in a.items:
        n, p = kv.split("=", 1); X = pickle.load(open(p, "rb")); c = list(X["p_m"])[0]
        pr = torch.from_numpy(np.asarray(X["p_m"][c])).double().view(-1, 24, 3, 3); gt = torch.from_numpy(np.asarray(X["t_m"][c])).double().view(-1, 24, 3, 3)
        pr[:, 0] = torch.eye(3, dtype=torch.float64); gt[:, 0] = torch.eye(3, dtype=torch.float64)       # root-relative, as SIP is scored
        P, T = fk(pr), fk(gt); D = T.transpose(-1, -2) @ P; k = torch.randperm(len(D), generator=torch.Generator().manual_seed(0))[:a.max_frames]
        Cm = proj(D.mean(0)); Cr = torch.stack([median_rot(D[k, j]) for j in range(24)]); I = torch.eye(3, dtype=torch.float64).expand(24, 3, 3)
        res[n] = dict(err=ang(P, T).mean(0).numpy(), mean=ang(Cm, I).numpy(), rob=ang(Cr, I).numpy(), rv=rotvec(Cr), C=Cr, left=ang(P @ Cr.transpose(-1, -2), T).mean(0).numpy(), frames=len(D))
    names = list(res); print("frames: " + ", ".join(f"{n} {res[n]['frames']}" for n in names))
    print(f"{'joint':10s} " + " ".join(f"{n:>26s}" for n in names) + "    (error | mean constant | robust constant | error with the robust constant removed)")
    for j in range(1, 22): print(f"{NAMES[j]:10s} " + " ".join(f"{res[n]['err'][j]:7.2f} {res[n]['mean'][j]:5.1f} {res[n]['rob'][j]:5.1f} {res[n]['left'][j]:6.2f}" for n in names))
    sip = [1, 2, 16, 17]; print(f"{'SIP':10s} " + " ".join(f"{res[n]['err'][sip].mean():7.2f} {res[n]['mean'][sip].mean():5.1f} {res[n]['rob'][sip].mean():5.1f} {res[n]['left'][sip].mean():6.2f}" for n in names))
    print("robust constant as a rotation vector in the segment frame (deg):")
    for j in show: print(f"{NAMES[j]:10s} " + "  ".join(f"{n} [{res[n]['rv'][j][0]:+6.1f} {res[n]['rv'][j][1]:+6.1f} {res[n]['rv'][j][2]:+6.1f}]" for n in names))
    if a.out: json.dump({n: res[n]["C"].tolist() for n in names}, open(a.out, "w")); print(f"wrote {a.out}")


def compose(a):
    spec = json.load(open(a.fix)); B = torch.tensor(json.load(open(a.res))[a.key], dtype=torch.float64); joints = [int(x) for x in a.joints.split(",")] if a.joints else list(range(1, 22))
    if a.ref:                                              # take the reference data's own constant out first (the model's error on its own convention)
        B0 = torch.tensor(json.load(open(a.res))[a.ref], dtype=torch.float64); B = B @ B0.transpose(-1, -2)
    v = spec[a.name]; C = torch.tensor(v["C"], dtype=torch.float64)
    for j in joints: C[j] = C[j] @ B[j]
    v["C"] = C.tolist(); v["applied"] = list(v.get("applied", [])) + [f"model:{NAMES[j]}" for j in joints]
    json.dump(spec, open(a.out, "w")); print(f"wrote {a.out}: {a.name} joints {joints} multiplied by the residual of {a.key}" + (f" (minus {a.ref})" if a.ref else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("--match", required=True); s.add_argument("--n", type=int, default=300); s.add_argument("--len", type=int, default=375)
    s.add_argument("--min_len", type=int, default=150); s.add_argument("--fix", default=""); s.add_argument("--out", required=True); s.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("cmp"); c.add_argument("items", nargs="+"); c.add_argument("--out", default=""); c.add_argument("--max_frames", type=int, default=40000)
    m = sub.add_parser("compose"); m.add_argument("--fix", required=True); m.add_argument("--res", required=True); m.add_argument("--key", required=True); m.add_argument("--name", required=True)
    m.add_argument("--out", required=True); m.add_argument("--joints", default=""); m.add_argument("--ref", default="")
    a = ap.parse_args(); {"sample": sample, "cmp": cmp, "compose": compose}[a.cmd](a)
