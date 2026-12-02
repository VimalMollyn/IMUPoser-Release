"""Scaling-law study for full-body pose from SIX IMUs in the TransPose / PIP / DIP setting (60 fps; left / right forearm,
left / right lower leg, head, pelvis).  Data files come from scripts/1. Preprocessing/six_imu_preprocess.py.

Setting kept from TransPose: the input normalisation (accelerations and orientations of the five leaf sensors relative to
the pelvis sensor, in the pelvis frame, accelerations / 30; 72 numbers per frame), the output (rotations of the 15 "reduced"
joints relative to the root, 6D), the root orientation taken from the pelvis sensor, the eight "ignored" joints (feet,
hands) set to identity, and the five metrics of its evaluator on DIP-IMU test (s_09, s_10) and TotalCapture, both with real
sensors: SIP error (deg), angular error (deg), positional error (cm), mesh error (cm), jitter (100 m/s^3).
What is varied: the model (a bidirectional transformer over a window, width / depth / heads set on the command line), the
amount of training data (--frac of the sequences, --train files) and the number of optimizer steps.

  train:  python six_imu.py train --data <dir> --out <run dir> --d 512 --layers 8 [--frac 1.0] [--steps 40000] ...
  eval:   python six_imu.py eval  --data <dir> --ckpt <run dir>/best.pt [--mesh 1]
Logs: <run dir>/log.jsonl (one line per evaluation), <run dir>/final.json (best-validation checkpoint, all five metrics).
"""
import argparse, glob, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from imuposer import math as M                                   # noqa: E402
from imuposer.smpl.parametricModel import ParametricModel        # noqa: E402

SMPL = REPO / "src/imuposer/smpl/basicmodel_m_lbs_10_207_0_v1.0.0_np.pkl"
PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
REDUCED = [1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19]
IGNORED = [0, 7, 8, 10, 11, 20, 21, 22, 23]
SIP_J = [1, 2, 16, 17]
ACC_SCALE = 30.0
TEST_SETS = {"dip": "dip_test.pt", "tc": "totalcapture.pt"}
# --tok: one learned vector per dataset group, added to the input of every frame, so that the sets' different labelling habits
# (which no constant removes) need not be averaged.  Fixed order: checkpoints of different data mixes agree on the numbering.
GROUPS = ["amass", "nymeria", "bones", "embody", "romo", "dip", "spare1", "spare2"]


def group_of(path, data):
    """Dataset group of a data file: its folder under --data; a file directly in --data (DIP-IMU train) is 'dip'."""
    parts = Path(os.path.relpath(path, data)).parts
    return GROUPS.index(parts[0] if len(parts) > 1 else "dip")


# ------------------------------------------------------------------ geometry
def global_rot(Rl):
    """(N,24,3,3) local -> global rotations along the SMPL tree."""
    out = [Rl[:, 0]]
    for j in range(1, 24):
        out.append(out[PAR[j]] @ Rl[:, j])
    return torch.stack(out, 1)


def r6d_to_mat(x):
    a, b = x[..., :3], x[..., 3:]
    b1 = nn.functional.normalize(a, dim=-1); b2 = nn.functional.normalize(b - (b1 * b).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], -1)


def mat_to_r6d(R): return torch.cat([R[..., 0], R[..., 1]], -1)


def normalize_input(acc, ori):
    """TransPose normalize_and_concat: (T,6,3), (T,6,3,3) global -> (T,72)."""
    root = ori[:, 5]
    a = torch.cat([acc[:, :5] - acc[:, 5:], acc[:, 5:]], 1) @ root / ACC_SCALE              # row vectors: a R = R^T a
    o = torch.cat([root.transpose(1, 2).unsqueeze(1) @ ori[:, :5], ori[:, 5:]], 1)
    return torch.cat([a.flatten(1), o.flatten(1)], 1)


def target_of(pose_aa):
    """(T,24,3) axis-angle -> (T,90): 6D rotations of the reduced joints relative to the root."""
    Rl = M.axis_angle_to_rotation_matrix(pose_aa.reshape(-1, 3)).view(-1, 24, 3, 3); G = global_rot(Rl)
    return mat_to_r6d(G[:, :1].transpose(2, 3) @ G[:, REDUCED]).flatten(1)


def full_local(red_rel, root):
    """Reduced root-relative global rotations (T,15,3,3) + root orientation (T,3,3) -> local pose (T,24,3,3) as TransPose."""
    T = red_rel.shape[0]; G = torch.eye(3, device=red_rel.device).repeat(T, 24, 1, 1); G[:, REDUCED] = red_rel
    L = G.clone()
    for j in range(1, 24):
        L[:, j] = G[:, PAR[j]].transpose(1, 2) @ G[:, j]
    L[:, IGNORED] = torch.eye(3, device=L.device); L[:, 0] = root
    return L


def angle_deg(A, B):
    return torch.rad2deg(torch.acos((((A.transpose(-1, -2) @ B).diagonal(dim1=-2, dim2=-1).sum(-1)) - 1).div(2).clamp(-1, 1)))


# ------------------------------------------------------------------ data
def load_files(paths):
    seqs = []
    for p in paths:
        d = torch.load(p)
        for i in range(len(d["pose"])):
            seqs.append((f"{Path(p).stem}/{d['names'][i]}", d["acc"][i].float(), d["ori"][i].float(), d["pose"][i].float()))
    return seqs


def cache_of(path):
    """Normalised inputs and targets of one data file as float16 memory maps next to it (<file>.x.f16 (N,72), <file>.y.f16
    (N,90), <file>.idx.json with sequence names and lengths), built on first use.  Runs share them through the page cache,
    so several hundred hours of 60 fps data cost no private memory."""
    p = Path(path); cx, cy, ci = (Path(str(p) + e) for e in (".x.f16", ".y.f16", ".idx.json")); fx = p.parent / "target_fix.json"
    # <folder>/target_fix.json {"B": 15 x 3 x 3}: a constant rotation per predicted joint that brings this dataset's labels to
    # the AMASS convention (six_probe.py --save): the label's root-relative global rotation G_j becomes G_j B_j.  Sensor data
    # are untouched (the constants of the sensor bones are left at identity by the probe).
    if not (ci.exists() and ci.stat().st_mtime >= p.stat().st_mtime and (not fx.exists() or ci.stat().st_mtime >= fx.stat().st_mtime)):
        d = torch.load(p); lens = [len(q) for q in d["pose"]]; N = sum(lens); tmp = f".tmp{os.getpid()}"
        Bfix = torch.tensor(json.loads(fx.read_text())["B"], dtype=torch.float32) if fx.exists() else None
        mx = np.memmap(str(cx) + tmp, dtype=np.float16, mode="w+", shape=(N, 72)); my = np.memmap(str(cy) + tmp, dtype=np.float16, mode="w+", shape=(N, 90)); o = 0
        for i, n in enumerate(lens):
            mx[o:o + n] = normalize_input(d["acc"][i].float(), d["ori"][i].float()).clamp(-6e4, 6e4).numpy().astype(np.float16)
            y = target_of(d["pose"][i].float())
            if Bfix is not None:
                y = mat_to_r6d(r6d_to_mat(y.view(-1, 15, 6)) @ Bfix).flatten(1)
            my[o:o + n] = y.numpy().astype(np.float16); o += n
        mx.flush(); my.flush(); del mx, my
        os.replace(str(cx) + tmp, cx); os.replace(str(cy) + tmp, cy)
        Path(str(ci) + tmp).write_text(json.dumps({"names": [f"{p.stem}/{n}" for n in d["names"]], "lens": lens})); os.replace(str(ci) + tmp, ci)
    idx = json.loads(ci.read_text()); N = sum(idx["lens"])
    return np.memmap(cx, dtype=np.float16, mode="r", shape=(N, 72)), np.memmap(cy, dtype=np.float16, mode="r", shape=(N, 90)), idx["names"], idx["lens"]


def index_of(files):
    """[(file number, sequence number, offset in the file, length, name)] in file order."""
    out = []
    for fi, f in enumerate(files):
        _, _, names, lens = cache_of(f); o = 0
        for si, (nm, n) in enumerate(zip(names, lens)):
            out.append((fi, si, o, n, nm)); o += n
    return out


def val_sequences(data, val_glob, val_frac=0.02):
    """The synthetic validation set: a fixed 2 % of the sequences of the --val_from files (seed-0 permutation), the same for
    every run and never trained on.  Raw sequences for the evaluator, kept in <data>/val_<key>.pt after the first run."""
    import hashlib
    files = sorted(glob.glob(str(Path(data) / val_glob))); key = hashlib.md5(",".join(Path(f).name for f in files).encode()).hexdigest()[:8]
    c = Path(data) / f"val_{key}.pt"
    if c.exists():
        return torch.load(c)
    idx = index_of(files); g = torch.Generator().manual_seed(0); perm = torch.randperm(len(idx), generator=g).tolist()
    nval = max(1, int(round(val_frac * len(idx)))); byfile = {}
    for i in perm[:nval]:
        byfile.setdefault(idx[i][0], []).append(idx[i])
    seqs = []
    for fi in sorted(byfile):
        d = torch.load(files[fi])
        for _, si, _, _, nm in byfile[fi]:
            seqs.append((nm, d["acc"][si].float(), d["ori"][si].float(), d["pose"][si].float()))
    tmp = str(c) + f".tmp{os.getpid()}"; torch.save(seqs, tmp); os.replace(tmp, c)
    return seqs


def train_entries(files, val_names, frac, seed):
    """Training sequences: everything in the files that is not a validation sequence, taken in a fixed seeded order until
    --frac of the frames is reached, so that smaller fractions are subsets of larger ones."""
    idx = index_of(files); g = torch.Generator().manual_seed(0); perm = torch.randperm(len(idx), generator=g).tolist()
    rest = [idx[i] for i in perm if idx[i][4] not in val_names]
    g2 = torch.Generator().manual_seed(1000 + seed); order = torch.randperm(len(rest), generator=g2).tolist(); total = sum(e[3] for e in rest); tr, n = [], 0
    for i in order:
        if n >= frac * total:
            break
        tr.append(rest[i]); n += rest[i][3]
    return tr


class Windows:
    """Random training windows read straight from the memory-mapped caches."""
    def __init__(self, files, entries, T, groups=None):
        self.mm = [cache_of(f)[:2] for f in files]; self.T = T; self.grp = groups if groups is not None else [0] * len(files)
        self.ent = [(fi, o, n) for fi, _, o, n, _ in entries if n >= T]
        self.cum = np.cumsum([n - T + 1 for _, _, n in self.ent]); self.hours = sum(n for _, _, n in self.ent) / 216000

    def batch(self, B, rng):
        T = self.T; r = rng.integers(0, int(self.cum[-1]), B); si = np.searchsorted(self.cum, r, side="right")
        xs, ys, gs = np.empty((B, T, 72), np.float16), np.empty((B, T, 90), np.float16), np.empty(B, np.int64)
        for k in range(B):
            fi, o, n = self.ent[si[k]]; st = o + int(r[k] - (self.cum[si[k] - 1] if si[k] else 0))
            xs[k] = self.mm[fi][0][st:st + T]; ys[k] = self.mm[fi][1][st:st + T]; gs[k] = self.grp[fi]
        return torch.from_numpy(xs.astype(np.float32)), torch.from_numpy(ys.astype(np.float32)), torch.from_numpy(gs)


# ------------------------------------------------------------------ model
class Net(nn.Module):
    def __init__(self, d, layers, heads, ff, drop, T, tok=0):
        super().__init__()
        self.inp = nn.Linear(72, d); self.tok = nn.Embedding(tok, d) if tok else None
        if tok:
            nn.init.zeros_(self.tok.weight)                       # dataset tokens start as no-ops
        pe = torch.zeros(4096, d); pos = torch.arange(4096).unsqueeze(1); div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div); self.register_buffer("pe", pe, persistent=False)
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); self.norm = nn.LayerNorm(d); self.out = nn.Linear(d, 90)

    def forward(self, x, g=None):
        h = self.inp(x) + self.pe[:x.shape[1]]
        if self.tok is not None:                                  # g: (B,) dataset group of each window; none given = group 0 (AMASS)
            h = h + self.tok(torch.zeros(len(x), dtype=torch.long, device=x.device) if g is None else g)[:, None]
        return self.out(self.norm(self.enc(h)))


def build(cfg, T): return Net(cfg["d"], cfg["layers"], cfg["heads"], cfg["ff"], cfg["drop"], T, cfg.get("tok", 0))


@torch.no_grad()
def predict(model, x, T, stride, dev, bs=256, g=None):
    """Sliding windows over one sequence (T,72), overlapping predictions averaged in 6D.  g: dataset group asked of a --tok model."""
    n = len(x)
    if n < T:
        x = torch.cat([x, x[-1:].expand(T - n, -1)])
    st = list(range(0, len(x) - T + 1, stride))
    if st[-1] != len(x) - T:
        st.append(len(x) - T)
    acc = torch.zeros(len(x), 90, device=dev); cnt = torch.zeros(len(x), 1, device=dev)
    for b in range(0, len(st), bs):
        w = torch.stack([x[s:s + T] for s in st[b:b + bs]]).to(dev)
        p = model(w) if g is None else model(w, torch.full((len(w),), g, dtype=torch.long, device=dev))
        for k, s in enumerate(st[b:b + bs]):
            acc[s:s + T] += p[k]; cnt[s:s + T] += 1
    return (acc / cnt)[:n]


class Evaluator:
    def __init__(self, dev):
        self.body = ParametricModel(str(SMPL), device=dev); self.dev = dev

    @torch.no_grad()
    def seq(self, pred6d, root, pose_aa, mesh):
        """TransPose's FullMotionEvaluator numbers for one sequence (sums over frames, so sequences pool by frame)."""
        dev = self.dev; T = len(pred6d)
        Pl = full_local(r6d_to_mat(pred6d.view(T, 15, 6)), root.to(dev))
        Tl = M.axis_angle_to_rotation_matrix(pose_aa.reshape(-1, 3).to(dev)).view(T, 24, 3, 3).clone()
        Pl[:, IGNORED] = torch.eye(3, device=dev); Tl[:, IGNORED] = torch.eye(3, device=dev)       # TransPose's PoseEvaluator: root and the ignored joints are identity in both
        out = {"n": T, "sip": 0.0, "ang": 0.0, "pos": 0.0, "mesh": 0.0, "jit": 0.0}
        jp_all = []
        for s in range(0, T, 2000):
            if mesh:
                Gp, Jp, Vp = self.body.forward_kinematics(Pl[s:s + 2000], calc_mesh=True); Gt, Jt, Vt = self.body.forward_kinematics(Tl[s:s + 2000], calc_mesh=True)
                out["mesh"] += float(((Vp - Jp[:, :1]) - (Vt - Jt[:, :1])).norm(dim=-1).mean(1).sum())
            else:
                Gp, Jp = self.body.forward_kinematics(Pl[s:s + 2000]); Gt, Jt = self.body.forward_kinematics(Tl[s:s + 2000])
            e = angle_deg(Gp, Gt); out["sip"] += float(e[:, SIP_J].mean(1).sum()); out["ang"] += float(e.mean(1).sum())
            out["pos"] += float(((Jp - Jp[:, :1]) - (Jt - Jt[:, :1])).norm(dim=-1).mean(1).sum()); jp_all.append(Jp)
        J = torch.cat(jp_all)
        if T > 3:
            out["jit"] = float(((J[3:] - 3 * J[2:-1] + 3 * J[1:-2] - J[:-3]) * 60 ** 3).norm(dim=-1).mean(1).sum()); out["njit"] = T - 3
        else:
            out["njit"] = 0
        return out

    def dataset(self, model, seqs, T, stride, mesh=False, g=None):
        tot = {"n": 0, "njit": 0, "sip": 0.0, "ang": 0.0, "pos": 0.0, "mesh": 0.0, "jit": 0.0}
        for _, acc, ori, pose in seqs:
            x = normalize_input(acc, ori); p = predict(model, x, T, stride, self.dev, g=g)
            r = self.seq(p, ori[:, 5], pose, mesh)
            for k in tot:
                tot[k] += r[k]
        n = max(tot["n"], 1)
        return {"sip": tot["sip"] / n, "ang": tot["ang"] / n, "pos_cm": 100 * tot["pos"] / n, "mesh_cm": 100 * tot["mesh"] / n if mesh else None,
                "jitter": tot["jit"] / max(tot["njit"], 1) / 100, "frames": tot["n"]}


# ------------------------------------------------------------------ train / eval
def train(a):
    torch.manual_seed(a.seed); dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(sum([glob.glob(str(Path(a.data) / pat)) for pat in a.train.split(",")], []))
    va = val_sequences(a.data, a.val_from); tr = train_entries(files, {v[0] for v in va}, a.frac, a.seed)
    groups = None
    if a.tok:                                                     # --token_as: every training window carries that group (fine-tuning a --tok model on DIP-IMU train as "amass")
        groups = [GROUPS.index(a.token_as)] * len(files) if a.token_as else [group_of(f, a.data) for f in files]
    eg = GROUPS.index(a.eval_token) if a.tok else None            # the group asked for on validation and test data
    W = Windows(files, tr, a.T, groups); tests = {k: load_files([str(Path(a.data) / f)]) for k, f in TEST_SETS.items() if (Path(a.data) / f).exists()}
    cfg = dict(d=a.d, layers=a.layers, heads=a.heads or max(1, a.d // 64), ff=a.ff or 4 * a.d, drop=a.drop, T=a.T)
    if a.tok:
        cfg["tok"] = len(GROUPS)
    model = build(cfg, a.T).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu")["state_dict"])
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * (a.lr_min + (1 - a.lr_min) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    ev = Evaluator(dev); gen = np.random.default_rng(a.seed); best = (1e9, -1); t0 = time.time(); run = 0.0
    meta = dict(cfg=cfg, params=nparam, train_hours=W.hours, train_seqs=len(tr), val_seqs=len(va), frac=a.frac, files=[Path(f).name for f in files], steps=a.steps, bs=a.bs, lr=a.lr,
                seed=a.seed, init=a.init, accum=a.accum, tok=a.tok, eval_token=a.eval_token if a.tok else "", token_as=a.token_as if a.tok else "")
    print(json.dumps(meta), flush=True); (out / "meta.json").write_text(json.dumps(meta))
    log = open(out / "log.jsonl", "a")
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            r = {"step": step, "train_loss": run, "sec": time.time() - t0, "val": ev.dataset(model, va, a.T, a.T // 4, g=eg)}
            for k, s in tests.items():
                r[k] = ev.dataset(model, s, a.T, a.T // 4, g=eg)
            log.write(json.dumps(r) + "\n"); log.flush()
            print(f"step {step}/{a.steps} loss {run:.5f} | val sip {r['val']['sip']:.2f} ang {r['val']['ang']:.2f} | " + " | ".join(
                f"{k} sip {r[k]['sip']:.2f} ang {r[k]['ang']:.2f} pos {r[k]['pos_cm']:.2f}" for k in tests) + f" ({time.time() - t0:.0f}s)", flush=True)
            if r["val"]["ang"] < best[0]:
                best = (r["val"]["ang"], step); torch.save({"state_dict": model.state_dict(), "cfg": cfg, "step": step}, out / "best.pt")
            model.train()
        if step == a.steps:
            break
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(step)
        opt.zero_grad(set_to_none=True); lv = 0.0
        for _ in range(a.accum):                                  # --bs windows per step in --accum equal parts (memory of the large models)
            x, y, g = W.batch(a.bs // a.accum, gen); x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if a.noise > 0:                                       # optional input noise (off by default: clean synthetic sensors as TransPose)
                x = x + a.noise * torch.randn_like(x)
            loss = nn.functional.mse_loss(model(x, g.to(dev) if a.tok else None), y) / a.accum; loss.backward(); lv += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run = lv if step == 0 else 0.98 * run + 0.02 * lv
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "step": a.steps}, out / "last.pt")
    if a.pick == "best":                                          # fine-tuning on real data reports the last step: the synthetic validation set cannot choose there
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu")["state_dict"])
    model.eval()
    fin = dict(meta, best_step=best[1] if a.pick == "best" else a.steps, pick=a.pick, val=ev.dataset(model, va, a.T, a.T // 4, mesh=True, g=eg), sec=time.time() - t0)
    for k, s in tests.items():
        fin[k] = ev.dataset(model, s, a.T, a.T // 4, mesh=True, g=eg)
    (out / "final.json").write_text(json.dumps(fin)); print("FINAL " + json.dumps(fin), flush=True); print("SIX TRAIN DONE", flush=True)


def evaluate(a):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"); ck = torch.load(a.ckpt, map_location="cpu"); cfg = ck["cfg"]
    model = build(cfg, cfg["T"]).to(dev); model.load_state_dict(ck["state_dict"]); model.eval(); ev = Evaluator(dev)
    eg = GROUPS.index(a.token) if cfg.get("tok") else None
    for k, f in TEST_SETS.items():
        if (Path(a.data) / f).exists():
            print(k, json.dumps(ev.dataset(model, load_files([str(Path(a.data) / f)]), cfg["T"], a.stride or cfg["T"] // 4, mesh=bool(a.mesh), g=eg)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--out", required=True); t.add_argument("--train", default="amass/*.pt")
    t.add_argument("--val_from", default="amass/*.pt", help="glob (relative to --data): the files whose fixed 2 %% of sequences is the synthetic validation set of every run")
    t.add_argument("--frac", type=float, default=1.0); t.add_argument("--T", type=int, default=120); t.add_argument("--d", type=int, default=256); t.add_argument("--layers", type=int, default=6)
    t.add_argument("--heads", type=int, default=0); t.add_argument("--ff", type=int, default=0); t.add_argument("--drop", type=float, default=0.1); t.add_argument("--bs", type=int, default=256)
    t.add_argument("--steps", type=int, default=40000); t.add_argument("--lr", type=float, default=3e-4); t.add_argument("--lr_min", type=float, default=0.02); t.add_argument("--warmup", type=int, default=1000)
    t.add_argument("--wd", type=float, default=0.01); t.add_argument("--noise", type=float, default=0.0); t.add_argument("--eval_every", type=int, default=2000); t.add_argument("--seed", type=int, default=1)
    t.add_argument("--init", default="", help="checkpoint to start from (fine-tuning)"); t.add_argument("--pick", default="best", choices=["best", "last"], help="checkpoint reported in final.json"); t.add_argument("--accum", type=int, default=1, help="split each step's batch into this many parts")
    t.add_argument("--tok", type=int, default=0, help="1: dataset tokens (one learned input vector per dataset group, see GROUPS)"); t.add_argument("--eval_token", default="amass", help="group asked for on validation / test data (--tok)")
    t.add_argument("--token_as", default="", help="--tok: give every training window this group instead of its own (fine-tuning)")
    c = sub.add_parser("cache", help="build the memory-mapped caches of data files ahead of the runs"); c.add_argument("--data", required=True); c.add_argument("--train", default="amass/*.pt")
    e = sub.add_parser("eval"); e.add_argument("--data", required=True); e.add_argument("--ckpt", required=True); e.add_argument("--mesh", type=int, default=1); e.add_argument("--stride", type=int, default=0); e.add_argument("--token", default="amass", help="group asked of a --tok model")
    a = ap.parse_args()
    if a.cmd == "cache":
        for f in sorted(sum([glob.glob(str(Path(a.data) / pat)) for pat in a.train.split(",")], [])):
            x, _, names, lens = cache_of(f); print(f"{Path(f).name}: {len(names)} sequences, {len(x) / 216000:.2f} h", flush=True)
        print("SIX CACHE DONE", flush=True)
    else:
        {"train": train, "eval": evaluate}[a.cmd](a)
