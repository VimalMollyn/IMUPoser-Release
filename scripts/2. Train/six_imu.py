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


class Windows:
    """All training sequences as two big tensors and a table of valid window starts; random windows on demand."""
    def __init__(self, seqs, T, rot_aug=False):
        xs, ys, starts, off = [], [], [], 0
        for _, acc, ori, pose in seqs:
            if len(acc) < T:
                continue
            xs.append(normalize_input(acc, ori).half()); ys.append(target_of(pose).half())
            starts.append(torch.arange(off, off + len(acc) - T + 1)); off += len(acc)
        self.x, self.y, self.starts, self.T = torch.cat(xs), torch.cat(ys), torch.cat(starts), T
        self.hours = len(self.x) / 216000

    def batch(self, B, gen):
        s = self.starts[torch.randint(len(self.starts), (B,), generator=gen)]
        idx = s[:, None] + torch.arange(self.T)[None]
        return self.x[idx].float(), self.y[idx].float()


def split_train_val(seqs, frac, seed, val_frac=0.02):
    """A fixed 2 % of the sequences (by a seed-0 permutation, never trained on at any --frac) is the synthetic validation
    set; of the rest, sequences are added in a fixed order until --frac of the frames is reached (nested subsets)."""
    g = torch.Generator().manual_seed(0); perm = torch.randperm(len(seqs), generator=g).tolist()
    nval = max(1, int(round(val_frac * len(seqs)))); val = [seqs[i] for i in perm[:nval]]; rest = [seqs[i] for i in perm[nval:]]
    g2 = torch.Generator().manual_seed(1000 + seed); order = torch.randperm(len(rest), generator=g2).tolist()
    total = sum(len(s[1]) for s in rest); train, n = [], 0
    for i in order:
        if n >= frac * total:
            break
        train.append(rest[i]); n += len(rest[i][1])
    return train, val


# ------------------------------------------------------------------ model
class Net(nn.Module):
    def __init__(self, d, layers, heads, ff, drop, T):
        super().__init__()
        self.inp = nn.Linear(72, d)
        pe = torch.zeros(4096, d); pos = torch.arange(4096).unsqueeze(1); div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div); self.register_buffer("pe", pe, persistent=False)
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); self.norm = nn.LayerNorm(d); self.out = nn.Linear(d, 90)

    def forward(self, x):
        h = self.inp(x) + self.pe[:x.shape[1]]
        return self.out(self.norm(self.enc(h)))


def build(cfg, T): return Net(cfg["d"], cfg["layers"], cfg["heads"], cfg["ff"], cfg["drop"], T)


@torch.no_grad()
def predict(model, x, T, stride, dev, bs=256):
    """Sliding windows over one sequence (T,72), overlapping predictions averaged in 6D."""
    n = len(x)
    if n < T:
        x = torch.cat([x, x[-1:].expand(T - n, -1)])
    st = list(range(0, len(x) - T + 1, stride))
    if st[-1] != len(x) - T:
        st.append(len(x) - T)
    acc = torch.zeros(len(x), 90, device=dev); cnt = torch.zeros(len(x), 1, device=dev)
    for b in range(0, len(st), bs):
        w = torch.stack([x[s:s + T] for s in st[b:b + bs]]).to(dev); p = model(w)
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

    def dataset(self, model, seqs, T, stride, mesh=False):
        tot = {"n": 0, "njit": 0, "sip": 0.0, "ang": 0.0, "pos": 0.0, "mesh": 0.0, "jit": 0.0}
        for _, acc, ori, pose in seqs:
            x = normalize_input(acc, ori); p = predict(model, x, T, stride, self.dev)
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
    seqs = load_files(files); tr, va = split_train_val(seqs, a.frac, a.seed)
    if a.val_only_from:                                          # validation sequences always from these files (same set at every data mix)
        base = load_files(sorted(glob.glob(str(Path(a.data) / a.val_only_from)))); _, va = split_train_val(base, 1.0, a.seed)
    W = Windows(tr, a.T); tests = {k: load_files([str(Path(a.data) / f)]) for k, f in TEST_SETS.items() if (Path(a.data) / f).exists()}
    cfg = dict(d=a.d, layers=a.layers, heads=a.heads or max(1, a.d // 64), ff=a.ff or 4 * a.d, drop=a.drop, T=a.T)
    model = build(cfg, a.T).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu")["state_dict"])
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
    sched = lambda s: min(1.0, (s + 1) / a.warmup) * (a.lr_min + (1 - a.lr_min) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    ev = Evaluator(dev); gen = torch.Generator().manual_seed(a.seed); best = (1e9, -1); t0 = time.time(); run = 0.0
    meta = dict(cfg=cfg, params=nparam, train_hours=W.hours, train_seqs=len(tr), val_seqs=len(va), frac=a.frac, files=[Path(f).name for f in files], steps=a.steps, bs=a.bs, lr=a.lr,
                seed=a.seed, init=a.init)
    print(json.dumps(meta), flush=True); (out / "meta.json").write_text(json.dumps(meta))
    log = open(out / "log.jsonl", "a")
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            r = {"step": step, "train_loss": run, "sec": time.time() - t0, "val": ev.dataset(model, va, a.T, a.T // 4)}
            for k, s in tests.items():
                r[k] = ev.dataset(model, s, a.T, a.T // 4)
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
        x, y = W.batch(a.bs, gen); x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        if a.noise > 0:                                           # optional input noise (off by default: clean synthetic sensors as TransPose)
            x = x + a.noise * torch.randn_like(x)
        loss = nn.functional.mse_loss(model(x), y)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        run = loss.item() if step == 0 else 0.98 * run + 0.02 * loss.item()
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "step": a.steps}, out / "last.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu")["state_dict"]); model.eval()
    fin = dict(meta, best_step=best[1], val=ev.dataset(model, va, a.T, a.T // 4, mesh=True), sec=time.time() - t0)
    for k, s in tests.items():
        fin[k] = ev.dataset(model, s, a.T, a.T // 4, mesh=True)
    (out / "final.json").write_text(json.dumps(fin)); print("FINAL " + json.dumps(fin), flush=True); print("SIX TRAIN DONE", flush=True)


def evaluate(a):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"); ck = torch.load(a.ckpt, map_location="cpu"); cfg = ck["cfg"]
    model = build(cfg, cfg["T"]).to(dev); model.load_state_dict(ck["state_dict"]); model.eval(); ev = Evaluator(dev)
    for k, f in TEST_SETS.items():
        if (Path(a.data) / f).exists():
            print(k, json.dumps(ev.dataset(model, load_files([str(Path(a.data) / f)]), cfg["T"], a.stride or cfg["T"] // 4, mesh=bool(a.mesh))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--out", required=True); t.add_argument("--train", default="amass/*.pt")
    t.add_argument("--val_only_from", default="", help="glob (relative to --data): take the validation sequences from these files whatever --train is")
    t.add_argument("--frac", type=float, default=1.0); t.add_argument("--T", type=int, default=120); t.add_argument("--d", type=int, default=256); t.add_argument("--layers", type=int, default=6)
    t.add_argument("--heads", type=int, default=0); t.add_argument("--ff", type=int, default=0); t.add_argument("--drop", type=float, default=0.1); t.add_argument("--bs", type=int, default=256)
    t.add_argument("--steps", type=int, default=40000); t.add_argument("--lr", type=float, default=3e-4); t.add_argument("--lr_min", type=float, default=0.02); t.add_argument("--warmup", type=int, default=1000)
    t.add_argument("--wd", type=float, default=0.01); t.add_argument("--noise", type=float, default=0.0); t.add_argument("--eval_every", type=int, default=2000); t.add_argument("--seed", type=int, default=1)
    t.add_argument("--init", default="", help="checkpoint to start from (fine-tuning)")
    e = sub.add_parser("eval"); e.add_argument("--data", required=True); e.add_argument("--ckpt", required=True); e.add_argument("--mesh", type=int, default=1); e.add_argument("--stride", type=int, default=0)
    a = ap.parse_args()
    {"train": train, "eval": evaluate}[a.cmd](a)
