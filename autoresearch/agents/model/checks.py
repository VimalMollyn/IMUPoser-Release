"""CPU checks of the three options added to the copy of six_imu.py in this folder (no training, a few seconds).

  python checks.py <original six_imu.py> <modified six_imu.py> <data dir with a few cached files>

1  default path: same seed -> identical initial weights, identical loss, identical batches as the original file
2  --ctx: with its (zero-initialised) feedback switched off the layer loop equals the stock encoder; a run of K windows and an
   explicit summary give the same output; the K windows of a training run come from one sequence
3  --stok: group + NG * kind is decoded correctly; a model without the option is untouched
4  --loss geo: the angle inside the loss equals the evaluator's angle
"""
import importlib.util, glob, sys
from pathlib import Path
import numpy as np
import torch


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


orig, new = load(sys.argv[1], "six_orig"), load(sys.argv[2], "six_new"); data = sys.argv[3]
torch.set_num_threads(4)
cfg = dict(d=64, layers=3, heads=2, ff=128, drop=0.1, T=120, tok=8)
files = sorted(glob.glob(str(Path(data) / "amass/*.pt")) + glob.glob(str(Path(data) / "nymeria_x*/*.pt")))

# 1 ---------------------------------------------------------------- default path
torch.manual_seed(1); a = orig.build(cfg); torch.manual_seed(1); b = new.build(cfg)
sa, sb = a.state_dict(), b.state_dict()
assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa), "initial weights differ"
idx_o, idx_n = orig.index_of(files), new.index_of(files); assert idx_o == idx_n
Wo = orig.Windows(files, idx_o, 120, [orig.group_of(f, data) for f in files]); Wn = new.Windows(files, idx_n, 120, [new.group_of(f, data) for f in files])
ro, rn = np.random.default_rng(3), np.random.default_rng(3)
for _ in range(3):
    bo, bn = Wo.batch(16, ro), Wn.batch(16, rn); assert all(torch.equal(u, v) for u, v in zip(bo, bn)), "batches differ"
x, y, g = bn
torch.manual_seed(5); la = a.loss(x, y, g); torch.manual_seed(5); lb = b.loss(x, y, g)
assert torch.equal(la, lb), (la, lb)
a.eval(); b.eval()
with torch.no_grad():
    assert torch.equal(a(x, g), b(x, g)) and torch.equal(orig.predict(a, x[0], 120, 30, torch.device("cpu"), g=0), new.predict(b, x[0], 120, 30, torch.device("cpu"), g=0))
print(f"1 default path: weights, batches, loss ({la.item():.6f}), outputs and predict() identical to the original file")

# 2 ---------------------------------------------------------------- --ctx
torch.manual_seed(1); c = new.build(dict(cfg, ctx=4)); c.eval()
c.load_state_dict(sb, strict=False)                                # same encoder weights as the plain model; the feedback MLP ends in zeros
with torch.no_grad():
    d0 = (c(x, g) - b(x, g)).abs().max().item()
    torch.nn.init.normal_(c.ctxp[2].weight, std=0.5)               # now let the summary act
    run = c.out(c.feat(x, g, k=4)); s = c.feat(x, g, True); cg = s.view(-1, 4, s.shape[-1]).mean(1, keepdim=True).expand(-1, 4, -1).reshape(s.shape)
    d1 = (run - c(x, g, cg)).abs().max().item(); d2 = (run - c(x, g)).abs().max().item()
    seq = torch.cat([x[0], x[1], x[2]])                            # predict(): one summary for the whole recording
    new.CTX_EVAL = "seq"; p_seq = new.predict(c, seq, 120, 30, torch.device("cpu"), g=0); new.CTX_EVAL = "win"; p_win = new.predict(c, seq, 120, 30, torch.device("cpu"), g=0); new.CTX_EVAL = "seq"
    st = list(range(0, len(seq) - 119, 30)); w = torch.stack([seq[i:i + 120] for i in st]); gv = torch.zeros(len(w), dtype=torch.long)
    ref = torch.zeros(len(seq), 90); cnt = torch.zeros(len(seq), 1); pw = c(w, gv, c.feat(w, gv, True).mean(0, keepdim=True).expand(len(w), -1))
    for k_, i in enumerate(st):
        ref[i:i + 120] += pw[k_]; cnt[i:i + 120] += 1
    d3 = (p_seq - ref / cnt).abs().max().item(); d4 = (p_seq - p_win).abs().max().item()
assert d0 < 1e-5 and d1 < 1e-5 and d2 > 1e-3 and d3 < 1e-5 and d4 > 1e-3, (d0, d1, d2, d3, d4)
xs, ys, gs = Wn.batch(16, np.random.default_rng(7), 4); cum = np.concatenate([[0], Wn.cum])
rr = np.random.default_rng(7); r0 = rr.integers(0, int(Wn.cum[-1]), 4); si = np.repeat(np.searchsorted(Wn.cum, r0, side="right"), 4)
ok = True
for k_ in range(16):                                               # every row must be a window of the sequence its run was drawn for
    fi, o, n = Wn.ent[si[k_]]; mm = Wn.mm[fi][0]; row = xs[k_].numpy().astype(np.float16); hit = np.flatnonzero((np.asarray(mm[o:o + n - 119]) == row[0]).all(1)) + o
    ok &= any(np.array_equal(mm[s_:s_ + 120], row) for s_ in hit)
starts = len({tuple(xs[k_, 0, :6].tolist()) for k_ in range(16)})
assert ok and starts > 4, (ok, starts)
print(f"2 --ctx: feedback off = stock encoder (max diff {d0:.1e}); run of K = explicit summary ({d1:.1e}); summary changes the output ({d2:.2f}); "
      f"predict() pools over the recording ({d3:.1e}; differs from per-window pooling by {d4:.2f}); 4 runs x 4 windows, each run inside one sequence, {starts} distinct starts")

# 3 ---------------------------------------------------------------- --stok
torch.manual_seed(1); e = new.build(dict(cfg, stok=1)); e.eval(); miss = e.load_state_dict(sb, strict=False); assert miss.missing_keys == ["stok.weight"]
with torch.no_grad():
    d5 = (e(x, g) - b(x, g)).abs().max().item(); e.stok.weight[1].normal_(std=0.5)
    kind = torch.tensor([0, 1] * 8); out = e(x, g + new.NG * kind); ref = b(x, g)
    d6 = (out[kind == 0] - ref[kind == 0]).abs().max().item(); d7 = (out[kind == 1] - ref[kind == 1]).abs().max().item()
assert d5 == 0 and d6 == 0 and d7 > 1e-3
kinds = {Path(f).parent.name: new.sensor_of(f, data) for f in files}; kinds["dip_train.pt"] = new.sensor_of(str(Path(data) / "dip_train.pt"), data)
Ws = new.Windows(files, idx_n, 120, [new.group_of(f, data) for f in files], sens=[new.sensor_of(f, data) for f in files]); gs = Ws.batch(64, np.random.default_rng(1))[2]
assert kinds.get("amass") == 0 and kinds.get("nymeria_xdir", 1) == 1 and kinds.get("nymeria_xdsyn", 0) == 0 and kinds["dip_train.pt"] == 1
print(f"3 --stok: zero vectors = plain model ({d5:.0e}); only rows asked as 'measured' change ({d6:.0e} / {d7:.2f}); sensor kinds {kinds}; ids in a batch {sorted(set(gs.tolist()))}")

# 4 ---------------------------------------------------------------- --loss geo
torch.manual_seed(2); f = new.build(dict(cfg, loss="geo", geo_delta=1e-9, geo_w=1.0, geo_mse=0.0))        # delta -> 0: the loss is the mean angle itself
p = torch.randn(4, 120, 90); A, Bm = new.r6d_to_mat(p.view(4, 120, 15, 6)), new.r6d_to_mat(y[:4].view(4, 120, 15, 6))
ang = torch.deg2rad(new.angle_deg(A, Bm)).mean().item(); lg = f.pose_loss(p, y[:4]).item()
pp = p.clone().requires_grad_(True); f.pose_loss(pp, y[:4]).backward(); f2 = new.build(dict(cfg, loss="geo")); yy = y[:4].clone().requires_grad_(True); f2.pose_loss(yy, y[:4]).backward()
assert abs(ang - lg) < 1e-4 and torch.isfinite(pp.grad).all() and torch.isfinite(yy.grad).all(), (ang, lg)
print(f"4 --loss geo: mean angle in the loss {lg:.5f} rad = evaluator's {ang:.5f} rad; gradients finite, also at zero error")
print("ALL CHECKS PASSED")
