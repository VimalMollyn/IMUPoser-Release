r"""Generative pretraining of IMUPoser: train the mixture-density model (imuposer.models.gen_poser.GenPoser) by
maximum likelihood on the same data and device combinations as the public generalist, starting from the trained
regressor.  This is the "model trained the normal way, with an output you can sample from" that reward tuning
(arXiv 2302.08242) starts from; reward_tune.py --policy gen then tunes it.

  python gen_pretrain.py --ckpt <regressor.ckpt> --data_dir <processed_25fps dir> --out <dir> [--K 4] [--steps 30000]
Validation (fixed slice of ACCAD + MPI_HDM05) by number of devices:
  nll        negative log-likelihood per output dimension (nats) -- the training objective
  mode / mean  joint error (cm) and SIP (deg) of the committed decode (most likely component per body part) and of
             the mixture mean; "motion" = predicted joint speed / labelled joint speed (1 = as lively as the labels)
  best-of-8  joint error of the best of 8 samples per frame (how much of the truth the distribution covers)
  conf       mean probability of the most likely component (1/K = the weights carry no information)
Saves best.ckpt (lowest validation nll) and last.ckpt: {"gen_state_dict", "K", "sigma0", ...}."""
import os, sys, json, time, math, argparse
from pathlib import Path
import numpy as np, torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from imuposer.config import Config, amass_combos
from imuposer.models.utils import get_model
from imuposer.models.gen_poser import GenPoser
from imuposer.datasets.utils import get_datamodule
from imuposer.smpl.parametricModel import ParametricModel
from reward_tune import Rewards, flat, REPO, SIP, FPS


@torch.no_grad()
def validate_gen(model, rw, batches, dev, n_samples=8):
    A = {n: dict(nll=0.0, n=0, conf=0.0, best=0.0, **{f"{d}_{q}": 0.0 for d in ("mode", "mean") for q in ("je", "sip", "spd")}, gspd=0.0, ns=0) for n in (1, 2, 3)}
    for x, tgt, lens in batches:
        x, tgt = x.to(dev), tgt.to(dev); out = model(x, lens); y = flat(tgt[:, :, :144], lens); xv = flat(x, lens)
        nd = (xv[:, 15:60].reshape(-1, 5, 9).abs().sum(-1) > 0).sum(1)
        lp, _ = model.log_prob(out, y); Rt, gt, jt = rw.joints(y)
        first = torch.zeros(len(y), dtype=torch.bool, device=dev); s = 0
        for L in lens: first[s] = True; s += L
        dec = {d: rw.joints(model.decode(out, d)) for d in ("mode", "mean")}
        best = torch.full((len(y),), 1e9, device=dev)
        for _ in range(n_samples): best = torch.minimum(best, (rw.joints(model.sample(out)[0])[2] - jt).norm(dim=-1).mean(1))
        gs = torch.zeros(len(y), device=dev); gs[1:] = ((jt[1:] - jt[:-1]) * FPS).norm(dim=-1).mean(1); gs[first] = 0
        for k in (1, 2, 3):
            m = nd == k; n = int(m.sum())
            if n == 0: continue
            a = A[k]; a["n"] += n; a["nll"] += float(-lp[m].sum()) / 144; a["conf"] += float(out["log_pi"][m].exp().amax(-1).mean(1).sum()); a["best"] += float(best[m].sum()) * 100
            a["gspd"] += float(gs[m].sum())
            for d, (Rp, gp, jp) in dec.items():
                cos = ((gp[:, SIP] * gt[:, SIP]).sum((-1, -2)) - 1) / 2
                sp = torch.zeros(len(y), device=dev); sp[1:] = ((jp[1:] - jp[:-1]) * FPS).norm(dim=-1).mean(1); sp[first] = 0
                a[f"{d}_je"] += float((jp - jt).norm(dim=-1).mean(1)[m].sum()) * 100; a[f"{d}_sip"] += float(torch.rad2deg(torch.acos(cos.clamp(-1, 1))).mean(1)[m].sum()); a[f"{d}_spd"] += float(sp[m].sum())
    res = {}
    for k, a in A.items():
        n = max(a["n"], 1); res[k] = dict(nll=a["nll"] / n, conf=a["conf"] / n, best=a["best"] / n, **{f"{d}_{q}": a[f"{d}_{q}"] / n for d in ("mode", "mean") for q in ("je", "sip")},
                                           mode_motion=a["mode_spd"] / max(a["gspd"], 1e-9), mean_motion=a["mean_spd"] / max(a["gspd"], 1e-9))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="regressor checkpoint to start from (not needed with --scratch 1)"); ap.add_argument("--data_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", type=int, default=0, help="1 = random initialisation, no regressor: component means start at the mean pose (plus the usual offsets), widths at the spread of the targets")
    ap.add_argument("--K", type=int, default=4); ap.add_argument("--spread", type=float, default=0.5)
    ap.add_argument("--dropout", type=float, default=0.2, help="dropout on the raw input, as in the regressor's recipe (0 = the first version, which lost accuracy on real data)")
    ap.add_argument("--steps", type=int, default=30000); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--log_every", type=int, default=100); ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--val_batches", type=int, default=12); ap.add_argument("--sigma_batches", type=int, default=40); ap.add_argument("--device", default="0")
    ap.add_argument("--train_combo", default="", help="one device combination (e.g. lw_rp_h): train and validate on it only, for a single-combination model")
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    config = Config(model="GlobalModelIMUPoser", project_root_dir=str(REPO), joints_set=amass_combos["global"], normalize="no_translation",
                    r6d=True, loss_type="mse", use_joint_loss=True, device=a.device, mkdir=False)
    config.processed_imu_poser_25fps = Path(a.data_dir); config.original_train_only = True; config.batch_size = a.bs
    config.train_combo = a.train_combo or None
    dev = config.device; out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True); logf = open(out_dir / "log.jsonl", "a")
    assert a.scratch or a.ckpt, "give --ckpt <regressor> or --scratch 1"
    if not a.scratch:
        reg = get_model(config); sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"]; reg.load_state_dict(sd, strict=False); reg = reg.to(dev).eval()
    bm = ParametricModel(config.og_smpl_model_path, device=dev)

    class _A: kappa, delta, tau, lam, imu_acc = 0.10, 0.10, 0.01, 0.5, 0.0
    rw = Rewards(bm, _A, dev)
    dm = get_datamodule(config); dm.setup(); dm.train_dataset.augment = False; train = dm.train_dataloader(); val = []
    for i, b in enumerate(dm.val_dataloader()):
        if i % 7 == 0: val.append((b[0], b[1], b[2]))
        if len(val) >= a.val_batches: break
    with torch.no_grad():                               # starting sigma: the regressor's residual, or (from scratch) the spread of the targets
        s1 = torch.zeros(144, device=dev); s2 = torch.zeros(144, device=dev); n = 0
        for i, (x, tgt, lens, _) in enumerate(train):
            if i >= a.sigma_batches: break
            x, tgt = x.to(dev), tgt.to(dev); t = flat(tgt[:, :, :144], lens)
            r = t if a.scratch else flat(reg(x, lens)[:, :, :144], lens) - t
            s1 += r.sum(0); s2 += (r ** 2).sum(0); n += len(r)
        mean0 = s1 / n; sigma0 = ((s2 / n - mean0 ** 2) if a.scratch else s2 / n).sqrt().clamp_min(1e-3)
    if a.scratch:
        model = GenPoser(K=a.K, p_drop=a.dropout)
        g = torch.Generator().manual_seed(a.seed); off = torch.randn(a.K, 144, generator=g) * sigma0.cpu() * a.spread; off[0] = 0
        with torch.no_grad():
            model.mu.bias.copy_((mean0.cpu()[None] + off).reshape(-1)); model.ls.weight.zero_(); model.ls.bias.copy_(sigma0.cpu().log().repeat(a.K)); model.pi.weight.zero_(); model.pi.bias.zero_()
        model = model.to(dev)
    else:
        model = GenPoser.from_regressor(sd, a.K, sigma0, a.spread, a.seed, a.dropout).to(dev); del reg
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))))
    print(f"[gen_pretrain] K {a.K}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, {len(dm.train_dataset)} training items, {a.steps} steps of {a.bs}, lr {a.lr}, input dropout {a.dropout}; starting sigma mean {float(sigma0.mean()):.4f}", flush=True)
    best = [1e9]

    def do_eval(step):
        model.eval(); v = validate_gen(model, rw, val, dev); model.train(); ks = [k for k in v if v[k]["mode_je"] > 0] or list(v); nll = float(np.mean([v[k]["nll"] for k in ks]))      # device counts that occur (one with --train_combo)
        logf.write(json.dumps(dict(step=step, val=v)) + "\n"); logf.flush()
        print(f"  val @ {step}: nll/dim {nll:+.4f} | " + " | ".join(f"{k} dev: mode {v[k]['mode_je']:.2f} cm (motion {v[k]['mode_motion']:.2f}), mean {v[k]['mean_je']:.2f} cm (motion {v[k]['mean_motion']:.2f}), best-of-8 {v[k]['best']:.2f}, conf {v[k]['conf']:.2f}" for k in (1, 2, 3)), flush=True)
        ck = {"gen_state_dict": model.state_dict(), "K": a.K, "hidden": 512, "layers": 2, "sigma0": sigma0.cpu(), "p_drop": a.dropout, "step": step, "val": v, "args": vars(a)}
        torch.save(ck, out_dir / "last.ckpt")
        if nll < best[0]: best[0] = nll; torch.save(ck, out_dir / "best.ckpt")
    do_eval(0); step, t0, run = 0, time.time(), [0.0, 0]
    while step < a.steps:
        for x, tgt, lens, _ in train:
            x, tgt = x.to(dev), tgt.to(dev); o = model(x, lens); lp, _ = model.log_prob(o, flat(tgt[:, :, :144], lens)); loss = -(lp / 144).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            run[0] += float(loss); run[1] += 1
            if step % a.log_every == 0:
                print(f"step {step}/{a.steps}  nll/dim {run[0] / run[1]:+.4f}  lr {sched.get_last_lr()[0]:.2e}  ({time.time() - t0:.0f}s)", flush=True)
                logf.write(json.dumps(dict(step=step, nll=run[0] / run[1], sec=time.time() - t0)) + "\n"); logf.flush(); run = [0.0, 0]
            if step % a.eval_every == 0 or step == a.steps: do_eval(step)
            if step >= a.steps: break
    print(f"GEN PRETRAIN DONE best val nll/dim {best[0]:+.4f}", flush=True)


if __name__ == "__main__":
    main()
