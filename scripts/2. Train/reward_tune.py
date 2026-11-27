r"""Reward tuning of a trained IMUPoser regressor, after "Tuning computer vision models with task rewards"
(Pinto et al., arXiv 2302.08242): take a model trained the normal way, make its output a distribution that can be
sampled, and fine-tune it with REINFORCE where a second sample of the same input is the baseline.

Base model   the public IMUPoser generalist (GlobalModelIMUPoser LSTM, all 24 device combinations, 6D rotations).
Output head  a diagonal Gaussian around the regressor's output mu(x) (144 = 24 joints x 6D), one sigma per output
             dimension, fitted by maximum likelihood with mu frozen (= the residual RMS on training data), times
             --sigma_scale.  Sampling y = mu + sigma * eps, one independent eps per frame.
Update (--mode rl)      for every frame: y1, y2 ~ p(.|x);  loss = -(R(y1) - R(y2)) * log p(y1 | x)   (rewards carry
             no gradient; only y1 gets a gradient, y2 is the baseline -- the paper's two-sample estimator, applied per
             frame because every frame is one pose output with its own reward).
--mode loss  the same reward term as an ordinary loss: loss = -R(mu(x)), back-propagated (only for differentiable R).
--mode base  ordinary training continued (the model's own loss: MSE on 6D rotations + MSE on joints).
Constant learning rate, no regularisation, no weight decay, no gradient clipping (the paper's recipe; the paper used
an Adafactor variant, this uses Adam).  Dropout is off in every mode so that both samples see the same mu.

Rewards (per frame)
  mpjpe    -(official IMUPoser joint error): root, ankles, feet, wrists and hands set to identity in prediction and
           label, forward kinematics, mean Euclidean distance over the 24 joints (m).                [differentiable]
  pck      fraction of the 24 joints within --kappa metres (same joints / convention).              [not differentiable]
  taihri   lam * exp(-E / tau) + (1 - lam) * pck,  E = mean Huber_delta(distance)  (TAIHRI, arXiv 2604.08921, Sec. 3.5).
           The paper does not state lam, delta, kappa, tau; here kappa = delta = 0.10 m, tau = delta^2, lam = 0.5
           unless overridden.  --mode loss uses the exp term alone (the pck term has no gradient).
  exp      the exp(-E / tau) term alone.                                                             [differentiable]
  imu      IMU consistency, no labels: -(mean geodesic angle, rad) between the predicted global orientation of the
           device-carrying bones (full predicted pose, root included) and the measured sensor orientation, present
           devices only.  --imu_acc w adds  -w * |acc from predicted sensor-joint positions - measured acc| (scaled
           units), which needs temporally smooth samples (--smooth).                                 [differentiable]
Sampled dimensions: for the pose rewards only the 15 scored joints are sampled (the others cannot change the reward
and would only add noise to the estimator); for the IMU reward all 24.

  python reward_tune.py --ckpt <base.ckpt> --data_dir <processed_25fps dir> --out <dir> --reward pck --mode rl \
      [--lr 1e-6] [--steps 10000] [--bs 256] [--sigma_scale 1.0] [--seed 1] [--eval_every 1000] [--real_files "a.pt b.pt"]
Logs every --log_every steps; validates mu on a fixed slice of the AMASS validation sets (ACCAD, MPI_HDM05) by number
of devices: joint error (cm), SIP (deg), jitter (10^2 m/s^3), reward.  Saves step_<n>.ckpt ({"state_dict": ...},
readable by eval_dip.py and eval_reward_tune.py)."""
import os, sys, json, time, argparse
from pathlib import Path
import numpy as np, torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from imuposer.config import Config, amass_combos
from imuposer.models.utils import get_model
from imuposer.datasets.utils import get_datamodule, pad_seq
from imuposer.smpl.parametricModel import ParametricModel
from imuposer.math.angular import r6d_to_rotation_matrix, rotation_matrix_to_r6d

REPO = Path(__file__).resolve().parents[2]
IGNORED = [0, 7, 8, 10, 11, 20, 21, 22, 23]; SIP = [1, 2, 16, 17]; IMU_J = [18, 19, 1, 2, 15]; FPS = 25.0


class Rewards:
    """per-frame rewards of a batch of 6D poses y (N,144); differentiable in y where the reward is"""
    def __init__(self, bm, a, dev):
        self.bm, self.a, self.dev = bm, a, dev
        self.I3 = torch.eye(3, device=dev); self.ign = torch.tensor(IGNORED, device=dev)

    def joints(self, r6d, relative=True):
        R = r6d_to_rotation_matrix(r6d.reshape(-1, 6)).view(-1, 24, 3, 3)
        if relative:
            R = R.clone(); R[:, self.ign] = self.I3
        g, j = self.bm.forward_kinematics(R)[:2]
        return R, g, j

    def dist(self, y, tgt_j):                       # (N,24) joint distances, official convention
        return (self.joints(y)[2] - tgt_j).norm(dim=-1)

    def huber_E(self, d):
        dl = self.a.delta
        return torch.where(d <= dl, 0.5 * d * d, dl * (d - 0.5 * dl)).mean(1)

    def imu_angle(self, y, x):                      # mean geodesic angle (rad) over present devices, per frame
        g = self.joints(y, relative=False)[1][:, IMU_J]                              # (N,5,3,3)
        obs = x[:, 15:60].reshape(-1, 5, 3, 3); m = (obs.abs().flatten(2).sum(-1) > 0).float()
        cos = ((g * obs).sum((-1, -2)) - 1) / 2
        ang = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
        return (ang * m).sum(1) / m.sum(1).clamp_min(1)

    def __call__(self, name, y, tgt_j, x, lens=None):
        if name == "imu":
            r = -self.imu_angle(y, x)
            if self.a.imu_acc > 0:                  # acceleration consistency on whole sequences (needs lens)
                r = r - self.a.imu_acc * self.acc_err(y, x, lens)
            return r
        d = self.dist(y, tgt_j)
        if name == "mpjpe": return -d.mean(1)
        pck = (d < self.a.kappa).float().mean(1)
        if name == "pck": return pck
        ex = torch.exp(-self.huber_E(d) / self.a.tau)
        if name == "exp": return ex
        if name == "taihri": return self.a.lam * ex + (1 - self.a.lam) * pck
        raise ValueError(name)

    def acc_err(self, y, x, lens):                  # per frame |acc(pred sensor joints) - measured|, present devices
        jp = self.joints(y, relative=False)[2][:, IMU_J]                             # (N,5,3), valid frames concatenated
        obs_a = x[:, :15].reshape(-1, 5, 3); obs = x[:, 15:60].reshape(-1, 5, 9); m = (obs.abs().sum(-1) > 0).float()
        out = torch.zeros(len(jp), device=jp.device); s = 0
        for L in lens:
            p = jp[s:s + L]; a = torch.zeros_like(p)
            if L > 2: a[1:-1] = (p[:-2] + p[2:] - 2 * p[1:-1]) * FPS ** 2 / 30.0
            e = (a - obs_a[s:s + L]).norm(dim=-1); out[s:s + L] = (e * m[s:s + L]).sum(1) / m[s:s + L].sum(1).clamp_min(1); s += L
        return out


class RealWindows(torch.utils.data.Dataset):
    """Windows of REAL recordings (evaluator-format files: acc / ori / pose lists) paired with every device combination,
    for tuning with a label-free reward on unlabelled sensor data.  The labels are returned only so that the usual
    logging works; the imu reward never reads them."""
    def __init__(self, files, acc_scale, win=300):
        self.items, self.combos = [], list(amass_combos.values())
        for f in files:
            d = torch.load(f, weights_only=False)
            for acc, ori, pose in zip(d["acc"], d["ori"], d["pose"]):
                acc = acc.view(-1, 6, 3)[:, :5].float() / acc_scale; ori = ori.view(-1, 6, 3, 3)[:, :5].float()
                r6 = rotation_matrix_to_r6d(pose.view(-1, 3, 3).float()).view(-1, 144)
                for s0 in range(0, len(acc), win):
                    if len(acc) - s0 >= 30: self.items.append((acc[s0:s0 + win], ori[s0:s0 + win], r6[s0:s0 + win]))

    def __len__(self):
        return len(self.items) * len(self.combos)

    def __getitem__(self, i):
        acc, ori, r6 = self.items[i // len(self.combos)]; c = self.combos[i % len(self.combos)]
        a = torch.zeros_like(acc); o = torch.zeros_like(ori); a[:, c] = acc[:, c]; o[:, c] = ori[:, c]
        return torch.cat([a.flatten(1), o.flatten(1)], 1), r6


def flat(t, lens):                                   # (B,T,...) padded -> valid frames concatenated
    return torch.cat([t[i, :L] for i, L in enumerate(lens)])


def smooth_noise(lens, dim, dev, k):                 # temporally smooth unit-variance noise: k-frame box filter of white noise
    out = []
    for L in lens:
        e = torch.randn(L + k - 1, dim, device=dev); c = torch.cumsum(torch.cat([torch.zeros(1, dim, device=dev), e]), 0)
        out.append((c[k:] - c[:-k]) / k ** 0.5)
    return torch.cat(out)


@torch.no_grad()
def validate(model, rw, batches, a, dev):
    """mu on fixed validation batches, by number of devices: joint error cm, SIP deg, jitter, the reward"""
    acc = {n: dict(je=0.0, sip=0.0, jit=0.0, r=0.0, n=0, nj=0) for n in (1, 2, 3)}
    for x, tgt, lens in batches:
        x, tgt = x.to(dev), tgt.to(dev); mu = model(x, lens)[:, :, :144]
        ndev = (x[:, 0, 15:60].reshape(-1, 5, 9).abs().sum(-1) > 0).sum(1)
        for i, L in enumerate(lens):
            k = int(ndev[i])
            if k not in acc: continue
            Rp, gp, jp = rw.joints(mu[i, :L]); Rt, gt, jt = rw.joints(tgt[i, :L, :144])
            cos = ((gp[:, SIP] * gt[:, SIP]).sum((-1, -2)) - 1) / 2
            A = acc[k]; A["je"] += float((jp - jt).norm(dim=-1).mean(1).sum()) * 100; A["sip"] += float(torch.rad2deg(torch.acos(cos.clamp(-1, 1))).mean(1).sum())
            A["r"] += float(rw(a.reward, mu[i, :L], jt, x[i, :L], [L]).sum()); A["n"] += L
            if L > 3:
                A["jit"] += float(((jp[3:] - 3 * jp[2:-1] + 3 * jp[1:-2] - jp[:-3]) * FPS ** 3).norm(dim=-1).mean(1).sum()) / 100; A["nj"] += L - 3
    return {k: dict(je=v["je"] / max(v["n"], 1), sip=v["sip"] / max(v["n"], 1), jit=v["jit"] / max(v["nj"], 1), r=v["r"] / max(v["n"], 1)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--reward", default="mpjpe", choices=["mpjpe", "pck", "taihri", "exp", "imu"]); ap.add_argument("--mode", default="rl", choices=["rl", "loss", "base"])
    ap.add_argument("--lr", type=float, default=1e-6); ap.add_argument("--steps", type=int, default=10000); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--sigma_scale", type=float, default=1.0); ap.add_argument("--learn_sigma", type=int, default=1)
    ap.add_argument("--kappa", type=float, default=0.10); ap.add_argument("--delta", type=float, default=0.10); ap.add_argument("--tau", type=float, default=0.01); ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--imu_acc", type=float, default=0.0); ap.add_argument("--smooth", type=int, default=1, help="box length (frames) of the sampling noise; 1 = independent per frame")
    ap.add_argument("--real_files", default="", help="tune on these real recordings (evaluator-format .pt, space separated) instead of the training set; sigma still comes from the training set")
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--log_every", type=int, default=100); ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--save_at", default=""); ap.add_argument("--val_batches", type=int, default=24); ap.add_argument("--sigma_batches", type=int, default=40); ap.add_argument("--device", default="0")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    config = Config(model="GlobalModelIMUPoser", project_root_dir=str(REPO), joints_set=amass_combos["global"], normalize="no_translation",
                    r6d=True, loss_type="mse", use_joint_loss=True, device=a.device, mkdir=False)
    config.processed_imu_poser_25fps = Path(a.data_dir); config.original_train_only = True; config.batch_size = a.bs
    dev = config.device; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); logf = open(out / "log.jsonl", "a")
    model = get_model(config); sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    inc = model.load_state_dict(sd, strict=False); assert not [k for k in inc.missing_keys if "dip_model" in k], inc
    model = model.to(dev); model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout): m.p = 0.0
    bm = ParametricModel(config.og_smpl_model_path, device=dev); model.bodymodel = bm; rw = Rewards(bm, a, dev)
    dm = get_datamodule(config); dm.setup(); dm.train_dataset.augment = False
    train = dm.train_dataloader(); val = []
    for i, b in enumerate(dm.val_dataloader()):       # fixed validation slice: every (a.val_stride)-th batch
        if i % 7 == 0: val.append((b[0], b[1], b[2]))
        if len(val) >= a.val_batches: break
    print(f"[reward_tune] {len(dm.train_dataset)} training items, {len(train)} batches/epoch, {len(val)} validation batches; reward {a.reward}, mode {a.mode}, lr {a.lr}, {a.steps} steps of {a.bs}", flush=True)

    # Gaussian head: sigma per output dimension by maximum likelihood with mu frozen
    active = torch.ones(144, device=dev)
    if a.reward != "imu": active.view(24, 6)[IGNORED] = 0.0
    with torch.no_grad():
        s2 = torch.zeros(144, device=dev); n = 0
        for i, (x, tgt, lens, _) in enumerate(train):
            if i >= a.sigma_batches: break
            x, tgt = x.to(dev), tgt.to(dev); r = flat(model(x, lens)[:, :, :144] - tgt[:, :, :144], lens); s2 += (r ** 2).sum(0); n += len(r)
        sig_mle = (s2 / n).sqrt().clamp_min(1e-3)
    if a.real_files:
        rd = RealWindows(a.real_files.split(), config.acc_scale)
        train = torch.utils.data.DataLoader(rd, batch_size=a.bs, collate_fn=pad_seq, num_workers=int(os.environ.get("NUM_WORKERS", "4")), shuffle=True, drop_last=len(rd) >= a.bs)
        print(f"[reward_tune] tuning on REAL recordings: {len(rd.items)} windows x {len(rd.combos)} combinations = {len(rd)} items, {len(train)} batches/epoch", flush=True)
    log_sigma = torch.nn.Parameter((sig_mle * a.sigma_scale).log())
    print(f"[reward_tune] MLE sigma per 6D dim: mean {float(sig_mle.mean()):.4f}, min {float(sig_mle.min()):.4f}, max {float(sig_mle.max()):.4f} (x {a.sigma_scale}); sampled dims {int(active.sum())}", flush=True)
    params = list(model.dip_model.parameters()) + ([log_sigma] if (a.mode == "rl" and a.learn_sigma) else [])
    opt = torch.optim.Adam(params, lr=a.lr)
    save_at = {int(s) for s in a.save_at.split(",") if s} | {a.steps}

    def do_eval(step):
        model.eval(); v = validate(model, rw, val, a, dev); model.train()
        rec = dict(step=step, val=v, sigma=float(log_sigma.exp().mean())); logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(f"  val @ {step}: " + "  ".join(f"{k} dev: joint {v[k]['je']:.2f} cm, SIP {v[k]['sip']:.2f}, jitter {v[k]['jit']:.2f}, reward {v[k]['r']:.4f}" for k in (1, 2, 3)), flush=True)
    do_eval(0)
    step, t0, run = 0, time.time(), dict(loss=0.0, r_mu=0.0, r_s=0.0, adv=0.0, gn=0.0, n=0)
    while step < a.steps:
        for x, tgt, lens, _ in train:
            x, tgt = x.to(dev), tgt.to(dev)
            mu_p = model(x, lens)[:, :, :144]; mu = flat(mu_p, lens); xv = flat(x, lens); tv = flat(tgt[:, :, :144], lens)
            with torch.no_grad():
                tj = rw.joints(tv)[2]; r_mu = rw(a.reward, mu, tj, xv, lens)
            if a.mode == "rl":
                sig = log_sigma.exp()
                with torch.no_grad():
                    e1, e2 = (smooth_noise(lens, 144, dev, a.smooth) if a.smooth > 1 else torch.randn_like(mu) for _ in range(2))
                    y1 = mu + sig * e1 * active; y2 = mu + sig * e2 * active
                    r1, r2 = rw(a.reward, y1, tj, xv, lens), rw(a.reward, y2, tj, xv, lens)
                logp = (-0.5 * ((y1 - mu) / sig) ** 2 - log_sigma).mul(active).sum(1)
                loss = -((r1 - r2) * logp).mean(); r_s, adv = float(r1.mean()), float((r1 - r2).abs().mean())
            elif a.mode == "loss":
                loss = -rw(a.reward, mu, tj, xv, lens).mean(); r_s = adv = 0.0
            else:
                pj = rw.joints(mu, relative=False)[2]; tjf = rw.joints(tv, relative=False)[2]
                loss = torch.nn.functional.mse_loss(mu, tv) + torch.nn.functional.mse_loss(pj, tjf); r_s = adv = 0.0
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.dip_model.parameters() if p.grad is not None)))
            opt.step(); step += 1
            run["loss"] += float(loss); run["r_mu"] += float(r_mu.mean()); run["r_s"] += r_s; run["adv"] += adv; run["gn"] += gn; run["n"] += 1
            if step % a.log_every == 0:
                k = run["n"]; rec = dict(step=step, loss=run["loss"] / k, r_mu=run["r_mu"] / k, r_sample=run["r_s"] / k, adv=run["adv"] / k, grad_norm=run["gn"] / k, sigma=float(log_sigma.exp().mean()), sec=time.time() - t0)
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                print(f"step {step}/{a.steps}  loss {rec['loss']:+.5f}  reward(mu) {rec['r_mu']:.5f}  reward(sample) {rec['r_sample']:.5f}  |adv| {rec['adv']:.5f}  grad {rec['grad_norm']:.4f}  sigma {rec['sigma']:.4f}  ({rec['sec']:.0f}s)", flush=True)
                run = dict(loss=0.0, r_mu=0.0, r_s=0.0, adv=0.0, gn=0.0, n=0)
            if step % a.eval_every == 0 or step == a.steps: do_eval(step)
            if step in save_at:
                torch.save({"state_dict": model.state_dict(), "log_sigma": log_sigma.detach().cpu(), "args": vars(a), "step": step}, out / f"step_{step}.ckpt")
            if step >= a.steps: break
    print("REWARD TUNE DONE", flush=True)


if __name__ == "__main__":
    main()
