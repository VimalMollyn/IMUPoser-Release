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
from imuposer.models.gen_poser import load_gen
import copy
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

    def imu_terms(self, y, x, lens=None):
        """per frame: mean geodesic angle (rad) between predicted and measured orientation of the device bones, the
        saturating / tolerant versions of it, and (with --imu_vel) the mount-invariant angular-velocity mismatch"""
        g = self.joints(y, relative=False)[1][:, IMU_J]                              # (N,5,3,3)
        obs = x[:, 15:60].reshape(-1, 5, 3, 3); m = (obs.abs().flatten(2).sum(-1) > 0).float(); nm = m.sum(1).clamp_min(1)
        ang = torch.acos((((g * obs).sum((-1, -2)) - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6))
        a = self.a
        if a.imu_tau > 0: r = (torch.exp(-ang / a.imu_tau) * m).sum(1) / nm - 1.0     # saturating: in (-1, 0]
        elif a.imu_tol > 0: r = -((ang - a.imu_tol).clamp_min(0) * m).sum(1) / nm     # dead zone: no gain below the tolerance
        else: r = -(ang * m).sum(1) / nm
        if a.imu_vel > 0 and lens is not None:
            # world-frame relative rotation over --imu_lag frames.  bone = sensor * mount  =>  bone(t+k) bone(t)^T =
            # sensor(t+k) sensor(t)^T exactly, whatever the (constant) mounting offset: a consistency term that real,
            # mis-mounted sensors satisfy too.
            k = a.imu_lag; v = torch.zeros(len(g), device=g.device); s0 = 0
            for L in lens:
                if L > k:
                    gp, go = g[s0:s0 + L], obs[s0:s0 + L]
                    rp = gp[k:] @ gp[:-k].transpose(-1, -2); ro = go[k:] @ go[:-k].transpose(-1, -2)
                    da = torch.acos((((rp * ro).sum((-1, -2)) - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6))
                    mm = m[s0:s0 + L - k]; v[s0:s0 + L - k] = (da * mm).sum(1) / mm.sum(1).clamp_min(1)
                s0 += L
            r = r - a.imu_vel * v
        return r

    def imu_angle(self, y, x):                      # plain mean angle, for logging
        g = self.joints(y, relative=False)[1][:, IMU_J]; obs = x[:, 15:60].reshape(-1, 5, 3, 3); m = (obs.abs().flatten(2).sum(-1) > 0).float()
        ang = torch.acos((((g * obs).sum((-1, -2)) - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6))
        return (ang * m).sum(1) / m.sum(1).clamp_min(1)

    def __call__(self, name, y, tgt_j, x, lens=None):
        if name == "imu":
            r = self.imu_terms(y, x, lens)
            if self.a.imu_acc > 0:                  # acceleration consistency on whole sequences (needs lens)
                e = self.acc_err(y, x, lens)
                r = r - self.a.imu_acc * (e.clamp_max(self.a.imu_acc_cap) if self.a.imu_acc_cap > 0 else e)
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
    def __init__(self, files, acc_scale, win=300, combo=""):
        self.items, self.combos = [], ([amass_combos[combo]] if combo else list(amass_combos.values()))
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
def validate(predict, rw, batches, a, dev):
    """mu on fixed validation batches, by number of devices: joint error cm, SIP deg, jitter, the reward"""
    acc = {n: dict(je=0.0, sip=0.0, jit=0.0, r=0.0, n=0, nj=0) for n in (1, 2, 3)}
    for x, tgt, lens in batches:
        x, tgt = x.to(dev), tgt.to(dev); mu = predict(x, lens)
        ndev = (x[:, 0, 15:60].reshape(-1, 5, 9).abs().sum(-1) > 0).sum(1)
        for i, L in enumerate(lens):
            k = int(ndev[i])
            if k not in acc: continue
            Rp, gp, jp = rw.joints(mu[i]); Rt, gt, jt = rw.joints(tgt[i, :L, :144])
            cos = ((gp[:, SIP] * gt[:, SIP]).sum((-1, -2)) - 1) / 2
            A = acc[k]; A["je"] += float((jp - jt).norm(dim=-1).mean(1).sum()) * 100; A["sip"] += float(torch.rad2deg(torch.acos(cos.clamp(-1, 1))).mean(1).sum())
            A["r"] += float(rw(a.reward, mu[i], jt, x[i, :L], [L]).sum()); A["n"] += L
            if L > 3:
                A["jit"] += float(((jp[3:] - 3 * jp[2:-1] + 3 * jp[1:-2] - jp[:-3]) * FPS ** 3).norm(dim=-1).mean(1).sum()) / 100; A["nj"] += L - 3
    return {k: dict(je=v["je"] / max(v["n"], 1), sip=v["sip"] / max(v["n"], 1), jit=v["jit"] / max(v["nj"], 1), r=v["r"] / max(v["n"], 1)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--reward", default="mpjpe", choices=["mpjpe", "pck", "taihri", "exp", "imu"]); ap.add_argument("--mode", default="rl", choices=["rl", "loss", "eloss", "base"])
    ap.add_argument("--lr", type=float, default=1e-6); ap.add_argument("--steps", type=int, default=10000); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--sigma_scale", type=float, default=1.0); ap.add_argument("--learn_sigma", type=int, default=1)
    ap.add_argument("--kappa", type=float, default=0.10); ap.add_argument("--delta", type=float, default=0.10); ap.add_argument("--tau", type=float, default=0.01); ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--imu_tau", type=float, default=0.0, help="saturating IMU reward exp(-angle/tau) (rad); 0 = plain -angle")
    ap.add_argument("--imu_tol", type=float, default=0.0, help="IMU reward dead zone (rad): no gain below this mismatch")
    ap.add_argument("--imu_vel", type=float, default=0.0, help="weight of the mount-invariant angular-velocity mismatch"); ap.add_argument("--imu_lag", type=int, default=5)
    ap.add_argument("--imu_acc_cap", type=float, default=0.0, help="cap on the per-frame acceleration mismatch (scaled units); 0 = none")
    ap.add_argument("--anchor", type=float, default=0.0, help="weight of 0.5*((output - pretrained output)/sigma0)^2: stay near the pretrained model")
    ap.add_argument("--policy", default="gauss", choices=["gauss", "gen"], help="gauss: regressor + fitted Gaussian; gen: the MLE-pretrained mixture model (--ckpt is then a gen_pretrain.py checkpoint)")
    ap.add_argument("--decode", default="mode", choices=["mode", "mean"], help="gen policy: how the deterministic output is read out")
    ap.add_argument("--imu_acc", type=float, default=0.0); ap.add_argument("--smooth", type=int, default=1, help="box length (frames) of the sampling noise; 1 = independent per frame")
    ap.add_argument("--real_files", default="", help="tune on these real recordings (evaluator-format .pt, space separated) instead of the training set; sigma still comes from the training set")
    ap.add_argument("--dropout", type=float, default=0.0, help="dropout on the raw input while tuning; the regressor's training recipe is 0.2 (0 = off, as in the first set of runs); < 0 = leave the model's own dropout as built (campaign transformers)")
    ap.add_argument("--real_win", type=int, default=300, help="window length (frames) cut from --real_files; 125 for a campaign transformer (its training window)")
    ap.add_argument("--train", default="all", choices=["all", "pi"], help="gen policy: all parameters, or only the mixture-weight head (isolates 'pick a better component' from 'move the components')")
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--log_every", type=int, default=100); ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--train_combo", default="", help="one device combination (e.g. lw_rp_h): tune and validate on it only (for a model trained for that combination)")
    ap.add_argument("--opt", default="adam", choices=["adam", "sgd"], help="sgd: plain (momentum) SGD -- steps proportional to the gradient instead of Adam's equal-size step for every weight")
    ap.add_argument("--sup", type=float, default=0.0, help="regressor on the labelled training set: add this weight times the ordinary supervised loss (as --mode base) to the reward term")
    ap.add_argument("--flow_grad", type=int, default=2, help="campaign flow member: number of final sampling steps the gradient is kept through (of GEN_STEPS, 8)")
    ap.add_argument("--momentum", type=float, default=0.0); ap.add_argument("--only", default="", help="train only parameters whose name contains one of these comma-separated strings (e.g. net.inp)")
    ap.add_argument("--save_at", default=""); ap.add_argument("--val_batches", type=int, default=24); ap.add_argument("--sigma_batches", type=int, default=40); ap.add_argument("--device", default="0")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    config = Config(model="GlobalModelIMUPoser", project_root_dir=str(REPO), joints_set=amass_combos["global"], normalize="no_translation",
                    r6d=True, loss_type="mse", use_joint_loss=True, device=a.device, mkdir=False)
    config.processed_imu_poser_25fps = Path(a.data_dir); config.original_train_only = True; config.batch_size = a.bs
    config.train_combo = a.train_combo or None
    dev = config.device; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); logf = open(out / "log.jsonl", "a")
    gen = a.policy == "gen"
    if gen:                                           # MLE-pretrained mixture model (gen_pretrain.py)
        model, gck = load_gen(a.ckpt); model = model.to(dev); model.train(); model.dropout.p = a.dropout
    else:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"]
        flow = "gen_kind" in sd and int(sd["gen_kind"]) == 1                          # a campaign flow-matching member (GenIMUPoser.FlowIMUPoser)
        if flow or ("gen_kind" not in sd and any(k.startswith("net.enc.") for k in sd)):   # a campaign transformer: size read off the weights, as offline_fit.py does
            config.model = "FlowIMUPoser" if flow else "TransformerIMUPoser"; os.environ["TF_DMODEL"] = str(sd["net.inp.weight"].shape[0])
            os.environ["TF_LAYERS"] = str(len({k.split(".")[3] for k in sd if k.startswith("net.enc.layers.")})); os.environ["TF_FF"] = str(sd["net.enc.layers.0.linear1.weight"].shape[0])
            print(f"[reward_tune] campaign {'flow model' if flow else 'transformer'}: d_model {os.environ['TF_DMODEL']}, {os.environ['TF_LAYERS']} layers, feed-forward {os.environ['TF_FF']}", flush=True)
        model = get_model(config)
        inc = model.load_state_dict(sd, strict=False); assert not [k for k in inc.missing_keys if "dip_model" in k or k.startswith("net.")], inc
        model = model.to(dev); model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout) and a.dropout >= 0: m.p = a.dropout
    bm = ParametricModel(config.og_smpl_model_path, device=dev); rw = Rewards(bm, a, dev)
    if not gen: model.bodymodel = bm

    def split(v, lens):
        out_, s0 = [], 0
        for L in lens: out_.append(v[s0:s0 + L]); s0 += L
        return out_

    def flow_sample(mdl, x, lens):                    # campaign flow member while tuning: its Euler sample from fresh noise, with the
        B, T, _ = x.shape; pad = mdl._pad_mask(lens, T, x.device); steps = int(os.environ.get("GEN_STEPS", "8"))   # gradient kept through the last --flow_grad steps
        y = torch.randn(B, T, mdl.n_pose_output, device=x.device); ts = torch.linspace(0.0, 1.0, steps + 1).tolist()
        for i in range(steps):
            with torch.set_grad_enabled(i >= steps - a.flow_grad): y = mdl._sample_step(y, x, ts[i], ts[i + 1], pad, 1.0)
        return mdl._denorm(y).masked_fill(pad.unsqueeze(-1), 0.0)

    def greedy(mdl, x, lens):                         # deterministic output on the valid frames (N,144) [+ the mixture]
        if gen:
            o = mdl(x, lens); return mdl.decode(o, a.decode), o
        if getattr(mdl, "generative", False) and mdl.training and torch.is_grad_enabled(): return flat(flow_sample(mdl, x, lens)[:, :, :144], lens), None
        return flat(mdl(x, lens)[:, :, :144], lens), None
    predict = lambda x, lens: split(greedy(model, x, lens)[0], lens)
    dm = get_datamodule(config); dm.setup(); dm.train_dataset.augment = False
    if dm.train_dataset.miscalib is not None:         # AUG_MISCALIB (+ MISCALIB_ANCHOR, MISCALIB_VAL=1): tune on input with the calibration removed,
        dm.train_dataset.miscalib_random = True       # a fresh corruption every time a window is drawn (validation: fixed per window)
        print(f"[reward_tune] calibration removed from the tuning input: {os.environ.get('AUG_MISCALIB')}, anchor slot {dm.train_dataset.miscalib_anchor}, validation too: {dm.train_dataset.miscalib_val}", flush=True)
    train = dm.train_dataloader(); val = []
    for i, b in enumerate(dm.val_dataloader()):       # fixed validation slice: every (a.val_stride)-th batch
        if i % 7 == 0: val.append((b[0], b[1], b[2]))
        if len(val) >= a.val_batches: break
    print(f"[reward_tune] {len(dm.train_dataset)} training items, {len(train)} batches/epoch, {len(val)} validation batches; reward {a.reward}, mode {a.mode}, lr {a.lr}, {a.steps} steps of {a.bs}, input dropout {a.dropout}", flush=True)

    # Gaussian head: sigma per output dimension by maximum likelihood with mu frozen
    active = torch.ones(144, device=dev)
    if a.reward != "imu": active.view(24, 6)[IGNORED] = 0.0
    if gen: sig_mle = gck["sigma0"].to(dev)
    else:
        model.eval()                                  # sigma of the deterministic output (no dropout noise in it)
        with torch.no_grad():
            s2 = torch.zeros(144, device=dev); n = 0
            for i, (x, tgt, lens, _) in enumerate(train):
                if i >= a.sigma_batches: break
                x, tgt = x.to(dev), tgt.to(dev); r = flat(model(x, lens)[:, :, :144] - tgt[:, :, :144], lens); s2 += (r ** 2).sum(0); n += len(r)
            sig_mle = (s2 / n).sqrt().clamp_min(1e-3)
        model.train()
    model0 = copy.deepcopy(model).eval() if a.anchor > 0 else None      # frozen pretrained model for --anchor
    if model0 is not None:
        for q in model0.parameters(): q.requires_grad_(False)
    if a.real_files:
        rd = RealWindows(a.real_files.split(), config.acc_scale, win=a.real_win, combo=a.train_combo)
        train = torch.utils.data.DataLoader(rd, batch_size=a.bs, collate_fn=pad_seq, num_workers=int(os.environ.get("RT_REAL_WORKERS", "0")), shuffle=True, drop_last=len(rd) >= a.bs)   # in memory and a few batches per pass: worker start-up every pass cost more than it saved
        print(f"[reward_tune] tuning on REAL recordings: {len(rd.items)} windows x {len(rd.combos)} combinations = {len(rd)} items, {len(train)} batches/epoch", flush=True)
    log_sigma = torch.nn.Parameter((sig_mle * a.sigma_scale).log())
    print(f"[reward_tune] MLE sigma per 6D dim: mean {float(sig_mle.mean()):.4f}, min {float(sig_mle.min()):.4f}, max {float(sig_mle.max()):.4f} (x {a.sigma_scale}); sampled dims {int(active.sum())}", flush=True)
    net_params = list(model.parameters()) if gen else list((model.dip_model if hasattr(model, "dip_model") else model.net).parameters())
    if a.train == "pi":                                  # mixture-weight head only: which component to commit to, means and widths frozen
        assert gen, "--train pi needs --policy gen"; net_params = list(model.pi.parameters())
        for q in model.parameters(): q.requires_grad_(False)
        for q in net_params: q.requires_grad_(True)
    if a.only:                                           # a named subset of the network
        keys = [k for k in a.only.split(",") if k]; net_params = [q for n_, q in model.named_parameters() if any(k in n_ for k in keys)]
        for q in model.parameters(): q.requires_grad_(False)
        for q in net_params: q.requires_grad_(True)
        print(f"[reward_tune] training only {a.only}: {len(net_params)} tensors, {sum(q.numel() for q in net_params)} parameters", flush=True); assert net_params
    params = net_params + ([log_sigma] if (a.mode == "rl" and a.learn_sigma and not gen) else [])
    opt = torch.optim.Adam(params, lr=a.lr) if a.opt == "adam" else torch.optim.SGD(params, lr=a.lr, momentum=a.momentum)
    save_at = {int(s) for s in a.save_at.split(",") if s} | {a.steps}

    def do_eval(step):
        model.eval(); v = validate(predict, rw, val, a, dev); model.train()
        rec = dict(step=step, val=v, sigma=float(log_sigma.exp().mean())); logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(f"  val @ {step}: " + "  ".join(f"{k} dev: joint {v[k]['je']:.2f} cm, SIP {v[k]['sip']:.2f}, jitter {v[k]['jit']:.2f}, reward {v[k]['r']:.4f}" for k in (1, 2, 3)), flush=True)
    do_eval(0)
    step, t0, run = 0, time.time(), dict(loss=0.0, r_mu=0.0, r_s=0.0, adv=0.0, gn=0.0, n=0)
    while step < a.steps:
        for x, tgt, lens, _ in train:
            x, tgt = x.to(dev), tgt.to(dev)
            mu, mix = greedy(model, x, lens); xv = flat(x, lens); tv = flat(tgt[:, :, :144], lens)
            with torch.no_grad():
                tj = rw.joints(tv)[2]; r_mu = rw(a.reward, mu, tj, xv, lens)
            if a.mode == "rl" and gen:
                with torch.no_grad():
                    e1, e2 = (smooth_noise(lens, 144, dev, a.smooth) if a.smooth > 1 else None for _ in range(2))
                    y1 = model.sample(mix, active, e1)[0]; y2 = model.sample(mix, active, e2)[0]
                    r1, r2 = rw(a.reward, y1, tj, xv, lens), rw(a.reward, y2, tj, xv, lens)
                logp = model.log_prob(mix, y1, active)[0]
                loss = -((r1 - r2) * logp).mean(); r_s, adv = float(r1.mean()), float((r1 - r2).abs().mean())
            elif a.mode == "rl":
                sig = log_sigma.exp()
                with torch.no_grad():
                    e1, e2 = (smooth_noise(lens, 144, dev, a.smooth) if a.smooth > 1 else torch.randn_like(mu) for _ in range(2))
                    y1 = mu + sig * e1 * active; y2 = mu + sig * e2 * active
                    r1, r2 = rw(a.reward, y1, tj, xv, lens), rw(a.reward, y2, tj, xv, lens)
                logp = (-0.5 * ((y1 - mu) / sig) ** 2 - log_sigma).mul(active).sum(1)
                loss = -((r1 - r2) * logp).mean(); r_s, adv = float(r1.mean()), float((r1 - r2).abs().mean())
            elif a.mode == "loss":
                loss = -rw(a.reward, mu, tj, xv, lens).mean(); r_s = adv = 0.0
            elif a.mode == "eloss":
                # mixture model only: the loss on the committed read-out PLUS the expected reward through the mixture
                # weights -- for every body part, sum_k pi_k * R(read-out with that part switched to component k).
                # No sampling; unlike "loss" it also trains which component is chosen (and so works for a reward
                # without a gradient, such as the thresholded one).
                assert gen, "--mode eloss needs --policy gen"
                with torch.no_grad():
                    km = mix["log_pi"].argmax(-1); rk = torch.zeros(len(mu), model.P, model.K, device=dev)
                    for p_ in range(model.P):
                        for k_ in range(model.K):
                            kk = km.clone(); kk[:, p_] = k_; rk[:, p_, k_] = rw(a.reward, model._select(mix, kk)[0], tj, xv, lens)
                loss = -(rw(a.reward, mu, tj, xv, lens) + (mix["log_pi"].exp() * rk).sum(-1).mean(1)).mean(); r_s = float(rk.mean()); adv = float((rk.amax(-1) - rk.amin(-1)).mean())
            elif gen:                                 # ordinary training continued = maximum likelihood
                loss = -(model.log_prob(mix, tv)[0] / 144).mean(); r_s = adv = 0.0
            else:
                pj = rw.joints(mu, relative=False)[2]; tjf = rw.joints(tv, relative=False)[2]
                loss = torch.nn.functional.mse_loss(mu, tv) + torch.nn.functional.mse_loss(pj, tjf); r_s = adv = 0.0
            if a.sup > 0 and a.mode != "base":        # the ordinary supervised loss next to the reward term (needs labels: training set only)
                assert not gen and not a.real_files; pj = rw.joints(mu, relative=False)[2]; tjf = rw.joints(tv, relative=False)[2]
                loss = loss + a.sup * (torch.nn.functional.mse_loss(mu, tv) + torch.nn.functional.mse_loss(pj, tjf))
            if model0 is not None:                    # stay near the pretrained model's output
                with torch.no_grad(): mu0 = greedy(model0, x, lens)[0]
                loss = loss + a.anchor * 0.5 * ((((mu - mu0) / sig_mle) ** 2) * active).sum(1).mean() / active.sum()
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = float(torch.sqrt(sum((p.grad ** 2).sum() for p in net_params if p.grad is not None)))
            opt.step(); step += 1
            run["loss"] += float(loss); run["r_mu"] += float(r_mu.mean()); run["r_s"] += r_s; run["adv"] += adv; run["gn"] += gn; run["n"] += 1
            if step % a.log_every == 0:
                k = run["n"]; rec = dict(step=step, loss=run["loss"] / k, r_mu=run["r_mu"] / k, r_sample=run["r_s"] / k, adv=run["adv"] / k, grad_norm=run["gn"] / k, sigma=float(log_sigma.exp().mean()), sec=time.time() - t0)
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                print(f"step {step}/{a.steps}  loss {rec['loss']:+.5f}  reward(mu) {rec['r_mu']:.5f}  reward(sample) {rec['r_sample']:.5f}  |adv| {rec['adv']:.5f}  grad {rec['grad_norm']:.4f}  sigma {rec['sigma']:.4f}  ({rec['sec']:.0f}s)", flush=True)
                run = dict(loss=0.0, r_mu=0.0, r_s=0.0, adv=0.0, gn=0.0, n=0)
            if step % a.eval_every == 0 or step == a.steps: do_eval(step)
            if step in save_at:
                if gen: torch.save({"gen_state_dict": model.state_dict(), "K": model.K, "hidden": 512, "layers": 2, "sigma0": sig_mle.cpu(), "p_drop": a.dropout, "args": vars(a), "step": step}, out / f"step_{step}.ckpt")
                else: torch.save({"state_dict": model.state_dict(), "log_sigma": log_sigma.detach().cpu(), "args": vars(a), "step": step}, out / f"step_{step}.ckpt")
            if step >= a.steps: break
    print("REWARD TUNE DONE", flush=True)


if __name__ == "__main__":
    main()
