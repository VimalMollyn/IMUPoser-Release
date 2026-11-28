r"""A calibration policy in front of a FROZEN pose model, trained three ways (autoresearch/REWARD_TUNING.md, "Calibration
and drift"): can REINFORCE remove the need for the initial calibration and for drift correction?

Setting (datasets/miscalib.py): every device reports in its own gravity-aligned frame, so with no calibration pose each
device has an arbitrary heading that drifts.  The policy (models/calib_policy.py) reads a 5 s window of the uncalibrated
sensors and outputs, for every device but the anchor, a von Mises distribution over the heading correction.  The corrected
window goes to the frozen pose model.  Drift needs nothing more: the policy is run on sliding windows at test time.

  --mode sup    maximum likelihood of the injected heading (supervised; needs the injected error, so synthetic corruption)
  --mode loss   the reward as an ordinary loss, by backpropagation through the frozen pose model into the policy's mean
  --mode rl     REINFORCE: two sampled corrections per window, the second sample's reward as the baseline (arXiv 2302.08242)
  --reward mpjpe | pck | exp | taihri   pose rewards (labels; pck has no gradient, so rl only)
  --reward imu                          label-free: minus the angle between the pose model's device bones and the corrected sensors

Start from scratch or from a checkpoint (--init, e.g. the supervised policy, then reward-tune it at a small constant
learning rate as in the paper).  Data: the synthetic training windows of one device combination, or real recordings
(--real_files) with the calibration removed on top.

  python calib_policy.py --pose_ckpt <specialist> --data_dir <processed> --out <dir> --mode sup --lr 1e-3 --steps 20000
"""
import argparse, importlib.util, json, math, os, time
from pathlib import Path
import numpy as np
import torch
from imuposer.config import Config, amass_combos
from imuposer.models.utils import get_model
from imuposer.models import calib_policy as cp
from imuposer.smpl.parametricModel import ParametricModel
from imuposer.datasets.utils import get_datamodule, pad_seq
from imuposer.datasets import miscalib

REPO = Path(__file__).resolve().parents[2]
_s = importlib.util.spec_from_file_location("reward_tune", Path(__file__).with_name("reward_tune.py")); _rt = importlib.util.module_from_spec(_s); _s.loader.exec_module(_rt)
Rewards, RealWindows, flat = _rt.Rewards, _rt.RealWindows, _rt.flat
wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose_ckpt", required=True); ap.add_argument("--data_dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("--init", default="")
    ap.add_argument("--mode", default="sup", choices=["sup", "loss", "rl"]); ap.add_argument("--reward", default="mpjpe", choices=["mpjpe", "pck", "taihri", "exp", "imu"])
    ap.add_argument("--combo", default="lw_rp_h"); ap.add_argument("--anchor", type=int, default=3); ap.add_argument("--corrupt", default="head=180,drift=1")
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=256); ap.add_argument("--layers", type=int, default=2); ap.add_argument("--p_drop", type=float, default=0.1)
    ap.add_argument("--adv_norm", type=int, default=0, help="rl: divide the advantage by its batch standard deviation (the paper does not)")
    ap.add_argument("--kappa_max", type=float, default=500.0, help="cap on the policy's concentration while training (rl: 30 keeps about 10 deg of sampling noise, so the policy cannot stop exploring)")
    ap.add_argument("--real_files", default="", help="train on these real recordings (calibration removed on top) instead of the synthetic training windows")
    ap.add_argument("--kappa", type=float, default=0.10); ap.add_argument("--delta", type=float, default=0.10); ap.add_argument("--tau", type=float, default=0.01); ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--imu_tau", type=float, default=0.0); ap.add_argument("--imu_tol", type=float, default=0.0); ap.add_argument("--imu_vel", type=float, default=0.0); ap.add_argument("--imu_lag", type=int, default=5)
    ap.add_argument("--imu_acc", type=float, default=0.0); ap.add_argument("--imu_acc_cap", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--log_every", type=int, default=100); ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--val_batches", type=int, default=16)
    ap.add_argument("--save_at", default=""); ap.add_argument("--device", default="0")
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    assert not (a.mode == "loss" and a.reward == "pck"), "the thresholded reward has no gradient: rl only"
    config = Config(model="GlobalModelIMUPoser", project_root_dir=str(REPO), joints_set=amass_combos["global"], normalize="no_translation",
                    r6d=True, loss_type="mse", use_joint_loss=True, device=a.device, mkdir=False)
    config.processed_imu_poser_25fps = Path(a.data_dir); config.original_train_only = True; config.batch_size = a.bs; config.train_combo = a.combo
    dev = config.device; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); logf = open(out / "log.jsonl", "a")
    idx = amass_combos[a.combo]; n = len(idx); ak = idx.index(a.anchor); free = [k for k in range(n) if k != ak]; nf = len(free); cor = miscalib.parse(a.corrupt)

    pose = get_model(config); pose.load_state_dict(torch.load(a.pose_ckpt, map_location="cpu", weights_only=False)["state_dict"], strict=False); pose = pose.to(dev)
    pose.train()                                               # cuDNN LSTMs only backpropagate in train mode; every dropout off instead
    for m in pose.modules():
        if isinstance(m, torch.nn.Dropout): m.eval()
    for p in pose.parameters(): p.requires_grad_(False)
    bm = ParametricModel(config.og_smpl_model_path, device=dev); rw = Rewards(bm, a, dev)

    if a.init:
        pol, ck0 = cp.load(a.init, dev); assert ck0["idx"] == idx and ck0["free"] == free, "policy was trained for another device set / anchor"
        pol.drop.p = a.p_drop; hidden, layers = ck0["hidden"], ck0["layers"]
    else:
        pol = cp.CalibPolicy(n, nf, a.hidden, a.layers, a.p_drop).to(dev); hidden, layers = a.hidden, a.layers
    pol.train(); pol.kappa_max = a.kappa_max; opt = torch.optim.Adam(pol.parameters(), lr=a.lr)

    dm = get_datamodule(config); dm.setup(); dm.train_dataset.augment = False; train = dm.train_dataloader(); val = []
    for i, b in enumerate(dm.val_dataloader()):
        if i % 7 == 0: val.append((b[0], b[1], b[2]))
        if len(val) >= a.val_batches: break
    if a.real_files:
        rd = RealWindows(a.real_files.split(), config.acc_scale, win=125, combo=a.combo)
        train = torch.utils.data.DataLoader(rd, batch_size=a.bs, collate_fn=pad_seq, num_workers=int(os.environ.get("NUM_WORKERS", "4")), shuffle=True, drop_last=len(rd) >= a.bs)
        print(f"[calib_policy] training on REAL recordings: {len(rd)} windows, {len(train)} batches/epoch", flush=True)
    print(f"[calib_policy] {a.combo} anchor slot {a.anchor}, free devices {[idx[k] for k in free]}; corruption '{a.corrupt}'; mode {a.mode}, reward {a.reward}, lr {a.lr}, {a.steps} steps of {a.bs}; "
          f"{sum(p.numel() for p in pol.parameters()) / 1e6:.2f} M parameters; {len(val)} validation batches", flush=True)

    def split(x):                                              # (B, T, 60) -> acc (B, T, n, 3), ori (B, T, n, 3, 3) at the combination's devices
        B, T = x.shape[:2]; return x[..., :15].reshape(B, T, 5, 3)[:, :, idx], x[..., 15:60].reshape(B, T, 5, 3, 3)[:, :, idx]

    def target(psi, lens):                                     # relative heading of the free devices at the middle of each window (B, nf)
        mid = torch.as_tensor([(L - 1) // 2 for L in lens], device=dev); bi = torch.arange(len(lens), device=dev)
        return wrap(psi[bi, mid][:, free] - psi[bi, mid][:, ak:ak + 1])

    def reward(acc, ori, phi, tj, lens, grad=False, name=None):
        """per-window reward of the correction phi (B, nf): frozen pose model on the corrected window, mean over its frames"""
        a2, o2 = cp.correct(acc, ori, phi, free); x2 = cp.pack(a2, o2, idx)
        with torch.set_grad_enabled(grad):
            y = flat(pose(x2, lens)[:, :, :144], lens); r = rw(name or a.reward, y, tj, flat(x2, lens), lens)
            L = torch.as_tensor(lens, device=dev); wi = torch.repeat_interleave(torch.arange(len(lens), device=dev), L)
            return torch.zeros(len(lens), device=dev).index_add(0, wi, r) / L

    @torch.no_grad()
    def do_eval(step):
        pol.eval(); g = torch.Generator(device=dev).manual_seed(12345); S = dict(he=[], kap=0.0, n=0, none=0.0, pol=0.0, orc=0.0, r=0.0)
        for x, tgt, lens in val:
            x, tgt = x.to(dev), tgt.to(dev); acc, ori = split(x); acc, ori, psi = cp.corrupt(acc, ori, cor, g); tr = target(psi, lens)
            mu, kap = pol(cp.features(acc, ori), lens); tj = rw.joints(flat(tgt[:, :, :144], lens))[2]; B = len(lens)
            S["he"].append(torch.rad2deg(wrap(mu - tr).abs()).flatten().cpu()); S["kap"] += float(kap.mean()) * B; S["n"] += B
            for k, phi in (("none", torch.zeros_like(mu)), ("pol", mu), ("orc", tr)): S[k] += -float(reward(acc, ori, phi, tj, lens, name="mpjpe").sum()) * 100
            S["r"] += float(reward(acc, ori, mu, tj, lens).sum())
        he = torch.cat(S["he"]); N = S["n"]; pol.train(); torch.cuda.empty_cache()      # give the validation peak back: several runs share a card
        rec = dict(step=step, herr_mean=float(he.mean()), herr_median=float(he.median()), herr_w15=float((he < 15).float().mean()), kappa=S["kap"] / N,
                   je_none=S["none"] / N, je_policy=S["pol"] / N, je_oracle=S["orc"] / N, reward=S["r"] / N)
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(f"  val @ {step}: heading error {rec['herr_mean']:.1f} deg mean, {rec['herr_median']:.1f} median, {rec['herr_w15']:.2f} within 15; kappa {rec['kappa']:.1f}; "
              f"joint cm: no correction {rec['je_none']:.2f}, policy {rec['je_policy']:.2f}, true heading {rec['je_oracle']:.2f}; reward {rec['reward']:.4f}", flush=True)
        return rec

    def save(step):
        torch.save(dict(state_dict=pol.state_dict(), idx=idx, free=free, anchor=a.anchor, hidden=hidden, layers=layers, args=vars(a), step=step), out / f"step_{step}.ckpt")

    do_eval(0); save_at = {int(s) for s in a.save_at.split(",") if s} | {a.steps}
    step, t0, run = 0, time.time(), dict(loss=0.0, r=0.0, adv=0.0, he=0.0, n=0)
    while step < a.steps:
        for x, tgt, lens, _ in train:
            x, tgt = x.to(dev), tgt.to(dev); acc, ori = split(x)
            with torch.no_grad(): acc, ori, psi = cp.corrupt(acc, ori, cor); tr = target(psi, lens); tj = rw.joints(flat(tgt[:, :, :144], lens))[2]
            mu, kap = pol(cp.features(acc, ori), lens); dist = torch.distributions.VonMises(mu, kap)
            if a.mode == "sup":
                loss = -dist.log_prob(tr).mean(); r_, adv_ = 0.0, 0.0
            elif a.mode == "loss":
                r = reward(acc, ori, mu, tj, lens, grad=True); loss = -r.mean(); r_, adv_ = float(r.mean()), 0.0
            else:
                with torch.no_grad():
                    p1, p2 = dist.sample(), dist.sample(); r1, r2 = reward(acc, ori, p1, tj, lens), reward(acc, ori, p2, tj, lens); adv = r1 - r2
                    if a.adv_norm: adv = adv / (adv.std() + 1e-8)
                loss = -(adv * dist.log_prob(p1).sum(-1)).mean(); r_, adv_ = float(r1.mean()), float((r1 - r2).abs().mean())
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 5.0); opt.step(); step += 1
            run["loss"] += float(loss); run["r"] += r_; run["adv"] += adv_; run["he"] += float(torch.rad2deg(wrap(mu.detach() - tr).abs()).mean()); run["n"] += 1
            if step % a.log_every == 0:
                k = run["n"]; rec = dict(step=step, loss=run["loss"] / k, r_sample=run["r"] / k, adv=run["adv"] / k, herr_train=run["he"] / k, sec=time.time() - t0)
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                print(f"step {step}/{a.steps}  loss {rec['loss']:+.5f}  reward {rec['r_sample']:.5f}  |adv| {rec['adv']:.5f}  heading error (train) {rec['herr_train']:.1f}  ({rec['sec']:.0f}s)", flush=True)
                run = dict(loss=0.0, r=0.0, adv=0.0, he=0.0, n=0)
            if step % a.eval_every == 0 or step == a.steps: do_eval(step)
            if step in save_at: save(step)
            if step >= a.steps: break
    print("CALIB POLICY DONE", flush=True)


if __name__ == "__main__":
    main()
