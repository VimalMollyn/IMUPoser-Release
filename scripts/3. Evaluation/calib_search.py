r"""Label-free self-calibration of heading and heading drift at test time, in front of a FROZEN pose model: REINFORCE against
gradient descent on the same score, with random search and a grid as references.

Setting (src/imuposer/datasets/miscalib.py): every device reports orientation and acceleration in its own gravity-aligned
world frame, so without a calibration pose each device has an arbitrary heading psi_d (plus a drift rate).  One device is
the anchor (its frame defines the output's heading); for every other device the unknowns are a heading correction phi and,
with --drift 1, a rate omega:   ori' = Ry(-(phi + omega t)) ori,  acc' = Ry(-(phi + omega t)) acc.

Score of a candidate (no labels): run the frozen pose model on the corrected recording and measure how well its own output
agrees with the corrected sensors -- the angle between the predicted global orientation of the device-carrying bones and
the corrected orientations ("angle": minus the mean angle; "within": fraction of frames x devices under --within_deg,
which has no gradient).  A model trained on calibrated data cannot reproduce inputs whose headings contradict each other.

Methods, per recording:
  none     no correction                      oracle   the true relative heading (and rate)
  grid     phi on a regular grid              random   uniform samples, best by score
  rl       REINFORCE: von Mises policy per free device (broad at the start), N samples per step, baseline = mean score of the
           other samples (N = 2 is the second-sample baseline of arXiv 2302.08242); output = best-scoring sample seen
  grad     gradient ascent on the score through the frozen model, --starts starting points (the first is "no correction"),
           best final point by score.  Only for --score angle.
  est      a trained calibration policy (--est, scripts/2. Train/calib_policy.py): one pass over 5 s windows of the
           recording, the windows' von Mises estimates combined into ONE heading per device (no search, no pose-model pass)
  esttrack the same windows, combined locally in time (Gaussian kernel, --track_s seconds): a heading that follows drift
Reported per method: joint error / SIP against the labels (never used by the search), remaining relative-heading error,
and the number of forward passes of the pose model per recording.

  python calib_search.py --ckpt <ckpt> --files "<dip_test.pt> <imuposer_test8.pt>" --corrupt head=180 --methods none,oracle,grid,random,rl,grad --out <json>
"""
import argparse, json, math
from pathlib import Path
import torch
from imuposer.config import Config, amass_combos
from imuposer.models.utils import get_model
from imuposer.models.gen_poser import GenPoser
from imuposer.smpl.parametricModel import ParametricModel
from imuposer.math.angular import r6d_to_rotation_matrix
from imuposer.datasets import miscalib
from imuposer.models import calib_policy as cp

REPO = Path(__file__).resolve().parents[2]
IGNORED = [0, 7, 8, 10, 11, 20, 21, 22, 23]; SIP = [1, 2, 16, 17]; IMU_J = [18, 19, 1, 2, 15]; FPS = 25.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--files", required=True); ap.add_argument("--out", default="")
    ap.add_argument("--combo", default="lw_rp_h"); ap.add_argument("--anchor", type=int, default=3, help="slot of the anchor device (3 = right pocket)")
    ap.add_argument("--corrupt", default="head=180"); ap.add_argument("--corrupt_seed", type=int, default=0)
    ap.add_argument("--methods", default="none,oracle,grid,random,rl,grad"); ap.add_argument("--score", default="angle", choices=["angle", "within"])
    ap.add_argument("--within_deg", type=float, default=15.0); ap.add_argument("--drift", type=int, default=0, help="1: also search a heading rate per free device")
    ap.add_argument("--iters", type=int, default=40); ap.add_argument("--N", type=int, default=8, help="samples per REINFORCE step")
    ap.add_argument("--rl_lr", type=float, default=0.2); ap.add_argument("--starts", type=int, default=4); ap.add_argument("--grad_lr", type=float, default=0.05)
    ap.add_argument("--grid", type=int, default=12); ap.add_argument("--rate_sigma", type=float, default=1.0, help="deg/s, prior spread of the drift rate")
    ap.add_argument("--max_frames", type=int, default=1500, help="search on at most this many frames from the start of a recording (the result is applied to all of it)")
    ap.add_argument("--chunk", type=int, default=8, help="candidates per forward pass (memory)")
    ap.add_argument("--est", default="", help="calibration policy checkpoint for the methods est / esttrack"); ap.add_argument("--est_stride", type=int, default=25)
    ap.add_argument("--track_s", type=float, default=5.0, help="esttrack: width (s) of the kernel that combines neighbouring windows")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="0")
    a = ap.parse_args(); torch.manual_seed(a.seed)
    config = Config(model="GlobalModelIMUPoser", project_root_dir=str(REPO), joints_set=amass_combos["global"], normalize="no_translation",
                    r6d=True, loss_type="mse", use_joint_loss=True, device=a.device, mkdir=False)
    dev = config.device; bm = ParametricModel(config.og_smpl_model_path, device=dev); I3 = torch.eye(3, device=dev)
    idx = amass_combos[a.combo]; n = len(idx); ak = idx.index(a.anchor); free = [k for k in range(n) if k != ak]; nf = len(free); bones = [IMU_J[s] for s in idx]
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if "gen_state_dict" in ck:
        g = GenPoser(K=ck["K"]); g.load_state_dict(ck["gen_state_dict"]); net = g.to(dev)
        fwd = lambda x: net.decode(net(x, [x.shape[1]] * x.shape[0]), "mode").reshape(x.shape[0], x.shape[1], 144)
    else:
        net = get_model(config); net.load_state_dict(ck["state_dict"], strict=False); net = net.to(dev)
        fwd = lambda x: net(x, [x.shape[1]] * x.shape[0])[:, :, :144]
    net.train()                                                # cuDNN LSTMs only backpropagate in train mode; switch every dropout off instead
    for m in net.modules():
        if isinstance(m, torch.nn.Dropout): m.eval()
    for p in net.parameters(): p.requires_grad_(False)
    cor = miscalib.parse(a.corrupt); methods = a.methods.split(","); res = {}; est = None
    if a.est:
        est, eck = cp.load(a.est, dev); assert eck["idx"] == idx and eck["free"] == free, "policy was trained for another device set / anchor"
    angf = lambda A, B: torch.acos((((A * B).sum((-1, -2)) - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6))
    wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi

    for f in a.files.split():
        data = torch.load(f, weights_only=False); fn = Path(f).stem; nrec = len(data["acc"]) if not a.limit else min(a.limit, len(data["acc"]))
        tot = {m: dict(je=0.0, sip=0.0, n=0, herr=[], sc=0.0, fp=0, k=0) for m in methods}
        for i in range(nrec):
            acc = data["acc"][i].view(-1, 6, 3)[:, :5].float(); ori = data["ori"][i].view(-1, 6, 3, 3)[:, :5].float(); gt = data["pose"][i].view(-1, 24, 3, 3).float().to(dev)
            gg = torch.Generator().manual_seed(a.corrupt_seed * 100003 + i)                 # the stress test's corruption, same seeds
            acc, ori, _, psi = miscalib.miscalibrate(acc, ori, list(range(5)), FPS, gen=gg, **cor)
            acc = acc[:, idx].to(dev); ori = ori[:, idx].to(dev); psi = psi[idx].to(dev); T = acc.shape[0]; t = torch.arange(T, device=dev) / FPS
            true_phi = psi[free] - psi[ak:ak + 1]                                            # (nf, T): what the correction should be
            Ts = min(T, a.max_frames); nfp = [0]

            def run(phi, om, frames=None, grad=False, tv=None):                             # phi, om (B, nf) [or tv (B, T, nf), a correction per frame] -> predicted rotations (B, F, 24, 3, 3), corrected ori (B, F, n, 3, 3)
                F = frames or T; B = phi.shape[0]; th = torch.zeros(B, F, n, device=dev)
                th[:, :, free] = -(phi[:, None, :] + om[:, None, :] * t[None, :F, None]) if tv is None else -tv[:, :F]; H = miscalib._ry(th)
                o2 = H @ ori[None, :F]; a2 = torch.einsum("bfnij,fnj->bfni", H, acc[:F])
                ca = torch.zeros(B, F, 5, 3, device=dev); co = torch.zeros(B, F, 5, 3, 3, device=dev); ca[:, :, idx] = a2 / config.acc_scale; co[:, :, idx] = o2
                x = torch.cat([ca.reshape(B, F, -1), co.reshape(B, F, -1)], 2); nfp[0] += B
                with torch.set_grad_enabled(grad):
                    R = r6d_to_rotation_matrix(fwd(x).reshape(-1, 6)).view(B, F, 24, 3, 3)
                return R, o2

            def score(phi, om, grad=False, chunk=a.chunk, tv=None):                              # (B,) higher is better; label-free
                out = []
                for s in range(0, phi.shape[0], chunk):
                    R, o2 = run(phi[s:s + chunk], om[s:s + chunk], Ts, grad, tv); B = R.shape[0]
                    with torch.set_grad_enabled(grad):
                        G = bm.forward_kinematics(R.reshape(-1, 24, 3, 3))[0].view(B, Ts, 24, 3, 3)[:, :, bones]; d = angf(G, o2)
                        out.append(-d.mean((1, 2)) if a.score == "angle" else (d < math.radians(a.within_deg)).float().mean((1, 2)))
                return torch.cat(out)

            Z = lambda b=1: torch.zeros(b, nf, device=dev)
            for m in methods:
                nfp[0] = 0; tv = None
                if m == "none": phi, om = Z(), Z()
                elif m == "oracle":
                    om = ((true_phi[:, -1] - true_phi[:, 0]) / max(t[-1].item(), 1e-6))[None] if T > 1 else Z(); phi = true_phi[:, 0][None]
                elif m == "grid":
                    ax = torch.arange(a.grid, device=dev) * (2 * math.pi / a.grid) - math.pi; P = torch.cartesian_prod(*([ax] * nf)).view(-1, nf)
                    r = score(P, torch.zeros_like(P)); phi, om = P[r.argmax()][None], Z()
                elif m == "random":
                    M = a.N * a.iters; P = (torch.rand(M, nf, device=dev) * 2 - 1) * math.pi
                    W = torch.randn(M, nf, device=dev) * math.radians(a.rate_sigma) if a.drift else torch.zeros(M, nf, device=dev)
                    r = score(P, W); j = r.argmax(); phi, om = P[j][None], W[j][None]
                elif m == "rl":
                    mu = torch.zeros(nf, device=dev, requires_grad=True); lk = torch.full((nf,), math.log(0.05), device=dev, requires_grad=True)
                    mw = torch.zeros(nf, device=dev, requires_grad=True); ls = torch.full((nf,), math.log(math.radians(a.rate_sigma)), device=dev, requires_grad=True)
                    opt = torch.optim.Adam([{"params": [mu, lk], "lr": a.rl_lr}, {"params": [mw, ls], "lr": a.rl_lr * 0.05}]); best = (-1e9, Z(), Z())
                    for it in range(a.iters):
                        dp = torch.distributions.VonMises(mu, lk.exp()); P = dp.sample((a.N,)); lp = dp.log_prob(P).sum(-1)
                        if a.drift: dw = torch.distributions.Normal(mw, ls.exp()); W = dw.sample((a.N,)); lp = lp + dw.log_prob(W).sum(-1)
                        else: W = torch.zeros(a.N, nf, device=dev)
                        r = score(P, W); j = r.argmax()
                        if r[j] > best[0]: best = (float(r[j]), P[j][None].clone(), W[j][None].clone())
                        adv = r - (r.sum() - r) / (a.N - 1); adv = adv / (adv.std() + 1e-8)        # leave-one-out baseline
                        opt.zero_grad(); (-(adv * lp).mean()).backward(); opt.step()
                        with torch.no_grad(): lk.clamp_(math.log(0.02), math.log(150.0)); ls.clamp_(math.log(math.radians(0.02)), math.log(math.radians(5.0)))
                    phi, om = best[1], best[2]
                elif m == "grad":
                    P = (torch.rand(a.starts, nf, device=dev) * 2 - 1) * math.pi; P[0] = 0; P.requires_grad_(True); W = torch.zeros(a.starts, nf, device=dev, requires_grad=True)
                    opt = torch.optim.Adam([{"params": [P], "lr": a.grad_lr}] + ([{"params": [W], "lr": a.grad_lr * 0.05}] if a.drift else []))
                    for it in range(a.iters):
                        opt.zero_grad(); (-score(P, W, grad=True).sum()).backward(); opt.step()
                    with torch.no_grad(): r = score(P.detach(), W.detach()); j = r.argmax(); phi, om = P.detach()[j][None], W.detach()[j][None]
                elif m in ("est", "esttrack"):
                    W = 125; st = list(range(0, max(T - W, 0) + 1, a.est_stride))
                    if st[-1] + W < T: st.append(T - W)
                    fe = [torch.cat([acc[s:s + W].flatten(1) / config.acc_scale, ori[s:s + W].flatten(1)], 1) for s in st]; ln = [len(f) for f in fe]
                    with torch.no_grad(): mu_w, kap_w = est(torch.nn.utils.rnn.pad_sequence(fe, batch_first=True), ln)   # (windows, nf)
                    v = kap_w[..., None] * torch.stack([mu_w.cos(), mu_w.sin()], -1); phi, om = Z(), Z()                 # each window's evidence as a vector
                    if m == "est": vv = v.sum(0); phi = torch.atan2(vv[:, 1], vv[:, 0])[None]
                    else:
                        tc = torch.tensor([s + (L - 1) / 2 for s, L in zip(st, ln)], device=dev) / FPS
                        vv = torch.einsum("tw,wfc->tfc", torch.exp(-0.5 * ((t[:, None] - tc[None]) / a.track_s) ** 2), v); tv = torch.atan2(vv[..., 1], vv[..., 0])[None]
                else: raise ValueError(m)
                used = nfp[0]
                with torch.no_grad():
                    sc = float(score(phi, om, tv=tv)[0]); R, _ = run(phi, om, tv=tv); R = R[0]; S = tot[m]
                    Rr = R.clone(); Rr[:, IGNORED] = I3; gp, jp = bm.forward_kinematics(Rr)[:2]; tg = gt.clone(); tg[:, IGNORED] = I3; gG, jg = bm.forward_kinematics(tg)[:2]
                    S["je"] += float((jp - jg).norm(dim=-1).mean(1).sum()) * 100; S["sip"] += float(torch.rad2deg(angf(gp, gG))[:, SIP].mean(1).sum()); S["n"] += T
                    cur = (phi[0][:, None] + om[0][:, None] * t[None]) if tv is None else tv[0].T
                    he = torch.rad2deg(wrap(cur - true_phi).abs()).mean(1)                                             # (nf,) time-mean |heading error|
                    S["herr"] += he.tolist(); S["sc"] += sc; S["fp"] += used; S["k"] += 1
            if (i + 1) % 20 == 0 or i + 1 == nrec:
                print(f"  {fn} {i + 1}/{nrec}: " + "  ".join(f"{m} {tot[m]['je'] / tot[m]['n']:.2f}" for m in methods), flush=True)
        print(f"\n===== {fn}: {nrec} recordings, corruption '{a.corrupt}', score '{a.score}', drift search {a.drift}")
        print(f"{'method':8s} joint cm    SIP   heading err deg (mean / median / within 15)   score   model passes per recording")
        res[fn] = {}
        for m in methods:
            S = tot[m]; h = torch.tensor(S["herr"])
            res[fn][m] = dict(je=S["je"] / S["n"], sip=S["sip"] / S["n"], herr_mean=float(h.mean()), herr_median=float(h.median()), herr_w15=float((h < 15).float().mean()),
                              score=S["sc"] / S["k"], passes=S["fp"] / S["k"])
            r = res[fn][m]; sc = -math.degrees(r["score"]) if a.score == "angle" else r["score"]
            print(f"{m:8s} {r['je']:8.2f} {r['sip']:6.1f}   {r['herr_mean']:6.1f} / {r['herr_median']:6.1f} / {r['herr_w15']:.2f}   {sc:28.2f} {r['passes']:10.0f}", flush=True)
        if a.out: json.dump(dict(args=vars(a), res=res), open(a.out, "w"))
    print("CALIB SEARCH DONE")


if __name__ == "__main__":
    main()
