r"""
Ground-truth-free self-calibration of sensor mounting offsets, evaluated zero-shot.

WHY. On the collected IMUPoser recordings the real sensors do not sit in the convention the models are trained on
(orientation = the bone's global orientation): each carries a constant mounting offset per recording, median 21-24 deg at
the wrists and 15 deg at the pocket (tools: mount_diag.py). Removing the offsets with constants fitted from the ground
truth lowers SIP by 1.0-1.6 deg (headroom, not a result). This script estimates the same constants WITHOUT ground truth:

  repeat:  pose = model(acc, ori_cur)                      # full recording
           bone_s(t) = FK(pose) global rotation of the bone under sensor s
           D_s = proj_SO3( sum_t raw_s(t)^T bone_s(t) )    # the constant that best maps the raw sensor onto the predicted bone
           ori_cur_s = raw_s D_s^gain

The model was trained with small orientation noise, so its prediction follows the mis-mounted sensor only partly; the
part it does not follow (pose prior, the other sensors, acceleration, which a mounting offset leaves untouched) shows up as
a constant discrepancy, and averaging it over a whole recording (--pool rec) or all recordings of a participant
(--pool part) gives the offset estimate. Reports SIP after every iteration and, when a mount_diag json is given, how
close D_s is to the offset fitted from the ground truth.

  GEN_STEPS=8 TF_EVAL_WINDOW=125 TF_EVAL_STRIDE=31 uv run python "scripts/3. Evaluation/selfcal_eval.py" \
      --data imuposer_sel.pt --combo lw_rw_rp --members a.ckpt,b.ckpt [--cal_members c.ckpt] --iters 4 --pool rec
"""
import argparse, importlib.util, json, os, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("offline_fit", HERE / "offline_fit.py")
OF = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(OF)
from imuposer.config import Config, amass_combos
from imuposer.models.utils import get_model
from imuposer.smpl.parametricModel import ParametricModel
from imuposer.math.angular import r6d_to_rotation_matrix

PAR = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
SLOT_NAME = ["lw", "rw", "lp", "rp", "head"]


def proj(Mx):
    U, _, Vh = torch.linalg.svd(Mx)
    d = torch.linalg.det(U @ Vh)
    U = U.clone(); U[..., :, -1] = U[..., :, -1] * d.unsqueeze(-1)
    return U @ Vh


def ang(A, B):
    return torch.rad2deg(torch.acos((((A * B).sum(dim=(-1, -2))) - 1).div(2).clamp(-1, 1)))


def rot_pow(Rm, g):
    """Rm^g for a single rotation matrix (axis-angle scaling)."""
    if g == 1.0:
        return Rm
    from scipy.spatial.transform import Rotation as sRot
    return torch.from_numpy(sRot.from_rotvec(g * sRot.from_matrix(Rm.cpu().numpy()).as_rotvec()).as_matrix()).to(Rm)


def fk_global(R):
    G = [R[:, 0]]
    for j in range(1, 24):
        G.append(G[PAR[j]] @ R[:, j])
    return torch.stack(G, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--members", required=True, help="pose model(s) that are scored")
    ap.add_argument("--weights", default="")
    ap.add_argument("--cal_members", default="", help="model(s) whose predictions estimate the offsets (default: --members)")
    ap.add_argument("--combo", default="lw_rw_rp")
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--pool", default="rec", choices=["rec", "part"], help="estimate one offset per recording or per participant")
    ap.add_argument("--schedule", default="", help="comma list, one entry per round, overriding --pool/--iters: 'part', 'rec', or 'rec@L' = "
                    "per-recording estimate shrunk towards the previous one with weight L (L=1: the prior counts as much as the recording)")
    ap.add_argument("--calib_first", type=int, default=0, help="estimate each participant's offsets from their first K recordings only "
                    "(session order) and apply them to all; also reports SIP on the recordings NOT used for calibration")
    ap.add_argument("--slots", default="", help="comma list of sensor slots to calibrate (default: all in the combo)")
    ap.add_argument("--save_pt", default="", help="write the data file with the final offsets applied (ori_s <- raw_s D_s) under this name, "
                    "so the standard evaluator can score it; with --no_final the last scoring pass is skipped")
    ap.add_argument("--no_final", action="store_true")
    ap.add_argument("--mount_json", default="", help="mount_diag_<split>.json: compare the estimate with the ground-truth fit")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()

    cfg = Config(model="GlobalModelIMUPoser", project_root_dir=str(OF.REPO), joints_set=amass_combos["global"],
                 normalize="no_translation", r6d=True, loss_type="mse", use_joint_loss=True, device=a.device, mkdir=False)
    cfg.processed_imu_poser_25fps = OF.DD
    dev = cfg.device
    bm = ParametricModel(cfg.og_smpl_model_path, device=dev)

    def build(path):
        sd = torch.load(path, map_location=dev, weights_only=False)["state_dict"]
        cfg.model = OF._detect(sd)
        if "net.inp.weight" in sd:
            os.environ["TF_DMODEL"] = str(sd["net.inp.weight"].shape[0])
            os.environ["TF_LAYERS"] = str(len({k.split(".")[3] for k in sd if k.startswith("net.enc.layers.")}))
            if "net.enc.layers.0.linear1.weight" in sd:
                os.environ["TF_FF"] = str(sd["net.enc.layers.0.linear1.weight"].shape[0])
            elif "net.enc.layers.0.moe.linear1.0.weight" in sd:
                os.environ["TF_FF"] = str(sd["net.enc.layers.0.moe.linear1.0.weight"].shape[0])
                os.environ["GEN_MOE_E"] = str(len({k.split(".")[6] for k in sd if k.startswith("net.enc.layers.0.moe.linear1.")}))
        m = get_model(cfg); m.load_state_dict(sd, strict=False); return m.eval().to(dev)

    names = a.members.split(",")
    members = [build(n) for n in names]
    mw = [float(x) for x in a.weights.split(",")] if a.weights else [1.0] * len(members)
    if a.cal_members:
        cal_members = [build(n) for n in a.cal_members.split(",")]; cw = [1.0] * len(cal_members)
    else:
        cal_members, cw = members, mw
    combo = amass_combos[a.combo]
    cal_slots = [int(s) for s in a.slots.split(",")] if a.slots else list(combo)
    data = torch.load(OF.DD / a.data, weights_only=False)
    gt_rm = None
    if a.mount_json:
        from scipy.spatial.transform import Rotation as sRot
        rows = json.load(open(a.mount_json))
        gt_rm = [torch.from_numpy(sRot.from_rotvec(np.array(r["rm"])).as_matrix()).float() for r in rows]   # (5,3,3) per recording
        assert len(gt_rm) == len(data["acc"])

    A = [d.view(-1, 6, 3)[:, :5].float() for d in data["acc"]]
    O = [d.view(-1, 6, 3, 3)[:, :5].float() for d in data["ori"]]
    G = [d.view(-1, 24, 3, 3).float() for d in data["pose"]]
    parts = [n.split("/")[0] for n in data.get("names", [str(i) for i in range(len(A))])]
    N = len(A)
    rank = [0] * N
    if a.calib_first:
        import re
        num = [int(re.match(r"\s*(\d+)", n.split("/")[-1]).group(1)) for n in data["names"]]
        for p_ in set(parts):
            ii = sorted([i for i in range(N) if parts[i] == p_], key=lambda i: num[i])
            for r_, i in enumerate(ii):
                rank[i] = r_

    @torch.no_grad()
    def predict(models, w, ai, oi):
        n = ai.shape[0]
        ca, co = torch.zeros_like(ai), torch.zeros_like(oi)
        ca[:, combo] = ai[:, combo] / cfg.acc_scale; co[:, combo] = oi[:, combo]
        inp = torch.cat([ca.reshape(n, -1), co.reshape(n, -1)], 1).to(dev)
        r6 = sum(x * m(inp.unsqueeze(0), [n])[0, :, :144] for x, m in zip(w, models)) / sum(w)
        return r6d_to_rotation_matrix(r6.view(n, 24, 6)).view(n, 24, 3, 3)

    sched = a.schedule.split(",") if a.schedule else [a.pool] * a.iters
    a.iters = len(sched)
    D = [{s: torch.eye(3) for s in cal_slots} for _ in range(N)]        # current offset estimate per recording
    t0 = time.time()
    for it in range(a.iters + (0 if a.no_final else 1)):
        acc = dict(sip=0, mpjre=0, mpjpe=0, mpvpe=0, n=0, mpjve=0, nv=0, jp=0, jg=0, nj=0, perjoint=torch.zeros(24))
        Msum = [{s: torch.zeros(3, 3) for s in cal_slots} for _ in range(N)]
        held = dict(sip=0.0, n=0)
        for i in range(N):
            oi = O[i].clone()
            for s in cal_slots:
                oi[:, s] = O[i][:, s] @ D[i][s]
            pr = predict(members, mw, A[i], oi)
            m = OF.seq_metrics(pr, G[i].to(dev), bm, dev)
            for k in acc:
                acc[k] += m[k]
            if a.calib_first and rank[i] >= a.calib_first:
                held["sip"] += m["sip"]; held["n"] += m["n"]
            if it < a.iters:
                pc = pr if cal_members is members else predict(cal_members, cw, A[i], oi)
                Gp = fk_global(pc).cpu()
                for s in cal_slots:
                    Msum[i][s] = torch.einsum("tji,tjk->ik", O[i][:, s], Gp[:, OF.JI5[s]])
        line = f"iter {it}: SIP {acc['sip'] / acc['n']:.2f}  MPJRE {acc['mpjre'] / acc['n']:.2f}  mesh {acc['mpvpe'] / acc['n']:.2f} cm"
        if gt_rm is not None:
            e = {s: float(np.mean([float(ang(D[i][s], gt_rm[i][s])) for i in range(N)])) for s in cal_slots}
            mag = {s: float(np.mean([float(ang(D[i][s], torch.eye(3))) for i in range(N)])) for s in cal_slots}
            line += "   | offset estimate vs ground-truth fit (deg): " + "  ".join(f"{SLOT_NAME[s]} {e[s]:.1f} (|D| {mag[s]:.1f})" for s in cal_slots)
        if a.calib_first and held["n"]:
            line += f"   | held-out recordings only: SIP {held['sip'] / held['n']:.2f}"
        print(line + f"   ({time.time() - t0:.0f}s)", flush=True)
        if it == a.iters:
            OF.fmt(acc, f"FINAL after {a.iters} rounds")
        if it < a.iters:
            mode, _, lam = sched[it].partition("@")
            Dn = []
            for i in range(N):
                grp = [j for j in range(N) if parts[j] == parts[i]] if mode == "part" else [i]
                if a.calib_first and mode == "part":
                    grp = [j for j in grp if rank[j] < a.calib_first]
                prior = (float(lam) * A[i].shape[0]) if lam else 0.0
                Dn.append({s: rot_pow(proj(sum(Msum[j][s] for j in grp) + prior * D[i][s]), a.gain) for s in cal_slots})
            D = Dn
    if a.save_pt:
        new = dict(data); new["ori"] = []
        for i, o in enumerate(data["ori"]):
            o = o.clone().view(-1, 6, 3, 3)
            for s_ in cal_slots:
                o[:, s_] = o[:, s_] @ D[i][s_].to(o.dtype)
            new["ori"].append(o)
        torch.save(new, OF.DD / f"{a.save_pt}.pt"); print("wrote", OF.DD / f"{a.save_pt}.pt")
        json.dump([{SLOT_NAME[s_]: D[i][s_].tolist() for s_ in cal_slots} for i in range(N)], open(OF.DD.parent / "logs" / f"{a.save_pt}_offsets.json", "w"))
    print(f"SELFCAL DONE {a.data} schedule={','.join(sched)} gain={a.gain} slots={cal_slots}")


if __name__ == "__main__":
    main()
