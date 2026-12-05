"""6-IMU study: label-free mounting calibration.

A model trained with random mounting rotations (six_imu.py --mount) predicts the pose from sensors whose mounting it does not
trust.  For the five sensors other than the pelvis, the mean rotation between the bone orientation it predicts and the
orientation the sensor measures, over all frames of one test subject, is an estimate of how that sensor sits on its bone.
The inverse is applied to that subject's sensor data, which is then scored with any model.  No labels enter the calibration;
it uses the subject's own sensor data only (all sequences of the subject, as a calibration recording would).

  python six_selfcal.py --robust <mount run>/best.pt --score name=<run>/best.pt[,name=...] --data <six60> [--sets tc,dip] [--iters 2]"""
import argparse, collections, importlib.util, json, math
from pathlib import Path
import torch
spec = importlib.util.spec_from_file_location("six", str(Path(__file__).resolve().parents[1] / "2. Train" / "six_imu.py")); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
SENSORS = ["left forearm", "right forearm", "left lower leg", "right lower leg", "head"]
SJ = [six.REDUCED.index(j) for j in (18, 19, 4, 5, 15)]            # the sensor bones among the 15 predicted joints
KEYS = ("sip", "ang", "pos_cm")


def load(path, dev):
    ck = torch.load(path, map_location="cpu"); m = six.build(ck["cfg"]).to(dev); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["cfg"]


def proj(Msum):
    """Nearest rotation to a summed 3x3 matrix (chordal mean)."""
    U, _, Vt = torch.linalg.svd(Msum); d = torch.det(U @ Vt)
    return U @ torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1)) @ Vt


def angle(R): return math.degrees(math.acos(max(-1.0, min(1.0, (float(R.trace()) - 1) / 2))))


@torch.no_grad()
def estimate(model, cfg, seqs, token, dev):
    """(5,3,3): per sensor, the mean rotation from the predicted bone to the measured sensor orientation (both relative to the pelvis sensor)."""
    g = six.GROUPS.index(token) if cfg.get("tok") else None; S = torch.zeros(5, 3, 3, device=dev)
    for _, acc, ori, _ in seqs:
        p = six.predict(model, six.normalize_input(acc, ori), cfg["T"], cfg["T"] // 4, dev, g=g); B = six.r6d_to_mat(p.view(len(p), 15, 6))[:, SJ]
        M = (ori[:, 5:].transpose(-1, -2) @ ori[:, :5]).to(dev); S += (B.transpose(-1, -2) @ M).sum(0)
    return proj(S).cpu()


def apply(seqs, D):
    out = []
    for n, acc, ori, pose in seqs:
        o = ori.clone(); o[:, :5] = ori[:, :5] @ D.transpose(-1, -2); out.append((n, acc, o, pose))
    return out


def score(ev, model, cfg, seqs, token):
    r = ev.dataset(model, seqs, cfg["T"], cfg["T"] // 4, mesh=False, g=six.GROUPS.index(token) if cfg.get("tok") else None)
    return {k: r[k] * r["frames"] for k in KEYS} | {"frames": r["frames"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--robust", required=True); ap.add_argument("--score", required=True, help="name=checkpoint[,name=checkpoint...]: the models scored on the calibrated data")
    ap.add_argument("--data", required=True); ap.add_argument("--sets", default="tc"); ap.add_argument("--token", default="amass"); ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--out", default=""); a = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25, 0)
    rob, rcfg = load(a.robust, dev); models = {kv.split("=")[0]: load(kv.split("=", 1)[1], dev) for kv in a.score.split(",")}; ev = six.Evaluator(dev); res = {"robust": a.robust, "sets": {}}
    for name in a.sets.split(","):
        seqs = six.load_files([str(Path(a.data) / six.TEST_SETS[name])]); by = collections.defaultdict(list)
        for s in seqs:
            by[s[0].split("/")[1].split("_")[0] if name == "tc" else s[0].split("/")[1]].append(s)
        tot = collections.defaultdict(lambda: collections.defaultdict(float)); per = {}
        for sj, ss in sorted(by.items()):
            cur = ss; D = torch.eye(3).repeat(5, 1, 1)
            for it in range(a.iters):                            # re-estimate on the corrected data: the first estimate is itself made from offset sensors
                D = estimate(rob, rcfg, cur, a.token, dev) @ D; cur = apply(ss, D)
            per[sj] = {"deg": [angle(D[i]) for i in range(5)]}
            print(f"{name} {sj}: estimated rotations (deg) " + ", ".join(f"{s} {d:.1f}" for s, d in zip(SENSORS, per[sj]["deg"])), flush=True)
            for mn, (m, cfg) in models.items():
                b = score(ev, m, cfg, ss, a.token); c = score(ev, m, cfg, cur, a.token)
                for k, v in b.items():
                    tot[mn + " as is"][k] += v
                for k, v in c.items():
                    tot[mn + " calibrated"][k] += v
                print(f"   {mn}: as is sip {b['sip'] / b['frames']:.2f} ang {b['ang'] / b['frames']:.2f} pos {b['pos_cm'] / b['frames']:.2f} | calibrated sip {c['sip'] / c['frames']:.2f} ang {c['ang'] / c['frames']:.2f} pos {c['pos_cm'] / c['frames']:.2f}", flush=True)
        res["sets"][name] = {k: {m: v[m] / v["frames"] for m in KEYS} for k, v in tot.items()} | {"subjects": per}
        for k, v in res["sets"][name].items():
            if k != "subjects":
                print(f"== {name} {k}: sip {v['sip']:.2f} ang {v['ang']:.2f} pos {v['pos_cm']:.2f}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res))
    print("SIX SELFCAL DONE", flush=True)
