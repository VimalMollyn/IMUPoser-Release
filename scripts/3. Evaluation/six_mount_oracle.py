"""6-IMU study, diagnostic: how much of a trained model's error on the real-sensor test sets is a constant mounting error
of the sensors (the sensor not sitting on the bone the way the synthetic sensors of the training data do)?

For each test subject, one rotation per sensor (6 x 3 numbers), multiplied on the right of that sensor's global orientation,
is fitted through the frozen model by gradient descent on the squared error of the model's output against the labels.
Two-fold: the rotations are fitted on every other sequence of the subject and scored on the rest, and the reverse, so every
sequence is scored with rotations that did not see it.  --ceiling 1 also fits them on the scored sequences themselves;
--across 1 fits them on all OTHER subjects and scores the subject left out (are the rotations a property of the data set?).
Accelerations are left as they are: they are measured in the global frame and do not depend on how the sensor sits on the bone.
The fit uses the labels, so this measures how much there is to gain, not a method.

  python six_mount_oracle.py --ckpt <run>/best.pt --data <six60> [--sets tc,dip] [--token amass] [--out result.json]"""
import argparse, collections, importlib.util, json
from pathlib import Path
import torch
spec = importlib.util.spec_from_file_location("six", str(Path(__file__).resolve().parents[1] / "2. Train" / "six_imu.py")); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
SENSORS = ["left forearm", "right forearm", "left lower leg", "right lower leg", "head", "pelvis"]
KEYS = ("sip", "ang", "pos_cm")


def rot(q):
    """(6,3) axis-angle -> (6,3,3)."""
    K = torch.zeros(q.shape[0], 3, 3, device=q.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -q[:, 2], q[:, 1], q[:, 2], -q[:, 0], -q[:, 1], q[:, 0]
    return torch.matrix_exp(K)


def run_model(model, x, g):
    return model(x) if g is None else model(x, torch.full((len(x),), g, dtype=torch.long, device=x.device))


def fit(model, seqs, T, g, dev, steps, bs, lr, seed):
    gen = torch.Generator().manual_seed(seed)
    data = [(acc.to(dev), ori.to(dev), six.target_of(pose).to(dev)) for _, acc, ori, pose in seqs if len(acc) >= T]
    w = torch.tensor([len(d[0]) - T + 1 for d in data], dtype=torch.float)
    q = torch.zeros(6, 3, device=dev, requires_grad=True); opt = torch.optim.Adam([q], lr=lr); first = last = None
    for step in range(steps):
        R = rot(q); xs, ys = [], []
        for i in torch.multinomial(w, bs, replacement=True, generator=gen).tolist():
            acc, ori, y = data[i]; s = int(torch.randint(0, len(acc) - T + 1, (1,), generator=gen))
            xs.append(six.normalize_input(acc[s:s + T], ori[s:s + T] @ R)); ys.append(y[s:s + T])
        loss = ((run_model(model, torch.stack(xs), g) - torch.stack(ys)) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        first = float(loss) if step == 0 else first; last = float(loss) if step == 0 else 0.95 * last + 0.05 * float(loss)
    return rot(q).detach().cpu(), torch.rad2deg(q.detach().norm(dim=1)).cpu().tolist(), first, last, torch.rad2deg(q.detach()).cpu().tolist()


def score(ev, model, seqs, R, T, g):
    r = ev.dataset(model, [(n, acc, ori if R is None else ori @ R, pose) for n, acc, ori, pose in seqs], T, T // 4, mesh=False, g=g)
    return {k: r[k] * r["frames"] for k in KEYS} | {"frames": r["frames"]}


def add(tot, r):
    for k, v in r.items():
        tot[k] += v


def mean(tot): return {k: tot[k] / max(tot["frames"], 1) for k in KEYS}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True); ap.add_argument("--sets", default="tc,dip")
    ap.add_argument("--token", default="amass", help="group asked of a --tok model"); ap.add_argument("--steps", type=int, default=400); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.01); ap.add_argument("--ceiling", type=int, default=1); ap.add_argument("--across", type=int, default=0); ap.add_argument("--mem", type=float, default=0.25, help="cap on this process's share of the card")
    ap.add_argument("--out", default=""); a = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.mem, 0)      # shares the card with training runs
    ck = torch.load(a.ckpt, map_location="cpu"); cfg = ck["cfg"]; T = cfg["T"]; model = six.build(cfg).to(dev); model.load_state_dict(ck["state_dict"]); model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    g = six.GROUPS.index(a.token) if cfg.get("tok") else None; ev = six.Evaluator(dev); res = {"ckpt": a.ckpt, "token": a.token if cfg.get("tok") else "", "steps": a.steps, "sets": {}}
    for name in a.sets.split(","):
        seqs = six.load_files([str(Path(a.data) / six.TEST_SETS[name])]); by = collections.defaultdict(list)
        for s in seqs:
            by[s[0].split("/")[1].split("_")[0] if name == "tc" else s[0].split("/")[1]].append(s)
        tot = {m: collections.defaultdict(float) for m in ("base", "fold", "ceil", "across")}; per = {}
        for sj, ss in sorted(by.items()):
            st = {m: collections.defaultdict(float) for m in ("base", "fold", "ceil", "across")}; degs = []; qs = {}
            for k, (tr, te) in enumerate(((ss[0::2], ss[1::2]), (ss[1::2], ss[0::2]))):
                R, deg, l0, l1, qv = fit(model, tr, T, g, dev, a.steps, a.bs, a.lr, seed=k); degs.append(deg); qs[f"fold{k}"] = qv
                add(st["base"], score(ev, model, te, None, T, g)); add(st["fold"], score(ev, model, te, R, T, g))
                print(f"{name} {sj} fold {k}: fit loss {l0:.5f} -> {l1:.5f}; rotations (deg) " + ", ".join(f"{s} {d:.1f}" for s, d in zip(SENSORS, deg)), flush=True)
            if a.ceiling:
                R, deg, l0, l1, qs["ceil"] = fit(model, ss, T, g, dev, a.steps, a.bs, a.lr, seed=2); add(st["ceil"], score(ev, model, ss, R, T, g))
            if a.across and len(by) > 1:
                R, deg, l0, l1, qs["across"] = fit(model, [s for k2, v in by.items() if k2 != sj for s in v], T, g, dev, a.steps, a.bs, a.lr, seed=3); add(st["across"], score(ev, model, ss, R, T, g))
                print(f"{name} {sj} from the other subjects: rotations (deg) " + ", ".join(f"{s} {d:.1f}" for s, d in zip(SENSORS, deg)), flush=True)
            per[sj] = {m: mean(st[m]) for m in st if st[m]["frames"]} | {"frames": st["base"]["frames"], "deg": [sum(d[i] for d in degs) / len(degs) for i in range(6)], "q_deg": qs}
            print(f"{name} {sj}: " + " | ".join(f"{m} sip {v['sip']:.2f} ang {v['ang']:.2f} pos {v['pos_cm']:.2f}" for m, v in per[sj].items() if isinstance(v, dict) and "sip" in v), flush=True)
            for m in st:
                add(tot[m], st[m])
        res["sets"][name] = {m: mean(tot[m]) for m in tot if tot[m]["frames"]} | {"frames": tot["base"]["frames"], "subjects": per}
        print(f"== {name}: " + " | ".join(f"{m} sip {v['sip']:.2f} ang {v['ang']:.2f} pos {v['pos_cm']:.2f}" for m, v in res["sets"][name].items() if isinstance(v, dict) and "sip" in v), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res))
    print("SIX MOUNT ORACLE DONE", flush=True)
