"""Label-convention probe for the 6-IMU study: run a model trained on AMASS only on another dataset's own synthetic sensors
and compare its predictions with that dataset's labels.  A dataset labelled in the AMASS convention shows errors like the
AMASS validation sequences; a constant rotation per joint (a different labelling convention of that segment) shows up as a
large "constant" column that disappears when the constant is removed.
  python six_probe.py --ckpt <run>/best.pt --data <six60 dir> --files "embody/EMBODY_LOCOMOTION_00*.pt,amass/ACCAD.pt" [--max_seqs 60]
Per file group: angular error of the 15 predicted joints (root-relative global), the size of the fitted constant per joint
(deg) and the error left after removing it."""
import argparse, glob, importlib.util, json, sys
from pathlib import Path
import torch
spec = importlib.util.spec_from_file_location("six", str(Path(__file__).resolve().parents[1] / "2. Train" / "six_imu.py")); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
NAMES = ["lhip", "rhip", "spine1", "lknee", "rknee", "spine2", "spine3", "neck", "lcollar", "rcollar", "head", "lshoulder", "rshoulder", "lelbow", "relbow"]
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--data", required=True); ap.add_argument("--files", required=True); ap.add_argument("--max_seqs", type=int, default=60)
ap.add_argument("--save", default="", help="write the fitted constants of the LAST group to this target_fix.json (sensor bones left at identity)")
ap.add_argument("--apply", default="", help="a target_fix.json to apply to the labels before measuring (to check a saved fit)")
a = ap.parse_args(); dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
ck = torch.load(a.ckpt, map_location="cpu"); cfg = ck["cfg"]; model = six.build(cfg, cfg["T"]).to(dev); model.load_state_dict(ck["state_dict"]); model.eval()
def proj(Mx):
    U, _, Vh = torch.linalg.svd(Mx); U = U.clone(); U[..., 2] = U[..., 2] * torch.det(U @ Vh).unsqueeze(-1); return U @ Vh
print("group | sequences | frames | mean error deg | after removing constants | constant size per joint (deg): " + " ".join(NAMES))
for pat in a.files.split(","):
    files = sorted(glob.glob(str(Path(a.data) / pat))); A = torch.zeros(15, 3, 3, dtype=torch.float64, device=dev); P, G, n = [], [], 0
    for f in files:
        d = torch.load(f); k = max(1, len(d["pose"]) // max(1, a.max_seqs // max(1, len(files))))
        for i in range(0, len(d["pose"]), k):
            x = six.normalize_input(d["acc"][i].float(), d["ori"][i].float()); p = six.predict(model, x, cfg["T"], cfg["T"] // 4, dev)
            Rp = six.r6d_to_mat(p.view(-1, 15, 6)); Rg = six.r6d_to_mat(six.target_of(d["pose"][i].float()).to(dev).view(-1, 15, 6))
            if a.apply:
                Rg = Rg @ torch.tensor(json.loads(open(a.apply).read())["B"], dtype=torch.float32, device=dev)
            A += (Rg.transpose(-1, -2) @ Rp).double().sum(0); P.append(Rp[::4].cpu()); G.append(Rg[::4].cpu()); n += 1
    P, G = torch.cat(P), torch.cat(G); B = proj(A).float().cpu()                         # prediction ~ label @ B
    e0 = six.angle_deg(P, G).mean(0); e1 = six.angle_deg(P @ B.transpose(-1, -2), G).mean(0); size = six.angle_deg(B, torch.eye(3).expand(15, 3, 3))
    print(f"{pat} | {n} | {len(P) * 4} | {e0.mean():.2f} | {e1.mean():.2f} | " + " ".join(f"{v:.1f}" for v in size.tolist()), flush=True)
if a.save:
    SENSOR = [NAMES.index(k) for k in ("lknee", "rknee", "head", "lelbow", "relbow")]            # bones a sensor sits on: lower legs, head, forearms
    Bs = B.clone(); Bs[SENSOR] = torch.eye(3)
    open(a.save, "w").write(json.dumps({"B": Bs.tolist(), "size_deg": size.tolist(), "names": NAMES, "ckpt": a.ckpt, "files": a.files.split(",")[-1], "sequences": n}))
    print("saved", a.save, flush=True)
