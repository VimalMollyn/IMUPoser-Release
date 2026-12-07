"""6-IMU study: score checkpoints on arbitrary six60 data files (for example the Nymeria sets with measured Xsens trackers).

  python six_eval_files.py --data <six60> --ckpt name=<run>/best.pt[,name=...] --files "nymeria_xsyn/A.pt,nymeria_xsens/A.pt" [--token nymeria] [--out result.json]
  --files also takes <folder>:<n> (n files of a folder at even spacing) and globs relative to --data (e.g. "xsens_andy/Participant_9*.pt")."""
import argparse, importlib.util, json
from pathlib import Path
import torch
spec = importlib.util.spec_from_file_location("six", str(Path(__file__).resolve().parents[1] / "2. Train" / "six_imu.py")); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--files", required=True)
    ap.add_argument("--token", default="amass"); ap.add_argument("--mesh", type=int, default=0); ap.add_argument("--mem", type=float, default=0.3); ap.add_argument("--out", default=""); a = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.mem, 0)
    groups = {}
    for spec_ in a.files.split(","):
        if "*" in spec_ or "[" in spec_:                              # a glob relative to --data
            groups.setdefault(spec_.split("/")[0], []).extend(sorted(str(p.relative_to(a.data)) for p in Path(a.data).glob(spec_)))
        elif ":" in spec_:
            folder, n = spec_.split(":"); fs = sorted(p.name for p in (Path(a.data) / folder).glob("*.pt")); n = int(n); groups[folder] = [f"{folder}/{fs[i * len(fs) // n]}" for i in range(n)]
        else:
            groups.setdefault(spec_.split("/")[0], []).append(spec_)
    ev = six.Evaluator(dev); res = {}
    for kv in a.ckpt.split(","):
        name, path = kv.split("=", 1); ck = torch.load(path, map_location="cpu"); cfg = ck["cfg"]; model = six.build(cfg, cfg["T"]).to(dev); model.load_state_dict(ck["state_dict"]); model.eval()
        for tok in a.token.split(","):
            g = six.GROUPS.index(tok) if cfg.get("tok") else None
            for grp, files in groups.items():
                r = ev.dataset(model, six.load_files([str(Path(a.data) / f) for f in files]), cfg["T"], cfg["T"] // 4, mesh=bool(a.mesh), g=g)
                res[f"{name}|{tok if cfg.get('tok') else '-'}|{grp}"] = r
                print(f"{name:28s} token {tok if cfg.get('tok') else '-':8s} {grp:16s} {len(files):3d} files: sip {r['sip']:.2f} ang {r['ang']:.2f} pos {r['pos_cm']:.2f} jitter {r['jitter']:.1f} ({r['frames']} frames)", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res))
    print("SIX EVAL FILES DONE", flush=True)
