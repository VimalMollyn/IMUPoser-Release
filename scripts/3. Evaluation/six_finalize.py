"""6-IMU study: write final.json for a run whose training finished but whose last evaluation (the one with meshes, about
2.6 GB of GPU memory) did not, e.g. out of memory on a shared card.  Uses the saved checkpoint and the run's meta.json, and
writes exactly what six_imu.py train writes at its end.  Runs on the CPU when no GPU is visible.
  python six_finalize.py --run <run dir> --data <six60 dir> --pick best|last"""
import argparse, importlib.util, json
from pathlib import Path
import torch
spec = importlib.util.spec_from_file_location("six", str(Path(__file__).resolve().parents[1] / "2. Train" / "six_imu.py")); six = importlib.util.module_from_spec(spec); spec.loader.exec_module(six)
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--data", required=True); ap.add_argument("--pick", required=True, choices=["best", "last"]); a = ap.parse_args()
run = Path(a.run); assert not (run / "final.json").exists(), "final.json exists already"
meta = json.loads((run / "meta.json").read_text()); rows = [json.loads(l) for l in open(run / "log.jsonl") if l.strip()]
assert rows[-1]["step"] == meta["steps"], f"training did not reach its last step ({rows[-1]['step']} of {meta['steps']})"
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu"); ck = torch.load(run / f"{a.pick}.pt", map_location="cpu"); cfg = ck["cfg"]; T = cfg["T"]
model = six.build(cfg).to(dev); model.load_state_dict(ck["state_dict"]); model.eval(); ev = six.Evaluator(dev)
eg = six.GROUPS.index(meta["eval_token"]) if meta.get("tok") else None
etok = {"dip": six.GROUPS.index(meta["dip_token"])} if (meta.get("tok") and meta.get("dip_token")) else {}
fin = dict(meta, best_step=ck["step"], pick=a.pick, val=ev.dataset(model, six.val_sequences(a.data, "amass/*.pt"), T, T // 4, mesh=True, g=eg), sec=rows[-1]["sec"], finalized_later=True)
for k, f in six.TEST_SETS.items():
    if (Path(a.data) / f).exists():
        fin[k] = ev.dataset(model, six.load_files([str(Path(a.data) / f)]), T, T // 4, mesh=True, g=etok.get(k, eg))
# the checkpoint must be the one the log describes: its numbers at that step are reproduced (meshes aside)
ref = next(r for r in rows if r["step"] == ck["step"]); d = max(abs(fin[k]["sip"] - ref[k]["sip"]) for k in ("val", "dip", "tc") if k in fin)
assert d < 0.02, f"checkpoint does not reproduce the logged evaluation of step {ck['step']} (SIP differs by {d:.3f})"
(run / "final.json").write_text(json.dumps(fin)); print("FINAL " + json.dumps(fin), flush=True); print("SIX FINALIZE DONE", flush=True)
