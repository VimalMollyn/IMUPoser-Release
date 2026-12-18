"""Team "errors", step 0: run the study's best checkpoints exactly as their final.json was made, check the scores against it and
save the predictions for the analysis (preds/<short>__<file key>__<token>.pt: names, pred [(T,90) 6D], per-sequence metric sums).

  run5.sh $B/agents/errors/err_dump.py [--only jt512_s1,...] [--sets dip,tc,diptrain,tcsyn,val]
Reproduction check: DIP-IMU test and TotalCapture SIP / angular / positional error against final.json; stops with an error above 0.02."""
import argparse, json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from err_common import *                                          # noqa: F401,F403

ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--sets", default=""); a = ap.parse_args()
dev = device(); ev = six.Evaluator(dev); (OUT / "preds").mkdir(parents=True, exist_ok=True); rep = {}; cache = {}
plan = [(r, "last", [("dip", "dip"), ("tc", "amass"), ("diptrain", "dip")]) for r in JT] + \
       [(r, "best", [("tc", "amass"), ("dip", "amass"), ("diptrain", "amass"), ("tcsyn", "amass"), ("val", "amass")]) for r in S6]
for run, which, jobs in plan:
    if a.only and SHORT[run] not in a.only.split(","):
        continue
    model, cfg = load_model(run, which, dev); fin = json.loads((CKPT / run / "final.json").read_text()); T = cfg["T"]
    for key, tok in jobs:
        if a.sets and key not in a.sets.split(","):
            continue
        out = OUT / "preds" / f"{SHORT[run]}__{key}__{tok}.pt"
        if key not in cache:
            cache[key] = load_seqs(key)
        g = six.GROUPS.index(tok) if cfg.get("tok") else None; t0 = time.time(); preds, per = [], []; tot = {"n": 0, "sip": 0.0, "ang": 0.0, "pos": 0.0}
        for name, acc, ori, pose in cache[key]:
            p = six.predict(model, six.normalize_input(acc, ori), T, T // 4, dev, g=g); r = ev.seq(p, ori[:, 5], pose, False)
            preds.append(p.cpu()); per.append({k: r[k] for k in ("n", "sip", "ang", "pos")})
            for k in tot:
                tot[k] += r[k]
        res = {"sip": tot["sip"] / tot["n"], "ang": tot["ang"] / tot["n"], "pos_cm": 100 * tot["pos"] / tot["n"], "frames": tot["n"]}
        line = f"{SHORT[run]:14s} {key:8s} token {tok:5s}: sip {res['sip']:.3f} ang {res['ang']:.3f} pos {res['pos_cm']:.3f} ({res['frames']} frames, {time.time() - t0:.0f}s)"
        ref = fin.get({"dip": "dip", "tc": "tc", "val": "val"}.get(key, ""), None)
        if ref is not None and not (which == "last" and key == "val"):
            d = [res[k] - ref[k] for k in ("sip", "ang", "pos_cm")]; ok = max(abs(v) for v in d) <= 0.02
            line += f" | final.json {ref['sip']:.3f} / {ref['ang']:.3f} / {ref['pos_cm']:.3f} -> difference {d[0]:+.4f} / {d[1]:+.4f} / {d[2]:+.4f} {'OK' if ok else 'MISMATCH'}"
            res["final_json"] = {k: ref[k] for k in ("sip", "ang", "pos_cm")}; res["reproduced"] = ok
        print(line, flush=True); rep[f"{SHORT[run]}|{key}|{tok}"] = res
        torch.save({"run": run, "which": which, "key": key, "token": tok, "names": [s[0] for s in cache[key]], "pred": preds, "per": per, "total": res}, out)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
old = json.loads((OUT / "repro.json").read_text()) if (OUT / "repro.json").exists() else {}
old.update(rep); (OUT / "repro.json").write_text(json.dumps(old, indent=1))
bad = [k for k, v in rep.items() if v.get("reproduced") is False]
print("ERR DUMP DONE" + (f" -- NOT REPRODUCED: {bad}" if bad else " -- every checked score reproduced within 0.02"), flush=True)
