"""Team "errors": the study's mounting diagnostic (scripts/3. Evaluation/six_mount_oracle.py: one rotation per sensor and subject, fitted
THROUGH the frozen model on the output error against the labels) on a current best model and on the re-aligned TotalCapture file.
Same fit and scoring functions as that script; only the sequences come from err_common.load_seqs.  Uses labels: a ceiling, not a method.
  run5.sh $B/agents/errors/err_mountfit.py --model s6_384BE_s1 [--set tcfix] [--steps 250]"""
import argparse, collections, importlib.util, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from err_common import *                                          # noqa: F401,F403
sp = importlib.util.spec_from_file_location("mo", str(REPO / "scripts/3. Evaluation/six_mount_oracle.py")); mo = importlib.util.module_from_spec(sp); sp.loader.exec_module(mo)
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--set", default="tcfix"); ap.add_argument("--steps", type=int, default=250); ap.add_argument("--bs", type=int, default=48); a = ap.parse_args()
dev = device(); run = {v: k for k, v in SHORT.items()}[a.model]; which = "last" if run.startswith("jt_") else "best"; tok = "dip" if (run.startswith("jt_") and a.set == "dip") else "amass"
model, cfg = load_model(run, which, dev); T = cfg["T"]; g = six.GROUPS.index(tok) if cfg.get("tok") else None; ev = six.Evaluator(dev)
for p in model.parameters():
    p.requires_grad_(False)
seqs = load_seqs(a.set); by = collections.defaultdict(list)
for s in seqs:
    by[subject_of(a.set, s[0])].append(s)
tot = {m: collections.defaultdict(float) for m in ("base", "fold", "ceil", "across")}; per = {}
for sj, ss in sorted(by.items()):
    st = {m: collections.defaultdict(float) for m in tot}; qs = {}
    for k, (tr, te) in enumerate(((ss[0::2], ss[1::2]), (ss[1::2], ss[0::2]))):
        R, deg, l0, l1, qs[f"fold{k}"] = mo.fit(model, tr, T, g, dev, a.steps, a.bs, 0.01, seed=k); mo.add(st["base"], mo.score(ev, model, te, None, T, g)); mo.add(st["fold"], mo.score(ev, model, te, R, T, g))
    R, deg, l0, l1, qs["ceil"] = mo.fit(model, ss, T, g, dev, a.steps, a.bs, 0.01, seed=2); mo.add(st["ceil"], mo.score(ev, model, ss, R, T, g))
    if len(by) > 1:
        R, deg, l0, l1, qs["across"] = mo.fit(model, [s for k2, v in by.items() if k2 != sj for s in v], T, g, dev, a.steps, a.bs, 0.01, seed=3); mo.add(st["across"], mo.score(ev, model, ss, R, T, g))
    per[sj] = {m: mo.mean(st[m]) for m in st if st[m]["frames"]} | {"q_deg": qs}
    print(f"{a.set} {sj}: " + " | ".join(f"{m} sip {v['sip']:.2f} ang {v['ang']:.2f} pos {v['pos_cm']:.2f}" for m, v in per[sj].items() if m != "q_deg") + " | ceiling rotations (deg): " + " ".join("[" + ",".join(f"{x:+.0f}" for x in q) + "]" for q in qs["ceil"]), flush=True)
    for m in st:
        mo.add(tot[m], st[m])
res = {m: mo.mean(tot[m]) for m in tot if tot[m]["frames"]} | {"subjects": per, "steps": a.steps}
print(f"== {a.model} {a.set}: " + " | ".join(f"{m} sip {v['sip']:.2f} ang {v['ang']:.2f} pos {v['pos_cm']:.2f}" for m, v in res.items() if isinstance(v, dict) and "sip" in v), flush=True)
(OUT / f"mountfit_{a.model}__{a.set}.json").write_text(json.dumps(res, indent=1)); print("ERR MOUNTFIT DONE", flush=True)
