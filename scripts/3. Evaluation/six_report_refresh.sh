#!/bin/bash
# Refresh the 6-IMU study's results page: dump every run on fig3 into autoresearch/six_runs.json (meta, final scores, evaluation
# curve), then rebuild autoresearch/six_imu_report.html.  Publishing the page (same file path) is a separate step.
#   bash "scripts/3. Evaluation/six_report_refresh.sh"
set -e
cd "$(dirname "$0")/../.."
ssh -o ConnectTimeout=15 paan@128.2.2.212 'python3 - <<PY
import json, os, sys, time
C = "/mnt/mx500-2/vimal_imuposer/imuposer_data/ckpt_six"; out = {"generated_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "runs": {}}
def slim(d):
    return None if not d else {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if k in ("sip", "ang", "pos_cm", "mesh_cm", "jitter")}
for r in sorted(os.listdir(C)):
    p = os.path.join(C, r)
    if not os.path.isfile(p + "/meta.json"): continue
    m = json.load(open(p + "/meta.json")); e = {"params": m.get("params"), "hours": round(m.get("train_hours", 0), 1), "steps": m.get("steps"), "cfg": m.get("cfg"), "seed": m.get("seed"), "tok": m.get("tok", 0), "init": os.path.basename(os.path.dirname(m.get("init", ""))) if m.get("init") else ""}
    if os.path.isfile(p + "/final.json"):
        f = json.load(open(p + "/final.json")); e["final"] = {"best_step": f.get("best_step"), "val": slim(f.get("val")), "dip": slim(f.get("dip")), "tc": slim(f.get("tc"))}
    rows = []
    if os.path.isfile(p + "/log.jsonl"):
        for l in open(p + "/log.jsonl"):
            if l.strip():
                d = json.loads(l); rows.append([d["step"], round(d["val"]["ang"], 3), round(d["dip"]["sip"], 3) if "dip" in d else None, round(d["tc"]["sip"], 3) if "tc" in d else None, round(d["dip"]["pos_cm"], 3) if "dip" in d else None, round(d["tc"]["pos_cm"], 3) if "tc" in d else None])
    e["log"] = rows; out["runs"][r] = e
M = "/mnt/mx500-2/vimal_imuposer/imuposer_data/mount_oracle/s6_d256x6_noTC_ANBE_tok_90k.json"      # six_mount_oracle.py on the 4.8 M, 918 h model
if os.path.isfile(M): out["mount_oracle"] = json.load(open(M))
import glob
out["mount_oracle_more"] = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.dirname(M) + "/*.json") if not os.path.basename(f).startswith(("twist_", "s6_d256x6_noTC_ANBE_tok_90k"))}
# six_twist_scan.py: fixed forearm twist, by model
out["twist_scan"] = {os.path.basename(f)[6:-5]: json.load(open(f))["twists"] for f in glob.glob(os.path.dirname(M) + "/twist_*.json")}
# six_eval_files.py: existing models on public Xsens recordings they did not train on
X = "/mnt/mx500-2/vimal_imuposer/imuposer_data/xsens_eval/public_eval.json"
if os.path.isfile(X): out["xsens_public_eval"] = json.load(open(X))
X = "/mnt/mx500-2/vimal_imuposer/imuposer_data/xsens_eval/heldout_eval.json"                        # the same on held-out subjects of the public sets
if os.path.isfile(X): out["xsens_heldout_eval"] = json.load(open(X))
json.dump(out, sys.stdout)
PY' > autoresearch/six_runs.json.tmp
python3 -c "import json; d = json.load(open('autoresearch/six_runs.json.tmp')); print(len(d['runs']), 'runs,', sum('final' in v for v in d['runs'].values()), 'finished')"
mv autoresearch/six_runs.json.tmp autoresearch/six_runs.json
uv run python "scripts/3. Evaluation/six_report.py"
