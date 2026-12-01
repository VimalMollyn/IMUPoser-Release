"""Collect the 6-IMU scaling-study runs into one table.   python six_table.py <ckpt_six dir> [--live]
Reads <run>/final.json (best-validation checkpoint; all five TransPose metrics) and, with --live, the last line of
<run>/log.jsonl for runs still training."""
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); live = "--live" in sys.argv; rows = []
for d in sorted(root.iterdir()):
    f = d / "final.json"
    if f.exists():
        r = json.loads(f.read_text()); rows.append((d.name, r["params"] / 1e6, r["train_hours"], r["steps"], r.get("best_step"), r, "done"))
    elif live and (d / "log.jsonl").exists() and (d / "meta.json").exists():
        m = json.loads((d / "meta.json").read_text()); ls = (d / "log.jsonl").read_text().strip().splitlines()
        if ls:
            r = json.loads(ls[-1]); rows.append((d.name, m["params"] / 1e6, m["train_hours"], m["steps"], r["step"], r, "step %d" % r["step"]))
g = lambda r, k, m: ("%.2f" % r[k][m]) if k in r and r[k].get(m) is not None else "-"
print("| run | params M | train h | steps | best / at | val SIP / ang | DIP SIP / ang / pos cm / mesh cm / jitter | TotalCapture SIP / ang / pos cm / mesh cm / jitter | state |")
print("|---|---|---|---|---|---|---|---|---|")
for n, p, h, s, b, r, st in rows:
    print(f"| {n} | {p:.2f} | {h:.1f} | {s} | {b} | {g(r, 'val', 'sip')} / {g(r, 'val', 'ang')} | " + " | ".join(
        " / ".join(g(r, k, m) for m in ("sip", "ang", "pos_cm", "mesh_cm", "jitter")) for k in ("dip", "tc")) + f" | {st} |")
