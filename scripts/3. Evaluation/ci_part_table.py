r"""Combine per-participant adaptation scores (fig3 tools/ci_part.sh logs, or ensemble logs in the same format) into one
frame-weighted number per checkpoint.

  python ci_part_table.py <logs dir> <parts.json> <tag> [<tag> ...]
A log logs/rt/ci_<tag>_<participant>.log holds blocks "## step_<n>.ckpt" / "===== ..." / "  SIP x deg  MPJRE ...".
"""
import sys, re, json
from pathlib import Path

L = Path(sys.argv[1]); frames = json.load(open(sys.argv[2])); num = re.compile(r"(SIP|MPJRE|MPJPE|MPVPE)\s+([0-9.]+)")
for tag in sys.argv[3:]:
    acc = {}
    for p, n in frames.items():
        f = L / f"ci_{tag}_{p}.log"
        if not f.exists(): print(f"{tag}: missing {f.name}"); continue
        key = None
        for line in f.read_text().splitlines():
            if line.startswith("## "): key = line[3:].strip()
            elif "SIP" in line and key is not None:
                m = dict(num.findall(line)); a = acc.setdefault(key, dict(n=0, parts=[], SIP=0.0, MPJRE=0.0, MPJPE=0.0, MPVPE=0.0))
                for k in ("SIP", "MPJRE", "MPJPE", "MPVPE"): a[k] += n * float(m[k])
                a["n"] += n; a["parts"].append(f"{p} {float(m['SIP']):.2f}"); key = None
    order = lambda k: int(re.sub(r"\D", "", k) or 0)
    for k in sorted(acc, key=order):
        a = acc[k]; n = a["n"]
        print(f"{tag:22s} {k:16s} SIP {a['SIP'] / n:6.2f}  MPJRE {a['MPJRE'] / n:6.2f}  MPJPE {a['MPJPE'] / n:5.2f} cm  mesh {a['MPVPE'] / n:5.2f} cm   [{len(a['parts'])} participants: {', '.join(a['parts'])}]")
