r"""Split an evaluator-format recording file (acc / ori / pose / names lists, names = "<participant>/<recording>") into one
file per participant, for per-wearer adaptation runs (fig3 tools/ci_part.sh).

  uv run python "scripts/3. Evaluation/split_participants.py" <dir>/imuposer_sel_mnv2.pt
  -> <dir>/imuposer_sel_mnv2_P1.pt, ..._P2.pt and <dir>/imuposer_sel_mnv2_parts.json  {participant: frames}
"""
import sys, json, torch
from pathlib import Path

for f in sys.argv[1:]:
    f = Path(f); d = torch.load(f, weights_only=False); parts = {}
    for i, n in enumerate(d["names"]): parts.setdefault(n.split("/")[0], []).append(i)
    frames = {}
    for p, idx in parts.items():
        sub = {k: [v[i] for i in idx] for k, v in d.items() if isinstance(v, (list, tuple)) and len(v) == len(d["names"])}
        torch.save(sub, f.with_name(f"{f.stem}_{p}.pt")); frames[p] = int(sum(len(a) for a in sub["acc"]))
    json.dump(frames, open(f.with_name(f"{f.stem}_parts.json"), "w"), indent=1)
    print(f.name, frames)
