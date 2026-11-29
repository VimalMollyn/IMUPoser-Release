r"""Split an evaluator-format recording file (acc / ori / pose / names lists, names = "<participant>/<recording>") into one
file per participant, for per-wearer adaptation runs (fig3 tools/ci_part.sh).

  uv run python "scripts/3. Evaluation/split_participants.py" <dir>/imuposer_sel_mnv2.pt
  -> <dir>/imuposer_sel_mnv2_P1.pt, ..._P2.pt and <dir>/imuposer_sel_mnv2_parts.json  {participant: frames}
  --halves: instead write <stem>_h1.pt / <stem>_h2.pt, every participant's recordings alternately (adapt on one half of a
  wearer's recordings, score on the other half)
"""
import sys, json, torch
from pathlib import Path

halves = "--halves" in sys.argv
for f in [x for x in sys.argv[1:] if x != "--halves"]:
    f = Path(f); d = torch.load(f, weights_only=False); parts = {}
    for i, n in enumerate(d["names"]): parts.setdefault(n.split("/")[0], []).append(i)
    if halves:                                 # every participant's recordings alternately into <stem>_h1.pt / <stem>_h2.pt
        for h in (0, 1):
            idx = [i for ix in parts.values() for i in ix[h::2]]
            sub = {k: [v[i] for i in idx] for k, v in d.items() if isinstance(v, (list, tuple)) and len(v) == len(d["names"])}
            torch.save(sub, f.with_name(f"{f.stem}_h{h + 1}.pt")); print(f"{f.stem}_h{h + 1}", len(idx), "recordings", int(sum(len(a) for a in sub["acc"])), "frames")
        continue
    frames = {}
    for p, idx in parts.items():
        sub = {k: [v[i] for i in idx] for k, v in d.items() if isinstance(v, (list, tuple)) and len(v) == len(d["names"])}
        torch.save(sub, f.with_name(f"{f.stem}_{p}.pt")); frames[p] = int(sum(len(a) for a in sub["acc"]))
    json.dump(frames, open(f.with_name(f"{f.stem}_parts.json"), "w"), indent=1)
    print(f.name, frames)
