import json, sys, torch
dd, shard = sys.argv[1], sys.argv[2]
ref = torch.load(f"{dd}/imuposer_test8.pt"); print("test8 keys:", {k: (type(v).__name__, len(v), tuple(v[0].shape) if hasattr(v[0], "shape") else v[0]) for k, v in ref.items()})
print("test8 hours:", sum(x.shape[0] for x in ref["pose"]) / 25 / 3600)
rows = json.load(open(f"{shard}/PRISM_00000/prism_index.json"))["rows"]
for nm in ("prism_real", "prism_virtual"):
    d = torch.load(f"{dd}/{nm}.pt")
    if nm == "prism_real": print("prism keys:", {k: (type(v).__name__, len(v), tuple(v[0].shape)) for k, v in d.items()})
    assert len(d["pose"]) == len(rows)
    for tag, sel in (("both", [i for i, r in enumerate(rows) if r[4] and r[5]]), ("left", [i for i, r in enumerate(rows) if r[4]])):
        sub = {k: [v[i] for i in sel] for k, v in d.items()}
        torch.save(sub, f"{dd}/{nm}_{tag}.pt"); print(nm, tag, len(sel), "takes", round(sum(x.shape[0] for x in sub["pose"]) / 25 / 3600, 2), "h")
from collections import Counter
print(Counter(r[2].split()[0] for i, r in enumerate(rows) if r[4] and r[5]).most_common(12))
