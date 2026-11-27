"""Diagnostic ceiling (uses ground truth): correct each sensor with ONE constant per PARTICIPANT, the mean of the
per-recording ground-truth-fitted mount offsets saved by mount_diag.py, instead of one per recording."""
import sys, json, numpy as np, torch
from scipy.spatial.transform import Rotation as R
dd, split = sys.argv[1], sys.argv[2]
d = torch.load(f"{dd}/{split}.pt"); rows = json.load(open(f"{dd}/../logs/mount_diag_{split}.json"))
part = [n.split("/")[0] for n in d["names"]]; rm = np.array([r["rm"] for r in rows]); L = np.array([r["L"] for r in rows], float)
new = dict(d); new["ori"] = []; res = []
for i, o in enumerate(d["ori"]):
    ii = [j for j, p in enumerate(part) if p == part[i]]
    o = o.clone().view(-1, 6, 3, 3)
    for c in range(5):
        m = R.from_rotvec(rm[ii, c]).mean(weights=L[ii]); o[:, c] = o[:, c] @ torch.from_numpy(m.as_matrix()).to(o.dtype)
        if c in (0, 1, 3): res.append(np.degrees((m.inv() * R.from_rotvec(rm[i, c])).magnitude()))
    new["ori"].append(o)
torch.save(new, f"{dd}/{split}_mountfix_part.pt"); print(f"{split}: wrote {split}_mountfix_part.pt; mean per-recording offset left after the participant constant: {np.mean(res):.1f} deg")
