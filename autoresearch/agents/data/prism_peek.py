"""Read-only look at PRISM (real IMUs at eight sites + mocap SMPL) on fig3: fields, sites, rates, hours."""
import glob, os, pickle, sys
import numpy as np
R = "/mnt/mx500-2/vimal_imuposer/datasets/PRISM/data/PRISM"
def desc(v, d=0, key=""):
    pad = "  " * d
    if isinstance(v, dict):
        for k, x in list(v.items())[:40]:
            if isinstance(x, (dict,)):
                print(f"{pad}{k}:"); desc(x, d + 1, k)
            else:
                desc(x, d, k)
    elif hasattr(v, "shape"):
        print(f"{pad}{key}: array {v.shape} {v.dtype}")
    elif isinstance(v, (list, tuple)):
        print(f"{pad}{key}: {type(v).__name__} len {len(v)} first {str(v[:3])[:120]}")
    else:
        print(f"{pad}{key}: {type(v).__name__} {str(v)[:120]}")
files = sorted(glob.glob(R + "/subj*/*.pkl")); print(len(files), "takes")
d = pickle.load(open(files[0], "rb")); print(files[0]); desc(d)
tot = 0; per = {}
for f in files:
    d = pickle.load(open(f, "rb")); n = len(d["smpl_params"]["poses"]) if "smpl_params" in d else 0; tot += n
    s = f.split("/")[-2]; per[s] = per.get(s, 0) + n
print("hours at 100 fps:", tot / 360000, {k: round(v / 360000, 2) for k, v in per.items()})
names = sorted({os.path.basename(f).rsplit("_", 1)[0] for f in files}); print(len(names), names[:60])
