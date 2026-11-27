"""Is part of the mount offset the SAME rotation for everyone (a frame-convention difference that a fixed correction would
remove), or is it individual? Uses the per-recording offsets saved by mount_diag.py."""
import sys, json, collections, numpy as np
from scipy.spatial.transform import Rotation as R
logs = sys.argv[1]; nm = ["lw", "rw", "lp", "rp", "head"]
rows = json.load(open(f"{logs}/mount_diag_imuposer_all.json"))
part = [r["name"].split("/")[0] for r in rows]; rm = np.array([r["rm"] for r in rows]); L = np.array([r["L"] for r in rows], float)
def mean_rot(v, w=None): return R.from_rotvec(v).mean(weights=w)
print("per-participant mean offset as a rotation vector in the bone frame (deg):")
pm = {}
for p in sorted(set(part), key=lambda x: int(x[1:])):
    ii = [i for i, q in enumerate(part) if q == p]; pm[p] = [mean_rot(rm[ii, c], L[ii]) for c in range(5)]
    print(f"  {p:4s}", "  ".join(f"{nm[c]} [{', '.join(f'{x:+4.0f}' for x in np.degrees(pm[p][c].as_rotvec()))}]" for c in (0, 1, 3)))
for grp, name in (([f"P{i}" for i in (1, 2)], "select participants (P1-2)"), ([f"P{i}" for i in range(3, 11)], "report participants (P3-10)"), ([f"P{i}" for i in range(1, 11)], "all")):
    ii = [i for i, q in enumerate(part) if q in grp]
    g = [mean_rot(rm[ii, c], L[ii]) for c in range(5)]
    res = [np.degrees((g[c].inv() * R.from_rotvec(rm[ii, c])).magnitude()) for c in range(5)]
    raw = [np.degrees(np.linalg.norm(rm[ii, c], axis=-1)) for c in range(5)]
    print(f"{name}: global mean offset (deg) " + "  ".join(f"{nm[c]} |{np.degrees(g[c].magnitude()):4.1f}| [{', '.join(f'{x:+4.0f}' for x in np.degrees(g[c].as_rotvec()))}]" for c in (0, 1, 3)))
    print(f"    mean |offset| before -> after removing that group's global mean: " + "  ".join(f"{nm[c]} {np.average(raw[c], weights=L[ii]):.1f} -> {np.average(res[c], weights=L[ii]):.1f}" for c in (0, 1, 3)))
# cross-check: remove the SELECT participants' global mean from the REPORT participants
ii = [i for i, q in enumerate(part) if q in ("P1", "P2")]; jj = [i for i, q in enumerate(part) if q not in ("P1", "P2")]
g = [mean_rot(rm[ii, c], L[ii]) for c in range(5)]
print("report participants, mean |offset| before -> after removing the SELECT participants' global mean: " + "  ".join(
    f"{nm[c]} {np.average(np.degrees(np.linalg.norm(rm[jj, c], axis=-1)), weights=L[jj]):.1f} -> {np.average(np.degrees((g[c].inv() * R.from_rotvec(rm[jj, c])).magnitude()), weights=L[jj]):.1f}" for c in (0, 1, 3)))
