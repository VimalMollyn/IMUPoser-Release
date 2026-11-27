"""Split a ProtoMotions recorder episode (rb (S, N, 24, 7), one env per motion) into per-clip dumps in the PHC dump format."""
import sys, numpy as np
ep, stem = sys.argv[1], sys.argv[2]; names = sys.argv[3:]
d = np.load(ep, allow_pickle=True)
rb, dones, mids, mlen, dt = d["rb"], d["dones"], d["motion_ids"], d["motion_lengths"], float(d["dt"])
print("rb", rb.shape, "dones", dones.shape, "motion ids", mids, "lengths (s)", np.round(mlen, 2), "dt", dt)
print("body names:", list(d["body_names"]))
for i, mid in enumerate(mids):
    steps = int(np.floor(mlen[i] / dt))
    dn = np.nonzero(dones[:steps, 0, i] | dones[:steps, 1, i])[0]
    end = int(dn[0]) if len(dn) else steps
    x = rb[:2 * end, i]
    out = np.zeros((x.shape[0], 24, 13), np.float32); out[..., :7] = x
    np.savez_compressed(f"{stem}_{names[mid]}.npz", rb=out, progress=np.arange(x.shape[0]) // 2, pred_pos=np.zeros((1, 24, 3)), gt_pos=np.zeros((1, 24, 3)), dt=dt, sim_dt=dt / 2)
    print(names[mid], "control steps", steps, "first done at", (int(dn[0]) if len(dn) else None), "-> states", x.shape[0])
