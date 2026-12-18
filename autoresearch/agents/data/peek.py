"""Read-only look at the six60 files: keys, shapes, sizes (team DATA).  python peek.py"""
import glob, json, os, sys, torch
D = "/mnt/mx500-2/vimal_imuposer/imuposer_data/six60"
torch.set_num_threads(4)
def show(p):
    d = torch.load(p)
    print(p.replace(D + "/", ""), "keys", {k: (type(v).__name__, len(v) if hasattr(v, "__len__") else v) for k, v in d.items()})
    for k, v in d.items():
        if isinstance(v, list) and len(v) and torch.is_tensor(v[0]):
            print("   ", k, tuple(v[0].shape), v[0].dtype)
        elif isinstance(v, list) and len(v):
            print("   ", k, v[:3])
        elif not isinstance(v, list):
            print("   ", k, v if not torch.is_tensor(v) else tuple(v.shape))
for p in ["dip_test.pt", "dip_train.pt", "totalcapture.pt"]:
    show(os.path.join(D, p))
for s in ["nymeria_xdir", "nymeria_xdsyn", "xsens_andy", "xsens_virginia", "xsens_emokine", "embody", "bones", "romo", "amass"]:
    fs = sorted(glob.glob(os.path.join(D, s, "*.pt")))
    show(fs[0])
    # hours from idx.json
    tot = 0; n = 0; miss = 0
    for f in fs:
        ij = f + ".idx.json"
        if os.path.exists(ij):
            j = json.load(open(ij)); tot += sum(j["lens"]); n += len(j["lens"])
        else:
            miss += 1
    print(f"  == {s}: files {len(fs)}, sequences {n}, hours {tot/216000:.2f}, files without cache {miss}")
    extra = [x for x in os.listdir(os.path.join(D, s)) if not (x.endswith(".pt") or x.endswith(".f16") or x.endswith(".json"))]
    print("  other entries:", extra[:10], [x for x in os.listdir(os.path.join(D, s)) if x.endswith(".json") and not x.endswith(".idx.json") and not x.endswith(".z.json")][:10])
