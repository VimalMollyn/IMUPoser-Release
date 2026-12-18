import sys, torch
gp, ours = sys.argv[1], sys.argv[2]
for f in ["dipimu.pt", "totalcapture_dipcalib.pt", "totalcapture_officalib.pt"]:
    d = torch.load(f"{gp}/{f}", map_location="cpu", weights_only=True)
    print("==", f, type(d), list(d.keys()))
    for k, v in d.items():
        if isinstance(v, list):
            e = v[0]
            print("   ", k, len(v), type(e).__name__, (tuple(e.shape) if hasattr(e, "shape") else e), [ (tuple(x.shape)[0] if hasattr(x, "shape") and x.dim() > 0 else x) for x in v[:60]] if k in ("name", "pose") else "")
for f in ["dip_test.pt", "totalcapture.pt"]:
    d = torch.load(f"{ours}/{f}", map_location="cpu", weights_only=False)
    print("== ours", f, list(d.keys()), len(d["pose"]))
    print("    names", d["names"])
    print("    lens", [len(p) for p in d["pose"]], sum(len(p) for p in d["pose"]))
