"""DATASET_KEEP json for the kinematic arm that matches the physics arm clip for clip: for every ROMO_<split>_<idx> shard keep
exactly the sequences whose sample id survived in ROMOPHYS_<split>_<idx> (tracker success + tracking error limit).
  python build_physmatch_keep.py <shard root> <out.json>"""
import sys, json, os
root, out = sys.argv[1], sys.argv[2]
keep, n_kin, n_phys, hk, hp = {}, 0, 0, 0.0, 0.0
for name in sorted(os.listdir(root)):
    if not name.startswith("ROMO_"): continue
    rows = json.load(open(f"{root}/{name}/romo_index.json"))["rows"]; lens = json.load(open(f"{root}/{name}/meta.json"))["seq_lens"]
    pdir = f"{root}/{name.replace('ROMO_', 'ROMOPHYS_')}"
    ids = {r[0] for r in json.load(open(f"{pdir}/romo_index.json"))["rows"]} if os.path.exists(f"{pdir}/meta.json") else set()
    if ids: hp += sum(json.load(open(f"{pdir}/meta.json"))["seq_lens"]) / 25 / 3600
    k = [i for i, r in enumerate(rows) if r[0] in ids]
    keep[name] = k; n_kin += len(rows); n_phys += len(k); hk += sum(lens[i] for i in k) / 25 / 3600
json.dump(keep, open(out, "w"))
print(f"{len(keep)} ROMO shards: keep {n_phys} of {n_kin} sequences; kinematic kept {hk:.1f} h, physics shards hold {hp:.1f} h -> {out}")
