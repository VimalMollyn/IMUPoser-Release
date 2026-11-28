r"""Description-picked subset of BONES-SEED, cut from the already-packed shards (no conversion).

BONES-SEED is game-animation capture: of its 144 h, 20 h are 13 calibration-like routines repeated by hundreds of
actors ("Baseline"), 13 h are acted injuries, 11 h dance, 11 h gaming props, plus crates, crutches, scaffolding,
crawling and stunts.  The whole set was screened unfiltered and did not help; this builds the part that looks like
everyday motion, using the release's own metadata (seed_metadata_v004.csv) and the clip index from bones_index.py.

Kept (rule "everyday"):  uniform style "neutral"; package Locomotion / Communication / Everyday / Sport / Other;
  category not in Baseline, Unusual Locomotion, Stunts, Complex Actions, Dancing, Magic, Martial Arts;
  body position standing or sitting (no crawling, all fours, lying, handstand, plank, ladder);
  no prop, or only a chair / cellphone / small item / door;
  movement type without crawling, climbing, flipping, hands-and-knees, dancing.
Writes shard-only datasets <tag>_<nnn> (3 h each) next to the others and <tag>_index.json with the clip names.

  uv run python "scripts/1. Preprocessing/bones_subset.py" [--tag BONESSEL] [--no_shaking] [--dry]
"""
import argparse, csv, collections, json, os, re
from pathlib import Path
import numpy as np

SH = Path(os.environ.get("IMUPOSER_SHARD_DIR", "/home/vimal/imuposer_data/shards_processed_imuposer_25fps"))
META = Path(os.environ.get("BONES_SEED_META", "/home/vimal/Downloads/kimodo/BONES-SEED/metadata/seed_metadata_v004.csv"))
FIELDS = {"acc": (5, 3), "ori": (5, 3, 3), "pose_aa": (24, 3), "joint": (24, 3), "tran": (3,)}
PKG = {"Locomotion", "Communication", "Everyday", "Sport", "Other"}
BAD_CAT = {"Baseline", "Unusual Locomotion", "Stunts", "Complex Actions", "Dancing", "Magic", "Martial Arts"}
OK_PROP = {"0", "chair", "cellphone", "small item", "door"}
BAD_POS = re.compile(r"crawl|all fours|lying|handstand|plank|ladder|combat|on a box")
BAD_MOVE = re.compile(r"crawl|climb|flip|hands and knees|danc|combat|fight")
# Motions that convulse or shake (shivering, swatting at bugs, panic runs, acted burning / gassing / death throes): the
# 33 motion names of github.com/DollhouseRobotics/super-gpc docs/removed-shaking-motions.csv fall in these six families;
# with --no_shaking every take of them is dropped (235 clips, 0.36 h of the "everyday" rule's 61 h).
SHAKING = re.compile(r"^(freezing_cold|panic_run_away|postmortem_convulsions|get_rid_of_bug|toxic_gas|burning)_")


def everyday(r):
    return (r["content_uniform_style"].strip() == "neutral" and r["package"] in PKG and r["category"] not in BAD_CAT
            and not BAD_POS.search(r["content_body_position"].lower()) and r["content_props"].strip().lower() in OK_PROP
            and not BAD_MOVE.search(r["content_type_of_movement"].lower()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="BONESSEL"); ap.add_argument("--index", default="/home/vimal/imuposer_data/bones_index.json")
    ap.add_argument("--chunk_hours", type=float, default=3.0); ap.add_argument("--dry", action="store_true"); ap.add_argument("--no_shaking", action="store_true")
    a = ap.parse_args(); csv.field_size_limit(10 ** 9); keep = {}; allh = collections.Counter(); keeph = collections.Counter(); shak = [0, 0.0]
    with open(META, newline="") as f:
        for r in csv.DictReader(f):
            if r["is_mirror"] == "True": continue
            h = float(r["move_duration_frames"]) / 120 / 3600; nm = re.sub(r"^.*?bvh/|\.bvh$", "", r["move_soma_uniform_path"]); allh[r["category"]] += h
            if everyday(r):
                if a.no_shaking and SHAKING.search(nm.split("/")[-1]): shak[0] += 1; shak[1] += h; continue
                keep[nm] = (r["package"], r["category"], r["content_type_of_movement"]); keeph[r["category"]] += h
    print(f"metadata: {sum(allh.values()):.1f} h of originals, rule keeps {sum(keeph.values()):.1f} h in {len(keep)} clips")
    for c, h in sorted(allh.items(), key=lambda kv: -kv[1]): print(f"  {c:28s} {keeph[c]:6.1f} of {h:6.1f} h")
    if a.no_shaking: print(f"  --no_shaking dropped {shak[0]} clips, {shak[1]:.2f} h")
    idx = json.load(open(a.index)); assert all(v["complete"] for v in idx["_stats"].values()), "clip index is incomplete"
    plan = []                                           # (source folder, first frame, length, clip name)
    for folder in sorted(k for k in idx if not k.startswith("_")):
        lens = json.load(open(SH / folder / "meta.json"))["seq_lens"]; assert len(lens) == len(idx[folder]), folder; off = 0
        for L, nm in zip(lens, idx[folder]):
            if nm in keep: plan.append((folder, off, L, nm))
            off += L
    F = sum(p[2] for p in plan); mt = collections.Counter()
    for p in plan: mt[keep[p[3]][2]] += p[2] / 25 / 3600
    print(f"shards: {len(plan)} sequences, {F / 25 / 3600:.1f} h at 25 fps; sequences shorter than 125 frames: {sum(p[2] < 125 for p in plan)}")
    print("  by movement type: " + ", ".join(f"{k} {v:.1f}" for k, v in mt.most_common(14)))
    if a.dry: return
    chunk = int(a.chunk_hours * 3600 * 25); groups, cur, n = [], [], 0
    for p in plan:
        cur.append(p); n += p[2]
        if n >= chunk: groups.append(cur); cur, n = [], 0
    if cur: groups.append(cur)
    index = {}; src = {}
    for g, items in enumerate(groups):
        out = SH / f"{a.tag}_{g:03d}"; tmp = out.with_name(out.name + ".packing"); tmp.mkdir(parents=True, exist_ok=True); Fg = sum(p[2] for p in items)
        mm = {k: np.memmap(tmp / f"{k}.f32", dtype=np.float32, mode="w+", shape=(Fg,) + s) for k, s in FIELDS.items()}; o = 0
        for folder, off, L, nm in items:
            if folder not in src:
                nf = json.load(open(SH / folder / "meta.json"))["n_frames"]; src[folder] = {k: np.memmap(SH / folder / f"{k}.f32", dtype=np.float32, mode="r", shape=(nf,) + s) for k, s in FIELDS.items()}
            for k in FIELDS: mm[k][o:o + L] = src[folder][k][off:off + L]
            o += L
        for m in mm.values(): m.flush()
        del mm
        (tmp / "meta.json").write_text(json.dumps({"version": 1, "n_frames": Fg, "n_seqs": len(items), "seq_lens": [p[2] for p in items], "fields": {k: list(s) for k, s in FIELDS.items()},
                                                   "src": f"subset of BONES_s* ({Path(__file__).name}, rule everyday{', no shaking' if a.no_shaking else ''})", "src_mtime": 0, "src_size": 0}))
        if out.exists():
            import shutil; shutil.rmtree(out)
        os.replace(tmp, out); index[out.name] = [p[3] for p in items]; print(f"  wrote {out.name}: {len(items)} sequences, {Fg / 25 / 3600:.2f} h", flush=True)
    json.dump(index, open(SH.parent / f"{a.tag.lower()}_index.json", "w")); print(f"SUBSET DONE {a.tag}: {len(groups)} shard folders, {F / 25 / 3600:.1f} h; index {SH.parent / (a.tag.lower() + '_index.json')}")


if __name__ == "__main__":
    main()
