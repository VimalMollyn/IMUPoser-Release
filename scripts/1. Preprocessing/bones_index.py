r"""Clip names for the already-converted BONES-SEED shards, without converting again.

bones_seed_convert.py kept no clip names.  Its order is deterministic (tar order, every n-th original per process, a
few skip rules, a new chunk every 3 h), so this replays the tar reading only each BVH's header (rig, frame count, frame
time), applies the same skip rules, and lines the surviving clips up with the sequence lengths stored in the shards
(expected 25 fps length = len(arange(0, ceil(N / 2), 2.4))).  A clip whose length does not match the next stored
sequence is taken as one the converter dropped for non-finite values.  The run is only accepted when every stored
sequence is matched.

  uv run python "scripts/1. Preprocessing/bones_index.py" [--shards 3] [--out <json>]
Output: {"BONES_s0_000": ["230317/clip__A283", ...], ...} in sequence order, plus "_stats".
"""
import argparse, json, os, re, tarfile, time
from pathlib import Path
import numpy as np, torch

TAR = Path(os.environ.get("BONES_SEED_TAR", "/home/vimal/Downloads/kimodo/BONES-SEED/soma_uniform.tar.gz"))
SH = Path(os.environ.get("IMUPOSER_SHARD_DIR", "/home/vimal/imuposer_data/shards_processed_imuposer_25fps"))
HEAD = 400_000                                   # bytes of each BVH that are read (the hierarchy is ~20 kB)


def header(text):
    m = text.index("MOTION"); toks = text[:m].split(); names, offs, stack, i = [], [], [], 0
    while i < len(toks):
        t = toks[i]
        if t in ("ROOT", "JOINT"): names.append(toks[i + 1]); offs.append(None); i += 2
        elif t == "End": i += 8                  # End Site { OFFSET x y z }
        elif t == "{": stack.append(len(names) - 1); i += 1
        elif t == "}": stack.pop(); i += 1
        elif t == "OFFSET": offs[stack[-1]] = [float(toks[i + 1]), float(toks[i + 2]), float(toks[i + 3])]; i += 4
        elif t == "CHANNELS": i += 2 + int(toks[i + 1])
        else: i += 1
    fr = re.search(r"Frames:\s*(\d+)", text[m:]); ft = re.search(r"Frame Time:\s*([0-9.eE+-]+)", text[m:])
    return names, np.asarray(offs, np.float32), int(fr.group(1)), float(ft.group(1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shards", type=int, default=3); ap.add_argument("--tag", default="BONES")
    ap.add_argument("--out", default="/home/vimal/imuposer_data/bones_index.json"); ap.add_argument("--min_frames", type=int, default=60)
    a = ap.parse_args(); n = a.shards; t0 = time.time()
    clips = [[] for _ in range(n)]; rig0 = [None] * n; rule_skip = [0] * n; k = 0
    with tarfile.open(TAR, "r:gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".bvh") or m.name.endswith("_M.bvh"): continue
            k += 1; s = (k - 1) % n
            try: names, offs, N, dt = header(tf.extractfile(m).read(HEAD).decode("utf-8", "replace"))
            except Exception as e: print(f"  header failed {m.name}: {e!r}", flush=True); rule_skip[s] += 1; continue
            if N < a.min_frames or abs(1.0 / dt - 120.0) > 1: rule_skip[s] += 1; continue
            if rig0[s] is None: rig0[s] = (names, offs)
            elif names != rig0[s][0] or not np.allclose(offs, rig0[s][1], atol=1e-4): rule_skip[s] += 1; continue
            clips[s].append((m.name, N))
            if k % 5000 == 0: print(f"  {k} originals read ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"tar read: {k} originals in {(time.time() - t0) / 60:.1f} min; kept by the rules {[len(c) for c in clips]}, skipped {rule_skip}", flush=True)
    L25 = {}; out = {}; stats = {}
    for s in range(n):
        tag = f"{a.tag}_s{s}" if n > 1 else a.tag; folders = sorted(p for p in SH.iterdir() if re.fullmatch(rf"{tag}_\d+", p.name)); ci = 0; drop = 0; ok = True
        for f in folders:
            names = []
            for L in json.load(open(f / "meta.json"))["seq_lens"]:
                while ci < len(clips[s]):
                    nm, N = clips[s][ci]; n60 = (N + 1) // 2
                    if n60 not in L25: L25[n60] = len(torch.arange(0, n60, 60 / 25))
                    ci += 1
                    if L25[n60] == L: names.append(re.sub(r"^.*?bvh/|\.bvh$", "", nm)); break
                    drop += 1
                else: ok = False; break
            out[f.name] = names
            if not ok: break
        left = len(clips[s]) - ci; stats[tag] = dict(sequences=sum(len(out[f.name]) for f in folders if f.name in out), rule_skipped=rule_skip[s], length_skipped=drop, clips_left_over=left, complete=ok)
        print(f"{tag}: {stats[tag]}", flush=True)
    out["_stats"] = stats; json.dump(out, open(a.out, "w")); print(f"wrote {a.out}  ({(time.time() - t0) / 60:.1f} min)  ALL MATCHED: {all(v['complete'] for v in stats.values())}")


if __name__ == "__main__":
    main()
