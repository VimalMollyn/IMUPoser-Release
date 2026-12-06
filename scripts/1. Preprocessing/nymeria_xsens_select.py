"""Nymeria Xsens sets: keep the same clean clips in all four sets (run on fig3 after nymeria_xsens_convert.py).

From the per-sequence statistics of the conversion (<six60>/nymeria_xsens/_stats/<sequence>.json):
  rejected (all four sets -> <set>/_rejected/)   the recording itself is unusable: a tracker more than 3 deg (median, mean of
            six) from the suit's own skeleton or more than 5 % of its frames invalid, more than 1 % of frames without a
            label (broken timestamps leave holes in time), or the measured acceleration does not follow the one
            synthesised from the suit's skeleton (correlation below 0.5, or synthetic rms above 15 m/s^2).
  extra    (xdir / xdsyn -> <set>/_extra/)        the recording is fine but the dataset's SMPL fit could not be used for it
            (frames not matched, or the fit's own motion has spikes): usable with the suit-skeleton labels only.
What stays at the top of the four folders is the same list of sequences everywhere.  Idempotent.

  python nymeria_xsens_select.py --out <six60 dir> [--dry 1]"""
import argparse, json, shutil
from pathlib import Path
import numpy as np

SETS = ("nymeria_xsens", "nymeria_xsyn", "nymeria_xdir", "nymeria_xdsyn")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--dry", type=int, default=0); a = ap.parse_args(); out = Path(a.out)
    why = {}; hours = {"keep": 0.0, "extra": 0.0, "rejected": 0.0}; cls = {}
    for f in sorted((out / "nymeria_xsens" / "_stats").glob("*.json")):
        s = json.loads(f.read_text()); n = f.stem
        if "skip" in s:
            continue
        r = []
        if np.mean(s["dir"]["res_median"]) > 3: r.append("tracker off the suit's skeleton")
        if max(s["bad_pct"]) > 5: r.append("tracker frames invalid")
        if s["no_label_pct"] > 1: r.append("holes in time")
        if np.mean(s["acc_corr_dir"]) < 0.5 or max(s["acc_rms_syn_dir"]) > 15: r.append("acceleration does not follow the skeleton")
        c = "rejected" if r else ("keep" if s.get("fit_ok") and max(s["acc_rms_syn"]) <= 15 else "extra")
        cls[n] = c; hours[c] += s["hours"]
        for w in r:
            why[w] = why.get(w, 0) + 1
    for n, c in cls.items():
        for st in SETS:
            src = None
            for cand in (out / st / f"{n}.pt", out / st / "_extra" / f"{n}.pt", out / st / "_rejected" / f"{n}.pt"):
                if cand.exists():
                    src = cand; break
            if src is None:
                continue
            sub = "" if c == "keep" else ("_rejected" if c == "rejected" or st in ("nymeria_xsens", "nymeria_xsyn") else "_extra")
            dst = out / st / sub / f"{n}.pt" if sub else out / st / f"{n}.pt"
            if dst != src and not a.dry:
                dst.parent.mkdir(exist_ok=True); shutil.move(str(src), str(dst))
                for ext in (".x.f16", ".y.f16", ".idx.json"):                                  # caches of a moved file are stale paths: drop them
                    p = Path(str(src) + ext)
                    if p.exists():
                        p.unlink()
    cnt = {c: sum(1 for v in cls.values() if v == c) for c in hours}
    print("sequences: " + ", ".join(f"{c} {cnt[c]} ({hours[c]:.1f} h)" for c in hours)); print("rejected for: " + (", ".join(f"{k} {v}" for k, v in why.items()) or "-"))
    if not a.dry:
        tops = {st: sorted(p.name for p in (out / st).glob("*.pt")) for st in SETS}
        print("top-level files: " + ", ".join(f"{st} {len(v)}" for st, v in tops.items()) + (" | identical lists" if len({tuple(v) for v in tops.values()}) == 1 else " | LISTS DIFFER"))
    print("NYMERIA XSENS SELECT DONE")
