"""Back-test of selection measures: across stored single models, which labelled score that does not use the report
participants orders the models the way the report split does?  Reads the logs of fig3/backtest_sel.sh (raw SIP per
model and data file) and fig3/backtest_own.sh (SIP with each wearer's own constant removed).
  python backtest_report.py <log dir> [--target imuposer_test8_mountnet_v2_part1]
Classes are analysed separately (S20 screens, L60-size runs): a size difference would otherwise dominate every measure."""
import sys, re, glob, itertools, numpy as np
from scipy.stats import spearmanr, pearsonr
d = sys.argv[1]; target = sys.argv[sys.argv.index("--target") + 1] if "--target" in sys.argv else "imuposer_test8_mountnet_v2_part1"
S = {}
for f in glob.glob(f"{d}/*.log"):
    for ln in open(f):
        p = [x.strip() for x in ln.split("|")]
        if len(p) < 3: continue
        m = re.search(r"SIP\s+([\d.]+) deg", p[2])
        if m: S.setdefault(p[0], {})[p[1]] = float(m.group(1)); continue
        m = re.search(r"SIP ([\d.]+) -> own constants removed ([\d.]+); one constant for all ([\d.]+); constant from the other subjects ([\d.]+)", p[2])
        if m: S.setdefault(p[0], {})[p[1] + ":own"] = float(m.group(2)); S[p[0]][p[1] + ":loso"] = float(m.group(4))
def cls(n):
    if n.startswith("prism_"): return None                       # trained on PRISM: excluded
    if "_ci_" in n: return "tuned"
    if n.endswith("_s20") or "_s20_" in n: return "S20"
    if n in ("h5_l120", "h5_xl"): return "other"
    return "L60"
def conc(x, y):                                                  # share of model pairs ordered the same way
    ok = [(a1 - a2) * (b1 - b2) > 0 for (a1, b1), (a2, b2) in itertools.combinations(zip(x, y), 2)]
    return float(np.mean(ok)), len(ok)
cols = sorted({k for v in S.values() for k in v if k != target})
for c in ("S20", "L60"):
    names = [n for n in sorted(S) if cls(n) == c and target in S[n]]
    print(f"\n== {c}: {len(names)} models with a {target} score (range {min(S[n][target] for n in names):.2f}-{max(S[n][target] for n in names):.2f})")
    print(f"{'selection measure':42s}   n  spearman  pearson  pairs ordered like the report split | regret of picking the best by it")
    for k in cols:
        nn = [n for n in names if k in S[n]]
        if len(nn) < 5: continue
        x = np.array([S[n][k] for n in nn]); y = np.array([S[n][target] for n in nn]); cc, npair = conc(x, y)
        print(f"{k:42s} {len(nn):3d}   {spearmanr(x, y)[0]:+.2f}    {pearsonr(x, y)[0]:+.2f}    {cc:.2f} of {npair:4d}                       | {y[int(np.argmin(x))] - y.min():+.2f}")
    comb = [("imuposer_sel_mnv2:own", "prism_real"), ("imuposer_sel_mnv2", "prism_real")]
    for a, b in comb:
        nn = [n for n in names if a in S[n] and b in S[n]]
        if len(nn) < 5: continue
        za = np.array([S[n][a] for n in nn]); zb = np.array([S[n][b] for n in nn]); y = np.array([S[n][target] for n in nn])
        x = (za - za.mean()) / za.std() + (zb - zb.mean()) / zb.std(); cc, npair = conc(x, y)
        print(f"{'z(' + a.replace('imuposer_', '') + ') + z(' + b + ')':42s} {len(nn):3d}   {spearmanr(x, y)[0]:+.2f}    {pearsonr(x, y)[0]:+.2f}    {cc:.2f} of {npair:4d}                       | {y[int(np.argmin(x))] - y.min():+.2f}")
print("\nper model:"); keys = ["imuposer_sel_mnv2", "imuposer_sel_mnv2:own", "prism_real", "prism_virtual", target]
print(f"{'model':26s} " + " ".join(f"{k.replace('imuposer_', '')[:22]:>22s}" for k in keys))
for n in sorted(S, key=lambda n: (str(cls(n)), S[n].get(target, 99))):
    print(f"{n:26s} " + " ".join(f"{S[n][k]:22.2f}" if k in S[n] else f"{'-':>22s}" for k in keys) + f"   {cls(n)}")
