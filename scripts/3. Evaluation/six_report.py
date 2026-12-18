"""Results page of the 6-IMU scaling study: static HTML with inline SVG charts and a few lines of plain JavaScript (hover
tooltips); no libraries, no build step.

  bash "scripts/3. Evaluation/six_report_refresh.sh"    dumps the runs on fig3 into autoresearch/six_runs.json and rebuilds
                                                        autoresearch/six_imu_report.html (this script alone: rebuild only)

Numbers are read from six_runs.json by run name, so the page follows the runs; the prose around them is written here."""
import datetime, html, json, math, os, re
from pathlib import Path

REPO = Path(os.environ.get("SIX_REPORT_REPO") or Path(__file__).resolve().parents[2])        # repository root (a copy of this file elsewhere sets it)
D = json.loads((REPO / "autoresearch/six_runs.json").read_text()); R = D["runs"]
esc = html.escape

# result files of the agent teams (autoresearch/agents, 16-18 December); any of them may be missing
AG = REPO / "autoresearch/agents"
def jload(rel):
    try:
        return json.loads((AG / rel).read_text())
    except (OSError, ValueError):
        return None
OR = {k: jload(f"data/results/{k}.json") for k in ("oracle_tc_pre", "oracle_tc_jt", "oracle_dip_ft", "oracle_dip_jt")}
orv = lambda f, key, k="sip": ((((OR.get(f) or {}).get("res") or {}).get(key) or {}).get("all") or {}).get(k)   # one input variant of one oracle file, all frames
PUB = jload("sota/published.json"); PE = jload("sota/results/protocol_eval.json")
pev = lambda m, st, how="seqmean", k="sip": (((PE or {}).get(f"{m}|{st}") or {}).get(how) or {}).get(k)   # our model re-scored under one protocol


def tc_const():
    """TotalCapture, current 4.8 M baseline before adaptation: SIP removed by one constant per subject, one per take, label orientations, label-derived inputs."""
    r, sc, tk, ori, both = (orv("oracle_tc_pre", k) for k in ("real", "subjconst", "seqconst", "oracle_ori", "oracle_both"))
    return None if None in (r, sc, tk, ori, both) else {"subj": r - sc, "take": r - tk, "ori": r - ori, "all": r - both}


def tc_const_txt():
    c = tc_const()
    if not c:
        return ""
    return (f"On the current 4.8 M baseline (measured mix with the 10° twist), one constant per subject and sensor removes {c['subj']:.2f}° and one per take {c['take']:.2f}° of the {c['all']:.2f}° that label-derived inputs remove: "
            + ("most of what is left on TotalCapture is not a constant rotation. " if c["take"] < c["all"] / 2 else "most of what is left on TotalCapture is a constant rotation. "))


# ------------------------------------------------------------------ data access
def fin(run, s="dip"):
    f = R.get(run, {}).get("final")
    return f.get(s) if f else None


def val(run, s="dip", k="sip"):
    d = fin(run, s)
    return None if not d or d.get(k) is None else float(d[k])


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def mval(runs, s="dip", k="sip"): return mean([val(r, s, k) for r in runs])
def f2(x, nd=2): return "–" if x is None else f"{x:.{nd}f}"


def quad(runs, s="dip", keys=("sip", "ang", "pos_cm", "mesh_cm")):
    runs = [runs] if isinstance(runs, str) else runs
    return " / ".join(f2(mval(runs, s, k)) for k in keys)


def last(run):
    """(step, total, val ang, dip sip, tc sip) of a run's latest evaluation."""
    e = R.get(run)
    if not e or not e["log"]:
        return None
    s = e["log"][-1]
    return s[0], e["steps"], s[1], s[2], s[3]


def done(run): return fin(run) is not None
def seeds(run): return [r for r in (run, run + "_s2", run + "_s3") if done(r)] or [run]      # finished seeds of a run (<name>, <name>_s2, <name>_s3)


# ------------------------------------------------------------------ svg
def nice_ticks(lo, hi, target=5):
    span = hi - lo; raw = span / target; mag = 10 ** math.floor(math.log10(raw))
    step = min((1, 2, 2.5, 5, 10), key=lambda m: abs(m * mag - raw)) * mag
    t = math.ceil(lo / step - 1e-9) * step; out = []
    while t <= hi + 1e-9:
        out.append(round(t, 6)); t += step
    return out


def chart_xy(series, xlabel, ylabel, xticks, w=600, h=340, logx=True, ymin=None, ymax=None, band=None, right=118):
    """series: [{name, slot (1-3), pts: [(x, y, tip, open?)], dash?}]; xticks: [(x, label)]; band: (y0, y1, label).
    A dashed series (a variant of the solid series in the same hue) gets a dashed line and square markers."""
    Lm, Tm, Bm = 66, 14, 44
    xs = [p[0] for s in series for p in s["pts"]] + [t[0] for t in xticks]; ys = [p[1] for s in series for p in s["pts"]]
    if band:
        ys += [band[0], band[1]]
    tx = (lambda v: math.log10(v)) if logx else (lambda v: v)
    x0, x1 = tx(min(xs)), tx(max(xs)); pad = (x1 - x0) * 0.05 or 1; x0 -= pad; x1 += pad
    lo = min(ys) if ymin is None else ymin; hi = max(ys) if ymax is None else ymax
    if ymin is None or ymax is None:
        p = (hi - lo) * 0.12 or 0.5; lo = lo - p if ymin is None else lo; hi = hi + p if ymax is None else hi
    X = lambda v: Lm + (tx(v) - x0) / (x1 - x0) * (w - Lm - right); Y = lambda v: Tm + (hi - v) / (hi - lo) * (h - Tm - Bm)
    g = [f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='{esc(ylabel)} against {esc(xlabel)}'>"]
    for t in nice_ticks(lo, hi):
        g.append(f"<line x1='{Lm}' x2='{w - right}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' class='grid'/><text x='{Lm - 6}' y='{Y(t) + 4:.1f}' class='tick' text-anchor='end'>{t:g}</text>")
    for xv, lab in xticks:
        g.append(f"<text x='{X(xv):.1f}' y='{h - Bm + 16}' class='tick' text-anchor='middle'>{esc(lab)}</text>")
    if band:
        g.append(f"<rect x='{Lm}' width='{w - right - Lm}' y='{Y(band[1]):.1f}' height='{Y(band[0]) - Y(band[1]):.1f}' class='band'/>"
                 f"<text x='{Lm + 6}' y='{Y(band[1]) - 5:.1f}' class='note'>{esc(band[2])}</text>")
    g.append(f"<text x='{(Lm + w - right) / 2:.0f}' y='{h - 8}' class='axis' text-anchor='middle'>{esc(xlabel)}</text>")
    g.append(f"<text x='15' y='{(Tm + h - Bm) / 2:.0f}' class='axis' text-anchor='middle' transform='rotate(-90 15 {(Tm + h - Bm) / 2:.0f})'>{esc(ylabel)}</text>")
    ends = []
    for s in series:
        pts = sorted(s["pts"], key=lambda p: p[0]); c = f"var(--s{s['slot']})"
        solid = [p for p in pts if not (len(p) > 3 and p[3])]
        dash = s.get("dash")
        if len(solid) > 1:
            g.append(f"<polyline fill='none' stroke='{c}' stroke-width='2' stroke-linejoin='round' " + ("stroke-dasharray='6 4'" if dash else "stroke-linecap='round'") + " points='" + " ".join(f"{X(p[0]):.1f},{Y(p[1]):.1f}" for p in solid) + "'/>")
        if len(solid) and len(solid) < len(pts):                  # runs still training: joined with a thin line
            g.append(f"<polyline fill='none' stroke='{c}' stroke-width='1' opacity='.55' points='" + " ".join(f"{X(p[0]):.1f},{Y(p[1]):.1f}" for p in pts) + "'/>")
        for p in pts:
            op = len(p) > 3 and p[3]; shape = f"rect x='{X(p[0]) - 4.2:.1f}' y='{Y(p[1]) - 4.2:.1f}' width='8.4' height='8.4'" if dash else f"circle cx='{X(p[0]):.1f}' cy='{Y(p[1]):.1f}' r='4.5'"
            g.append(f"<{shape} fill='{'var(--panel)' if op else c}' stroke='{c if op else 'var(--panel)'}' stroke-width='2' class='pt' tabindex='0' data-tip='{esc(p[2], quote=True)}'/>")
        ends.append([Y(pts[-1][1]), s["name"], X(pts[-1][0])])
    ends.sort()
    for i in range(1, len(ends)):                                 # keep the end labels apart
        if ends[i][0] - ends[i - 1][0] < 14:
            ends[i][0] = ends[i - 1][0] + 14
    for y, name, xe in ends:
        g.append(f"<text x='{xe + 9:.1f}' y='{y + 4:.1f}' class='endlab'>{esc(name)}</text>")
    g.append("</svg>")
    leg = "" if len(series) < 2 else "<div class='legend'>" + "".join(f"<span class='leg'><i " + (f"class='dash' style='border-color:var(--s{s['slot']})'" if s.get("dash") else f"style='background:var(--s{s['slot']})'") + f"></i>{esc(s.get('long', s['name']))}</span>" for s in series) + "</div>"
    return "<div class='chartwrap'>" + "".join(g) + "</div>" + leg


def chart_dots(rows, xlabel, band=None, lo=None, hi=None, w=720):
    """rows: [(label, value, tip, strong?)] one dot per row on a shared scale; band: (x0, x1, label)."""
    Lm, Rm, Tm, rowh = 322, 58, 26, 26; h = Tm + rowh * len(rows) + 42
    vs = [r[1] for r in rows] + ([band[0], band[1]] if band else [])
    lo = min(vs) - 0.2 if lo is None else lo; hi = max(vs) + 0.2 if hi is None else hi
    X = lambda v: Lm + (v - lo) / (hi - lo) * (w - Lm - Rm)
    g = [f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='{esc(xlabel)} by model'>"]
    if band:
        g.append(f"<rect x='{X(band[0]):.1f}' width='{X(band[1]) - X(band[0]):.1f}' y='{Tm - 6}' height='{rowh * len(rows) + 6}' class='band'/><text x='{X(band[0]):.1f}' y='{Tm - 11}' class='note'>{esc(band[2])}</text>")
    for t in nice_ticks(lo, hi, 6):
        g.append(f"<line x1='{X(t):.1f}' x2='{X(t):.1f}' y1='{Tm - 6}' y2='{Tm + rowh * len(rows)}' class='grid'/><text x='{X(t):.1f}' y='{Tm + rowh * len(rows) + 15}' class='tick' text-anchor='middle'>{t:g}</text>")
    for i, r in enumerate(rows):
        y = Tm + rowh * i + rowh / 2
        g.append(f"<text x='{Lm - 12}' y='{y + 4:.1f}' class='rowlab{' strong' if len(r) > 3 and r[3] else ''}' text-anchor='end'>{esc(r[0])}</text>"
                 f"<line x1='{Lm}' x2='{X(r[1]):.1f}' y1='{y:.1f}' y2='{y:.1f}' class='stem'/>"
                 f"<circle cx='{X(r[1]):.1f}' cy='{y:.1f}' r='5' fill='var(--s1)' stroke='var(--panel)' stroke-width='2' class='pt' tabindex='0' data-tip='{esc(r[2], quote=True)}'/>"
                 f"<text x='{X(r[1]) + 10:.1f}' y='{y + 4:.1f}' class='vallab'>{r[1]:.2f}</text>")
    g.append(f"<text x='{(Lm + w - Rm) / 2:.0f}' y='{h - 6}' class='axis' text-anchor='middle'>{esc(xlabel)}</text></svg>")
    return "<div class='chartwrap'>" + "".join(g) + "</div>"


def chart_rows(rows, panels, w=980, Lm=300):
    """One line per model, one panel per test set, on shared rows.
    rows: a string (group heading) or (label, [per panel: [per series: None | (value, tip, open?, slot?, square?)]], strong?); slot overrides the series' colour,
    square draws the variant marker of that hue;
    panels: [{title, xlabel, series: [(name, slot)], lo, hi, band?: (x0, x1, label)}]. A value beyond a panel's range is drawn at its edge with an arrow."""
    Tm, rowh, gap = 50, 23, 30; n = len(rows); h = Tm + rowh * n + 46; pw = (w - Lm - 8 - gap * (len(panels) - 1)) / len(panels)
    g = [f"<svg viewBox='0 0 {w} {h}' class='chart' style='min-width:820px' role='img' aria-label='" + esc(" and ".join(p["title"] for p in panels), quote=True) + " by model'>"]
    Yr = lambda i: Tm + rowh * i + rowh / 2
    for i, r in enumerate(rows):
        if isinstance(r, str):
            g.append(f"<text x='14' y='{Yr(i) + 6:.1f}' class='ghead'>{esc(r.upper())}</text>")
        else:
            g.append(f"<text x='24' y='{Yr(i) + 4:.1f}' class='rowlab{' strong' if len(r) > 2 and r[2] else ''}'>{esc(r[0])}</text>")
    for k, p in enumerate(panels):
        x0 = Lm + k * (pw + gap); res = 58 + 42 * (len(p["series"]) - 1); lo, hi = p["lo"], p["hi"]
        X = lambda v: x0 + (min(max(v, lo), hi) - lo) / (hi - lo) * (pw - res)
        g.append(f"<text x='{x0:.1f}' y='18' class='ptitle'>{esc(p['title'])}</text>")
        if p.get("band"):
            b = p["band"]; g.append(f"<rect x='{X(b[0]):.1f}' width='{X(b[1]) - X(b[0]):.1f}' y='{Tm - 4}' height='{rowh * n + 4}' class='band'/><text x='{X(b[0]):.1f}' y='{Tm - 9}' class='note'>{esc(b[2])}</text>")
        for t in nice_ticks(lo, hi, 4):
            g.append(f"<line x1='{X(t):.1f}' x2='{X(t):.1f}' y1='{Tm - 4}' y2='{Tm + rowh * n}' class='grid'/><text x='{X(t):.1f}' y='{Tm + rowh * n + 15}' class='tick' text-anchor='middle'>{t:g}</text>")
        g.append(f"<text x='{x0 + (pw - res) / 2:.1f}' y='{h - 8}' class='axis' text-anchor='middle'>{esc(p['xlabel'])}</text>")
        for i, r in enumerate(rows):
            if isinstance(r, str):
                continue
            cs = r[1][k]; have = [c for c in cs if c]
            if not have:
                continue
            y = Yr(i); xr = max(X(c[0]) for c in have)
            g.append(f"<line x1='{x0:.1f}' x2='{xr:.1f}' y1='{y:.1f}' y2='{y:.1f}' class='stem'/>")
            for (name, slot), c in zip(p["series"], cs):
                if c:
                    col = f"var(--s{c[3] if len(c) > 3 and c[3] else slot})"; op = len(c) > 2 and c[2]
                    shape = f"rect x='{X(c[0]) - 4.2:.1f}' y='{y - 4.2:.1f}' width='8.4' height='8.4'" if len(c) > 4 and c[4] else f"circle cx='{X(c[0]):.1f}' cy='{y:.1f}' r='4.5'"
                    g.append(f"<{shape} fill='{'var(--panel)' if op else col}' stroke='{col if op else 'var(--panel)'}' stroke-width='2' class='pt' tabindex='0' data-tip='{esc(c[1], quote=True)}'/>")
            lab = " / ".join("–" if not c else f"{c[0]:.2f}" for c in cs) + (" →" if any(c[0] > hi for c in have) else "")
            g.append(f"<text x='{xr + 12:.1f}' y='{y + 4:.1f}' class='vallab'>{lab}</text>")
    g.append("</svg>")
    leg = "<div class='legend'>" + "".join(f"<span class='leg'><i style='background:var(--s{slot})'></i>{esc(p['title'] if len(p['series']) == 1 else name)}</span>" for p in panels for name, slot in p["series"]) + "</div>"
    return "<div class='chartwrap'>" + "".join(g) + "</div>" + leg


def quadfit(xs, ys):
    """Least-squares parabola y = a x^2 + b x + c through (xs, ys); returns (a, b, c) or None."""
    n = len(xs)
    if n < 3:
        return None
    S = lambda p: sum(x ** p for x in xs); T = lambda p: sum(y * x ** p for x, y in zip(xs, ys))
    M = [[S(4), S(3), S(2), T(2)], [S(3), S(2), S(1), T(1)], [S(2), S(1), n, T(0)]]
    for i in range(3):                                            # Gauss-Jordan on the normal equations
        piv = max(range(i, 3), key=lambda r: abs(M[r][i])); M[i], M[piv] = M[piv], M[i]
        if abs(M[i][i]) < 1e-12:
            return None
        M[i] = [v / M[i][i] for v in M[i]]
        for r in range(3):
            if r != i:
                M[r] = [v - M[r][i] * w for v, w in zip(M[r], M[i])]
    return M[0][3], M[1][3], M[2][3]


def chart_iso(curves, ylabel, xticks, w=540, h=372, right=92):
    """Loss against model size at fixed compute. curves: [{name, q (1-6, step of the sequential ramp), pts: [(params in millions, y, tip, open?)]}].
    Finished points of a curve are joined by a dashed line: a fitted parabola in log(parameters) from three points on, else straight; a cross marks
    the lowest point of the fit (or the best finished point when there is no fit) once two sizes are finished; a grey line joins the crosses."""
    Lm, Tm, Bm = 62, 14, 44
    xs = [p[0] for c in curves for p in c["pts"]] + [t[0] for t in xticks]; ys = [p[1] for c in curves for p in c["pts"]]
    x0, x1 = math.log10(min(xs)), math.log10(max(xs)); pad = (x1 - x0) * 0.06 or 1; x0 -= pad; x1 += pad
    lo, hi = min(ys), max(ys); pd = (hi - lo) * 0.14 or 0.5; lo -= pd; hi += pd
    X = lambda v: Lm + (math.log10(v) - x0) / (x1 - x0) * (w - Lm - right); Y = lambda v: Tm + (hi - v) / (hi - lo) * (h - Tm - Bm)
    g = [f"<svg viewBox='0 0 {w} {h}' class='chart' role='img' aria-label='{esc(ylabel)} against parameters, one curve per compute budget'>"]
    for t in nice_ticks(lo, hi):
        g.append(f"<line x1='{Lm}' x2='{w - right}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' class='grid'/><text x='{Lm - 6}' y='{Y(t) + 4:.1f}' class='tick' text-anchor='end'>{t:g}</text>")
    for xv, lab in xticks:
        g.append(f"<text x='{X(xv):.1f}' y='{h - Bm + 16}' class='tick' text-anchor='middle'>{esc(lab)}</text>")
    g.append(f"<text x='{(Lm + w - right) / 2:.0f}' y='{h - 8}' class='axis' text-anchor='middle'>parameters, millions (log scale)</text>")
    g.append(f"<text x='15' y='{(Tm + h - Bm) / 2:.0f}' class='axis' text-anchor='middle' transform='rotate(-90 15 {(Tm + h - Bm) / 2:.0f})'>{esc(ylabel)}</text>")
    opt, ends, marks = [], [], []
    for c in curves:
        col = f"var(--q{c['q']})"; pts = sorted(c["pts"], key=lambda p: p[0]); solid = [p for p in pts if not (len(p) > 3 and p[3])]
        fit = quadfit([math.log10(p[0]) for p in solid], [p[1] for p in solid]) if len(solid) > 2 else None
        if fit and fit[0] > 0:                                     # a parabola that opens upwards: draw it and mark its lowest point inside the measured range
            l0, l1 = math.log10(solid[0][0]), math.log10(solid[-1][0]); f = lambda u: fit[0] * u * u + fit[1] * u + fit[2]
            g.append(f"<polyline fill='none' stroke='{col}' stroke-width='2' stroke-dasharray='6 4' points='" + " ".join(f"{X(10 ** (l0 + (l1 - l0) * i / 40)):.1f},{Y(f(l0 + (l1 - l0) * i / 40)):.1f}" for i in range(41)) + "'/>")
            uv = -fit[1] / (2 * fit[0]); u = min(max(uv, l0), l1)
            lowm = min(solid, key=lambda p: p[1])[0]; atedge = lowm in (solid[0][0], solid[-1][0])   # the best finished size is the smallest or largest measured: not an optimum yet
            best = (10 ** u, f(u), f"{c['name']} FLOPs\n" + (f"lowest point of the fitted curve: {10 ** u:.1f} M parameters" + (f"\nthe best finished size is still the {'smallest' if lowm == solid[0][0] else 'largest'} measured: not bracketed yet" if atedge else "") if l0 < uv < l1 else
                                                              f"best at the {'smallest' if uv <= l0 else 'largest'} size measured ({10 ** u:.1f} M): the optimum is not bracketed yet"))
        else:
            if len(solid) > 1:
                g.append(f"<polyline fill='none' stroke='{col}' stroke-width='2' stroke-dasharray='6 4' points='" + " ".join(f"{X(p[0]):.1f},{Y(p[1]):.1f}" for p in solid) + "'/>")
            b = min(solid, key=lambda p: p[1]) if len(solid) > 1 else None
            best = None if b is None else (b[0], b[1], f"{c['name']} FLOPs\nbest finished size so far: {b[0]:.1f} M parameters (no fitted optimum yet)")
        if len(solid) and len(solid) < len(pts):                   # runs still training: thin line to their latest evaluation
            g.append(f"<polyline fill='none' stroke='{col}' stroke-width='1' opacity='.55' points='" + " ".join(f"{X(p[0]):.1f},{Y(p[1]):.1f}" for p in pts) + "'/>")
        for q in pts:
            op = len(q) > 3 and q[3]
            g.append(f"<circle cx='{X(q[0]):.1f}' cy='{Y(q[1]):.1f}' r='4.2' fill='{'var(--panel)' if op else col}' stroke='{col if op else 'var(--panel)'}' stroke-width='2' class='pt' tabindex='0' data-tip='{esc(q[2], quote=True)}'/>")
        if best:
            opt.append(best); marks.append((best, col))
        ends.append([Y(pts[-1][1]), c["name"], X(pts[-1][0])])
    if len(opt) > 1:
        g.insert(1 + len(nice_ticks(lo, hi)) + len(xticks) + 2, f"<polyline fill='none' stroke='var(--muted)' stroke-width='1.2' opacity='.7' points='" + " ".join(f"{X(o[0]):.1f},{Y(o[1]):.1f}" for o in sorted(opt)) + "'/>")
    for o, col in marks:
        cx, cy, r = X(o[0]), Y(o[1]), 6.5; d = f"M{cx - r:.1f} {cy - r:.1f}L{cx + r:.1f} {cy + r:.1f}M{cx - r:.1f} {cy + r:.1f}L{cx + r:.1f} {cy - r:.1f}"
        g.append(f"<path d='{d}' stroke='var(--fg)' stroke-width='6' stroke-linecap='round' fill='none'/><path d='{d}' stroke='{col}' stroke-width='3' stroke-linecap='round' fill='none' class='pt' tabindex='0' data-tip='{esc(o[2], quote=True)}'/>")
    ends.sort()
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < 14:
            ends[i][0] = ends[i - 1][0] + 14
    for y, name, xe in ends:
        g.append(f"<text x='{xe + 10:.1f}' y='{y + 4:.1f}' class='endlab'>{esc(name)}</text>")
    g.append("</svg>")
    return "<div class='chartwrap'>" + "".join(g) + "</div>"


def chart_bars(rows, xlabel, w=980, Lm=330):
    """Horizontal bars. rows: [(label, value, text at the bar's end, strong?, tip)]."""
    Tm, rowh, Rm = 10, 25, 96; h = Tm + rowh * len(rows) + 42; hi = max(r[1] for r in rows) * 1.02
    X = lambda v: Lm + v / hi * (w - Lm - Rm)
    g = [f"<svg viewBox='0 0 {w} {h}' class='chart' style='min-width:640px' role='img' aria-label='{esc(xlabel)} by data set'>"]
    for t in nice_ticks(0, hi, 4):
        g.append(f"<line x1='{X(t):.1f}' x2='{X(t):.1f}' y1='{Tm}' y2='{Tm + rowh * len(rows)}' class='grid'/><text x='{X(t):.1f}' y='{Tm + rowh * len(rows) + 15}' class='tick' text-anchor='middle'>{t:,.0f}</text>")
    for i, r in enumerate(rows):
        y = Tm + rowh * i; strong = len(r) > 3 and r[3]
        g.append(f"<text x='{Lm - 10}' y='{y + rowh / 2 + 4:.1f}' class='rowlab{' strong' if strong else ''}' text-anchor='end'>{esc(r[0])}</text>"
                 f"<rect x='{Lm}' y='{y + 5}' width='{max(X(r[1]) - Lm, 1.5):.1f}' height='{rowh - 10}' rx='3' fill='{'var(--s1)' if strong else 'var(--line)'}' class='pt' tabindex='0' data-tip='{esc(r[4] if len(r) > 4 else r[0] + ': ' + r[2], quote=True)}'/>"
                 f"<text x='{X(r[1]) + 8:.1f}' y='{y + rowh / 2 + 4:.1f}' class='vallab'>{esc(r[2])}</text>")
    g.append(f"<text x='{(Lm + w - Rm) / 2:.0f}' y='{h - 6}' class='axis' text-anchor='middle'>{esc(xlabel)}</text></svg>")
    return "<div class='chartwrap'>" + "".join(g) + "</div>"


def table(head, rows, num=(), cls=""):
    th = "".join(f"<th{' class=num' if i in num else ''}>{h}</th>" for i, h in enumerate(head))
    nw = lambda c: f"<span class='nw'>{c}</span>" if isinstance(c, str) and " / " in c and "<span" not in c else c
    tb = "".join("<tr>" + "".join(f"<td{' class=num' if i in num else ''}>{nw(c)}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<div class='tablewrap'><table class='{cls}'><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div>"


def chip(kind, text): return f"<span class='chip {kind}'>{esc(text)}</span>"


# ------------------------------------------------------------------ page
def build():
    now = datetime.datetime.now().strftime("%-d %B %Y, %H:%M ET")
    REF = ["ft_d256x6", "ft_d256x6_pre2", "ft_d256x6_pre3"]; ref = [val(r) for r in REF]; ref_mean = mean(ref)
    JT_A = ["jt_d256x6_noTC", "jt_d256x6_s2", "jt_d256x6_s3"]; JT_M = ["jt_d256x6_noTC_ANBE_tok", "jt_d256x6_noTC_ANBE_tok_s2", "jt_d256x6_noTC_ANBE_tok_s3"]
    FT_M = ["ft_d256x6_noTC_ANBE_tok", "ft_d256x6_noTC_ANBE_tok_s2"]; JT_M = [r for r in JT_M if done(r)]
    P = []; A = P.append

    # ---------------- head
    A("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Six-IMU Scaling Study</title>
<meta name="claude:search" content="Results page of a research study on estimating full-body pose from six body-worn inertial sensors. It reports how model size, training length and training data change accuracy on the DIP-IMU and TotalCapture test sets, with a fixed-compute scaling analysis, a comparison with published systems and screens of new approaches. A long single-column report of tables and inline charts; hover a chart point for its numbers. Also called a scaling study or experiment log.">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* layout: measured prose column, full-width panels for charts and tables; same tokens as the 3-IMU results page */
:root{--bg:#f6f4ef;--fg:#1d1c19;--muted:#6a665c;--line:#dcd7cc;--panel:#fffdf8;--accent:#1f5f7a;--ok:#2f9e7a;--warn:#b9741f;--bad:#c4453c;--grid:#e6e1d6;--band:#e9e3d3;
--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--q1:#93bbec;--q2:#6399de;--q3:#3d7bcb;--q4:#2459a8;--q5:#143d7c;--q6:#0b2550;
--display:"Source Serif 4",Georgia,"Times New Roman",serif;--body:"IBM Plex Sans","Helvetica Neue",Arial,sans-serif;--mono:"IBM Plex Mono",ui-monospace,Menlo,monospace}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#171715;--fg:#ece8df;--muted:#a39e92;--line:#34322d;--panel:#1f1e1b;--accent:#7cc2dc;--ok:#5bc69e;--warn:#e8a85a;--bad:#e36a60;--grid:#2c2a26;--band:#2d2b26;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--q1:#2a4b7b;--q2:#3766a8;--q3:#4d86d0;--q4:#7aa9e8;--q5:#a9c8f3;--q6:#d6e5fb;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#171715;--fg:#ece8df;--muted:#a39e92;--line:#34322d;--panel:#1f1e1b;--accent:#7cc2dc;--ok:#5bc69e;--warn:#e8a85a;--bad:#e36a60;--grid:#2c2a26;--band:#2d2b26;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--q1:#2a4b7b;--q2:#3766a8;--q3:#4d86d0;--q4:#7aa9e8;--q5:#a9c8f3;--q6:#d6e5fb;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font-family:var(--body);font-size:15px;line-height:1.55;margin:0}
.wrap{max-width:1040px;margin:0 auto;padding-block:28px 56px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1,h2,h3{font-family:var(--display);text-wrap:balance;margin:0 0 .35em} h1{font-size:2rem;font-weight:700;line-height:1.2} h2{font-size:1.35rem;margin-top:2.4em} h3{font-size:1.05rem;margin-top:1.5em}
p{max-width:76ch;margin:.6em 0} .muted{color:var(--muted)} .eyebrow{font-size:.78rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:600}
.headline{background:var(--panel);border:1px solid var(--line);border-left:5px solid var(--accent);padding:16px 20px;margin:18px 0 8px} .headline .big{font-family:var(--display);font-size:1.3rem;font-weight:700;margin:0 0 6px;max-width:none}
table{border-collapse:collapse;width:100%;font-size:.9rem;margin:10px 0} th,td{text-align:left;padding:6px 9px;border-bottom:1px solid var(--line);vertical-align:top} th{font-size:.76rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:600}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap} .nw{white-space:nowrap;font-variant-numeric:tabular-nums} td:first-child{white-space:nowrap} .tablewrap{overflow-x:auto} .mono{font-family:var(--mono);font-size:.82rem}
.chip{display:inline-block;font-size:.7rem;font-weight:600;letter-spacing:.04em;text-transform:uppercase;padding:2px 7px;border-radius:999px;white-space:nowrap}
.chip.ok{background:color-mix(in srgb,var(--ok) 18%,transparent);color:var(--ok)} .chip.run{background:color-mix(in srgb,var(--warn) 18%,transparent);color:var(--warn)} .chip.bad{background:color-mix(in srgb,var(--bad) 18%,transparent);color:var(--bad)} .chip.wait{background:color-mix(in srgb,var(--muted) 18%,transparent);color:var(--muted)}
.chartwrap{overflow-x:auto} .chart{box-sizing:border-box;width:100%;min-width:500px;height:auto;display:block;background:var(--panel);border:1px solid var(--line);border-radius:4px}
.chart .grid{stroke:var(--grid);stroke-width:1} .chart .tick{fill:var(--muted);font-size:11px;font-family:var(--mono)} .chart .axis{fill:var(--fg);font-size:12px;font-family:var(--body)}
.chart .endlab{fill:var(--fg);font-size:11.5px;font-family:var(--body);paint-order:stroke;stroke:var(--panel);stroke-width:4px;stroke-linejoin:round} .chart .rowlab{fill:var(--fg);font-size:12.5px;font-family:var(--body)} .chart .rowlab.strong{font-weight:600}
.chart .vallab{fill:var(--muted);font-size:11px;font-family:var(--mono)} .chart .note{fill:var(--muted);font-size:10.5px;font-family:var(--body)} .chart .band{fill:var(--band)} .chart .stem{stroke:var(--grid);stroke-width:1}
.chart .ptitle{fill:var(--fg);font-size:12.5px;font-weight:600;font-family:var(--body)} .chart .ghead{fill:var(--muted);font-size:10.5px;font-weight:600;letter-spacing:.07em;font-family:var(--body)}
.chart .pt{cursor:default;outline:none} .chart .pt:hover,.chart .pt:focus-visible{stroke:var(--fg)}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:.84rem;margin:8px 0 0} .leg i{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-1px;margin-right:6px} .leg i.dash{width:20px;height:0;border-top:3px dashed;border-radius:0;vertical-align:3px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px;align-items:start} .grid2>div{min-width:0}
h4{font-family:var(--body);font-size:.92rem;font-weight:600;margin:1.3em 0 .5em} .grid2 h4{margin-top:.2em}
ul{padding-left:1.2em;max-width:76ch} li{margin:.3em 0} code{font-family:var(--mono);font-size:.86em}
details{margin:12px 0} summary{cursor:pointer;color:var(--accent);font-weight:500} summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
#tip{position:fixed;z-index:20;pointer-events:none;background:var(--fg);color:var(--bg);font-size:12px;line-height:1.35;padding:6px 9px;border-radius:4px;max-width:260px;white-space:pre-line}
[hidden]{display:none!important} img{max-width:100%}
</style>
</head>
<body>
<div class="wrap">""")
    A(f"<div class='eyebrow'>Six IMUs · forearms, lower legs, head, pelvis · 60 Hz · TransPose / PIP / DIP setting · generated {now}</div>")
    A("<h1>What moves full-body pose accuracy from six IMUs: model size, training length or data?</h1>")
    A("<p>Every model is trained on synthetic IMU signals computed from motion capture and scored on two sets recorded with real sensors: "
      "<b>DIP-IMU test</b> (subjects 9 and 10), after the model has been adapted on DIP-IMU's training subjects, and <b>TotalCapture</b>, with no adaptation. "
      "Scores are SIP error (hips and shoulders, degrees), mean joint position error and mesh error (cm); lower is better. "
      "All models here see up to two seconds of future; the published TransPose and PIP numbers are for online use, so they are not directly comparable.</p>")

    best_ft = val("ft_d768x8"); jm = mval(JT_M); ja = mval(JT_A)
    # 4.8 M, 90,000 steps, TotalCapture held out: AMASS and the 918 h mix (two seeds each), AMASS + Nymeria, and the mix + RoMo
    A90 = seeds("s6_d256x6_noTC_90k"); M90 = seeds("s6_d256x6_noTC_ANBE_tok_90k"); a90 = mval(A90, "tc"); m90 = mval(M90, "tc")
    n90 = mval(seeds("s6_d256x6_noTC_AN_tok_90k"), "tc"); r90 = val("s6_d256x6_noTC_ANBER_tok_90k", "tc")
    b90 = mval(seeds("s6_d256x6_noTC_ANB_tok_90k"), "tc")
    e90 = mval(seeds("s6_d256x6_noTC_AE_tok_90k"), "tc")
    which = "" if n90 is None else ("<li><b>Which data:</b> " + ("at 4.8 M the gain comes with the first additions. " if e90 is None else "at 4.8 M the gain comes with the first few hundred hours added to AMASS, whichever set they come from. ")
        + (f"AMASS + Nymeria (280 h) reaches {f2(n90)}°; BONES-SEED and Embody 3D add {f2(n90 - m90)}° on top and RoMo {f2(m90 - r90)}° more, both less than the 0.1° between seeds. " if b90 is None else
           f"Along the ladder TotalCapture reads {f2(a90)}° (AMASS, 48 h), {f2(n90)}° (+ Nymeria, 280 h), {f2(b90)}° (+ BONES-SEED, 421 h), {f2(m90)}° (+ Embody 3D, 918 h) and {f2(r90)}° (+ RoMo, 1,876 h): "
           + ("Nymeria gives most of it, BONES-SEED a little more, and nothing after 421 h improves on it (seeds differ by about 0.1°). " if e90 is None else
              f"nothing after 421 h improves on it. But it is not Nymeria in particular: AMASS + Embody 3D without the other sets (545 h) reaches {f2(e90)}°. Either set alone gives about the whole gain, and the sets do not add up (seeds differ by about 0.1°). "))
        + ("" if not done("jt_d256x6_noTC_AN_tok_90k") else f"On DIP-IMU test after joint training the later sets do add something: {f2(mval(seeds('jt_d256x6_noTC_AN_tok_90k')))}° → {f2(mval(seeds('jt_d256x6_noTC_ANBE_tok_90k')))}° SIP and "
           f"{f2(mval(seeds('jt_d256x6_noTC_AN_tok_90k'), 'dip', 'pos_cm'))} → {f2(mval(seeds('jt_d256x6_noTC_ANBE_tok_90k'), 'dip', 'pos_cm'))} cm in position from 280 h to 918 h, two to three times the difference between seeds. ")
        + ("Runs that add BONES-SEED or Embody 3D alone to AMASS are training.</li>" if e90 is None else
           "AMASS + BONES-SEED alone is training.</li>" if not done("s6_d256x6_noTC_AB_tok_90k") else
           f"BONES-SEED alone (141 h of animation capture) gives a smaller step, to {f2(val('s6_d256x6_noTC_AB_tok_90k', 'tc'))}° on TotalCapture, and about half of the positional gain.</li>"))
    d57 = done("s6_d768x8_noTC_ANBE_tok_90k") and done("s6_d768x8_noTC_90k")
    big = ("More data pays once the model is large enough to use it, and only shows after adaptation if the adaptation does not overwrite the model." if not d57 else
           "Adding a second source of real motion to AMASS is worth 0.7–0.8° on held-out sensors from 4.8 M parameters up. More sources, more hours and larger models add little beyond that, and the standard fine-tune hides the gain."
           + (" Training the model for how real sensors sit on the limbs is worth as much again on TotalCapture." if any(done(r) for r in ("s6_d256x6_noTC_ANBE_tok_mount_90k", "s6_d256x6_noTC_ANBE_tok_mount_90k_s2")) else ""))
    p57 = "" if not d57 else f", and at 57 M {f2(val('s6_d768x8_noTC_90k', 'tc') - val('s6_d768x8_noTC_ANBE_tok_90k', 'tc'))}° better ({f2(val('s6_d768x8_noTC_ANBE_tok_90k', 'tc'))}° against {f2(val('s6_d768x8_noTC_90k', 'tc'))}°)"
    amass_size = ("AMASS alone does not improve with size there." if not done("s6_d768x8_noTC_90k") else
                  f"AMASS alone improves little with size there: {f2(val('s6_d128x4_noTC_90k', 'tc'))}° at 0.8 M, {f2(val('s6_d512x8_noTC_90k', 'tc'))}° at 25 M and {f2(val('s6_d768x8_noTC_90k', 'tc'))}° at 57 M.")
    best_li = (f"<li><b>Best model so far, usable on both test sets:</b> 25 M on 918 h with dataset tokens, 90,000 steps, joint training: {quad('jt_d512x8_noTC_ANBE_tok_90k')} on DIP-IMU test (SIP ° / angular ° / position cm / mesh cm) and {quad('jt_d512x8_noTC_ANBE_tok_90k', 'tc')} on TotalCapture. "
               if not done("jt_d384x6_noTC_ANBE_tok_90k") else
               f"<li><b>Best models so far, usable on both test sets:</b> 918 h with dataset tokens, 90,000 steps, joint training. 10.7 M: {quad('jt_d384x6_noTC_ANBE_tok_90k')} on DIP-IMU test (SIP ° / angular ° / position cm / mesh cm) and {quad('jt_d384x6_noTC_ANBE_tok_90k', 'tc')} on TotalCapture; "
               f"25 M: {quad('jt_d512x8_noTC_ANBE_tok_90k')} and {quad('jt_d512x8_noTC_ANBE_tok_90k', 'tc')}"
               + ("" if not done("jt_d768x8_noTC_ANBE_tok_90k") else f"; 57 M: {quad('jt_d768x8_noTC_ANBE_tok_90k')} and {quad('jt_d768x8_noTC_ANBE_tok_90k', 'tc')}")
               + ". They are level in SIP (differences inside the range between seeds)" + ("; the 57 M model is the best in position and mesh error and on TotalCapture, by about one seed spread. " if done("jt_d768x8_noTC_ANBE_tok_90k") else ". ")) + \
              f"The best fine-tuned model (25 M on AMASS) is level on DIP-IMU at {quad('ft_d512x8_noTC_90k')} and at {f2(val('ft_d512x8_noTC_90k', 'tc'), 1)}° on TotalCapture.</li>"
    if done("jt_d512x8_noTC_ANBER_tok_90k"):
        best_li = best_li.replace("</li>", f" With RoMo added to the 25 M model's data it reaches {quad('jt_d512x8_noTC_ANBER_tok_90k')} and {quad('jt_d512x8_noTC_ANBER_tok_90k', 'tc')}: "
                                  "the lowest SIP and position error on DIP-IMU test here (one seed; joint-training seeds have differed by up to 0.4° in SIP).</li>")
    mo = D.get("mount_oracle"); left_li = ""
    if mo and done("s6_d256x6_90k"):
        t = mo["sets"]["tc"]
        left_li = (f"<li><b>What is left on TotalCapture:</b> a model that had TotalCapture's own motions in training still scores {f2(val('s6_d256x6_90k', 'tc'))}°, so motion data could be worth at most {f2(a90 - val('s6_d256x6_90k', 'tc'))}° and the mixes have half of that. "
                   f"On the 4.8 M, 918 h model, one rotation per sensor and subject, fitted with the labels on other sequences of the same subject, takes TotalCapture from {f2(t['base']['sip'])}° to {f2(t['fold']['sip'])}°. "
                   + ("" if "across" not in t else f"Fitted on the other subjects it still reaches {f2(t['across']['sip'])}°: most of that part is a twist of the forearm and lower-leg sensors that all subjects share. ")
                   + tc_const_txt()
                   + (("The next lever is on the sensor side (mounting and calibration), not more motion.</li>" if not tc_const() or tc_const()["take"] >= tc_const()["all"] / 2 else "</li>") if not any(done(r) for r in ("s6_d256x6_noTC_ANBE_tok_mount_90k", "s6_d256x6_noTC_ANBE_tok_mount_90k_s2")) else
                      f"Training with a random constant rotation of each sensor on every window takes the same 4.8 M recipe to {f2(mval([r for r in ('s6_d256x6_noTC_ANBE_tok_mount_90k', 's6_d256x6_noTC_ANBE_tok_mount_90k_s2') if done(r)], 'tc'))}° on TotalCapture, "
                      "the best score here, at some cost in angular accuracy on DIP-IMU; the rotation sizes were informed by the diagnostic"
                      + (", and runs that avoid that are in progress.</li>" if not done("s6_d256x6_noTC_ANBE_tok_mount3_90k") else
                         f", but 3° on every sensor, chosen without it, still reaches {f2(val('s6_d256x6_noTC_ANBE_tok_mount3_90k', 'tc'))}°.</li>")))
    romo_sz = ""                                                  # RoMo (918 h -> 1,876 h) against model size, TotalCapture before adaptation
    if done("s6_d384x6_noTC_ANBER_tok_90k") and done("s6_d512x8_noTC_ANBER_tok_90k"):
        rg = lambda d, k="sip": mval(seeds(f"s6_{d}_noTC_ANBE_tok_90k"), "tc", k) - mval(seeds(f"s6_{d}_noTC_ANBER_tok_90k"), "tc", k)
        r25 = seeds("s6_d512x8_noTC_ANBER_tok_90k"); m25 = seeds("s6_d512x8_noTC_ANBE_tok_90k")
        romo_sz = (f" Before adaptation its gain on TotalCapture grows with the model: {f2(rg('d256x6'))}° at 4.8 M, {f2(rg('d384x6'))}° at 10.7 M and {f2(rg('d512x8'))}° at 25 M "
                   f"({f2(mval(r25, 'tc'))}° against {f2(mval(m25, 'tc'))}°, and {f2(mval(r25, 'tc', 'pos_cm'))} against {f2(mval(m25, 'tc', 'pos_cm'))} cm in position; "
                   + ("one seed a side at the two larger sizes; a second seed at 25 M is queued). " if len(r25) < 2 or len(m25) < 2 else "two seeds a side at 25 M). ")
                   + ("Its adapted 25 M runs are in progress." if not done("jt_d512x8_noTC_ANBER_tok_90k") else
                      f"After joint training at 25 M it reads {quad('jt_d512x8_noTC_ANBER_tok_90k')} on DIP-IMU test and {f2(val('jt_d512x8_noTC_ANBER_tok_90k', 'tc'))}° on TotalCapture, "
                      f"against {quad('jt_d512x8_noTC_ANBE_tok_90k')} and {f2(val('jt_d512x8_noTC_ANBE_tok_90k', 'tc'))}° without it."))
    xs_li = ""
    if done("s6_d256x6_noTC_AXdirBE_tok_90k"):
        xs_li = (f"<li><b>Measured Xsens sensors (new, 6 December):</b> Nymeria's suit data is downloaded and converted (1,012 sequences, 264 h, measured trackers). The four-set mix with it in place of synthetic Nymeria reaches {quad(seeds('s6_d256x6_noTC_AXdirBE_tok_90k'), 'tc')} on TotalCapture "
                 f"against {quad(M90, 'tc')}: {f2(m90 - mval(seeds('s6_d256x6_noTC_AXdirBE_tok_90k'), 'tc'))}° in SIP" + (", two seeds a side. " if len(seeds('s6_d256x6_noTC_AXdirBE_tok_90k')) > 1 else ", one seed. ")
                 + ("" if not done("ft_d256x6_noTC_AXdir_tok_90k_s2") else
                    f"AMASS + the measured set, fine-tuned, reaches {quad(['ft_d256x6_noTC_AXdir_tok_90k', 'ft_d256x6_noTC_AXdir_tok_90k_s2'])} on DIP-IMU test against {quad(seeds('ft_d256x6_noTC_AN_tok_90k'))} with synthetic Nymeria (two seeds a side): the first added data that survives the standard fine-tune. ")
                 + ("" if not done("jt_d256x6_noTC_AXdir_tok_90k_s2") else
                    f"Under joint training: {quad(['jt_d256x6_noTC_AXdir_tok_90k', 'jt_d256x6_noTC_AXdir_tok_90k_s2'])} against {quad(seeds('jt_d256x6_noTC_AN_tok_90k'))} (two seeds a side). ")
                 + ("Runs that separate the sensors from the label version are in progress.</li>" if not done("ft_d256x6_noTC_AXdsyn_tok_90k_s2") else
                    f"<b>The four-way comparison shows the DIP-IMU gain is the label source, not the measured signals:</b> synthetic sensors on the suit-skeleton labels fine-tune to {quad(['ft_d256x6_noTC_AXdsyn_tok_90k', 'ft_d256x6_noTC_AXdsyn_tok_90k_s2'])}, level with the measured ones, "
                    f"while measured sensors with SMPL-fit labels give {quad(['ft_d256x6_noTC_AXsens_tok_90k', 'ft_d256x6_noTC_AXsens_tok_90k_s2'])}. Measured sensors add about 0.2° on TotalCapture before adaptation"
                    + ("" if not D.get("xsens_public_eval") else (lambda q: f", and {f2(q['A+Nym_syn_skel|nymeria|xsens_andy']['sip'] - q['A+Nym_meas_skel|nymeria|xsens_andy']['sip'])}° and {f2(q['A+Nym_syn_skel|nymeria|xsens_virginia']['sip'] - q['A+Nym_meas_skel|nymeria|xsens_virginia']['sip'])}° on two sets of other people's Xsens recordings that no model trained on")(D["xsens_public_eval"]))
                    + ". "
                    + ("" if not done("s6_d384x6_noTC_AXdirBE_tok_mounttw10_90k") else
                       f"<b>Lowest on held-out TotalCapture so far:</b> the measured mix trained with a random 10° twist on the limb sensors, {f2(mval(seeds('s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k'), 'tc'))}° at 4.8 M (two seeds) and {f2(mval(seeds('s6_d384x6_noTC_AXdirBE_tok_mounttw10_90k'), 'tc'))}° at 10.7 M ({('one seed', 'two seeds', 'three seeds')[len(seeds('s6_d384x6_noTC_AXdirBE_tok_mounttw10_90k')) - 1]})"
                       + ("" if not (done("s6_d256x6_noTC_AXdirBER_tok_mounttw10_90k") and done("s6_d384x6_noTC_AXdirBER_tok_mounttw10_90k")) else
                          (lambda r4, r10, nw: f"; with RoMo added (1,908 h), {f2(mval(r4, 'tc'))}° and {f2(mval(r10, 'tc'))}° ({nw[len(r4) - 1]} and {nw[len(r10) - 1]})"
                             + (f": at 4.8 M the seeds with and without RoMo do not overlap, a gain of {f2(mval(seeds('s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k'), 'tc') - mval(r4, 'tc'))}°" if len(r4) > 1 else ""))(
                              seeds("s6_d256x6_noTC_AXdirBER_tok_mounttw10_90k"), seeds("s6_d384x6_noTC_AXdirBER_tok_mounttw10_90k"), ("one seed", "two seeds", "three seeds")))
                       + ("" if not done("s6_d512x8_noTC_AXdirBER_tok_mounttw10_90k") else
                          (lambda r25, nw: f"; at 25 M with RoMo {f2(mval(r25, 'tc'))}° ({nw[len(r25) - 1]})")(seeds("s6_d512x8_noTC_AXdirBER_tok_mounttw10_90k"), ("one seed", "two seeds", "three seeds")))
                       + ". "
                       + ("" if not (done("s6_d384x6_noTC_AXdirBE_tok_mounttw10_180k") and done("s6_d512x8_noTC_AXdirBER_tok_mounttw10_90k") and done("s6_d384x6_noTC_AXdirBER_tok_mounttw10_90k")) else
                          (lambda rl, nw: f"<b>Trained for 180,000 steps in place of 90,000, the 10.7 M model without RoMo reaches {f2(mval(rl, 'tc'))}°</b> ({nw[len(rl) - 1]}): "
                                          f"{f2(mval(seeds('s6_d384x6_noTC_AXdirBE_tok_mounttw10_90k'), 'tc') - mval(rl, 'tc'))}° from the schedule, against "
                                          f"{f2(mval(seeds('s6_d384x6_noTC_AXdirBER_tok_mounttw10_90k'), 'tc') - mval(seeds('s6_d512x8_noTC_AXdirBER_tok_mounttw10_90k'), 'tc'))}° for the step from 10.7 M to 25 M at 90,000 steps. "
                                          + ("" if not done("jt_d384x6_noTC_AXdirBE_tok_mounttw10_180k") else
                                             (lambda lj, sj, lf, sf: f"After joint training the long runs keep it: {f2(mval(lj, 'tc'))}° against {f2(mval(sj, 'tc'))}° on TotalCapture and {f2(mval(lj))}° against {f2(mval(sj))}° on DIP-IMU test; "
                                                                    f"after the standard fine-tune {f2(mval(lf))}° against {f2(mval(sf))}°. ")(
                                                 seeds("jt_d384x6_noTC_AXdirBE_tok_mounttw10_180k"), seeds("jt_d384x6_noTC_AXdirBE_tok_mounttw10_90k"), seeds("ft_d384x6_noTC_AXdirBE_tok_mounttw10_180k"), seeds("ft_d384x6_noTC_AXdirBE_tok_mounttw10_90k"))))(
                              seeds("s6_d384x6_noTC_AXdirBE_tok_mounttw10_180k"), ("one seed", "two seeds", "three seeds")))
                       + ("" if not (done("jt_d384x6_noTC_AXdirBE_tok_mounttw10_360k") and done("ft_d384x6_noTC_AXdirBE_tok_mounttw10_360k")) else
                          (lambda r3, big_: f"<b>At 360,000 steps it reaches {f2(val('jt_' + r3))}° under joint training and {f2(val('ft_' + r3))}° after the fine-tune on DIP-IMU test</b> (one seed), the lowest at this size, "
                                            f"with TotalCapture at {f2(val('s6_' + r3, 'tc'))}° before and {f2(val('jt_' + r3, 'tc'))}° after joint training"
                                            + (f"; the 25 M and 57 M models with RoMo at 90,000 steps read {' and '.join(f2(mval(seeds('jt_' + b_))) for b_ in big_ if done('jt_' + b_))}° under joint training. " if any(done('jt_' + b_) for b_ in big_) else ". "))(
                              "d384x6_noTC_AXdirBE_tok_mounttw10_360k", ("d512x8_noTC_AXdirBER_tok_mounttw10_90k", "d768x8_noTC_AXdirBER_tok_mounttw10_90k")))
                       + ("" if len(seeds("jt_d384x6_noTC_AXdirBE_tok_90k")) < 2 else
                          f"On DIP-IMU test under joint training the measured mix shows no established gain at 10.7 M: two seeds read {' and '.join(f2(val(r)) for r in seeds('jt_d384x6_noTC_AXdirBE_tok_90k'))}°, against {' and '.join(f2(val(r)) for r in seeds('jt_d384x6_noTC_ANBE_tok_90k'))}° for the mix before."))
                    + "</li>"))
    # ---------------- new approaches (16-18 December): result files written by the agent teams under autoresearch/agents, read at build time
    ORK = [("real", "as recorded"), ("subjconst", "one constant per subject and sensor removed"), ("seqconst", "one constant per take and sensor removed"),
           ("oracle_ori", "orientations replaced by the label bones"), ("syn_acc", "accelerations synthesised from the labels"), ("oracle_both", "both: label orientations and synthesised accelerations")]
    TT = jload("testtime/results/final.json") or {}
    def ens(sc):
        """(mean single model, ensemble, number of members) from the test-time team's final file for one test set."""
        rows = TT.get(sc) or {}; k = next((k for k in rows if re.fullmatch(r"ensemble of \d+", k)), None)
        return (rows.get("as is"), rows[k], int(k.split()[-1])) if k and rows.get("as is") else (None, None, None)
    sgn = lambda d, nd=2: "–" if d is None else f"{d:+.{nd}f}".replace("-", "−")
    nwd = lambda n: ("one", "two", "three", "four")[n - 1] if 0 < n < 5 else str(n)
    def legend1(h):                                               # one legend entry per series name when two panels share their series
        seen = set(); return re.sub(r"<span class='leg'>.*?</span>", lambda m: "" if m.group(0) in seen or seen.add(m.group(0)) else m.group(0), h)
    new_li = []                                                   # at most three sentences in the opening summary
    # published six-IMU results against ours under their protocol (online, mean over sequences, one joint-trained model for both test sets)
    PCOL = list((PUB or {}).get("columns", {})); PSET = {v: k for k, v in ((PUB or {}).get("ours", {}).get("sets") or {}).items() if v in PCOL}   # column -> our set key
    PON = [r for r in (PUB or {}).get("rows", []) if not str(r.get("mode", "")).startswith("offline")]
    def pbest(col):
        """The best online published row on one column (lowest SIP) and our online joint-trained model's matched number there."""
        rows = [r for r in PON if r.get(col) is not None]; o = pev("online_joint", PSET[col]) if col in PSET else None
        return (min(rows, key=lambda r: r[col]), o) if rows and o is not None else (None, None)
    pstand = lambda col, what: (lambda b, o: "" if b is None else f"{f2(o)}° on {what} against {f2(b[col])}° for {esc(b['name'])}, {f2(abs(o - b[col]))}° {'ahead' if o < b[col] else 'behind'}")(*pbest(col))
    if pstand("dip", "") and pstand("tc_dip", ""):
        new_li.append("Scored as published systems are (online, mean over sequences, one joint-trained model for both test sets), our model reads " + pstand("dip", "DIP-IMU test") + ", and " + pstand("tc_dip", "TotalCapture") + ".")
    (et0, et1, etn), (ed0, ed1, edn) = ens("tc"), ens("dip")
    if et1 and ed1:
        new_li.append(f"Averaging the outputs of existing checkpoints reads {f2(et1['r']['sip'])}° SIP on TotalCapture ({etn} models, not adapted) and {f2(ed1['r']['sip'])}° on DIP-IMU test ({edn} models, joint training), "
                      f"against {f2(et0['r']['sip'])}° and {f2(ed0['r']['sip'])}° for the mean single model.")
    gtc = None if None in (orv("oracle_tc_pre", "real"), orv("oracle_tc_pre", "oracle_both")) else orv("oracle_tc_pre", "real") - orv("oracle_tc_pre", "oracle_both")
    gdp = None if None in (orv("oracle_dip_jt", "real"), orv("oracle_dip_jt", "oracle_both")) else orv("oracle_dip_jt", "real") - orv("oracle_dip_jt", "oracle_both")
    if gtc is not None and gdp is not None:
        new_li.append(f"Given orientations and accelerations derived from the labels, the 4.8 M baseline improves by {f2(gtc)}° on TotalCapture but by {f2(gdp)}° on DIP-IMU test after joint training: "
                      + ("the sensors limit TotalCapture far more than DIP-IMU test." if gdp < gtc / 2 else "the sensors limit both test sets." if gdp > 0.4 else "the sensors limit neither test set much."))
    new_li = "" if not new_li else "<li><b>New approaches (16–18 December):</b> " + " ".join(new_li) + " <a href='#new'>Details in the next section.</a></li>"

    def against_published():
        """Published six-IMU results (collected from the papers by an agent) and our models re-scored under their protocol."""
        A("<h3>Against published results</h3>")
        if not (PUB and PE and PCOL):
            A("<p class='muted'>The collected published results or our re-scoring under their protocol are not available.</p>")
            return
        A("<p>Published systems are scored online, as the mean of per-sequence means, with one model for both test sets, and train with TotalCapture's motion capture. "
          "The rest of this page scores an offline model with look-ahead, pools over frames, quotes each test set from a different model and trains without TotalCapture's motion capture. "
          "Our models below are re-scored under the published protocol; the scorer itself matches the official one.</p>")
        OM = [("online_joint", "This study: online, joint training", None), ("offline_joint", "This study: offline, joint training", True), ("offline_pretrain", "This study: offline, before adaptation", True)]
        OM = [z for z in OM if any(pev(z[0], PSET[c]) is not None for c in PCOL if c in PSET)]
        mdesc = (PUB.get("ours") or {}).get("models") or {}
        cn = PUB["columns"]
        link = lambda r: f"<a href='{esc(r['url'], quote=True)}'>{esc(r.get('source', 'paper'))}</a>" if r.get("url") else esc(r.get("source", ""))
        prow = [[esc(r["name"]), str(r.get("year", "")), esc(r.get("mode", "")) + ("" if not r.get("train") else f"; trained on {esc(r['train'])}")] + [f2(r.get(c)) for c in PCOL] + [link(r)] for r in PUB.get("rows", [])]
        orow = [[f"<b>{lab}</b>", "", "online" if not off else "offline"] + [f"<b>{f2(pev(m, PSET[c]))}</b>" if c in PSET else "–" for c in PCOL] + ["re-scored here"] for m, lab, off in OM]
        A(table(["method", "year", "mode"] + [esc(cn[c]).replace(", ", ",<br>") for c in PCOL] + ["source"], prow + orow, num=tuple(range(3, 3 + len(PCOL)))))
        tipp = lambda r, c: f"{r['name']} ({r.get('year', '')}), {r.get('mode', '')}\n{cn[c]}: {f2(r[c])}° SIP\n{r.get('source', '')}"
        tipo = lambda m, lab, c: f"{lab}\n{cn[c]}: {f2(pev(m, PSET[c]))}° SIP, mean over sequences\n{mdesc.get(m, '')}"
        rr = (["published"] + [(r["name"], [[(r[c], tipp(r, c))] if r.get(c) is not None else [None] for c in PCOL]) for r in PUB.get("rows", [])]
              + ["this study"] + [(lab, [[(pev(m, PSET[c]), tipo(m, lab, c), False, 2, off)] if c in PSET and pev(m, PSET[c]) is not None else [None] for c in PCOL], True) for m, lab, off in OM])
        def prng(i):                                              # scale set by the published values; ours beyond it are drawn at the edge with an arrow
            v = [r[PCOL[i]] for r in PUB.get("rows", []) if r.get(PCOL[i]) is not None] or [x[1][i][0][0] for x in rr if not isinstance(x, str) and x[1][i][0]] or [10, 20]
            w = v + [x[1][i][0][0] for x in rr if not isinstance(x, str) and x[1][i][0]]
            return {"lo": math.floor(min(w) - 0.5), "hi": math.ceil(max(v) + 0.5)}
        ch = chart_rows(rr, [dict({"title": cn[c], "xlabel": "SIP error, °", "series": [(cn[c], 1)]}, **prng(i)) for i, c in enumerate(PCOL)], Lm=300)
        A(ch.split("<div class='legend'>")[0] + "<div class='legend'><span class='leg'><i style='background:var(--s1)'></i>published</span><span class='leg'><i style='background:var(--s2)'></i>this study, online</span>"
          "<span class='leg'><i class='dash' style='border-color:var(--s2)'></i>this study, offline (square markers)</span></div>")
        # (d) the matched protocol: online, mean over sequences, one joint-trained model
        b_, o_ = pbest("tc_dip"); txt = ""
        if pstand("dip", "") and pstand("tc_dip", ""):
            txt += "Under the matched protocol our online joint-trained model reads " + pstand("dip", "DIP-IMU test") + ", and " + pstand("tc_dip", "TotalCapture with DIP calibration") + ". "
        if b_ is not None and b_.get("tc_off") is not None and "tc_off" in PSET and pev("online_joint", PSET["tc_off"]) is not None:
            lo_ = pev("online_joint", PSET["tc_off"]) - o_; lp = b_["tc_off"] - b_["tc_dip"]
            txt += (f"From DIP calibration to official calibration on TotalCapture our model loses {f2(lo_)}° and {esc(b_['name'])} {f2(lp)}°"
                    + (": the official calibration costs ours more." if lo_ > lp else ": the official calibration costs ours no more than it costs theirs.") + " ")
        if txt:
            A(f"<p>{txt}</p>")
        A("<p class='muted'>Published numbers are local SIP error in degrees, collected from the papers' own tables by an agent on 17 December and not re-read; – is not reported. "
          "Our rows exclude TotalCapture's motion capture from training, which published systems include. Our models: " + "; ".join(esc(mdesc.get(m, m)) for m, _, _ in OM) + ".</p>")
        # (c) the protocol differences, each measured on our models
        D_ = []
        if "dip" in PSET:
            D_.append(("Offline instead of online, DIP-IMU test", pev("offline_joint", PSET["dip"]), pev("online_joint", PSET["dip"]), "joint-trained models, mean over sequences"))
        if "tc_dip" in PSET:
            D_.append(("Offline instead of online, TotalCapture", pev("offline_joint", PSET["tc_dip"]), pev("online_joint", PSET["tc_dip"]), "joint-trained models, mean over sequences, DIP calibration"))
        d18 = next((k for k in (PUB.get("ours") or {}).get("sets", {}) if k.startswith("dip18")), None)
        if d18:
            D_.append(("Frames pooled instead of the mean over sequences, DIP-IMU test", pev("offline_joint", d18, "pooled"), pev("offline_joint", d18), "offline joint-trained model, 18 sequences"))
        if "tc_dip" in PSET:
            D_.append(("Frames pooled instead of the mean over sequences, TotalCapture", pev("offline_joint", PSET["tc_dip"], "pooled"), pev("offline_joint", PSET["tc_dip"]), "offline joint-trained model, DIP calibration"))
        if d18 and "dip" in PSET:
            for m, w in (("online_joint", "online"), ("offline_joint", "offline")):
                D_.append((f"18 instead of 19 DIP-IMU test sequences, {w}", pev(m, d18), pev(m, PSET["dip"]), f"{w} joint-trained model, mean over sequences"))
        if "tc_dip" in PSET:
            D_.append(("Model before adaptation instead of the joint-trained one, TotalCapture", pev("offline_pretrain", PSET["tc_dip"]), pev("offline_joint", PSET["tc_dip"]), "offline models, mean over sequences, DIP calibration"))
        D_ = [z for z in D_ if None not in (z[1], z[2])]
        WT, NT = "s6_d256x6_AXdirBE_tok_mounttw10_90k", "s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k"
        tcm = val(NT, "tc") - val(WT, "tc") if done(WT) and done(NT) else None
        lw = last(WT)
        trow = ["TotalCapture's motion capture left out of training, TotalCapture",
                sgn(tcm) if tcm is not None else ("a run measuring it on the current recipe is training" + (f" (step {lw[0]:,} of {lw[1]:,})" if lw else "")),
                "4.8 M baseline against the same recipe with it included, not adapted, frames pooled" if tcm is not None else "–"]
        A("<h4>How each difference from the published protocol moves our number</h4>")
        A(table(["our choice instead of the published one", "SIP, ours minus published choice, °", "measured on"], [[a, sgn(x - y), w] for a, x, y, w in D_] + [trow], num=(1,)))
        dots = [(a, x - y, f"{a}\n{w}\n{f2(x)}° against {f2(y)}°") for a, x, y, w in D_] + ([(trow[0], tcm, f"{trow[0]}\n{trow[2]}")] if tcm is not None else [])
        if dots:
            A(chart_dots(dots, "SIP change from our choice, ° (below zero: our choice flatters our number)", w=900))
        A("<p class='muted'>A negative value means the choice used elsewhere on this page makes our number look better than the published protocol would.</p>")

    def new_approaches():
        A("<h2 id='new'>New approaches (16–18 December)</h2>")
        A("<p>Results of three of the agent teams that looked for accuracy outside model size and training length: what limits each test set, what can be done at test time with the checkpoints that exist, "
          "and changes to the model, its inputs and its training data, each screened against the same 4.8 M model (measured mix with the 10° twist, 90,000 steps).</p>")

        against_published()

        # 1. inputs replaced by label-derived signals, one table and one chart per test set
        A("<h3>What limits each test set</h3>")
        A("<p>The 4.8 M model scored again with its inputs replaced step by step. Constants are removed on the input side: one rotation per subject (or per take) and sensor between the measured sensor and its label bone. "
          "Every row after the first uses the labels, so the rows measure headroom; they are not methods.</p>")
        def lim(title, cols, note):
            """cols: [(column heading, oracle file, colour slot)]; one table (SIP / angular / position) and one chart (SIP and angular error)."""
            cols = [c for c in cols if OR.get(c[1])]
            keys = [(k, lab) for k, lab in ORK if any(orv(f, k) is not None for _, f, _ in cols)]
            if not cols or not keys:
                return None
            A(f"<h4>{title}</h4>")
            A(table(["input"] + [h for h, _, _ in cols], [[lab] + [" / ".join(f2(orv(f, k, m)) for m in ("sip", "ang", "pos_cm")) if orv(f, k) is not None else "–" for _, f, _ in cols] for k, lab in keys]))
            tip = lambda h, f, k, lab: f"{lab}\n{h}\nSIP {f2(orv(f, k))}°, angular {f2(orv(f, k, 'ang'))}°, position {f2(orv(f, k, 'pos_cm'))} cm"
            rr = [(lab, [[(orv(f, k, m), tip(h, f, k, lab)) if orv(f, k, m) is not None else None for h, f, _ in cols] for m in ("sip", "ang")], k in ("real", "oracle_both")) for k, lab in keys]
            def rng(m):
                v = [orv(f, k, m) for k, _ in keys for _, f, _ in cols if orv(f, k, m) is not None]
                return {"lo": math.floor(min(v) - 0.5), "hi": math.ceil(max(v) + 0.5)}
            A(legend1(chart_rows(rr, [dict({"title": "SIP error", "xlabel": "SIP error, °", "series": [(h, sl) for h, _, sl in cols]}, **rng("sip")),
                                      dict({"title": "Angular error, all joints", "xlabel": "angular error, °", "series": [(h, sl) for h, _, sl in cols]}, **rng("ang"))], Lm=356)))
            A(f"<p class='muted'>SIP ° / angular ° / position cm. {note}</p>")
            return cols[0][1]
        f_tc = lim("TotalCapture", [("not adapted", "oracle_tc_pre", 3), ("after joint training", "oracle_tc_jt", 1)],
                   "Asked with the AMASS vector. Hue is the adaptation: aqua not adapted, blue joint training.")
        if f_tc and orv(f_tc, "oracle_both") is not None:
            r_, b_, s_, q_ = (orv(f_tc, k) for k in ("real", "oracle_both", "seqconst", "oracle_ori"))
            vs_ = val("s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k", "val")
            A(f"<p>On TotalCapture, label-derived inputs take the model from {f2(r_)}° to {f2(b_)}° SIP"
              + ("" if vs_ is None else f", {'within 0.4° of' if abs(b_ - vs_) < 0.4 else f'{f2(abs(b_ - vs_))}° from'} its own synthetic-validation error ({f2(vs_)}°)")
              + ("" if s_ is None else f"; one constant per take and sensor removes {f2(r_ - s_)}° of the {f2(r_ - b_)}°, so "
                 + ("most of what limits TotalCapture changes within a take rather than being a fixed mounting rotation" if r_ - s_ < (r_ - b_) / 2 else "most of what limits TotalCapture is a fixed rotation per take"))
              + ("" if q_ is None else f", and orientations alone give {f2(r_ - q_)}° of it") + ".</p>")
        f_dp = lim("DIP-IMU test", [("fine-tuned", "oracle_dip_ft", 2), ("after joint training", "oracle_dip_jt", 1)],
                   "Fine-tuned model asked with the AMASS vector, joint-trained model with the DIP-IMU vector, as each is scored. Hue is the adaptation: orange fine-tuned, blue joint training. "
                   "Constants fitted on the output side, between prediction and label, are not shown because they exist only in the team's logs: each subject's own constants, one constant per take fitted on the take itself, "
                   "and constants fitted on each take's first half applied to its second half.")
        if f_dp and orv("oracle_dip_jt", "oracle_both") is not None:
            r_, b_ = orv("oracle_dip_jt", "real"), orv("oracle_dip_jt", "oracle_both")
            A(f"<p>On DIP-IMU test after joint training, the same replacement moves SIP from {f2(r_)}° to {f2(b_)}°, {f2(r_ - b_)}°"
              + ("" if gtc is None else f" against {f2(gtc)}° on TotalCapture not adapted") + ": "
              + ("the measured sensors are a small part of what limits this test set." if gtc is not None and r_ - b_ < gtc / 2 else
                 "the measured sensors are not what limits this test set." if r_ - b_ < 0.4 else "the measured sensors limit this test set too.") + "</p>")

        # 2. averaging the outputs of existing checkpoints
        A("<h3>Averaging existing checkpoints</h3>")
        if not (et1 and ed1):
            A("<p class='muted'>The test-time team's result file is not available.</p>")
        else:
            A("<p>The outputs of models that already exist, averaged frame by frame (a chordal mean of the rotations): the not-adapted models on TotalCapture and the joint-trained ones on DIP-IMU test. "
              "No model was trained for this, and no member was dropped or weighted. Every other test-time lever the team measured (augmentation, smoothing, denser windows, calibration, kinematic projections) was left out by its pre-registered rule.</p>")
            MK = [("sip", "SIP °"), ("ang", "angular °"), ("pos_cm", "position cm"), ("mesh_cm", "mesh cm")]; BK = {"sip": "sip", "ang": "ang", "pos_cm": "pos", "mesh_cm": "mesh"}
            erows = []
            for nm, (m0, m1, n) in (("TotalCapture", (et0, et1, etn)), ("DIP-IMU test", (ed0, ed1, edn))):
                vs = m1.get("vs_single") or {}
                erows += [[f"{nm}, mean of the {n} single models"] + [f2(m0["r"][k]) for k, _ in MK], [f"<b>{nm}, ensemble of {n}</b>"] + [f"<b>{f2(m1['r'][k])}</b>" for k, _ in MK],
                          [f"{nm}, difference, paired over sequences [95 %]"] + [(lambda b: "–" if not b else f"{sgn(b[0])} [{sgn(b[1])}, {sgn(b[2])}]")(vs.get(BK[k])) for k, _ in MK]]
            A(table(["", *[h for _, h in MK]], erows, num=(1, 2, 3, 4)))
            cv = {sc: {int(k): v for k, v in (TT.get(f"{sc}|curve") or {}).items()} for sc in ("tc", "dip")}
            kmax = max([k for c in cv.values() for k in c] or [0])
            if kmax > 1:
                ctip = lambda sc, k: (lambda v: f"{'TotalCapture' if sc == 'tc' else 'DIP-IMU test'}, {k} member{'s' if k > 1 else ''}\nmean SIP over all {v['subsets']} subsets {f2(v['sip'])}°, angular {f2(v['ang'])}°"
                                      + (f"\nsubsets range {f2(v['sip_min'])}–{f2(v['sip_max'])}°" if v["subsets"] > 1 else ""))(cv[sc][k])
                cr = [("1 model (the mean single model)" if k == 1 else f"{k} models", [[(cv[sc][k]["sip"], ctip(sc, k))] if k in cv[sc] else [None] for sc in ("tc", "dip")], k == 1) for k in range(1, kmax + 1)]
                def crng(sc):
                    v = [z["sip"] for z in cv[sc].values()] or [0, 1]
                    return {"lo": math.floor((min(v) - 0.1) * 5) / 5, "hi": math.ceil((max(v) + 0.1) * 5) / 5}
                A("<h4>SIP against the number of members</h4>")
                A(chart_rows(cr, [dict({"title": "TotalCapture, not adapted", "xlabel": "SIP error, °", "series": [("TotalCapture, not adapted", 3)]}, **crng("tc")),
                                  dict({"title": "DIP-IMU test, joint training", "xlabel": "SIP error, °", "series": [("DIP-IMU test, joint training", 1)]}, **crng("dip"))], Lm=260))
            def eread(nm, m0, m1, n, sc):
                vs = m1.get("vs_single") or {}; below = [k for k, _ in MK if vs.get(BK[k]) and vs[BK[k]][2] < 0]
                c = cv.get(sc) or {}; last_ = (c[n - 1]["sip"] - c[n]["sip"]) if n in c and n - 1 in c else None
                return (f"{nm}: {f2(m1['r']['sip'])}° against {f2(m0['r']['sip'])}° SIP, "
                        + ("lower on all four measures with every interval below zero" if len(below) == 4 else f"with the interval below zero on {len(below)} of the four measures")
                        + ("" if last_ is None else f"; the last member added {f2(last_)}°") + ". ")
            A("<p>" + eread("TotalCapture", et0, et1, etn, "tc") + eread("DIP-IMU test", ed0, ed1, edn, "dip")
              + "The intervals are a bootstrap over sequences of the frame-weighted difference to the mean single model.</p>")
            mem = lambda sc: ", ".join(sorted((cv.get(sc) or {}).get(1, {}).get("each", {})))
            A(f"<p class='muted'>Members, TotalCapture: {esc(mem('tc'))}. DIP-IMU test: {esc(mem('dip'))}.</p>")

        # 3. screens against the 4.8 M baseline
        A("<h3>Screens against the 4.8 M baseline</h3>")
        BASE = "d256x6_noTC_AXdirBE_tok_mounttw10_90k"; BS = [BASE, BASE + "_s2"]
        SCR = [("4-second windows", "d256x6_noTC_AXdirBE_tok_mounttw10_T240_90k"),
               ("A summary of the whole recording, one mounting rotation per recording", "d256x6_noTC_AXdirBE_tok_mounttw10_ctx4_90k"),
               ("A learned sensor-kind vector, with measured Nymeria and its synthetic twin", "d256x6_noTC_AXdirXdsynBE_tok_mounttw10_stok_90k"),
               ("Measured PRISM residuals on half of the synthetic windows, seed 1", "d256x6_noTC_AXdirBE_tok_mounttw10_residP_90k"),
               ("Measured PRISM residuals on half of the synthetic windows, seed 2", "d256x6_noTC_AXdirBE_tok_mounttw10_residP_90k_s2"),
               ("A loss on the rotation angle", "d256x6_noTC_AXdirBE_tok_mounttw10_geo_90k"),
               ("TotalCapture's motion capture included in training (the published protocol)", "d256x6_AXdirBE_tok_mounttw10_90k")]
        RD = [("s6", "tc", "TotalCapture, not adapted"), ("ft", "dip", "DIP-IMU test, fine-tuned"), ("jt", "dip", "DIP-IMU test, joint"), ("jt", "tc", "TotalCapture after joint")]
        def rcell(run, sc):
            if done(run):
                return quad(run, sc)
            l = last(run)
            return f"step {l[0]:,} of {l[1]:,}" if l else "not started"
        def rdot(run, sc, lab, what):
            """A finished run, or one past two thirds of its schedule (drawn open, at its latest evaluation); else nothing."""
            if done(run):
                return (val(run, sc), f"{lab}\n{what}: {quad(run, sc)}")
            l = last(run)
            v = None if not l else l[3] if sc == "dip" else l[4]
            return (v, f"{lab}\n{what}: {f2(v)}° SIP\nstill training: step {l[0]:,} of {l[1]:,}", True) if v is not None and l[0] * 3 >= l[1] * 2 else None
        def rpanels(rr, tser, dser):
            def rg(i, pad):
                v = [c[0] for r in rr for c in r[1][i] if c] or [10, 13]; a_, b_ = min(v), max(v)
                for S_ in (1, 2, 4, 8, 16):                       # a span of 1, 2, 4 or 8 degrees: four or five ticks, no colliding labels
                    lo_ = math.floor(((a_ + b_) / 2 - S_ / 2) * 2) / 2
                    if lo_ <= a_ - pad and lo_ + S_ >= b_ + pad:
                        return {"lo": lo_, "hi": lo_ + S_}
                return {"lo": a_ - 1, "hi": b_ + 1}
            return [dict({"title": "TotalCapture", "xlabel": "SIP error, °", "series": tser}, **rg(0, 0.15)), dict({"title": "DIP-IMU test after adaptation", "xlabel": "SIP error, °", "series": dser}, **rg(1, 0.1))]
        def vs_base(run, sc, refs, what, adapted):
            """One reading of a finished run against the baseline's finished seeds: difference from their mean and whether it lies inside their range."""
            bs = [r for r in refs if done(r)]
            if not done(run) or not bs:
                return None
            v = val(run, sc); d = v - mval(bs, sc); lo, hi = min(val(r, sc) for r in bs), max(val(r, sc) for r in bs)
            return (f"{what} {f2(v)}° ({sgn(d)}° against the baseline's " + ("seed mean, " + ("inside" if lo <= v <= hi else "outside") + f" the range of its {nwd(len(bs))} seeds" if len(bs) > 1 else "one finished seed")
                    + ("; under 0.4° after adaptation, not a result from one seed" if adapted and abs(d) < 0.4 else "") + ")")
        A("<p>Each screen changes one thing in the baseline's recipe and runs the same chain: pretraining, then the standard fine-tune and joint training on DIP-IMU train. "
          "The baseline has two seeds; a screen is one seed unless its label says otherwise.</p>")
        rows_ = [("Baseline, seed 1", BASE), ("Baseline, seed 2", BASE + "_s2")] + SCR
        A(table(["4.8 M, 90,000 steps", *[w for _, _, w in RD]], [[lab] + [rcell(f"{p}_{b}", sc) for p, sc, _ in RD] for lab, b in rows_]))
        rr = [(lab, [[rdot(f"s6_{b}", "tc", lab, RD[0][2]), rdot(f"jt_{b}", "tc", lab, RD[3][2])], [rdot(f"ft_{b}", "dip", lab, RD[1][2]), rdot(f"jt_{b}", "dip", lab, RD[2][2])]], b in BS) for lab, b in rows_]
        A(chart_rows(rr, rpanels(rr, [("TotalCapture, not adapted", 3), ("TotalCapture after joint training", 1)], [("DIP-IMU test, standard fine-tune", 2), ("DIP-IMU test, joint training", 1)]), Lm=480))
        sread = []
        for lab, b in SCR:
            bits = [z for z in (vs_base(f"{p}_{b}", sc, [f"{p}_{x}" for x in BS], w, p != "s6") for p, sc, w in RD) if z]
            if bits:
                sread.append(f"<b>{esc(lab)}:</b> " + "; ".join(bits) + "." + ("" if all(done(f"{p}_{b}") for p, _, _ in RD) else " The other readings fill in as its chain finishes."))
        A("<p class='muted'>SIP ° / angular ° / position cm / mesh cm; a step count is a run still training (drawn open in the chart once past two thirds of its schedule). "
          "Hue is the adaptation: aqua not adapted, orange fine-tuned, blue joint training.</p>")
        if sread:
            A("<ul>" + "".join(f"<li>{z}</li>" for z in sread) + "</ul>")

        # adaptation-only tests: the joint phase changed, all from the baseline's pretrained model (seed 1)
        A("<h4>Adaptation-only tests, from the baseline's pretrained model</h4>")
        REF = "jt_" + BASE
        AD = [("Joint phase with PRISM real sensors added", "jtPreal_" + BASE), ("Joint phase with PRISM's synthetic twin added (the control)", "jtPsyn_" + BASE),
              ("DIP-IMU train with per-take label offsets replaced by their mean", "jtdn_" + BASE),
              ("2 of the 8 DIP-IMU train subjects", "jtdips2_" + BASE), ("4 of the 8 DIP-IMU train subjects", "jtdips4_" + BASE), ("6 of the 8 DIP-IMU train subjects", "jtdips6_" + BASE)]
        arows = [("Baseline joint training, seed 1 (same start)", REF), ("Baseline joint training, seed 2 (its own pretrained model)", REF + "_s2")] + AD
        A(table(["joint phase", "DIP-IMU test, joint", "TotalCapture after joint"], [[lab, rcell(r, "dip"), rcell(r, "tc")] for lab, r in arows]))
        ar = [(lab, [[rdot(r, "tc", lab, "TotalCapture after joint")], [rdot(r, "dip", lab, "DIP-IMU test, joint")]], r.startswith("jt_")) for lab, r in arows]
        A(chart_rows(ar, rpanels(ar, [("TotalCapture after joint training", 1)], [("DIP-IMU test, joint training", 1)]), Lm=420))
        aread = []
        for lab, r in AD:
            if done(r):
                d_, t_ = val(r) - val(REF) if done(REF) else None, val(r, "tc") - val(REF, "tc") if done(REF) else None
                bits = [z for z in (vs_base(r, "dip", [REF, REF + "_s2"], "DIP-IMU test", True), vs_base(r, "tc", [REF, REF + "_s2"], "TotalCapture", True)) if z]
                aread.append(f"<b>{esc(lab)}:</b> " + ("" if d_ is None else f"{sgn(d_)}° on DIP-IMU test and {sgn(t_)}° on TotalCapture against the seed-1 baseline it started from; ") + "; ".join(bits) + ".")
        if done(AD[0][1]) and done(AD[1][1]):
            dd, dt = val(AD[0][1]) - val(AD[1][1]), val(AD[0][1], "tc") - val(AD[1][1], "tc")
            aread.append(f"<b>Real against synthetic PRISM sensors:</b> {sgn(dd)}° on DIP-IMU test and {sgn(dt)}° on TotalCapture; "
                         + ("both under 0.4°, not a result from one run a side." if max(abs(dd), abs(dt)) < 0.4 else "at least one reading moves by 0.4° or more.")
                         + " The team pre-registered held-out PRISM subjects as the deciding measure; that file is not on this page.")
        cur = [(n_, r) for n_, r in ((2, AD[3][1]), (4, AD[4][1]), (6, AD[5][1]), (8, REF)) if done(r)]
        if len(cur) > 2:
            aread.append("<b>DIP-IMU train subjects against DIP-IMU test, joint:</b> " + ", ".join(f"{n_} subjects {f2(val(r))}°" for n_, r in cur) + ".")
        A("<p class='muted'>SIP ° / angular ° / position cm / mesh cm, scored at the end of each joint phase; compare with the seed-1 baseline, which starts from the same pretrained model. "
          "A step count is a run still training. Hue: blue, joint training.</p>")
        if aread:
            A("<ul>" + "".join(f"<li>{z}</li>" for z in aread) + "</ul>")

    A(f"""<div class="headline"><div class="eyebrow">where it stands</div>
<p class="big">{big}</p>
<ul>
{new_li}
<li><b>Data against model size, on TotalCapture (never seen in training):</b> at 0.8 M parameters the 918 h mix is level with AMASS alone ({f2(val('s6_d128x4_noTC_ANBE_tok_90k', 'tc'))}° against {f2(val('s6_d128x4_noTC_90k', 'tc'))}°); at 4.8 M it is {f2(a90 - m90)}° better ({f2(m90)}° against {f2(a90)}°, two seeds a side) and at 25 M {f2(val('s6_d512x8_noTC_90k', 'tc') - val('s6_d512x8_noTC_ANBE_tok_90k', 'tc'))}° better ({f2(val('s6_d512x8_noTC_ANBE_tok_90k', 'tc'))}° against {f2(val('s6_d512x8_noTC_90k', 'tc'))}°){p57}. {amass_size}</li>
{xs_li}
{which}
{left_li}
<li><b>Model size and training length, AMASS alone, DIP-IMU test after fine-tune:</b> {f2(val('ft_d128x4_noTC_90k'))}° at 0.8 M, {f2(val('ft_d256x6_90k'))}° at 4.8 M, {f2(val('ft_d512x8_noTC_90k'))}° at 25 M, all at 90,000 steps. At 30,000 steps the same models were at {f2(val('ft_d128x4'))}°, {f2(ref_mean)}° and {f2(val('ft_d512x8'))}°.</li>
{best_li}
<li><b>More data after adaptation, 4.8 M:</b> no gain under the standard fine-tune; {f2(ja - jm)}° SIP and {f2(mval(JT_A, 'dip', 'pos_cm') - mval(JT_M, 'dip', 'pos_cm'))} cm under joint training (three seeds a side, no overlap in position). RoMo, a further 958 h, adds nothing in accuracy at 4.8 M even at 90,000 steps and makes the output less smooth.{romo_sz}</li>
<li><b>Model type:</b> a transformer that maps IMU to pose directly is the design to scale. TransPose's intermediate positions, PIP's velocities and contacts, cascades and LSTMs do not help.</li>
<li><b>Two training choices matter for mixed data:</b> a learned vector per dataset removes a 2° penalty on TotalCapture, and training jointly with DIP-IMU train keeps one model usable on both test sets.</li>
</ul></div>""")

    new_approaches()

    # ---------------- levers table
    A("<h2>Each lever and what it is worth</h2>")
    A("<p>Effects on DIP-IMU test SIP after adaptation unless noted. Three training seeds of the same 4.8 M model differ by "
      f"{f2(max(ref) - min(ref))}° in SIP and by 0.03–0.07 in angular, positional and mesh error, so a single-run SIP difference under about 0.25° is not a finding.</p>")
    lev = [
        ("Model size, 0.8 M → 25 M", f"{f2(val('ft_d128x4_noTC_90k'))}° → {f2(val('ft_d512x8_noTC_90k'))}°", chip("ok", "large"), f"AMASS only, 90,000 steps; at 30,000 steps {f2(val('ft_d128x4'))}° → {f2(val('ft_d512x8'))}° (57 M: {f2(best_ft)}°)"),
        ("Amount of AMASS, 0.8 h → 49 h", f"{f2(val('ft_d256x6_f0.015625'))}° → {f2(val('ft_d256x6'))}°", chip("ok", "large"), "each fourfold step is worth less: −0.40°, −0.71°, −0.30°"),
        ("No look-ahead (online)", f"{f2(ref_mean)}° → {f2(val('ft_a6_tf_causal'))}°", chip("bad", "costs 1°"), "what the two seconds of future are worth"),
        ("Training length, 30,000 → 90,000 steps", f"{f2(ref_mean)}° → {f2(val('ft_d256x6_90k'))}°", chip("ok", "clear"), "AMASS only, 4.8 M; invisible before adaptation"),
        ("Dataset tokens on mixed data", f"TotalCapture {f2(val('s6_d256x6_noTC_ANBE', 'tc'))}° → {f2(val('s6_d256x6_noTC_ANBE_tok', 'tc'))}°", chip("ok", "large"), "918 h mix; the sets label the same motion differently"),
        ("Joint training instead of fine-tuning", f"TotalCapture {f2(val('ft_d256x6_noTC_ANBE_tok', 'tc'), 1)}° → {f2(val('jt_d256x6_noTC_ANBE_tok', 'tc'), 1)}°", chip("ok", "large"), "the fine-tuned model is unusable on anything but DIP-IMU"),
        ("More data sources, 48 h → 918 h, on TotalCapture", f"0.8 M: {f2(val('s6_d128x4_noTC_90k', 'tc'))}° → {f2(val('s6_d128x4_noTC_ANBE_tok_90k', 'tc'))}°; 4.8 M: {f2(a90)}° → {f2(m90)}°; 25 M: {f2(val('s6_d512x8_noTC_90k', 'tc'))}° → {f2(val('s6_d512x8_noTC_ANBE_tok_90k', 'tc'))}°", chip("ok", "from 4.8 M up"), "not adapted, never seen; 90,000 steps, tokens; 4.8 M is the mean of two seeds a side"),
        ("Nymeria alone, 48 h → 280 h, on TotalCapture", f"4.8 M: {f2(a90)}° → {f2(n90)}°", chip("ok", "most of it"), f"the further 638 h of BONES-SEED and Embody 3D add {f2(None if n90 is None else n90 - m90)}°; one seed"),
        ("More data sources, on DIP-IMU test, 4.8 M", f"fine-tune {f2(ref_mean)}° → {f2(mval(FT_M))}°; joint {f2(ja)}° → {f2(jm)}°", chip("run", "small"), "about one seed spread in SIP; clearer in position (−0.12 to −0.29 cm)"),
        ("Adding RoMo (video-estimated, 958 h)", f"joint {f2(jm)}° → {f2(val('jt_d256x6_noTC_ANBER_tok'))}°", (chip("run", "only at 25 M") if romo_sz else chip("wait", "none")), f"at 4.8 M and 90,000 steps level with the 918 h mix on TotalCapture ({f2(val('s6_d256x6_noTC_ANBER_tok_90k', 'tc'))}° against {f2(val('s6_d256x6_noTC_ANBE_tok_90k', 'tc'))}°) and less smooth (jitter {f2(val('s6_d256x6_noTC_ANBER_tok_90k', 'tc', 'jitter'), 1)} against {f2(val('s6_d256x6_noTC_ANBE_tok_90k', 'tc', 'jitter'), 1)}); worse at 30,000 steps"
         + ("" if not done("s6_d384x6_noTC_ANBER_tok_90k") else f". At 10.7 M it is worth a little: {f2(val('s6_d384x6_noTC_ANBE_tok_90k', 'tc'))}° → {f2(val('s6_d384x6_noTC_ANBER_tok_90k', 'tc'))}° and {f2(val('s6_d384x6_noTC_ANBE_tok_90k', 'tc', 'pos_cm'))} → {f2(val('s6_d384x6_noTC_ANBER_tok_90k', 'tc', 'pos_cm'))} cm")
         + ("" if not done("s6_d512x8_noTC_ANBER_tok_90k") else f"; at 25 M more: {f2(val('s6_d512x8_noTC_ANBE_tok_90k', 'tc'))}° → {f2(val('s6_d512x8_noTC_ANBER_tok_90k', 'tc'))}° and {f2(val('s6_d512x8_noTC_ANBE_tok_90k', 'tc', 'pos_cm'))} → {f2(val('s6_d512x8_noTC_ANBER_tok_90k', 'tc', 'pos_cm'))} cm (TotalCapture, not adapted, one seed a side)")),
        ("Intermediate joint positions (three ways)", f"{f2(val('ft_a6_tf_e2e'))}° / {f2(val('ft_a6_tf_auxpos'))}° / {f2(val('ft_a6_tf_casc'))}°", chip("wait", "none"), f"reference {f2(ref_mean)}°; separate stages are worse"),
        ("Velocities and contacts as targets", f"{f2(val('ft_a6_tf_auxposvel'))}°", chip("wait", "none"), "still needed to output global translation"),
        ("LSTM instead of transformer", f"{f2(val('ft_a6_lstm_h344'))}° at 4.8 M", chip("bad", "worse"), "and gains only 0.2° from six times the parameters"),
    ]
    A(table(["lever", "effect", "size", "note"], [list(r) for r in lev]))

    # ---------------- model size
    A("<h2>Model size</h2>")
    A("<p>AMASS only (49 h at 60 Hz), then the standard fine-tune on DIP-IMU train. The transformer improves at every step up in size, at both schedules; "
      "small models gain most from the longer schedule, so the size curve at 30,000 steps overstated the effect of size. "
      "A bidirectional LSTM is the better model below one million parameters at 30,000 steps and then stops: six times the parameters buy it 0.2°.</p>")
    tf = [("ft_d128x4", 0.81), ("ft_d256x6", 4.78), ("ft_d384x6", 10.7), ("ft_d512x8", 25.3), ("ft_d768x8", 56.8)]
    ls = [("ft_a6_lstm_h142", 0.85), ("ft_a6_lstm_h344", 4.83)]
    tip = lambda r, m: f"{m} M parameters\nSIP {f2(val(r))}°, angular {f2(val(r, 'dip', 'ang'))}°\nposition {f2(val(r, 'dip', 'pos_cm'))} cm, mesh {f2(val(r, 'dip', 'mesh_cm'))} cm"
    t90 = [(r, m) for r, m in [("ft_d128x4_noTC_90k", 0.81), ("ft_d256x6_90k", 4.78), ("ft_d512x8_noTC_90k", 25.3), ("ft_d768x8_noTC_90k", 56.8)] if done(r)]
    A(chart_xy([{"name": "30,000 steps", "slot": 1, "pts": [(m, val(r), tip(r, m)) for r, m in tf]},
                {"name": "90,000 steps", "slot": 3, "pts": [(m, val(r), tip(r, m)) for r, m in t90]},
                {"name": "LSTM, 30,000", "slot": 2, "pts": [(m, val(r), tip(r, m)) for r, m in ls]}],
               "parameters, millions (log scale)", "DIP-IMU test SIP after fine-tune, °", [(1, "1"), (5, "5"), (10, "10"), (25, "25"), (57, "57")]))
    rows = [[n, f"{m} M", quad(r.replace("ft_", "s6_") if r.startswith("ft_d") else r.replace("ft_", ""), "dip"), quad(r.replace("ft_", "s6_") if r.startswith("ft_d") else r.replace("ft_", ""), "tc"), f"<b>{quad(r)}</b>"]
            for n, (r, m) in zip(["transformer d128 × 4", "transformer d256 × 6", "transformer d384 × 6", "transformer d512 × 8", "transformer d768 × 8", "LSTM, hidden 142", "LSTM, hidden 344"], tf + ls)]
    A("<details><summary>Table: SIP ° / angular ° / position cm / mesh cm</summary>" + table(["model", "parameters", "DIP-IMU before adaptation", "TotalCapture", "DIP-IMU test, fine-tuned"], rows, num=(1,)) +
      "<p class='muted'>TotalCapture's own motions are part of AMASS in these runs, so the TotalCapture column here is partly a memory test (12.28° without them, 11.10° with them at 4.8 M). The data comparisons below hold them out.</p></details>")

    # ---------------- training length and AMASS amount
    A("<h2>Training length and the amount of AMASS</h2>")
    A("<div class='grid2'><div><h4>Hours of AMASS, 4.8 M model</h4>")
    fr = [("ft_d256x6_f0.015625", 0.8), ("ft_d256x6_f0.0625", 3.1), ("ft_d256x6_f0.25", 12.2), ("ft_d256x6", 48.8)]
    A(chart_xy([{"name": "", "slot": 1, "pts": [(h, val(r), f"{h} h of AMASS\nSIP {f2(val(r))}°, mesh {f2(val(r, 'dip', 'mesh_cm'))} cm") for r, h in fr]}],
               "hours of AMASS (log scale)", "DIP-IMU test SIP after fine-tune, °", [(0.8, "0.8"), (3.1, "3.1"), (12.2, "12.2"), (48.8, "48.8")], w=520, right=22))
    A("<p>Sixty-four times the data is worth 1.4° SIP and 0.8 cm of mesh error, with each fourfold step worth less than the one before.</p></div>")
    A("<div><h4>Steps, 4.8 M model: fine-tuned DIP-IMU test</h4>")
    A(table(["training data", "30,000 steps", "90,000 steps"], [
        ["AMASS, 49 h", f"{f2(ref_mean)}° (three seeds)", f"{f2(val('ft_d256x6_90k'))}°"],
        ["+ Nymeria, 281 h", f"{f2(val('ft_d256x6_AN'))}°", f"{f2(val('ft_d256x6_AN_90k'))}°"],
        ["+ BONES-SEED + Embody, 919 h", f"{f2(mean([val('ft_d256x6_ANBE'), val('ft_d256x6_ANBE_s2'), val('ft_d256x6_ANBE_s3')]))}°", f"{f2(val('ft_d256x6_ANBE_90k'))}°"]], num=(1, 2)))
    A(f"<p>At 30,000 steps every model was under-trained for this metric, including AMASS alone, and scores before adaptation did not show it "
      f"(AMASS: {f2(val('s6_d256x6'))}° → {f2(val('s6_d256x6_90k'))}° on DIP-IMU, {f2(val('s6_d256x6', 'tc'))}° → {f2(val('s6_d256x6_90k', 'tc'))}° on TotalCapture). "
      "With the long schedule on both sides, the 919 h mix is 0.28° ahead of AMASS under the fine-tune: one seed spread.</p></div></div>")

    # ---------------- data ladder
    A("<h2>Adding data sources</h2>")
    A("<p>The ladder you asked for: AMASS, then Nymeria, BONES-SEED, Embody 3D and RoMo. 4.8 M transformer, one learned vector per dataset, "
      "TotalCapture's motions removed from AMASS so that TotalCapture is a clean test. Before adaptation both test sets are asked with the AMASS vector. "
      "The first chart and table are at 30,000 steps; the TotalCapture chart and the second table add the same ladder at 90,000 steps.</p>")
    lad = [("AMASS", 48, "s6_d256x6_noTC", REF, JT_A), ("+ Nymeria", 280, "s6_d256x6_noTC_AN_tok", ["ft_d256x6_noTC_AN"], ["jt_d256x6_noTC_AN_tok"]),
           ("+ BONES-SEED", 421, "s6_d256x6_noTC_ANB_tok", [], ["jt_d256x6_noTC_ANB_tok"]),
           ("+ Embody 3D", 918, ["s6_d256x6_noTC_ANBE_tok", "s6_d256x6_noTC_ANBE_tok_s2"], FT_M, JT_M),
           ("+ RoMo", 1876, "s6_d256x6_noTC_ANBER_tok", ["ft_d256x6_noTC_ANBER_tok"], ["jt_d256x6_noTC_ANBER_tok"])]
    def pt(runs, h, name, s="dip", k="sip"):
        runs = [runs] if isinstance(runs, str) else runs; ok = [r for r in runs if done(r)]
        if ok:
            return (h, mval(ok, s, k), f"{name}, {h} h\n{quad(ok, s)}" + (f"\nmean of {len(ok)} seeds" if len(ok) > 1 else ""))
        l = last(runs[0]) if runs else None
        return None if not l or l[3] is None else (h, l[3] if s == "dip" else l[4], f"{name}, {h} h\nstill training: step {l[0]:,} of {l[1]:,}", True)
    ser_ft = [p for p in (pt(f, h, n) for n, h, _, f, _ in lad if f) if p]; ser_jt = [p for p in (pt(j, h, n) for n, h, _, _, j in lad) if p]
    xt = [(48, "48"), (280, "280"), (421, "421"), (918, "918"), (1876, "1,876")]
    A("<div class='grid2'><div><h4>DIP-IMU test after adaptation</h4>")
    A(chart_xy([{"name": "fine-tune", "slot": 2, "pts": ser_ft}, {"name": "joint training", "slot": 1, "pts": ser_jt}],
               "hours of training data (log scale)", "DIP-IMU test SIP, °", xt, w=540, right=96, band=(min(ref), max(ref), "seed range of the AMASS model, fine-tuned")))
    A("<p>Under the standard fine-tune the line is flat or rising. Under joint training it falls to 918 h and stops. "
      "A from-scratch control with tokens on both sides from the first step gives the same gap (0.37° and 0.19 cm), so it is the data and not the token mechanism.</p></div>")
    A("<div><h4>TotalCapture before adaptation (never seen in training)</h4>")
    tok = [p for p in (pt(z, h, n, "tc") for n, h, z, _, _ in lad) if p]
    plain = [p for p in (pt(z, h, n, "tc") for n, h, z in [("AMASS", 48, "s6_d256x6_noTC"), ("+ Nymeria", 280, "s6_d256x6_noTC_AN"), ("+ BONES-SEED + Embody 3D", 918, "s6_d256x6_noTC_ANBE")]) if p]
    lad90 = [("AMASS", 48, A90, seeds("ft_d256x6_noTC_90k"), seeds("jt_d256x6_noTC_90k")),
             ("+ Nymeria", 280, seeds("s6_d256x6_noTC_AN_tok_90k"), seeds("ft_d256x6_noTC_AN_tok_90k"), seeds("jt_d256x6_noTC_AN_tok_90k")),
             ("+ BONES-SEED", 421, seeds("s6_d256x6_noTC_ANB_tok_90k"), seeds("ft_d256x6_noTC_ANB_tok_90k"), seeds("jt_d256x6_noTC_ANB_tok_90k")),
             ("+ Embody 3D", 918, M90, seeds("ft_d256x6_noTC_ANBE_tok_90k"), seeds("jt_d256x6_noTC_ANBE_tok_90k")),
             ("+ RoMo", 1876, ["s6_d256x6_noTC_ANBER_tok_90k"], ["ft_d256x6_noTC_ANBER_tok_90k"], ["jt_d256x6_noTC_ANBER_tok_90k"])]
    tok90 = [pt(z, h, n, "tc") for n, h, z, _, _ in lad90 if any(done(r) for r in z)]          # finished rungs only: mid-schedule scores of the mixes swing
    A(chart_xy([{"name": "90,000 steps", "long": "tokens, 90,000 steps", "slot": 3, "pts": tok90}, {"name": "30,000 steps", "long": "tokens, 30,000 steps", "slot": 1, "pts": tok},
                {"name": "no tokens", "long": "no tokens, 30,000 steps", "slot": 2, "pts": plain}],
               "hours of training data (log scale)", "TotalCapture SIP, °", xt, w=540, right=96))
    A("<p>At 30,000 steps, with tokens, TotalCapture is flat from 48 h to 918 h and worse with RoMo: the mixes were under-trained. "
      + ("" if n90 is None else f"At 90,000 steps the mixes improve while AMASS alone gets slightly worse, and almost all of the gain arrives with the first addition: "
         f"Nymeria takes TotalCapture from {f2(a90)}° to {f2(n90)}°; "
         + (f"BONES-SEED and Embody 3D add {f2(n90 - m90)}° and RoMo {f2(m90 - r90)}° more. " if b90 is None else
            f"BONES-SEED takes it to {f2(b90)}°, and neither Embody 3D ({f2(m90)}°) nor RoMo ({f2(r90)}°) improves on that. "
            + ("" if e90 is None else f"The order of the ladder is not what matters: Embody 3D added to AMASS by itself gives {f2(e90)}° (table of single additions below). ")))
      + "Without tokens the 918 h mix costs 2°: the sets label the same motion differently, and a plain model has to average them.</p></div></div>")
    rows = []
    for n, h, z, f, j in lad:
        zs = [z] if isinstance(z, str) else z; jd = [r for r in j if done(r)]
        rows.append([n, f"{h:,}", f2(mval(zs, "val", "ang")), quad(zs, "dip"), quad(zs, "tc"), quad(f) if f else "–",
                     (f"<b>{quad(jd)}</b>" if jd else chip("run", "training")), (f2(mval([r for r in jd if "noTC" in r], "tc")) if jd else "–")])
    A(table(["training data", "hours", "validation °", "DIP-IMU, not adapted", "TotalCapture, not adapted", "DIP-IMU test, fine-tuned", "DIP-IMU test, joint training", "TotalCapture after joint, SIP °"], rows, num=(1, 2, 7)))
    A("<p class='muted'>SIP ° / angular ° / position cm / mesh cm; validation is the angular error on held-out AMASS. AMASS and the 918 h rows are seed means (three and two seeds) where more than one run exists; the AMASS fine-tune column uses the models that include TotalCapture's motions, which changes DIP-IMU by 0.02°. "
      "The validation error on AMASS rises along the ladder because the same 4.8 M parameters and 30,000 steps have to cover more motion; that is the argument for testing data together with model size (below).</p>")

    def cell(runs, s="dip", bold=False):
        ok = [r for r in runs if done(r)]
        if ok:
            return f"<b>{quad(ok, s)}</b>" if bold else quad(ok, s)
        l = last(runs[0]) if runs else None
        return chip("run", f"step {l[0]:,}") if l else chip("wait", "queued")
    A("<h4>The same ladder at 90,000 steps</h4>")
    A(table(["training data", "hours", "TotalCapture, not adapted", "jitter", "DIP-IMU, not adapted", "DIP-IMU test, fine-tuned", "DIP-IMU test, joint"],
            [[n, f"{h:,}", cell(z, "tc", True), f2(mval([r for r in z if done(r)], "tc", "jitter"), 1), cell(z), cell(f), cell(j)] for n, h, z, f, j in lad90], num=(1, 3)))
    if n90 is not None:
        AN2 = seeds("s6_d256x6_noTC_AN_tok_90k"); dp = mval(AN2, "tc", "pos_cm") - mval(M90, "tc", "pos_cm"); dm = mval(AN2, "tc", "mesh_cm") - mval(M90, "tc", "mesh_cm")
        two90 = ", ".join(f"{h:,} h" for _, h, z, _, _ in lad90 if len([r for r in z if done(r)]) > 1)
        A(f"<p class='muted'>SIP ° / angular ° / position cm / mesh cm; jitter is on TotalCapture; the last column is DIP-IMU test after joint training. Rows with two finished pretraining seeds are means of the two (the {two90} rows; seeds 0.06–0.12° and 0.02–0.05 cm apart on TotalCapture); the other rows are one seed. "
          f"On TotalCapture the 280 h model has {f2(a90 - n90)}° of the 918 h model's {f2(a90 - m90)}° gain; in position and mesh error the later sets add {f2(dp)} and {f2(dm)} cm, two to three times the difference between seeds. "
          + ("" if b90 is None else f"That remainder comes with BONES-SEED: the 421 h model is at least as good as the 918 h model on all four measures ({quad(seeds('s6_d256x6_noTC_ANB_tok_90k'), 'tc')} against {quad(M90, 'tc')}), so Embody 3D's 497 h add nothing on top of the first two sets here, although by themselves they give the whole gain (next table). ")
          +
          "DIP-IMU without adaptation keeps improving to 918 h; that score is dominated by DIP-IMU's own labelling of the upper arms, so it is the weaker evidence. "
          "After the standard fine-tune the rungs are within 0.2° of each other, with AMASS alone slightly ahead. "
          + ("" if not done("jt_d256x6_noTC_AN_tok_90k") else "Under joint training the order on DIP-IMU test follows the ladder to 918 h: the 918 h model is ahead of the 280 h model by "
             f"{f2(mval(seeds('jt_d256x6_noTC_AN_tok_90k')) - mval(seeds('jt_d256x6_noTC_ANBE_tok_90k')))}° SIP, {f2(mval(seeds('jt_d256x6_noTC_AN_tok_90k'), 'dip', 'pos_cm') - mval(seeds('jt_d256x6_noTC_ANBE_tok_90k'), 'dip', 'pos_cm'))} cm in position and "
             f"{f2(mval(seeds('jt_d256x6_noTC_AN_tok_90k'), 'dip', 'mesh_cm') - mval(seeds('jt_d256x6_noTC_ANBE_tok_90k'), 'dip', 'mesh_cm'))} cm in mesh error (both had dataset vectors from the start; the AMASS row did not, which costs it 0.4–0.7° SIP under joint training). ")
          + "RoMo makes the output less smooth.</p>")

    if done("s6_d384x6_noTC_ANBER_tok_90k"):
        A("<h4>RoMo against model size, 90,000 steps</h4>")
        rrows = []; gaps = []
        for n, d in (("4.8 M", "d256x6"), ("10.7 M", "d384x6"), ("25 M", "d512x8")):
            zz = {k: seeds(f"s6_{d}_noTC_{k}_tok_90k") for k in ("ANBE", "ANBER")}
            for lab, k in (("918 h", "ANBE"), ("1,876 h, with RoMo", "ANBER")):
                jj = seeds(f"jt_{d}_noTC_{k}_tok_90k")
                rrows.append([n, lab, cell(zz[k], "tc", True), cell(seeds(f"ft_{d}_noTC_{k}_tok_90k")), cell(jj), f2(mval(jj, "tc")) if any(done(r) for r in jj) else "–"])
            if all(any(done(r) for r in z) for z in zz.values()):
                gaps.append((n, mval(zz["ANBE"], "tc") - mval(zz["ANBER"], "tc"), mval(zz["ANBE"], "tc", "pos_cm") - mval(zz["ANBER"], "tc", "pos_cm"), min(len(z) for z in zz.values())))
        A(table(["model", "training data", "TotalCapture, not adapted", "DIP-IMU test, fine-tuned", "DIP-IMU test, joint", "TotalCapture after joint, SIP °"], rrows, num=(5,)))
        A("<p class='muted'>SIP ° / angular ° / position cm / mesh cm. RoMo doubles the hours (video-estimated motion). On TotalCapture before adaptation it is worth "
          + ", ".join(f"{f2(g)}° and {f2(p)} cm at {n}" for n, g, p, _ in gaps) + ": the gain grows with the model. "
          + ("The 4.8 M row without RoMo is the mean of two seeds; " if len(M90) > 1 else "")
          + ("the larger sizes are one seed a side, and seeds of a 4.8 M run differ by 0.04–0.16° there, so the 25 M step is outside one seed spread but is a single pair (a second seed at 25 M is queued). " if gaps and gaps[-1][3] < 2 else "")
          + ("" if len(gaps) < 3 else "About half of the 25 M gap opens late in training: the model without RoMo was at 11.60° at step 60,000 and drifted up, while the model with RoMo held its level. ")
          + ("After adaptation the 10.7 M gain is gone; the adapted 25 M runs decide whether the larger one survives.</p>" if not done("jt_d512x8_noTC_ANBER_tok_90k") else
             "The last three columns show what is left of it after adaptation.</p>"))

    if e90 is not None:
        A("<h4>One set added to AMASS at a time, 90,000 steps</h4>")
        sing = [("AMASS", 48, A90, seeds("ft_d256x6_noTC_90k"), seeds("jt_d256x6_noTC_90k")),
                ("AMASS + 15 h of Nymeria", 63, ["s6_d256x6_noTC_AN15_tok_90k"], ["ft_d256x6_noTC_AN15_tok_90k"], ["jt_d256x6_noTC_AN15_tok_90k"]),
                ("AMASS + 56 h of Nymeria", 104, ["s6_d256x6_noTC_AN56_tok_90k"], ["ft_d256x6_noTC_AN56_tok_90k"], ["jt_d256x6_noTC_AN56_tok_90k"]),
                ("AMASS + BONES-SEED", 188, seeds("s6_d256x6_noTC_AB_tok_90k"), seeds("ft_d256x6_noTC_AB_tok_90k"), seeds("jt_d256x6_noTC_AB_tok_90k")),
                ("AMASS + Nymeria", 280, seeds("s6_d256x6_noTC_AN_tok_90k"), seeds("ft_d256x6_noTC_AN_tok_90k"), seeds("jt_d256x6_noTC_AN_tok_90k")),
                ("AMASS + Embody 3D", 545, seeds("s6_d256x6_noTC_AE_tok_90k"), seeds("ft_d256x6_noTC_AE_tok_90k"), seeds("jt_d256x6_noTC_AE_tok_90k")),
                ("all four sets", 918, M90, seeds("ft_d256x6_noTC_ANBE_tok_90k"), seeds("jt_d256x6_noTC_ANBE_tok_90k"))]
        A(table(["training data", "hours", "TotalCapture, not adapted", "jitter", "DIP-IMU, not adapted", "DIP-IMU test, fine-tuned", "DIP-IMU test, joint"],
                [[n, f"{h:,}", cell(z, "tc", True), f2(mval([r for r in z if done(r)], "tc", "jitter"), 1), cell(z), cell(f), cell(j)] for n, h, z, f, j in sing], num=(1, 3)))
        A(f"<p class='muted'>SIP ° / angular ° / position cm / mesh cm; means of two seeds where two have finished ({", ".join(n for n, _, z, _, _ in sing if len([r for r in z if done(r)]) > 1)}), one seed otherwise. Nymeria (232 h, everyday activity captured with an inertial suit) and Embody 3D (497 h, multi-camera tracking) each take TotalCapture from {f2(a90)}° to about {f2((n90 + e90) / 2, 1)}°, "
          "which is where the four sets together land. The sets are interchangeable for this gain rather than cumulative; the Embody 3D model is the less smooth of the two. "
          + ("" if not done("s6_d256x6_noTC_AB_tok_90k") else f"BONES-SEED (141 h of animation capture) is the exception: alone it reaches {f2(val('s6_d256x6_noTC_AB_tok_90k', 'tc'))}°, with {f2(mval(A90, 'tc', 'pos_cm') - val('s6_d256x6_noTC_AB_tok_90k', 'tc', 'pos_cm'))} cm of the "
             f"{f2(mval(A90, 'tc', 'pos_cm') - mval(seeds('s6_d256x6_noTC_AN_tok_90k'), 'tc', 'pos_cm'))}–{f2(mval(A90, 'tc', 'pos_cm') - mval(seeds('s6_d256x6_noTC_AE_tok_90k'), 'tc', 'pos_cm'))} cm that the other two give in position, and the least smooth output. ")
          + ("Whether that is its fewer hours or its kind of motion is what the runs with 15 h and 56 h of Nymeria will show. " if not done("s6_d256x6_noTC_AN15_tok_90k") else
             f"Hours matter too: 15 h of Nymeria (6 % of it) take TotalCapture to {f2(val('s6_d256x6_noTC_AN15_tok_90k', 'tc'))}°, {f2(a90 - val('s6_d256x6_noTC_AN15_tok_90k', 'tc'))}° of the {f2(a90 - n90)}° that all 232 h give"
             + (f"; 56 h give {f2(val('s6_d256x6_noTC_AN56_tok_90k', 'tc'))}°, no better than 15 h (one seed each, and seeds differ by about 0.1°). So a small part of the gain comes with the first few hours and most of it between 56 h and the full set; BONES-SEED's 141 h sit on the same curve. "
                if done("s6_d256x6_noTC_AN56_tok_90k") else "; the 56 h run is still training. "))
          + ("" if not done("jt_d256x6_noTC_AE_tok_90k") else "On DIP-IMU test after joint training the two single additions are again the same model, and the four sets together are a little better than either "
             f"({f2(mval(seeds('jt_d256x6_noTC_ANBE_tok_90k'), 'dip', 'pos_cm'))} against {f2(mval(seeds('jt_d256x6_noTC_AE_tok_90k'), 'dip', 'pos_cm'))} cm in position, {f2(mval(seeds('jt_d256x6_noTC_ANBE_tok_90k'), 'dip', 'mesh_cm'))} against {f2(mval(seeds('jt_d256x6_noTC_AE_tok_90k'), 'dip', 'mesh_cm'))} cm in mesh error).") + "</p>")

    if e90 is not None and done("s6_d256x6_90k"):
        seen = val("s6_d256x6_90k", "tc"); best_mix = min(v for v in (n90, b90, e90, m90, r90) if v is not None); worst_mix = max(v for v in (n90, e90, m90, r90) if v is not None)
        A("<h4>How much is left on TotalCapture</h4>")
        A(f"<p>One earlier run had TotalCapture's own motions in its training set (as synthetic sensors, part of AMASS). That 4.8 M model scores {quad('s6_d256x6_90k', 'tc')} on TotalCapture's real sensors. "
          f"It is the most that better motion coverage can give this model: {f2(a90 - seen)}° below AMASS without those motions ({f2(a90)}°). The mixes, at {f2(best_mix)}–{f2(worst_mix)}°, recover {f2(a90 - worst_mix)}–{f2(a90 - best_mix)}° of it, about half. "
          f"The remaining {f2(seen, 1)}° and {f2(val('s6_d256x6_90k', 'tc', 'pos_cm'), 1)} cm are there even when the model has seen the exact motions, so they come from the difference between synthetic and real sensors (noise, mounting, calibration, the labels themselves), which no amount of motion data addresses. "
          "So motion data could never be worth more than about 1.6° on this test at this model size, and the mixes already have half of that.</p>")
        mo = D.get("mount_oracle")
        if mo:
            t = mo["sets"]["tc"]
            A("<h4>What the rest is: a test with the sensors' mounting</h4>")
            A(f"<p>A diagnostic on the 4.8 M, 918 h model (TotalCapture {f2(t['base']['sip'])}°). For each TotalCapture subject, one constant rotation per sensor is fitted through the frozen model on every other sequence of that subject, using the labels, and the model is scored on the remaining sequences with those rotations applied to its input. "
              f"The error falls to {f2(t['fold']['sip'])}° SIP, {f2(t['fold']['ang'])}° angular and {f2(t['fold']['pos_cm'])} cm (from {f2(t['base']['sip'])}° / {f2(t['base']['ang'])}° / {f2(t['base']['pos_cm'])} cm); fitted on the scored sequences themselves, to {f2(t['ceil']['sip'])}°. "
              "The fitted rotations are mostly 10–20° on the forearms, 3–11° on the lower legs and under 5° on the head and pelvis. For the three subjects with twelve sequences each they repeat between the two halves and take 0.2°, 1.7° and 1.3° off the SIP error; the two subjects with four and five sequences are less consistent and gain little. "
              f"So on this 918 h model {f2(t['base']['sip'] - t['fold']['sip'])}° of the error, more than all the added motion data bought, is a constant rotation per sensor and subject between the real data and the bone-aligned synthetic sensors of the training data: sensor mounting, calibration, or the labels' convention; this test cannot tell which. "
              + tc_const_txt()
              + ("" if "across" not in t else f"Rotations fitted on the other four subjects and applied to the one left out still give {f2(t['across']['sip'])}° ({f2(t['base']['sip'] - t['across']['sip'])}° of the {f2(t['base']['sip'] - t['fold']['sip'])}°): "
                 "most of it is shared by all five subjects. The shared part is a twist about the limb's long axis, about 12° and 8° on the left and right forearm sensors and about 4° on the lower-leg sensors, mirrored left to right; head and pelvis show nothing shared. "
                 "A likely cause, not tested: a sensor worn near the wrist follows the forearm's twist, while the synthetic sensor takes its orientation from the elbow joint of the body model, which carries only part of it. ")
              + "This uses the labels, so it measures what there is to gain, not a method. A run that trains with random mounting rotations is in progress.</p>")
            mo2 = D.get("mount_oracle_more", {})
            if mo2:
                lab = {"s6_d256x6_noTC_90k": "4.8 M, AMASS alone", "jt_d256x6_noTC_ANBE_tok_90k_tc": "4.8 M, 918 h, joint-trained", "s6_d768x8_noTC_ANBE_tok_90k": "57 M, 918 h"}
                fq = lambda v: f"{f2(v['sip'])} / {f2(v['ang'])} / {f2(v['pos_cm'])}"
                rows = [["4.8 M, 918 h", fq(t["base"]), fq(t["across"]) if "across" in t else "–", fq(t["fold"]), fq(t["ceil"])]] + [[lab[k], fq(v["base"]), fq(v["across"]) if "across" in v else "–", fq(v["fold"]), fq(v["ceil"])] for k, v in ((k, mo2[k]["sets"]["tc"]) for k in lab if k in mo2)]
                A(table(["model, TotalCapture not adapted", "as is", "rotations from the other subjects", "from the subject's other sequences", "ceiling"], rows))
                A("<p class='muted'>SIP ° / angular ° / position cm. The data and the rotations add up: AMASS alone with per-subject rotations reaches what the 918 h model reaches without them. The 57 M model gains half as much in SIP as the 4.8 M model, and with the rotations the 4.8 M model is the better of the two, which suggests that part of what the large model gained on TotalCapture was tolerance of this offset.</p>")
            ts = D.get("twist_scan", {}); two = [ts[k] for k in ("s6_d256x6_noTC_ANBE_tok_90k", "s6_d256x6_noTC_ANBE_tok_90k_s2") if k in ts]
            if len(two) == 2:
                tv = lambda tw, k: sum(x[tw][k] for x in two) / 2
                A(f"<p>Measured directly, without a model, the real forearm sensors of TotalCapture are twisted about the arm's axis against the label elbows by about 11° (left) and 7° (right) in every subject; DIP-IMU shows no such offset (under 1°), because its labels were computed from the sensors. "
                  f"A sensor worn near the wrist follows the forearm's twist, and the synthetic sensor, placed on the elbow joint, does not carry the part of it that the body model gives to the wrist joint. How much that is depends on the data set: the wrist's mean twist is 8–25° of the right sign in parts of the training data (ACCAD, CMU, Nymeria, BONES-SEED) and −3° to +7° in others (BMLmovi, KIT, Embody 3D), so the poses are not a clean source for the number. "
                  f"With one fixed twist of 10° on both forearm sensors and nothing fitted, the two 4.8 M 918 h models go from {f2(tv('0.0', 'sip'))}° / {f2(tv('0.0', 'ang'))}° to {f2(tv('10.0', 'sip'))}° / {f2(tv('10.0', 'ang'))}° (SIP / angular) on TotalCapture; 8° to 12° give the same. "
                  "The angle was chosen after looking at the test set, so this is evidence for the cause, not a result to report as held-out. "
                  "Two label-free tests are running: training with random mounting rotations of every sensor, and an AMASS-only model whose synthetic forearm sensors carry the wrist's twist.</p>")

    MT = seeds("s6_d256x6_noTC_ANBE_tok_mount_90k"); MT = [r for r in ("s6_d256x6_noTC_ANBE_tok_mount_90k", "s6_d256x6_noTC_ANBE_tok_mount_90k_s2") if done(r)]
    if MT:
        sub = lambda rs, pre: [r.replace("s6_", pre, 1) for r in rs]
        A("<h4>Training for it: a random mounting rotation per sensor on every training window</h4>")
        mrows = [("918 h, as before (2 seeds)", M90), ("918 h, mounting rotations, sizes per sensor" + (" (2 seeds)" if len(MT) > 1 else ""), MT),
                 ("918 h, mounting rotations, 6° on every sensor", ["s6_d256x6_noTC_ANBE_tok_mount6_90k"]), ("918 h, mounting rotations, 3° on every sensor", ["s6_d256x6_noTC_ANBE_tok_mount3_90k"]),
                 ("918 h, twist only on the four limb sensors, 10°", ["s6_d256x6_noTC_ANBE_tok_mounttw10_90k"]),
                 ("918 h, mounting rotations, 10.7 M model", ["s6_d384x6_noTC_ANBE_tok_mount_90k"]), ("918 h, mounting rotations, 25 M model", ["s6_d512x8_noTC_ANBE_tok_mount_90k"]),
                 ("918 h, online, as before (2 seeds)", seeds("s6_d256x6_noTC_ANBE_tok_causal_90k")), ("918 h, online, mounting rotations", ["s6_d256x6_noTC_ANBE_tok_causal_mount_90k"]),
                 ("AMASS, as before (2 seeds)", A90), ("AMASS, mounting rotations", ["s6_d256x6_noTC_mount_90k"]), ("AMASS, forearm sensors with the wrist's twist", ["s6_d256x6_noTC_wtwist_90k"])]
        A(table(["4.8 M unless noted, 90,000 steps", "TotalCapture, not adapted", "jitter", "DIP-IMU, not adapted", "DIP-IMU test, fine-tuned", "DIP-IMU test, joint"],
                [[n, cell(z, "tc", True), f2(mval([r for r in z if done(r)], "tc", "jitter"), 1), cell(z), cell(sub(z, "ft_")), cell(sub(z, "jt_"))] for n, z in mrows if any(last(r) for r in z)], num=(2,)))
        mt = lambda k: mval(MT, "tc", k)
        A(f"<p>SIP ° / angular ° / position cm / mesh cm. During training every window gets its own constant rotation of each sensor (about 13° on the forearms, 7° on the lower legs, 4° on the head, 2° on the pelvis); no labels of any test set are involved in training. "
          f"The same 4.8 M recipe goes from {f2(m90)}° to {f2(mt('sip'))}° SIP on held-out TotalCapture, from {f2(mval(M90, 'tc', 'ang'))}° to {f2(mt('ang'))}° in angular error and from {f2(mval(M90, 'tc', 'pos_cm'))} to {f2(mt('pos_cm'))} cm in position: "
          f"as much again as the 870 added hours gave, and better than the 57 M model without it ({quad('s6_d768x8_noTC_ANBE_tok_90k', 'tc')}). "
          "Two caveats. The sizes per sensor were taken from the diagnostic above, which used TotalCapture's labels, so the setting is informed by the test set"
          + ("; the runs with one size for every sensor test whether that matters. " if not done("s6_d256x6_noTC_ANBE_tok_mount6_90k") else
             f", and it matters: with 6° on every sensor the gain is gone ({quad('s6_d256x6_noTC_ANBE_tok_mount6_90k', 'tc')}, no better than without the option in SIP and worse in position). "
             "The likeliest reason is the pelvis: it is the reference for every other sensor, the per-sensor setting turns it by 2° and the uniform one by 10°. "
             + ("Runs with 3° on every sensor and with a twist on the four limb sensors only, a setting that needs no test data to justify, are in progress. " if not done("s6_d256x6_noTC_ANBE_tok_mount3_90k") else
                f"With 3° on every sensor, a size that was not read off the test set, the model reaches {quad('s6_d256x6_noTC_ANBE_tok_mount3_90k', 'tc')}: {f2(m90 - val('s6_d256x6_noTC_ANBE_tok_mount3_90k', 'tc'))}° of the {f2(m90 - mt('sip'))}° that the per-sensor sizes give (one seed). So the gain does not depend on the test-informed sizes, but small rotations help and large ones do not. "
                + ("The run with a twist on the four limb sensors only is in its last steps. " if not done("s6_d256x6_noTC_ANBE_tok_mounttw10_90k") else
                   f"A 10° twist on the four limb sensors only, which needs no test data to justify either, gives {quad('s6_d256x6_noTC_ANBE_tok_mounttw10_90k', 'tc')}. ")))
          + "And it is not free on DIP-IMU, where sensors and labels agree by construction: before adaptation its angular error there is about 2.4° higher, and after the standard fine-tune 0.45° higher, with SIP unchanged. The output is also less smooth. "
          + ("" if not done("s6_d256x6_noTC_mount_90k") else
             f"On AMASS alone the option gives {f2(val('s6_d256x6_noTC_mount_90k', 'tc'))}° at the checkpoint the validation set picked (step 45,000, the best of the run on TotalCapture by chance) and 11.86° on average over the last nine evaluations, against {f2(a90)}° without it: about 0.8°, so the option and the added data are close to additive. "
             f"The AMASS-only model whose synthetic forearm sensors carry the wrist's twist reaches {quad('s6_d256x6_noTC_wtwist_90k', 'tc')}: 0.2° of SIP and 0.4° of angular error, a quarter of what the rotations give. ")
          + ("" if not done("jt_d256x6_noTC_ANBE_tok_mount_90k_s2_m") else
             f"Under joint training the two test sets pull apart. With the rotations kept on the synthetic part of the joint phase the model holds TotalCapture ({quad('jt_d256x6_noTC_ANBE_tok_mount_90k_s2_m', 'tc')}) and scores {quad('jt_d256x6_noTC_ANBE_tok_mount_90k_s2_m')} on DIP-IMU test: SIP as before, angular error a degree higher. "
             f"With the rotations switched off in the joint phase it is {quad('jt_d256x6_noTC_ANBE_tok_mount_90k_s2')} on DIP-IMU test and {quad('jt_d256x6_noTC_ANBE_tok_mount_90k_s2', 'tc')} on TotalCapture. No single setting is best on both.")
          + "</p>")

    # ---------------- Nymeria with the suit's measured Xsens trackers
    XS = lambda k, n="d256x6": f"s6_{n}_noTC_AX{k}_tok_90k"
    if last(XS("dir")):
        sub2 = lambda rs, pre: [r.replace("s6_", pre, 1) for r in rs]
        A("<h3>Measured Xsens sensors: Nymeria's suit data</h3>")
        A("<p>Nymeria's motion was recorded with an Xsens suit. Until 6 December only its SMPL fit was used here, with sensors synthesised from it. The suit's 17 measured trackers (orientation and free acceleration at 240 Hz) are now downloaded for 1,073 of the 1,100 sequences, "
          "and 1,012 clean sequences (264 h) are converted into four sets with identical clips: measured or synthetic sensors, each with the dataset's SMPL fit as labels or with labels taken straight from the suit's skeleton (the way DIP-IMU's labels were made). "
          "The second label version exists because the SMPL fit follows the suit only loosely: the measured trackers sit 10.6° (median) from the fit's bones and 0.7° from the suit-skeleton labels; for scale, TotalCapture's real sensors sit about 5° from their labels and DIP-IMU's 1–2°.</p>")
        TWX = lambda n="d256x6", sets="BE", deg=10: f"s6_{n}_noTC_AXdir{sets}_tok_mounttw{deg}_90k"
        # a string starts a group in the chart; rows are (name in the table, pretraining seeds, name in the chart)
        xrows = ["4.8 M · AMASS + Nymeria, the same 1,012 clips",
                 ("AMASS + Nymeria, measured sensors, suit-skeleton labels", seeds(XS("dir")), "Measured sensors, suit-skeleton labels"),
                 ("AMASS + Nymeria, synthetic sensors, suit-skeleton labels", seeds(XS("dsyn")), "Synthetic sensors, suit-skeleton labels"),
                 ("AMASS + Nymeria, measured sensors, SMPL-fit labels", seeds(XS("sens")), "Measured sensors, SMPL-fit labels"),
                 ("AMASS + Nymeria, synthetic sensors, SMPL-fit labels", seeds(XS("syn")), "Synthetic sensors, SMPL-fit labels"),
                 ("AMASS + Nymeria as before (synthetic, SMPL fit, 232 h)", seeds("s6_d256x6_noTC_AN_tok_90k"), "Nymeria as before (synthetic, 232 h)"),
                 ("the first row with a 10° twist on the limb sensors", seeds(TWX(sets="")), "Measured, skeleton labels + 10° twist"),
                 ("the first row with labels from dataset-mean constants (control)", seeds(XS("bar")), "Measured, labels from mean constants"),
                 "4.8 M · four-set mix (+ BONES-SEED, Embody 3D)",
                 ("Four-set mix, Nymeria measured, suit-skeleton labels (950 h)", seeds(XS("dirBE")), "Nymeria measured (950 h)"),
                 ("the same with a 10° twist on the limb sensors", seeds(TWX()), "Nymeria measured + 10° twist"),
                 ("the same with a 5° twist", seeds(TWX(deg=5)), "Nymeria measured + 5° twist"), ("the same with a 15° twist", seeds(TWX(deg=15)), "Nymeria measured + 15° twist"),
                 ("the same with 3° mounting rotations about any axis", ["s6_d256x6_noTC_AXdirBE_tok_mount3_90k"], "Nymeria measured + 3° rotations, any axis"),
                 ("the 10° twist model trained for 180,000 steps", seeds(TWX().replace("_90k", "_180k")), "Measured + 10° twist, 180,000 steps"),
                 ("the 10° twist model with RoMo added (1,908 h)", seeds(TWX(sets="BER")), "Nymeria measured + RoMo + 10° twist"),
                 ("the RoMo + twist model trained for 180,000 steps (started 12 December)", seeds(TWX(sets="BER").replace("_90k", "_180k")), "Measured + RoMo + 10° twist, 180,000 steps"),
                 ("Four-set mix as before (918 h)", M90, "Mix as before, Nymeria synthetic (918 h)"),
                 "10.7 M",
                 ("10.7 M: four-set mix as before (918 h, synthetic Nymeria)", seeds("s6_d384x6_noTC_ANBE_tok_90k"), "Mix as before, Nymeria synthetic (918 h)"),
                 ("10.7 M: AMASS + Nymeria, measured, suit-skeleton labels", seeds(XS("dir", "d384x6")), "AMASS + Nymeria measured"),
                 ("10.7 M: four-set mix, Nymeria measured", seeds(XS("dirBE", "d384x6")), "Four-set mix, Nymeria measured"),
                 ("10.7 M: the same with a 10° twist", seeds(TWX("d384x6")), "Four-set mix, measured + 10° twist"),
                 ("10.7 M: the twist model with RoMo added (1,908 h)", seeds(TWX("d384x6", "BER")), "Mix, measured, + RoMo + 10° twist"),
                 ("10.7 M: the twist model trained for 180,000 steps", seeds(TWX("d384x6").replace("_90k", "_180k")), "Mix, measured + 10° twist, 180,000 steps"),
                 ("10.7 M: the twist model with RoMo, 180,000 steps (started 10 December)", seeds(TWX("d384x6", "BER").replace("_90k", "_180k")), "Mix + RoMo + 10° twist, 180,000 steps"),
                 ("10.7 M: the twist model trained for 360,000 steps (started 11 December)", seeds(TWX("d384x6").replace("_90k", "_360k")), "Mix, measured + 10° twist, 360,000 steps"),
                 ("10.7 M: AMASS + Nymeria measured + twist, 180,000 steps (312 h; started 11 December)", seeds("s6_d384x6_noTC_AXdir_tok_mounttw10_180k"), "AMASS + Nymeria + twist, 180,000 steps"),
                 ("10.7 M: AMASS alone + twist, 180,000 steps (48 h; started 11 December)", seeds("s6_d384x6_noTC_tok_mounttw10_180k"), "AMASS alone + twist, 180,000 steps"),
                 "25 M",
                 ("25 M: four-set mix as before (918 h, synthetic Nymeria)", seeds("s6_d512x8_noTC_ANBE_tok_90k"), "Mix as before, Nymeria synthetic (918 h)"),
                 ("25 M: AMASS + Nymeria, measured", seeds(XS("dir", "d512x8")), "AMASS + Nymeria measured"),
                 ("25 M: four-set mix, Nymeria measured, + RoMo", seeds(XS("dirBER", "d512x8")), "Mix, Nymeria measured, + RoMo"),
                 ("25 M: the same with a 10° twist", seeds(TWX("d512x8", "BER")), "Mix, measured, + RoMo + 10° twist"),
                 ("25 M: four-set mix, Nymeria measured, 10° twist, no RoMo (950 h)", seeds(TWX("d512x8")), "Mix, measured + 10° twist, no RoMo"),
                 ("25 M: the RoMo + twist model trained for 180,000 steps (started 11 December)", seeds(TWX("d512x8", "BER").replace("_90k", "_180k")), "Mix + RoMo + 10° twist, 180,000 steps"),
                 ("25 M: the twist model without RoMo trained for 180,000 steps (started 12 December)", seeds(TWX("d512x8").replace("_90k", "_180k")), "Mix + 10° twist, no RoMo, 180,000 steps"),
                 "57 M",
                 ("57 M: four-set mix, Nymeria measured, + RoMo, 10° twist", seeds(TWX("d768x8", "BER")), "Mix, measured, + RoMo + 10° twist"),
                 ("57 M: four-set mix, Nymeria measured, 10° twist, no RoMo (950 h; started 12 December)", seeds(TWX("d768x8")), "Mix, measured + 10° twist, no RoMo"),
                 "4.8 M · with the public Xsens sets, and without AMASS",
                 ("AMASS + Nymeria measured + public Xsens sets (44 h)", seeds(XS("dirP")), "AMASS + Nymeria measured + public sets"),
                 ("the same with whole subjects of the public sets held out", seeds(XS("dirPh")), "The same, public subjects held out"),
                 ("Measured data only: Nymeria + public Xsens sets, no AMASS (308 h)", seeds("s6_d256x6_XdirP_tok_90k"), "Nymeria measured + public sets, no AMASS"),
                 ("Measured Nymeria alone, no AMASS (264 h)", seeds("s6_d256x6_Xdir_tok_90k"), "Nymeria measured alone, no AMASS")]
        fa = [val(r) for r in seeds("ft_d256x6_noTC_90k") if done(r)]
        nmean = lambda rs: f"\nmean of {len(rs)} seeds" if len(rs) > 1 else ""

        # against hours: the ladder with synthetic Nymeria, with the measured set, and with the twist
        HS = [("Nymeria synthetic: " + n, h, z) for n, h, z, _, _ in lad90]
        HX = [("AMASS", 48, A90), ("AMASS + Nymeria measured", 312, seeds(XS("dir"))), ("Four-set mix, Nymeria measured", 950, seeds(XS("dirBE")))]
        HT = [("AMASS + Nymeria measured, 10° twist", 312, seeds(TWX(sets=""))), ("Four-set mix, Nymeria measured, 10° twist", 950, seeds(TWX()))]
        def hser(spec, sc, pre=None):
            out = []
            for n, h, z in spec:
                rs = [r for r in (z if pre is None else sub2([q for q in z if done(q)], pre)) if done(r)]
                if rs:
                    out.append((h, mval(rs, sc), f"{n}, {h:,} h\n{quad(rs, sc)}{nmean(rs)}"))
            return out
        hx = [(50, "50"), (100, "100"), (200, "200"), (500, "500"), (1000, "1,000"), (2000, "2,000")]
        mk = lambda sc, pre=None: [{"name": "synthetic", "long": "Nymeria with synthetic sensors and SMPL-fit labels", "slot": 1, "pts": hser(HS, sc, pre)},
                                   {"name": "measured", "long": "Nymeria with measured Xsens sensors and suit-skeleton labels", "slot": 3, "pts": hser(HX, sc, pre)},
                                   {"name": "+ 10° twist", "long": "the same, trained with a random 10° twist on the limb sensors", "slot": 3, "dash": True, "pts": hser(HT, sc, pre)}]
        hv = lambda z, sc="tc", pre=None: mval([r for r in (z if pre is None else sub2([q for q in z if done(q)], pre)) if done(r)], sc)
        A("<div class='grid2'><div><h4>TotalCapture, not adapted, against hours of data</h4>")
        A(chart_xy(mk("tc"), "hours of training data (log scale)", "TotalCapture SIP, °", hx, w=540, right=96))
        A("</div><div><h4>DIP-IMU test after the standard fine-tune</h4>")
        A(chart_xy(mk("dip", "ft_"), "hours of training data (log scale)", "DIP-IMU test SIP, °", hx, w=540, right=96, band=(min(fa), max(fa), "seed range of AMASS alone") if len(fa) > 1 else None))
        A("</div></div>")
        A(f"<p class='muted'>4.8 M model, 90,000 steps, dataset vectors; both lines start at AMASS alone (48 h); hover a point for all four measures. "
          f"With synthetic Nymeria, TotalCapture is flat after the first addition ({f2(n90)}° at 280 h, {f2(m90)}° at 918 h). With the measured set it keeps falling: "
          f"{f2(hv(HX[1][2]))}° at 312 h and {f2(hv(HX[2][2]))}° at 950 h, and {f2(hv(HT[1][2]))}° with the twist. "
          f"After the standard fine-tune every synthetic rung was behind AMASS alone ({f2(mean(fa))}°); the measured rungs are level with it or ahead "
          f"({f2(hv(HX[1][2], 'dip', 'ft_'))}° and {f2(hv(HX[2][2], 'dip', 'ft_'))}°; {f2(hv(HT[1][2], 'dip', 'ft_'))}° with the twist), by about one seed spread (0.2–0.3°) at most.</p>")

        # every model of this section on one line each
        def xcells(z, lab):
            ok = [r for r in z if done(r)]; ft = [r for r in sub2(ok, "ft_") if done(r)]; jt = [r for r in sub2(ok, "jt_") if done(r)]; l = last(z[0]) if z else None
            tc = ((mval(ok, "tc"), f"{lab}\nTotalCapture, not adapted\n{quad(ok, 'tc')}{nmean(ok)}") if ok else
                  None if not l or l[4] is None or l[0] * 3 < l[1] * 2 else (l[4], f"{lab}\nstill training: step {l[0]:,} of {l[1]:,}\nTotalCapture SIP at the latest evaluation", True))
            return [[tc], [(mval(ft), f"{lab}\nDIP-IMU test, standard fine-tune\n{quad(ft)}{nmean(ft)}") if ft else None,
                           (mval(jt), f"{lab}\nDIP-IMU test, joint training\n{quad(jt)}{nmean(jt)}\nTotalCapture afterwards {f2(mval(jt, 'tc'))}°") if jt else None]]
        ca = xcells(A90, "AMASS alone, 48 h")
        if ca[1][1]:
            ca[1][1] = (ca[1][1][0], ca[1][1][1] + "\nNo dataset vectors before the joint phase, which costs this model 0.4–0.7°")
        crow = []
        for r in xrows:
            if isinstance(r, str):
                crow.append(r)
                if len(crow) == 1:
                    crow.append(("AMASS alone (48 h)", ca, True))
                continue
            c = xcells(r[1], r[0] if r[0][0].isupper() or r[0][0].isdigit() else r[2])
            if any(x for pnl in c for x in pnl):
                crow.append((r[2], c))
        crow = [r for i, r in enumerate(crow) if not isinstance(r, str) or (i + 1 < len(crow) and not isinstance(crow[i + 1], str))]      # no empty groups
        tv = [c[0] for r in crow if not isinstance(r, str) for c in r[1][0] if c]; dv = [c[0] for r in crow if not isinstance(r, str) for c in r[1][1] if c]
        off = [r[0] for r in crow if not isinstance(r, str) and any(c and c[0] > 12.8 for c in r[1][0])]
        A("<h4>Every model of this section: held-out TotalCapture, and DIP-IMU test after adaptation</h4>")
        A(chart_rows(crow, [{"title": "TotalCapture, not adapted", "xlabel": "SIP error, °", "series": [("TotalCapture, not adapted", 3)], "lo": math.floor((min(tv) - 0.15) * 5) / 5, "hi": 12.8},
                            {"title": "DIP-IMU test after adaptation", "xlabel": "SIP error, °", "series": [("DIP-IMU test, standard fine-tune", 2), ("DIP-IMU test, joint training", 1)],
                             "lo": math.floor((min(dv) - 0.1) * 5) / 5, "hi": math.ceil((max(dv) + 0.05) * 5) / 5, "band": (min(fa), max(fa), "AMASS alone, fine-tuned (2 seeds)") if len(fa) > 1 else None}]))
        A("<p class='muted'>One line per model, lower is better; seed means where two seeds are finished; hover a dot for all four measures. The numbers on the right are fine-tune / joint training. "
          "Open dots are runs still training, at their latest evaluation; they are drawn from two thirds of the schedule on and can still move by a few tenths of a degree. A model with no dot in a panel has not reached that stage, and runs earlier in training are only in the table, with their step. "
          + (f"An arrow marks a score beyond the scale: the {len(off)} models trained without AMASS are near 17° on TotalCapture. " if off else "")
          + "The same numbers, with angular, position and mesh error, are in the table below.</p>")
        xt = [r for r in xrows if not isinstance(r, str)]
        nsd = lambda z: (f" ({len([r for r in z if done(r)])} seeds)" if len([r for r in z if done(r)]) > 1 else "")
        A(table(["4.8 M and 90,000 steps unless noted, tokens", "TotalCapture, not adapted", "DIP-IMU, not adapted", "DIP-IMU test, fine-tuned", "DIP-IMU test, joint", "TotalCapture after joint, SIP °"],
                [[n + nsd(z), cell(z, "tc", True), cell(z), cell(sub2(z, "ft_")), cell(sub2(z, "jt_")), (f2(mval([r for r in sub2(z, "jt_") if done(r)], "tc")) if any(done(r) for r in sub2(z, "jt_")) else "–")] for n, z, _ in xt], num=(5,)))
        xd = [r for r in seeds(XS("dirBE")) if done(r)]; JT90 = [r for r in seeds("jt_d256x6_noTC_ANBE_tok_90k") if done(r)]
        fourway = all(done(r.replace("s6_", "ft_", 1) + sfx) for r in (XS("dir"), XS("dsyn"), XS("sens"), XS("syn")) for sfx in ("", "_s2"))
        A("<p class='muted'>SIP ° / angular ° / position cm / mesh cm; a step count means the run is still training. Rows 1 against 2 and 3 against 4 compare measured with synthetic sensors on the same clips and labels; rows 1 against 3 compare the two label versions. "
          + ("" if not xd else f"First result: the four-set mix with the measured Nymeria set reaches {quad(xd, 'tc')} on held-out TotalCapture, against {quad(M90, 'tc')} for the same mix with synthetic Nymeria: "
             f"{f2(m90 - mval(xd, 'tc'))}° in SIP, better on all four measures and more than twice the largest difference between two seeds. That comparison changes sensors, label version and hours at once; the first four rows separate them when they finish. ")
          + ("" if not all(done(r) for r in (XS("dir"), XS("dir") + "_s2")) else
             f"With AMASS alone as the partner the measured set gives {quad(seeds(XS('dir')), 'tc')} against {quad(seeds('s6_d256x6_noTC_AN_tok_90k'), 'tc')} for Nymeria as before (two seeds a side, no overlap). ")
          + ("" if not all(done(r) for r in sub2(seeds(XS("dir")), "ft_")) or len(seeds(XS("dir"))) < 2 else
             f"<b>After the standard fine-tune it stays ahead:</b> {quad(sub2(seeds(XS('dir')), 'ft_'))} on DIP-IMU test, against {quad(seeds('ft_d256x6_noTC_AN_tok_90k'))} with synthetic Nymeria and {quad(seeds('ft_d256x6_noTC_90k'))} for AMASS alone. "
             "Every earlier addition was level with or behind AMASS alone after the fine-tune; this is the first that is ahead of it. ")
          + ("" if not all(done(r) for r in sub2(seeds(XS("dir")), "jt_")) or len(seeds(XS("dir"))) < 2 else
             f"<b>Under joint training it stays ahead:</b> {quad(sub2(seeds(XS('dir')), 'jt_'))}, against {quad(seeds('jt_d256x6_noTC_AN_tok_90k'))} with synthetic Nymeria (two seeds a side, no overlap) "
             f"and {quad(JT90)} for the 918 h four-set mix, which has three times the data. TotalCapture afterwards: {f2(mval(sub2(seeds(XS('dir')), 'jt_'), 'tc'))}° against {f2(mval(seeds('jt_d256x6_noTC_AN_tok_90k'), 'tc'))}°. "
             + ("Whether the gain comes from the measured sensors or from the suit-skeleton labels is what rows 1 to 4 will show once their adaptation runs finish. " if not fourway else ""))
          + "</p>")
        TW = "s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k"
        if done(TW):
            A(f"<p><b>Best on held-out TotalCapture so far:</b> the four-set mix with the measured Nymeria set, trained with a random 10° twist about the limb on the four limb sensors, reaches {quad(seeds(TW), 'tc')} "
              f"(the same mix without rotations {quad(xd, 'tc')}; the mix as it was before the Xsens data {quad(M90, 'tc')}). "
              + ("" if not done("s6_d256x6_90k") else f"The reference model that had TotalCapture's own motions in training scores {f2(val('s6_d256x6_90k', 'tc'))}° there. ")
              + "No setting in this model is taken from the test set. "
              + ("One seed; the second is training. " if len(seeds(TW)) < 2 else "Two seeds. ")
              + ("" if not done("s6_d384x6_noTC_AXdirBE_tok_mounttw10_90k") else
                 f"<b>At 10.7 M the same recipe reaches {quad('s6_d384x6_noTC_AXdirBE_tok_mounttw10_90k', 'tc')}</b> (one seed): the first model here below 11° on TotalCapture, and below the reference that had seen its motions. "
                 f"The 10.7 M mix without the twist is at {quad('s6_d384x6_noTC_AXdirBE_tok_90k', 'tc')} and the 10.7 M mix before the Xsens data at {quad('s6_d384x6_noTC_ANBE_tok_90k', 'tc')}.")
              + "</p>")
        J1, J2, J0 = "jt_d384x6_noTC_AXdirBE_tok_mounttw10_90k", "jt_d384x6_noTC_AXdirBE_tok_90k", "jt_d384x6_noTC_ANBE_tok_90k"
        if done(J1) and done(J2) and done(J0):
            jb = "jt_d512x8_noTC_ANBER_tok_90k"; z1, z2, z0 = seeds(J1), seeds(J2), seeds(J0)
            jeach = lambda z, sc="dip": (lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1])([f2(val(r, sc)) for r in z])
            nsd2 = lambda z: f" ({len(z)} seeds: {jeach(z)}°)" if len(z) > 1 else " (one seed)"
            A(f"<p><b>DIP-IMU test under joint training, 10.7 M models:</b> the measured mix reaches {quad(z2)}{nsd2(z2)} and with the twist {quad(z1)}{nsd2(z1)}; "
              f"the 10.7 M mix before the Xsens data {quad(z0)}{nsd2(z0)}"
              + ("" if not done(jb) else f", and the best earlier model (25 M, the old mix with RoMo) {quad(jb)}")
              + ". "
              + ("Each is one seed, and joint training has differed by up to 0.4° between seeds, so the second seeds (training) decide how much of the 0.25–0.37° gain holds. " if len(z2) < 2 else
                 f"The first seed of the measured mix read {f2(val(z2[0]))}° and was reported as the best joint result; the second came in at {f2(val(z2[1]))}°{'' if len(z2) < 3 else ' and the third at ' + f2(val(z2[2])) + '°'}. In the mean the measured mix is {f2(mval(z0) - mval(z2))}° under the mix before the Xsens data on DIP-IMU test, "
                 f"and {f2(mval(z0, 'dip', 'pos_cm') - mval(z2, 'dip', 'pos_cm'))} cm in position, "
                 + ("with the seed ranges overlapping: under this protocol the measured data shows no established gain on DIP-IMU at 10.7 M. " if max(val(r) for r in z2) >= min(val(r) for r in z0) else
                    "with the seed ranges apart: under this protocol the gain is established at 10.7 M. ")
                 + ""
                 f"What repeats is TotalCapture after joint training: {jeach(z2, 'tc')}° in its {('one seed', 'two seeds', 'three seeds')[len(z2) - 1]} against {jeach(z0, 'tc')}° for the mix before. "
                 + ("The twist model's score is one seed and has to be read the same way until its second seed finishes. " if len(z1) < 2 else
                    f"With the twist the pretraining seeds read {', '.join(f2(val(r)) for r in z1)}°: their mean is {f2(mval(z2) - mval(z1))}° under the measured mix without the twist and {f2(mval(z0) - mval(z1))}° under the mix before the Xsens data"
                    + (" (one seed on that side)" if len(z0) < 2 else "") + ". "
                    + (f"Both differences are smaller than the {f2(max(val(r) for r in z1) - min(val(r) for r in z1))}° between the twist model's own seeds, so on DIP-IMU test they are not established either. "
                       if max(mval(z2) - mval(z1), mval(z0) - mval(z1)) < max(val(r) for r in z1) - min(val(r) for r in z1) else
                       f"The twist model's own seeds span {f2(max(val(r) for r in z1) - min(val(r) for r in z1))}°, so only the larger of the two differences stands out of the seed spread. ")
                    + f"On TotalCapture after joint training the twist model's seeds read {', '.join(f2(val(r, 'tc')) for r in z1)}°, {f2(mval(z2, 'tc') - mval(z1, 'tc'))}° and {f2(mval(z0, 'tc') - mval(z1, 'tc'))}° under the other two: that part is solid. "))
              + ("" if not done("jt_d512x8_noTC_AXdirBER_tok_90k") else
                 f"The 25 M model on the measured mix with RoMo reaches {quad('jt_d512x8_noTC_AXdirBER_tok_90k')} (TotalCapture {f2(val('jt_d512x8_noTC_AXdirBER_tok_90k', 'tc'))}°), level with the 25 M old mix + RoMo on DIP-IMU test. "
                 "So DIP-IMU test under joint training sits in a band of about half a degree (11.8–12.3°) for all 10.7 M recipes and for the 25 M ones without the twist, and two seeds of one recipe span most of that band; at 10.7 M the measured set's gain is on TotalCapture. ")
              + ("" if not done("jt_d512x8_noTC_AXdirBER_tok_mounttw10_90k") else
                 (lambda zb, zr, zn: f"<b>At 25 M with the twist the models leave that band:</b> {quad(zb)}{nsd2(zb)} with RoMo"
                    + ("" if not any(done(r) for r in zn) else f" and {quad(zn)}{nsd2(zn)} without")
                    + f", against {quad(zr)}{nsd2(zr)} for the 10.7 M model on the same data as the first. "
                    + (f"The nearest seeds of the two sizes are {f2(min(val(r) for r in zr) - max(val(r) for r in zb))}° apart: under joint training the step from 10.7 M to 25 M is established on DIP-IMU test ({f2(mval(zr) - mval(zb))}°), where the 10.7 M recipes could not be told apart. "
                       if len(zb) > 1 and len(zr) > 1 and min(val(r) for r in zr) - max(val(r) for r in zb) > 0.15 else "")
                    + f"TotalCapture afterwards: {f2(mval(zb, 'tc'))}° against {f2(mval(zr, 'tc'))}°.")(
                  seeds("jt_d512x8_noTC_AXdirBER_tok_mounttw10_90k"), seeds("jt_d384x6_noTC_AXdirBER_tok_mounttw10_90k"), seeds("jt_d512x8_noTC_AXdirBE_tok_mounttw10_90k")))
              + "</p>")
        L5 = TWX().replace("_90k", "_180k")
        if done(L5):
            jn = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
            dsch = lambda L, S: mval([r for r in S if done(r)], "tc") - mval([r for r in seeds(L) if done(r)], "tc")
            L10 = TWX("d384x6").replace("_90k", "_180k")
            def sched(tag, L, S):
                S = [r for r in S if done(r)]; LS = [r for r in seeds(L) if done(r)]
                if not LS:
                    l = last(L); return f"The run at {tag} is at step {l[0]:,} of {l[1]:,}. " if l else ""
                bys = lambda z, sc="dip": f" ({jn([f2(val(r, sc)) for r in z])}° by seed)" if len(z) > 1 else " (one seed)"
                d = mval(S, "tc") - mval(LS, "tc"); sprS = max(val(r, "tc") for r in S) - min(val(r, "tc") for r in S); sprL = max(val(r, "tc") for r in LS) - min(val(r, "tc") for r in LS)
                spr = max(sprS, sprL); who = "180,000-step" if sprL > sprS else "90,000-step"; many = len(S) > 1 or len(LS) > 1   # the wider of the two seed pairs is the yardstick
                t = (f"At {tag}, 180,000 steps reach {quad(LS, 'tc')}{bys(LS, 'tc')} on TotalCapture before adaptation against {quad(S, 'tc')}{bys(S, 'tc')} at 90,000 steps: "
                     + (f"no better in SIP ({f2(-d)}° behind, inside what the 90,000-step seeds span), {f2(mval(S, 'tc', 'pos_cm') - mval(LS, 'tc', 'pos_cm'))} cm better in position. " if d <= 0 else
                        f"{f2(d)}° and {f2(mval(S, 'tc', 'pos_cm') - mval(LS, 'tc', 'pos_cm'))} cm better, "
                        + (f"which in SIP is less than the {f2(spr)}° between the {who} seeds. " if many and d < spr else f"against {f2(spr)}° between the {who} seeds. " if many else "one seed a side. ")))
                for pre, nm in (("ft_", "after the standard fine-tune"), ("jt_", "under joint training")):
                    a_, b_ = [r for r in sub2(LS, pre) if done(r)], [r for r in sub2(S, pre) if done(r)]
                    if a_ and b_:
                        t += f"DIP-IMU test {nm}: {quad(a_)}{bys(a_)} against {quad(b_)}{bys(b_)}" + (f"; TotalCapture afterwards {f2(mval(a_, 'tc'))}° against {f2(mval(b_, 'tc'))}°" if pre == "jt_" else "") + ". "
                return t
            def l25ad(l25, s25):                              # the 25 M + RoMo long run after adaptation, and the three sizes together
                fl, fs = [r for r in sub2(l25, "ft_") if done(r)], [r for r in sub2(s25, "ft_") if done(r)]
                jl, js = [r for r in sub2(l25, "jt_") if done(r)], [r for r in sub2(s25, "jt_") if done(r)]
                if not (fl and fs and jl and js):
                    return ""
                jm = lambda sfx: [v for v in (mval([r for r in sub2([q for q in seeds(TWX(n_, "BER").replace("_90k", sfx)) if done(q)], "jt_") if done(r)]) for n_ in ("d256x6", "d384x6", "d512x8")) if v is not None]
                jlong, jshort = jm("_180k"), jm("_90k")
                return (f"After adaptation the 25 M long run reads {f2(mval(fl))}° against {f2(mval(fs))}° after the fine-tune and {f2(mval(jl))}° against {f2(mval(js))}° under joint training: "
                        "the schedule gain of the smaller models is mostly gone at 25 M. "
                        + (f"Under joint training the three sizes with RoMo end at {f2(min(jlong))}–{f2(max(jlong))}° on the long schedule, against {f2(min(jshort))}–{f2(max(jshort))}° at 90,000 steps: "
                           "longer training brings the smaller models towards the level the 25 M model already had, and does not lower that level. " if len(jlong) > 2 and len(jshort) > 2 else ""))
            A("<p><b>Is 90,000 steps enough? (11 December)</b> The twist recipe trained for twice as long. "
              + sched("4.8 M", L5, seeds(TWX())) + sched("4.8 M with RoMo (1,908 h)", TWX(sets="BER").replace("_90k", "_180k"), seeds(TWX(sets="BER")))
              + sched("10.7 M", TWX("d384x6").replace("_90k", "_180k"), seeds(TWX("d384x6")))
              + sched("10.7 M with RoMo (1,908 h)", TWX("d384x6", "BER").replace("_90k", "_180k"), seeds(TWX("d384x6", "BER")))
              + ("" if not done(L10) else
                 (lambda S5, S10, fin_, dad, lst:
                    f"<b>On TotalCapture before adaptation the longer schedule pays more at the larger size</b> ({f2(dsch(L5, S5))}° at 4.8 M, {f2(dsch(L10, S10))}° at 10.7 M). "
                    + ("" if not (fin_(L5, "ft_") and fin_(L10, "ft_")) else
                       f"After the standard fine-tune the gain is {f2(dad(L5, S5, 'ft_'))}° at 4.8 M and {f2(dad(L10, S10, 'ft_'))}° at 10.7 M"
                       + (f", where the long runs read {lst(fin_(L10, 'ft_'))}° against {lst(fin_(S10[0].replace('_s2', '').replace('_s3', ''), 'ft_', S10))}° for the 90,000-step seeds: overlapping, so not established there. "
                          if max(val(r) for r in fin_(L10, "ft_")) >= min(val(r) for r in fin_(None, "ft_", S10)) else ", with the seed ranges apart at 10.7 M. "))
                    + ("" if not (fin_(L5, "jt_") and fin_(L10, "jt_")) else
                       f"Under joint training it is {f2(dad(L5, S5, 'jt_'))}° and {f2(dad(L10, S10, 'jt_'))}° on DIP-IMU test"
                       + (f", with every long 10.7 M run ({lst(fin_(L10, 'jt_'))}°) under every 90,000-step seed ({lst(fin_(None, 'jt_', S10))}°)" if max(val(r) for r in fin_(L10, "jt_")) < min(val(r) for r in fin_(None, "jt_", S10)) else "")
                       + f", and {f2(dad(L5, S5, 'jt_', 'tc'))}° and {f2(dad(L10, S10, 'jt_', 'tc'))}° on TotalCapture afterwards. ")
                    + ("" if not done(TWX("d384x6", "BER").replace("_90k", "_180k")) else
                       (lambda lr, sr, ln: f"<b>With RoMo in the mix the longer schedule did not help on TotalCapture at 10.7 M</b> ({f2(mval(lr, 'tc'))}° at 180,000 steps against {f2(mval(sr, 'tc'))}° at 90,000). "
                                           f"Twice the data, twice the steps, or both all leave the 10.7 M model at {f2(min(mval(lr, 'tc'), mval(sr, 'tc'), mval(ln, 'tc')))}–{f2(max(mval(lr, 'tc'), mval(sr, 'tc'), mval(ln, 'tc')))}° there, "
                                           "which reads as the limit of this model size on that set rather than of the data or the schedule. ")(
                           [r for r in seeds(TWX("d384x6", "BER").replace("_90k", "_180k")) if done(r)], [r for r in seeds(TWX("d384x6", "BER")) if done(r)], [r for r in seeds(L10) if done(r)]))
                    + (lambda l25, s25, lall: "The 25 M and 57 M models were also trained for 90,000 steps; 180,000-step runs at 25 M are training. " if not (l25 and s25) else
                       f"<b>At 25 M with RoMo the longer schedule does not help on TotalCapture either</b>: {f2(mval(l25, 'tc'))}° at 180,000 steps against {f2(mval(s25, 'tc'))}° at 90,000 "
                       f"({', '.join(f2(val(r, 'tc')) for r in s25)}° by seed), while validation error falls from {f2(mval(s25, 'val', 'ang'))}° to {f2(mval(l25, 'val', 'ang'))}°. "
                       + (f"With RoMo the 180,000-step runs of all three sizes end at {f2(min(lall))}–{f2(max(lall))}° there: the extra steps keep fitting the held-out synthetic motion and stop carrying over to the real-sensor set. " if len(lall) > 2 else "") + l25ad(l25, s25))(
                           [r for r in seeds(TWX("d512x8", "BER").replace("_90k", "_180k")) if done(r)], [r for r in seeds(TWX("d512x8", "BER")) if done(r)],
                           [mval([r for r in seeds(TWX(n_, "BER").replace("_90k", "_180k")) if done(r)], "tc") for n_ in ("d256x6", "d384x6", "d512x8") if done(TWX(n_, "BER").replace("_90k", "_180k"))]))(
                  seeds(TWX()), seeds(TWX("d384x6")),
                  lambda L, pre, S=None: [r for r in sub2([q for q in (S if S is not None else seeds(L)) if done(q)], pre) if done(r)],
                  lambda L, S, pre, sc="dip": mval([r for r in sub2([q for q in S if done(q)], pre) if done(r)], sc) - mval([r for r in sub2([q for q in seeds(L) if done(q)], pre) if done(r)], sc),
                  lambda z: jn([f2(val(r)) for r in z])))
              + (lambda L3, l10: "" if not done(L3) else
                   f"<b>At 360,000 steps</b> (one seed) the 10.7 M model reads {f2(val(L3, 'val', 'ang'))}° on validation against {f2(mval(l10, 'val', 'ang'))}° at 180,000 steps, and {f2(val(L3, 'tc'))}° against {f2(mval(l10, 'tc'))}° on TotalCapture before adaptation"
                   + (f"; fine-tuned it reads {quad(L3.replace('s6_', 'ft_', 1))} on DIP-IMU test against {f2(mval([r for r in sub2(l10, 'ft_') if done(r)]))}°" if done(L3.replace("s6_", "ft_", 1)) else "")
                   + (f"; under joint training {quad(L3.replace('s6_', 'jt_', 1))} against {f2(mval([r for r in sub2(l10, 'jt_') if done(r)]))}°, with TotalCapture afterwards {f2(val(L3.replace('s6_', 'jt_', 1), 'tc'))}°" if done(L3.replace("s6_", "jt_", 1)) else "")
                   + ". ")(TWX("d384x6").replace("_90k", "_360k"), [r for r in seeds(TWX("d384x6").replace("_90k", "_180k")) if done(r)])
              + (lambda a5, b5, a10, b10, g:
                   (lambda dn, sepd:
                      "" if not (dn(a5, "ft_") and dn(a10, "ft_") and dn(a5, "jt_") and dn(a10, "jt_")) else
                      f"<b>With RoMo the longer schedule shows after adaptation at both sizes:</b> {f2(g(a5, b5, 'ft_'))}° at 4.8 M and {f2(g(a10, b10, 'ft_'))}° at 10.7 M after the fine-tune, "
                      f"{f2(g(a5, b5, 'jt_'))}° and {f2(g(a10, b10, 'jt_'))}° under joint training (adapted long runs: {len(dn(a5, 'ft_'))} fine-tuned and {len(dn(a5, 'jt_'))} joint at 4.8 M, {len(dn(a10, 'ft_'))} and {len(dn(a10, 'jt_'))} at 10.7 M; "
                      f"90,000-step runs: {len(b5)} and {len(b10)} seeds). "
                      + "".join(f"At 10.7 M {nm} every long seed ({jn([f2(val(r)) for r in dn(a10, pre)])}°) is below every 90,000-step seed ({jn([f2(val(r)) for r in dn(b10, pre)])}°). "
                                for pre, nm in (("ft_", "after the fine-tune"), ("jt_", "under joint training")) if len(dn(a10, pre)) > 1 and sepd(dn(a10, pre), dn(b10, pre)))
                      + ("The comparisons that still rest on one long seed are at the edge of the seed spread; their second seeds are training. " if min(len(dn(a5, "ft_")), len(dn(a5, "jt_")), len(dn(a10, "ft_")), len(dn(a10, "jt_"))) == 1 else ""))(
                     lambda rs, pre: [r for r in sub2(rs, pre) if done(r)],
                     lambda A_, B_: max(val(r) for r in A_) < min(val(r) for r in B_)))(
                  [r for r in seeds(TWX(sets="BER").replace("_90k", "_180k")) if done(r)], [r for r in seeds(TWX(sets="BER")) if done(r)],
                  [r for r in seeds(TWX("d384x6", "BER").replace("_90k", "_180k")) if done(r)], [r for r in seeds(TWX("d384x6", "BER")) if done(r)],
                  lambda a_, b_, pre: mval([r for r in sub2(b_, pre) if done(r)]) - mval([r for r in sub2(a_, pre) if done(r)]))
              + "</p>")
            # the same against training length: one line per size, 90,000-step points are seed means
            def spts(base, pre, sc, lab):
                out = []
                for st in (90, 180, 360):
                    r0 = base.replace("_90k", f"_{st}k"); rs = [r for r in sub2([q for q in seeds(r0) if done(q)], pre) if done(r)] if pre != "s6_" else [q for q in seeds(r0) if done(q)]
                    if rs:
                        out.append((st, mval(rs, sc), f"{lab}, {st},000 steps\n{quad(rs, sc)}" + (f"\nmean of {len(rs)} seeds" if len(rs) > 1 else "\none seed")))
                    elif pre == "s6_":
                        l = last(r0)
                        if l and l[4] is not None and l[0] * 3 >= l[1] * 2:
                            out.append((st, l[4], f"{lab}, {st},000 steps\nstill training: step {l[0]:,} of {l[1]:,}\nTotalCapture SIP at the latest evaluation", True))
                return out
            smk = lambda pre, sc: [z for z in [
                {"name": "4.8 M", "long": "4.8 M, measured mix + 10° twist (950 h)", "slot": 1, "pts": spts(TWX(), pre, sc, "4.8 M, 950 h")},
                {"name": "4.8 M + RoMo", "long": "4.8 M with RoMo added (1,908 h)", "slot": 1, "dash": True, "pts": spts(TWX(sets="BER"), pre, sc, "4.8 M, 1,908 h")},
                {"name": "10.7 M", "long": "10.7 M (950 h)", "slot": 2, "pts": spts(TWX("d384x6"), pre, sc, "10.7 M, 950 h")},
                {"name": "10.7 M + RoMo", "long": "10.7 M with RoMo (1,908 h)", "slot": 2, "dash": True, "pts": spts(TWX("d384x6", "BER"), pre, sc, "10.7 M, 1,908 h")},
                {"name": "25 M", "long": "25 M (950 h)", "slot": 3, "pts": spts(TWX("d512x8"), pre, sc, "25 M, 950 h")},
                {"name": "25 M + RoMo", "long": "25 M with RoMo (1,908 h)", "slot": 3, "dash": True, "pts": spts(TWX("d512x8", "BER"), pre, sc, "25 M, 1,908 h")}] if z["pts"]]
            stx = [(90, "90,000"), (180, "180,000"), (360, "360,000")]
            A("<div class='grid2'><div><h4>Training length: TotalCapture, not adapted</h4>")
            A(chart_xy(smk("s6_", "tc"), "training steps (log scale)", "TotalCapture SIP, °", stx, w=540, right=112))
            A("</div><div><h4>Training length: DIP-IMU test after the standard fine-tune</h4>")
            A(chart_xy(smk("ft_", "dip"), "training steps (log scale)", "DIP-IMU test SIP, °", stx, w=540, right=112))
            A("</div></div>")
            if smk("jt_", "dip"):
                A("<div class='grid2'><div><h4>Training length: DIP-IMU test under joint training</h4>")
                A(chart_xy(smk("jt_", "dip"), "training steps (log scale)", "DIP-IMU test SIP, °", stx, w=540, right=112))
                A("</div><div><h4>Training length: TotalCapture after joint training</h4>")
                A(chart_xy(smk("jt_", "tc"), "training steps (log scale)", "TotalCapture SIP, °", stx, w=540, right=112))
                A("</div></div>")
            A("<p class='muted'>The 10° twist recipe: colour is model size, a dashed line with square markers the same size with RoMo in the mix; points are seed means (hover for the count and all four measures). "
              "An open marker is a run past two thirds of its schedule at its latest evaluation; long runs earlier in training join their lines as they pass that point.</p>")
            # hours of data at 10.7 M on the long schedule, by protocol; the 90,000-step rungs are the dashed variant
            HL = [("AMASS alone", 48, "s6_d384x6_noTC_tok_mounttw10_90k"), ("AMASS + measured Nymeria", 312, TWX("d384x6", "")),
                  ("four-set mix", 950, TWX("d384x6")), ("four-set mix + RoMo", 1908, TWX("d384x6", "BER"))]
            def hl_runs(b, st, pre):
                S0 = [q for q in seeds(b.replace("_90k", f"_{st}k")) if done(q)]
                return S0 if pre == "s6_" else [r for r in sub2(S0, pre) if done(r)]
            def hl_pts(st, pre, sc):
                out = []
                for n, h, b in HL:
                    rs = hl_runs(b, st, pre)
                    if rs:
                        out.append((h, mval(rs, sc), f"{n}, {h:,} h, {st},000 steps\n{quad(rs, sc)}" + (f"\nmean of {len(rs)} seeds" if len(rs) > 1 else "\none seed")))
                    elif pre == "s6_":
                        l = last(b.replace("_90k", f"_{st}k"))
                        if l and l[4] is not None and l[0] * 3 >= l[1] * 2:
                            out.append((h, l[4], f"{n}, {h:,} h, {st},000 steps\nstill training: step {l[0]:,} of {l[1]:,}\nTotalCapture SIP at the latest evaluation", True))
                return out
            hl_mk = lambda pre, sc: [z for z in [
                {"name": "180,000 steps", "long": "10.7 M, 180,000 steps", "slot": 2, "pts": hl_pts(180, pre, sc)},
                {"name": "90,000 steps", "long": "10.7 M, 90,000 steps (run on the two largest rungs only)", "slot": 2, "dash": True, "pts": hl_pts(90, pre, sc)}] if z["pts"]]
            if sum(1 for n, h, b in HL if hl_runs(b, 180, "s6_")) > 2:
                hl_list = lambda pre, sc: ", ".join(f"{f2(mval(rs, sc))}° on {h:,} h" + (f" ({len(rs)} seeds)" if len(rs) > 1 else "") for n, h, b in HL for rs in [hl_runs(b, 180, pre)] if rs)
                hl_n = lambda pre: sum(1 for n, h, b in HL if hl_runs(b, 180, pre))
                def hl_step(pre, sc, i, j):
                    a_, b_ = hl_runs(HL[i][2], 180, pre), hl_runs(HL[j][2], 180, pre)
                    if not (a_ and b_):
                        return ""
                    d = mval(a_, sc) - mval(b_, sc)
                    return f"{HL[i][1]:,} h to {HL[j][1]:,} h " + (f"is worth {f2(d)}°" if d > 0.1 else f"is {f2(-d)}° worse" if d < -0.1 else f"changes little ({f2(abs(d))}° {'better' if d > 0 else 'worse'})")
                l48 = None if hl_runs(HL[0][2], 180, "s6_") else last(HL[0][2].replace("_90k", "_180k"))
                hl_steps = [t for t in (hl_step("s6_", "tc", 0, 1), hl_step("s6_", "tc", 1, 2), hl_step("s6_", "tc", 2, 3)) if t]
                A("<p><b>More data on the long schedule (13 December).</b> The 10.7 M model trained for 180,000 steps on each rung of the data ladder, so the step in hours is read at a schedule long enough for this size. "
                  f"TotalCapture before adaptation: {hl_list('s6_', 'tc')}. "
                  + (f"The AMASS-alone run (48 h) is at step {l48[0]:,} of {l48[1]:,}, at {f2(l48[4])}° there. " if l48 and l48[4] is not None else "")
                  + ("Going from " + "; ".join(hl_steps) + ". " if hl_steps else "")
                  + (f"DIP-IMU test after the standard fine-tune: {hl_list('ft_', 'dip')}. " if hl_n("ft_") > 1 else "")
                  + (f"Under joint training: {hl_list('jt_', 'dip')}, with TotalCapture afterwards {hl_list('jt_', 'tc')}. " if hl_n("jt_") > 1 else "")
                  + ((lambda v, t: f"<b>From 312 h up, the DIP-IMU score under joint training does not move with the hours</b> (all within {f2(max(v) - min(v))}°), "
                                   f"while TotalCapture afterwards is up to {f2(t[0] - min(t[1:]))}° better beyond 312 h. " if max(v) - min(v) < 0.15 and t[0] - min(t[1:]) > 0.15 else "")(
                      [mval(hl_runs(b, 180, "jt_")) for n, h, b in HL[1:]], [mval(hl_runs(b, 180, "jt_"), "tc") for n, h, b in HL[1:]]) if all(hl_runs(b, 180, "jt_") for n, h, b in HL[1:]) else "")
                  + ("" if hl_runs(HL[1][2], 180, "jt_") else "The joint-training numbers for 312 h follow when that chain's joint run finishes. " if hl_runs(HL[1][2], 180, "ft_")
                     else "The adapted numbers for 312 h follow when that chain's fine-tune and joint run finish. ")
                  + ((lambda j0, j1, f0, f1: f"The first step, from AMASS alone to AMASS with the measured Nymeria set, is worth {f2(mval(j0) - mval(j1))}° under joint training and {f2(mval(f0) - mval(f1))}° after the fine-tune. ")(
                      hl_runs(HL[0][2], 180, "jt_"), hl_runs(HL[1][2], 180, "jt_"), hl_runs(HL[0][2], 180, "ft_"), hl_runs(HL[1][2], 180, "ft_")) if all(hl_runs(HL[i_][2], 180, p_) for i_ in (0, 1) for p_ in ("jt_", "ft_")) else "")
                  + (lambda one: "" if not one else f"The {jn(one)} rung{'s are one seed each' if len(one) > 1 else ' is one seed'}, and one-seed adapted differences under about 0.4° are not established.")(
                      [f"{h:,} h" for n, h, b in HL if len(hl_runs(b, 180, "s6_")) == 1])
                  + "</p>")
                hlx = [(50, "50"), (100, "100"), (200, "200"), (500, "500"), (1000, "1,000"), (2000, "2,000")]
                def hl_chart(pre, sc, ylabel):                    # at least 0.8° of vertical span, so that seed-level differences are not magnified
                    ser = hl_mk(pre, sc); ys = [q[1] for z in ser for q in z["pts"]]
                    if not ys:
                        return "<p class='muted'>No finished run yet.</p>"
                    lo, hi = min(ys), max(ys); m = max(0.0, 0.8 - (hi - lo)) / 2 + 0.08
                    return chart_xy(ser, "hours of training data (log scale)", ylabel, hlx, w=540, right=112, ymin=lo - m, ymax=hi + m)
                A("<div class='grid2'><div><h4>Hours of data at 10.7 M: TotalCapture, not adapted</h4>")
                A(hl_chart("s6_", "tc", "TotalCapture SIP, °"))
                A("</div><div><h4>Hours of data at 10.7 M: DIP-IMU test under joint training</h4>")
                A(hl_chart("jt_", "dip", "DIP-IMU test SIP, °"))
                A("</div></div>")
                A("<div class='grid2'><div><h4>Hours of data at 10.7 M: DIP-IMU test after the standard fine-tune</h4>")
                A(hl_chart("ft_", "dip", "DIP-IMU test SIP, °"))
                A("</div><div><h4>Hours of data at 10.7 M: TotalCapture after joint training</h4>")
                A(hl_chart("jt_", "tc", "TotalCapture SIP, °"))
                A("</div></div>")
                A("<p class='muted'>10.7 M model with the 10° twist. Solid line: 180,000 steps; dashed line with square markers: 90,000 steps. Points are seed means (hover for the count and all four measures); "
                  "an open marker is a run past two thirds of its schedule at its latest evaluation. Rungs: AMASS alone (48 h), + measured Nymeria (312 h), + BONES and Embody (950 h), + RoMo (1,908 h).</p>")
        XO, jx = "s6_d256x6_Xdir_tok_90k", "jt_d256x6_Xdir_tok_90k"
        if done(XO) and done("ft_d256x6_Xdir_tok_90k"):
            dP = lambda pre: mval([r for r in sub2(seeds(XS("dirP")), pre) if done(r)]) - mval([r for r in sub2(seeds(XS("dir")), pre) if done(r)])
            oP = lambda pre: val(pre + "d256x6_XdirP_tok_90k") - val(pre + "d256x6_Xdir_tok_90k")
            pub = all(done(pre + n) for pre in ("ft_", "jt_") for n in ("d256x6_XdirP_tok_90k", "d256x6_Xdir_tok_90k", "d256x6_noTC_AXdirP_tok_90k"))
            A("<p><b>Is AMASS still needed next to the measured data?</b> "
              f"For TotalCapture, yes: measured Nymeria alone (264 h) reaches {f2(val(XO, 'tc'))}° there, against {f2(mval(seeds(XS('dir')), 'tc'))}° with AMASS in the mix. "
              f"For DIP-IMU test after the standard fine-tune, no: {quad('ft_d256x6_Xdir_tok_90k')} without AMASS against {quad(sub2(seeds(XS('dir')), 'ft_'))} with it. "
              + ("Its joint run is training. " if not done(jx) else f"Under joint training the model without AMASS is behind on all four measures: {quad(jx)} against {quad(sub2(seeds(XS('dir')), 'jt_'))}. ")
              + "The models without AMASS are one seed each. "
              + ("" if not pub else f"Adding the public Xsens sets (44 h) made DIP-IMU test worse in all four pairings: by {f2(dP('ft_'))}° and {f2(dP('jt_'))}° (fine-tune, joint training) next to AMASS, and by {f2(oP('ft_'))}° and {f2(oP('jt_'))}° without it. "
                 "Their labels use dataset-mean constants in place of a per-recording fit. "
                 + ("The control for that is the “labels from dataset-mean constants” row, still training." if not done("ft_d256x6_noTC_AXbar_tok_90k") else
                    f"That does not explain it: Nymeria itself with labels from dataset-mean constants fine-tunes to {quad('ft_d256x6_noTC_AXbar_tok_90k')}, the same as with per-recording constants ({quad(sub2(seeds(XS('dir')), 'ft_'))}). "
                    f"On TotalCapture it is {f2(val(XS('bar'), 'tc') - mval(seeds(XS('dir')), 'tc'))}° and {f2(val(XS('bar'), 'tc', 'pos_cm') - mval(seeds(XS('dir')), 'tc', 'pos_cm'))} cm behind ({quad(XS('bar'), 'tc')} against {quad(seeds(XS('dir')), 'tc')}; one seed against two, at the edge of the seed spread), "
                    f"where the public sets cost {f2(mval(seeds(XS('dirP')), 'tc') - mval(seeds(XS('dir')), 'tc'))}°."
                    + ("" if not done("jt_d256x6_noTC_AXbar_tok_90k") else f" Joint training: {quad('jt_d256x6_noTC_AXbar_tok_90k')} against {quad(sub2(seeds(XS('dir')), 'jt_'))}.")
                    + " What the public sets cost on DIP-IMU test is therefore something else about them: other laboratories' suits, body measurements and software settings, or their content (44 h, mostly everyday and work activities)."))
              + "</p>")
        if fourway:
            fq = lambda k, pre="ft_": quad(sub2(seeds(XS(k)), pre)); fv = lambda k, pre="ft_", s_="dip": mval(sub2(seeds(XS(k)), pre), s_)
            A("<p><b>Sensors or labels? The labels.</b> Rows 1 to 4 are the same 1,012 clips with measured or synthetic sensors and with either label version, two seeds each. "
              f"After the standard fine-tune, synthetic sensors on the suit-skeleton labels reach {fq('dsyn')} on DIP-IMU test, level with the measured sensors on the same labels ({fq('dir')}). "
              f"With the SMPL-fit labels the measured sensors reach {fq('sens')} against {fq('syn')} for synthetic ones: no better in SIP and half a degree worse in angular error, because those sensors sit 10° from the bones they are labelled with. "
              f"So on DIP-IMU the gain is the label source ({f2(fv('syn') - fv('dsyn'))}° and {f2(fv('sens') - fv('dir'))}° in SIP), not the measured signals ({f2(fv('dsyn') - fv('dir'))}°). "
              "A likely reason: DIP-IMU's own labels were made from its Xsens trackers, so labels taken from an Xsens skeleton have the same habits, and the SMPL fit does not. "
              f"On TotalCapture before adaptation both count and add up: measured sensors are worth {f2(mval(seeds(XS('dsyn')), 'tc') - mval(seeds(XS('dir')), 'tc'))}° and {f2(mval(seeds(XS('syn')), 'tc') - mval(seeds(XS('sens')), 'tc'))}°, "
              f"the suit-skeleton labels {f2(mval(seeds(XS('sens')), 'tc') - mval(seeds(XS('dir')), 'tc'))}° and {f2(mval(seeds(XS('syn')), 'tc') - mval(seeds(XS('dsyn')), 'tc'))}°. "
              "One caveat on the sensor effect with SMPL-fit labels: that synthetic control is 0.3° worse on TotalCapture than the old synthetic Nymeria set, so part of it may be a weak control; the suit-skeleton pair has no such problem. "
              + ("" if not all(done(r.replace("s6_", "jt_", 1) + sfx) for r in (XS("dir"), XS("dsyn"), XS("sens"), XS("syn")) for sfx in ("", "_s2")) else
                 f"Joint training gives the same answer: {fq('dsyn', 'jt_')} with synthetic and {fq('dir', 'jt_')} with measured sensors on suit-skeleton labels, {fq('syn', 'jt_')} and {fq('sens', 'jt_')} on SMPL-fit labels; "
                 f"TotalCapture afterwards {f2(fv('dsyn', 'jt_', 'tc'))}°, {f2(fv('dir', 'jt_', 'tc'))}°, {f2(fv('syn', 'jt_', 'tc'))}° and {f2(fv('sens', 'jt_', 'tc'))}°.")
              + "</p>")

    # ---------------- measured against synthetic sensor signals, and GlobalPose's sensor simulation (diagnostic of 12 December; numbers from
    # `six_imu.py simstats` on 30 Nymeria recordings, 2.5 h: fig3 logs/sim/simstats_v1.log and simstats_v2.log)
    SN = ["Left forearm", "Right forearm", "Left lower leg", "Right lower leg", "Head", "Pelvis"]
    am_ = [3.43, 3.71, 3.72, 3.63, 1.77, 1.91]; as_ = [3.63, 3.90, 2.44, 2.36, 1.83, 1.57]; ad_ = [1.71, 1.74, 2.74, 2.52, 1.12, 1.04]
    A("<h4>What separates measured from synthetic sensors, and would simulated sensor noise close the gap?</h4>")
    A("<p>The synthetic sensors on this page follow TransPose and PIP: a sensor's orientation is its bone's orientation, and its acceleration is the second difference of a point on the body surface, smoothed over ±4 frames. "
      "GlobalPose (Yi et al., SIGGRAPH 2025) simulates the sensor itself: accelerometer with gravity, gyroscope and magnetometer signals with white noise and bias drift, a random position and orientation offset of the sensor on its bone, "
      "orientation by integrating the noisy gyroscope, and the acceleration turned back to the world with that erroneous orientation. "
      "<b>One part of that simulation is already in use, and it was the part that helped:</b> the constant sensor-to-bone rotation. In this project's earlier work with one to three devices it was worth 4.3° SIP on DIP-IMU (32.5° → 28.2°) "
      "and has been in every recipe since; in this study it is the mounting rotation, in its twist-only form the “10° twist” of the tables above. The other parts were tested in that earlier work and did not help: "
      "gyroscope-integration drift was neutral to worse on top of the constant rotation, and accelerometer bias, scale and noise and yaw-only drift each made the later, stronger models worse (by 1.5–2° SIP on the collected recordings). "
      "They had not been tried with six sensors. Nymeria allows a direct check of why, because its measured trackers and clean synthetic sensors exist for the same clips and labels.</p>")
    A(chart_rows([(n, [[(am_[i], f"{n}\nmeasured Xsens tracker\nacceleration RMS {am_[i]:.2f} m/s²"), (as_[i], f"{n}\nsynthetic sensor, same clips and labels\nacceleration RMS {as_[i]:.2f} m/s²")],
                       [(ad_[i], f"{n}\nRMS of measured minus synthetic: {ad_[i]:.2f} m/s²")]]) for i, n in enumerate(SN)],
                     [{"title": "Acceleration, RMS", "xlabel": "m/s²", "series": [("measured Xsens trackers", 1), ("synthetic sensors, same clips and labels", 2)], "lo": 1.0, "hi": 4.2},
                      {"title": "Measured minus synthetic, RMS", "xlabel": "m/s²", "series": [("difference", 3)], "lo": 0.5, "hi": 3.0}], Lm=170))
    A(table(["against clean synthetic sensors (median over 2 s windows)", "constant offset, °", "residual, °", "frame to frame, °", "acceleration, m/s²"],
            [["Nymeria's measured Xsens trackers", "0.50", "0.41", "0.07", "0.87"], ["GlobalPose simulation, published values", "5.61", "6.23", "8.78", "1.17"], ["the same at half scale", "2.84", "3.15", "4.40", "0.59"],
             ["the same at quarter scale", "1.47", "1.60", "2.20", "0.30"], ["the same with all noise off (numerical integration only)", "0.21", "0.30", "0.08", "0.05"]], num=(1, 2, 3, 4)))
    A("<p class='muted'>30 Nymeria recordings, 2.5 h. <b>Orientation is not where measured and synthetic differ:</b> the measured trackers sit half a degree from the clean synthetic orientations and move with them from frame to frame (0.07°); "
      "the published simulation adds about 6° of offset and nearly 9° of frame-to-frame noise, an order of magnitude more than these Xsens trackers show against labels taken from the same suit. "
      "<b>Acceleration is:</b> measured and synthetic are correlated at 0.80 and differ by 1.9 m/s² RMS over all sensors, most at the lower legs, where the measured signal carries half as much energy again (3.7 against 2.4 m/s²). "
      "The measured acceleration has 1.10 m/s² above the ±3-frame smoothing, the synthetic 0.40: fast content such as foot impacts, which motion reconstructed from the suit's kinematics does not contain and which the simulation does not add either "
      "(its acceleration error is orientation noise leaking gravity). This agrees with the earlier result that the dynamic parts of the simulation do not help: on Nymeria the orientation gap is a constant mounting offset, which the mounting rotation already covers, and the acceleration gap is content the simulation does not model"
      + (lambda c: "" if not c or c["take"] >= c["ori"] / 2 else f"; on TotalCapture, by contrast, the orientation gap is mostly not constant (one constant per take removes {c['take']:.2f}° of the {c['ori']:.2f}° that label orientations remove)")(tc_const())
      + ". "
      "For completeness with six sensors, the whole simulation was applied to every training window of AMASS + Nymeria with synthetic sensors, at the published values and at a quarter of them; the result is below.</p>")
    # the simulation as a training option: two arms against the clean-synthetic and the measured rows of the four-way comparison
    SIMR = [("Clean synthetic sensors, no simulation", "s6_d256x6_noTC_AXdsyn_tok_90k"), ("Whole simulation, published values", "s6_d256x6_noTC_AXdsyn_tok_sim_90k"),
            ("Whole simulation, quarter scale", "s6_d256x6_noTC_AXdsyn_tok_sim025_90k"), ("Measured Xsens trackers", "s6_d256x6_noTC_AXdir_tok_90k")]
    sgot = lambda b, pre: [r for r in [q if pre == "s6_" else q.replace("s6_", pre, 1) for q in seeds(b) if done(q)] if done(r)]
    if sgot(SIMR[1][1], "s6_") or sgot(SIMR[2][1], "s6_"):
        bys_ = lambda rs, sc: f" ({', '.join(f2(val(r, sc)) for r in rs)})" if len(rs) > 1 else ""
        def scell(b, pre, sc):
            rs = sgot(b, pre)
            if rs:
                return quad(rs, sc) + bys_(rs, sc)
            l = last(b.replace("s6_", pre, 1))
            return f"step {l[0]:,} of {l[1]:,}" if l else "–"
        def sdot(b, pre, sc, lab, what):
            rs = sgot(b, pre)
            return (mval(rs, sc), f"{lab}\n{what}: {quad(rs, sc)}" + ("\nmean of " + str(len(rs)) + " seeds" if len(rs) > 1 else "\none seed")) if rs else None
        def sim_block(title, head, rows):
            A(f"<h4>{title}</h4>")
            A(table([head, "TotalCapture, not adapted", "DIP-IMU test, fine-tuned", "DIP-IMU test, joint", "TotalCapture after joint"],
                    [[lab, scell(b, "s6_", "tc"), scell(b, "ft_", "dip"), scell(b, "jt_", "dip"), scell(b, "jt_", "tc")] for lab, b in rows]))
            rr = [(lab, [[sdot(b, "s6_", "tc", lab, "TotalCapture, not adapted"), sdot(b, "jt_", "tc", lab, "TotalCapture after joint training")],
                         [sdot(b, "ft_", "dip", lab, "DIP-IMU test, fine-tuned"), sdot(b, "jt_", "dip", lab, "DIP-IMU test, joint training")]]) for lab, b in rows]
            tv_ = [c[0] for r in rr for c in r[1][0] if c]; dv_ = [c[0] for r in rr for c in r[1][1] if c]
            A(chart_rows(rr, [{"title": "TotalCapture", "xlabel": "SIP error, °", "series": [("TotalCapture, not adapted", 3), ("TotalCapture after joint training", 1)],
                               "lo": math.floor((min(tv_) - 0.15) * 5) / 5, "hi": math.ceil((max(tv_) + 0.1) * 5) / 5},
                              {"title": "DIP-IMU test after adaptation", "xlabel": "SIP error, °", "series": [("DIP-IMU test, standard fine-tune", 2), ("DIP-IMU test, joint training", 1)],
                               "lo": math.floor((min(dv_) - 0.1) * 5) / 5, "hi": math.ceil((max(dv_) + 0.05) * 5) / 5}]))
        sim_block("The whole simulation in training, six sensors", "4.8 M, 90,000 steps, AMASS + Nymeria (312 h), suit-skeleton labels", SIMR)
        cs_, ms_ = sgot(SIMR[0][1], "s6_"), sgot(SIMR[3][1], "s6_")
        def sread(i):
            rs = sgot(SIMR[i][1], "s6_")
            if not rs or not cs_:
                return ""
            v = mval(rs, "tc"); lo_, hi_ = min(val(r, "tc") for r in cs_), max(val(r, "tc") for r in cs_)
            if len(rs) > 1:                                   # two arms with seeds: show the seeds, not a mean against one seed
                vs_ = [val(r, "tc") for r in rs]; sl = lambda rr: ", ".join(f2(val(r, "tc")) for r in rr)
                return (f"{SIMR[i][0]}: {f2(v)}° on TotalCapture before adaptation against {f2(mval(cs_, 'tc'))}° for clean synthetic sensors, "
                        + ("every seed below every clean-synthetic seed" if max(vs_) < lo_ - 0.05 else "every seed above every clean-synthetic seed" if min(vs_) > hi_ + 0.05 else "the seeds of the two arms touching or overlapping")
                        + f" ({sl(rs)} against {sl(cs_)}), with position error {f2(mval(rs, 'tc', 'pos_cm'))} cm against {f2(mval(cs_, 'tc', 'pos_cm'))} cm. ")
            return (f"{SIMR[i][0]}: {f2(v)}° on TotalCapture before adaptation, " + (f"inside the range of the two clean-synthetic seeds ({f2(lo_)}–{f2(hi_)}°)" if lo_ <= v <= hi_ else
                    f"{f2(lo_ - v)}° below the better clean-synthetic seed" if v < lo_ else f"{f2(v - hi_)}° above the worse clean-synthetic seed")
                    + f", with position error {f2(mval(rs, 'tc', 'pos_cm'))} cm against {f2(mval(cs_, 'tc', 'pos_cm'))} cm. ")
        def sadapt(i):
            b = SIMR[i][1]; f_, j_ = sgot(b, "ft_"), sgot(b, "jt_"); cf, cj = sgot(SIMR[0][1], "ft_"), sgot(SIMR[0][1], "jt_")
            if not (f_ and j_ and cf and cj):
                return ""
            df, dj, dt = mval(f_) - mval(cf), mval(j_) - mval(cj), mval(j_, "tc") - mval(cj, "tc"); n = len(sgot(b, "s6_"))
            word = lambda d: f"{f2(abs(d))}° {'worse' if d > 0 else 'better'}"
            return (f"{SIMR[i][0]}, after adaptation: the standard fine-tune reads {f2(mval(f_))}° against {f2(mval(cf))}° for clean synthetic sensors ({word(df)}); joint training reads {f2(mval(j_))}° against {f2(mval(cj))}° ({word(dj)}), "
                    f"with TotalCapture afterwards {f2(mval(j_, 'tc'))}° against {f2(mval(cj, 'tc'))}° ({word(dt)}). "
                    + (lambda sep, sl: (("<b>On DIP-IMU test the seeds of the two arms overlap under both adaptations</b>" if not sep(f_, cf) and not sep(j_, cj) else
                                          "<b>On DIP-IMU test the two arms separate under " + ("both adaptations" if sep(f_, cf) and sep(j_, cj) else "the fine-tune only" if sep(f_, cf) else "joint training only") + "</b>")
                                         + f" (fine-tune {sl(f_)} against {sl(cf)}; joint {sl(j_)} against {sl(cj)}; two seeds an arm). ") if min(len(f_), len(j_), len(cf), len(cj)) > 1 else
                       (("<b>On DIP-IMU test neither adaptation moves by more than 0.1°</b>" if max(abs(df), abs(dj)) < 0.1 else "<b>The two adaptations point in opposite directions</b>" if df * dj < 0 else "<b>Both adaptations point the same way</b>")
                        + (", each from one seed of the simulation arm. " if max(len(f_), len(j_)) == 1 else f" (simulation arm: {len(f_)} seed{'s' if len(f_) > 1 else ''} fine-tuned, {len(j_)} under joint training). ")))(
                           lambda a_, b_: max(val(r, "dip") for r in a_) < min(val(r, "dip") for r in b_) or min(val(r, "dip") for r in a_) > max(val(r, "dip") for r in b_),
                           lambda rr: ", ".join(f2(val(r, "dip")) for r in rr)))
        A("<p class='muted'>SIP ° / angular ° / position cm / mesh cm; seed values in brackets; a step count is a run still training. The simulation is applied to AMASS and Nymeria windows alike, in pretraining only (the fine-tune and the joint run are the standard ones); "
          "labels and clips are the same in all four rows. "
          + sread(1) + sadapt(1) + sread(2) + sadapt(2)
          + (f"Measured trackers: {f2(mval(ms_, 'tc'))}° on TotalCapture before adaptation. " if ms_ else "")
          + ("The remaining adapted columns fill in as the fine-tune and joint runs finish. " if not (sgot(SIMR[1][1], "jt_") and sgot(SIMR[2][1], "jt_")) else "")
          + "Hue is the adaptation: aqua not adapted, orange fine-tuned, blue joint training.</p>")
        ph_ = D.get("xsens_heldout_eval") or {}
        SH = [z for z in [("Clean synthetic sensors, seed 1", "A+Nym_syn_skel"), ("Clean synthetic sensors, seed 2", "A+Nym_syn_skel_s2"), ("Whole simulation, published values", "A+Nym_sim_skel"),
                          ("Whole simulation, quarter scale" + (", seed 1" if "A+Nym_sim025_skel_s2|nymeria|xsens_andy" in ph_ else ""), "A+Nym_sim025_skel"), ("Whole simulation, quarter scale, seed 2", "A+Nym_sim025_skel_s2"), ("Measured Xsens trackers, seed 1", "A+Nym_meas_skel"), ("Measured Xsens trackers, seed 2", "A+Nym_meas_skel_s2")]
              if f"{z[1]}|nymeria|xsens_andy" in ph_]
        if any(n in ("A+Nym_sim_skel", "A+Nym_sim025_skel") for _, n in SH):
            hs_ = [("xsens_andy", "AnDy, 3 held-out participants"), ("xsens_virginia", "Virginia Tech, 4 held-out workers"), ("xsens_emokine", "Emokine, all clips")]
            pv = lambda n, g, k="sip": ph_[f"{n}|nymeria|{g}"][k]
            cm = lambda g, k="sip": mean([pv(n, g, k) for _, n in SH if n.startswith("A+Nym_syn_skel")]); mm = lambda g, k="sip": mean([pv(n, g, k) for _, n in SH if n.startswith("A+Nym_meas_skel")])
            ns_ = lambda n: sum(1 for _, m_ in SH if m_ in (n, n + "_s2")); sv = lambda n, g, k="sip": mean([pv(m_, g, k) for _, m_ in SH if m_ in (n, n + "_s2")])   # an arm over its seeds
            A("<h4>The same arms on other people's Xsens recordings, not adapted</h4>")
            A(table(["4.8 M, 90,000 steps, AMASS + Nymeria"] + [lab for _, lab in hs_], [[lab] + [" / ".join(f2(pv(n, g, k)) for k in ("sip", "ang", "pos_cm")) for g, _ in hs_] for lab, n in SH]))
            def sh_chart(k, unit):
                def rng(vals):                                    # a span of 1, 2, 4 or 8 degrees around the data: four or five ticks in a narrow panel
                    a_, b_ = min(vals), max(vals)
                    for S_ in (1, 2, 4, 8, 16):
                        lo_ = math.floor(((a_ + b_) / 2 - S_ / 2) * 2) / 2
                        if lo_ <= a_ - 0.1 and lo_ + S_ >= b_ + 0.1:
                            return {"lo": lo_, "hi": lo_ + S_}
                    return {"lo": a_ - 1, "hi": b_ + 1}
                return chart_rows([(lab, [[(pv(n, g, k), f"{lab}\n{glab}\nSIP {f2(pv(n, g))}°, angular {f2(pv(n, g, 'ang'))}°, position {f2(pv(n, g, 'pos_cm'))} cm")] for g, glab in hs_]) for lab, n in SH],
                                  [dict({"title": glab.split(",")[0], "xlabel": unit, "series": [(glab.split(",")[0], i_ + 1)]}, **rng([pv(n, g, k) for _, n in SH])) for i_, (g, glab) in enumerate(hs_)])
            A("<h4>SIP error on the three sets</h4>"); A(sh_chart("sip", "SIP error, °"))
            A("<h4>Angular error over all joints on the three sets</h4>"); A(sh_chart("ang", "angular error, °"))
            def sh_read(n, lab):
                if f"{n}|nymeria|xsens_andy" not in ph_:
                    return ""
                part = lambda g: (cm(g) - sv(n, g)) / (cm(g) - mm(g)) * 100
                return (lab + (f" (mean of {ns_(n)} seeds: {f2(pv(n, 'xsens_andy'))}° and {f2(pv(n + '_s2', 'xsens_andy'))}° on AnDy, {f2(pv(n, 'xsens_virginia'))}° and {f2(pv(n + '_s2', 'xsens_virginia'))}° on Virginia Tech)" if ns_(n) > 1 else "")
                        + f": SIP {f2(sv(n, 'xsens_andy'))}° on AnDy and {f2(sv(n, 'xsens_virginia'))}° on the Virginia Tech workers, {part('xsens_andy'):.0f} % and {part('xsens_virginia'):.0f} % of the way from clean synthetic to measured sensors; "
                        f"Emokine {f2(sv(n, 'xsens_emokine'))}° against {f2(cm('xsens_emokine'))}° clean; angular error {f2(sv(n, 'xsens_andy', 'ang'))}° and {f2(sv(n, 'xsens_virginia', 'ang'))}° against {f2(cm('xsens_andy', 'ang'))}° and {f2(cm('xsens_virginia', 'ang'))}° clean. ")
            syn_ = [n for _, n in SH if n.startswith("A+Nym_syn_skel")]
            emo_ = lambda: (lambda e_: f" (the simulated arms read {f2(min(e_))}–{f2(max(e_))}° above clean synthetic there)" if e_ and min(e_) > 0 else "")([sv(n, "xsens_emokine") - cm("xsens_emokine") for n in ("A+Nym_sim025_skel", "A+Nym_sim_skel") if f"{n}|nymeria|xsens_andy" in ph_])
            A("<p class='muted'>SIP ° / angular ° / position cm; recordings from other laboratories with measured Xsens sensors, held out by subject, asked with Nymeria's vector. "
              f"Clean synthetic sensors read {f2(cm('xsens_andy'))}° on AnDy and {f2(cm('xsens_virginia'))}° on the Virginia Tech workers, measured ones {f2(mm('xsens_andy'))}° and {f2(mm('xsens_virginia'))}°. "
              + sh_read("A+Nym_sim025_skel", "Quarter scale") + sh_read("A+Nym_sim_skel", "Published values")
              + (lambda parts, angs: f"<b>On real sensors the model has never seen, the simulation recovers {min(parts):.0f}–{max(parts):.0f} % of what measured sensors give in SIP on the two larger sets, and nothing on Emokine{emo_()}. "
                                     + (f"At the published values it pays for that with {f2(min(angs), 1)}–{f2(max(angs), 1)}° of angular error; at a quarter of them it does not.</b> " if angs else "</b> "))(
                  [(cm(g) - sv(n, g)) / (cm(g) - mm(g)) * 100 for n in ("A+Nym_sim025_skel", "A+Nym_sim_skel") if f"{n}|nymeria|xsens_andy" in ph_ for g in ("xsens_andy", "xsens_virginia")],
                  [pv("A+Nym_sim_skel", g, "ang") - cm(g, "ang") for g, _ in hs_] if "A+Nym_sim_skel|nymeria|xsens_andy" in ph_ else [])
              + "Position error moves little in either arm. "
              + (("One seed per simulation arm" if ns_("A+Nym_sim025_skel") == 1 else "The quarter-scale arm is the mean of two seeds, the published-scale arm is one seed") + f"; the two clean-synthetic seeds differ by {f2(abs(pv(syn_[0], 'xsens_andy') - pv(syn_[1], 'xsens_andy')))}° on AnDy and {f2(abs(pv(syn_[0], 'xsens_virginia') - pv(syn_[1], 'xsens_virginia')))}° on Virginia Tech. " if len(syn_) > 1 else "")
              + ("A second quarter-scale seed is training since 14 December." if ns_("A+Nym_sim025_skel") == 1 else "") + "</p>")
        MS = "s6_d256x6_noTC_AXdirBE_tok_mounttw10_sim025_90k"
        if sgot(MS, "s6_"):
            sim_block("Quarter-scale simulation on the best 4.8 M recipe", "4.8 M, 90,000 steps, measured mix + 10° twist (950 h)",
                      [("Synthetic sets as they are", "s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k"), ("AMASS, BONES-SEED and Embody windows simulated at quarter scale", MS)])
            hq = lambda n, g, k="sip": ph_[f"{n}|nymeria|{g}"][k]
            A("<p class='muted'>SIP ° / angular ° / position cm / mesh cm; seed values in brackets; a step count is a run still training. The measured Nymeria windows are not simulated. "
              + (lambda c_, m_: f"TotalCapture before adaptation: {f2(mval(m_, 'tc'))}° against {f2(mval(c_, 'tc'))}° ({', '.join(f2(val(r, 'tc')) for r in c_)}° by seed): "
                                + ("inside the seeds of the recipe. " if min(val(r, "tc") for r in c_) <= mval(m_, "tc") <= max(val(r, "tc") for r in c_) else f"{f2(abs(mval(c_, 'tc') - mval(m_, 'tc')))}° {'better' if mval(m_, 'tc') < mval(c_, 'tc') else 'worse'}. "))(
                  sgot("s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k", "s6_"), sgot(MS, "s6_"))
              + ("" if "tw4_sim025|nymeria|xsens_andy" not in ph_ else
                 f"On the held-out Xsens recordings of other laboratories it reads {f2(hq('tw4_sim025', 'xsens_andy'))}° on AnDy and {f2(hq('tw4_sim025', 'xsens_virginia'))}° on the Virginia Tech workers, "
                 f"against {f2(hq('mix_meas_skel_twist', 'xsens_andy'))}° and {f2(hq('tw4_s2', 'xsens_andy'))}°, and {f2(hq('mix_meas_skel_twist', 'xsens_virginia'))}° and {f2(hq('tw4_s2', 'xsens_virginia'))}°, for the two seeds of the recipe: "
                 "level with or slightly ahead of both, a much smaller step than in the arm without measured sensors above. With measured Nymeria already in the mix there is little left for the simulation to add. ")
              + "</p>")

    pe = D.get("xsens_public_eval")
    if pe:
        sets_ = [("xsens_andy", "AnDy, 40 trials"), ("xsens_virginia", "Virginia Tech, 8 recordings"), ("xsens_emokine", "Emokine, 20 clips")]
        def pick(name):
            toks = sorted({k.split("|")[1] for k in pe if k.split("|")[0] == name})
            return min(toks, key=lambda t: sum(pe[f"{name}|{t}|{g}"]["sip"] for g, _ in sets_)) if toks else None
        prow = [("AMASS alone", "AMASS"), ("AMASS + Nymeria, synthetic sensors, SMPL-fit labels", "A+Nym_syn_fit"), ("AMASS + Nymeria, measured sensors, SMPL-fit labels", "A+Nym_meas_fit"),
                ("AMASS + Nymeria, synthetic sensors, suit-skeleton labels", "A+Nym_syn_skel"), ("AMASS + Nymeria, measured sensors, suit-skeleton labels", "A+Nym_meas_skel"),
                ("Four-set mix as before", "mix_old"), ("Four-set mix, Nymeria measured, suit-skeleton labels", "mix_meas_skel")]
        cellp = lambda n, g: " / ".join(f2(pe[f"{n}|{pick(n)}|{g}"][k]) for k in ("sip", "ang", "pos_cm")); sp = lambda n, g, k="sip": pe[f"{n}|{pick(n)}|{g}"][k]
        A("<h4>A third real-sensor test: other people's Xsens recordings</h4>")
        A(table(["4.8 M, not adapted"] + [lab for _, lab in sets_], [[lab] + [cellp(n, g) for g, _ in sets_] for lab, n in prow if pick(n)]))
        A("<p class='muted'>SIP ° / angular ° / position cm. Public Xsens recordings from other laboratories (other people, other suits), measured sensors, labels from the suit's skeleton; none of these models trained on them. Each model is asked with the dataset vector that suits it best. "
          f"<b>Here the measured sensors do matter:</b> with the same suit-skeleton labels in training, measured instead of synthetic Nymeria sensors take AnDy from {f2(sp('A+Nym_syn_skel', 'xsens_andy'))}° to {f2(sp('A+Nym_meas_skel', 'xsens_andy'))}° "
          f"and Virginia Tech from {f2(sp('A+Nym_syn_skel', 'xsens_virginia'))}° to {f2(sp('A+Nym_meas_skel', 'xsens_virginia'))}°, and position error by {f2(sp('A+Nym_syn_skel', 'xsens_andy', 'pos_cm') - sp('A+Nym_meas_skel', 'xsens_andy', 'pos_cm'))} and {f2(sp('A+Nym_syn_skel', 'xsens_virginia', 'pos_cm') - sp('A+Nym_meas_skel', 'xsens_virginia', 'pos_cm'))} cm. "
          "These recordings come out of the same Xsens software as Nymeria's, so a model trained on measured trackers has seen their kind of signal; DIP-IMU and TotalCapture did not show this (nothing and 0.2°). "
          f"The label source moves the numbers even more ({f2(sp('A+Nym_syn_fit', 'xsens_andy'))}° to {f2(sp('A+Nym_syn_skel', 'xsens_andy'))}° on AnDy), but part of that is by construction: these test labels are made the same way as the suit-skeleton training labels. The sensor comparison has no such advantage. "
          "Measured sensors with SMPL-fit labels are again the cell to avoid: asked with Nymeria's vector that model's angular error here is 15–19°.</p>")

    ph = D.get("xsens_heldout_eval")
    if ph:
        hs = [("xsens_andy", "AnDy, 3 held-out participants"), ("xsens_virginia", "Virginia Tech, 4 held-out workers"), ("xsens_emokine", "Emokine, all clips")]
        hc = lambda n, t, g: " / ".join(f2(ph[f"{n}|{t}|{g}"][k]) for k in ("sip", "ang", "pos_cm")); hv = lambda n, t, g, k="sip": ph[f"{n}|{t}|{g}"][k]
        hrow = [("AMASS alone", "AMASS", "-"), ("AMASS + Nymeria, synthetic sensors, suit-skeleton labels", "A+Nym_syn_skel", "nymeria"), ("AMASS + Nymeria, measured sensors, suit-skeleton labels", "A+Nym_meas_skel", "nymeria"),
                ("AMASS + Nymeria, synthetic sensors with the whole GlobalPose simulation, published values", "A+Nym_sim_skel", "nymeria"), ("the same at a quarter of the published values", "A+Nym_sim025_skel", "nymeria"),
                ("+ the other subjects of the public sets, asked with Nymeria's vector", "A+Nym+public_train", "nymeria"), ("the same model asked with the public sets' own vector", "A+Nym+public_train", "spare1"),
                ("Four-set mix, Nymeria measured", "mix_meas_skel", "nymeria"), ("the same with twist-only mounting rotations", "mix_meas_skel_twist", "nymeria"),
                ("the twist model, seed 2", "tw4_s2", "nymeria"), ("the twist model trained for 180,000 steps", "tw4_180k", "nymeria"), ("the twist model with its synthetic sets simulated at quarter scale", "tw4_sim025", "nymeria"),
                ("the same + RoMo + twist", "romo_tw5", "nymeria"),
                ("10.7 M: four-set mix as before (synthetic Nymeria)", "old10", "nymeria"), ("10.7 M: four-set mix, Nymeria measured", "mix10", "nymeria"),
                ("10.7 M: the same with the twist, seed 1", "tw10", "nymeria"), ("10.7 M: the same with the twist, seed 2", "tw10_s2", "nymeria"), ("10.7 M: the same with the twist, seed 3", "tw10_s3", "nymeria"),
                ("10.7 M: the twist model trained for 180,000 steps", "tw10_180k", "nymeria"), ("10.7 M: + RoMo + twist", "romo_tw10", "nymeria"),
                ("25 M: four-set mix, Nymeria measured, + RoMo", "romo25", "nymeria"), ("25 M: the same with the twist", "romo_tw25", "nymeria"), ("25 M: the same with the twist, seed 2", "romo_tw25_s2", "nymeria"),
                ("25 M: four-set mix, Nymeria measured, twist, no RoMo", "tw25", "nymeria")]
        hrow = [r for r in hrow if f"{r[1]}|{r[2]}|xsens_andy" in ph]
        A("<h4>The same test on subjects no model saw, with one model trained on the other subjects</h4>")
        A(table(["4.8 M unless noted, not adapted"] + [lab for _, lab in hs], [[lab] + [hc(n, t, g) for g, _ in hs] for lab, n, t in hrow]))
        hgrp = [("4.8 M", [("Four-set mix, Nymeria measured", "mix_meas_skel"), ("+ 10° twist, seed 1", "mix_meas_skel_twist"), ("+ 10° twist, seed 2", "tw4_s2"), ("+ 10° twist, 180,000 steps", "tw4_180k"), ("+ 10° twist + quarter-scale simulation", "tw4_sim025"), ("+ RoMo + 10° twist", "romo_tw5")]),
                ("10.7 M", [("Mix as before (synthetic Nymeria)", "old10"), ("Four-set mix, Nymeria measured", "mix10"), ("+ 10° twist, seed 1", "tw10"), ("+ 10° twist, seed 2", "tw10_s2"), ("+ 10° twist, seed 3", "tw10_s3"),
                            ("+ 10° twist, 180,000 steps", "tw10_180k"), ("+ RoMo + 10° twist", "romo_tw10")]),
                ("25 M", [("Mix, Nymeria measured, + RoMo", "romo25"), ("+ RoMo + 10° twist, seed 1", "romo_tw25"), ("+ RoMo + 10° twist, seed 2", "romo_tw25_s2"), ("+ 10° twist, no RoMo", "tw25")])]
        hin = lambda n: f"{n}|nymeria|xsens_andy" in ph
        if any(hin(n) for _, ms in hgrp for _, n in ms):
            hrows = []
            for gname, ms in hgrp:
                ms = [(l_, n) for l_, n in ms if hin(n)]
                if ms:
                    hrows.append(gname)
                    hrows += [(l_, [[(hv(n, "nymeria", g), f"{gname}: {l_}\n{glab}\nSIP {f2(hv(n, 'nymeria', g))}°, angular {f2(hv(n, 'nymeria', g, 'ang'))}°, position {f2(hv(n, 'nymeria', g, 'pos_cm'))} cm")] for g, glab in hs]) for l_, n in ms]
            meas = [n for _, ms in hgrp for _, n in ms if hin(n) and n != "old10"]
            hpan = [{"title": glab.split(",")[0], "xlabel": "SIP error, °", "series": [(glab.split(",")[0], k + 1)],
                     "lo": math.floor((min(hv(n, "nymeria", g) for n in meas) - 0.08) * 5) / 5, "hi": math.ceil((max(hv(n, "nymeria", g) for n in meas) + 0.08) * 5) / 5} for k, (g, glab) in enumerate(hs)]
            A("<h4>The held-out recordings as a chart: measured-mix models by size</h4>")
            A(chart_rows(hrows, hpan))
            A("<p class='muted'>One line per model, asked with Nymeria's vector, not adapted; lower is better; hover a dot for angular and position error. Each panel has its own scale. "
              + ("An arrow marks a score beyond the scale: the 10.7 M mix with synthetic Nymeria sensors is several degrees behind on all three sets. " if hin("old10") else "")
              + (lambda sp: f"Across size, RoMo, twist and schedule the measured-mix models span {sp('xsens_andy')}° on AnDy and {sp('xsens_virginia')}° on the Virginia Tech workers; Emokine, the small set, spans {sp('xsens_emokine')}°.</p>")(
                  lambda g: f2(max(hv(n, "nymeria", g) for n in meas) - min(hv(n, "nymeria", g) for n in meas))))
        A("<p class='muted'>SIP ° / angular ° / position cm. Held out by subject: AnDy participants 909, 9266 and 9875 (45 trials), the four Virginia Tech workers (22 recordings), all of Emokine. "
          f"Measured against synthetic sensors again: {f2(hv('A+Nym_syn_skel', 'nymeria', 'xsens_andy'))}° → {f2(hv('A+Nym_meas_skel', 'nymeria', 'xsens_andy'))}° on AnDy and {f2(hv('A+Nym_syn_skel', 'nymeria', 'xsens_virginia'))}° → {f2(hv('A+Nym_meas_skel', 'nymeria', 'xsens_virginia'))}° on Virginia Tech "
          f"(position {f2(hv('A+Nym_syn_skel', 'nymeria', 'xsens_virginia', 'pos_cm'))} → {f2(hv('A+Nym_meas_skel', 'nymeria', 'xsens_virginia', 'pos_cm'))} cm). "
          + ("" if "A+Nym+public_train|spare1|xsens_andy" not in ph else
             f"Training on the other subjects of these sets helps where the held-out people did the same protocol (AnDy: {f2(hv('A+Nym_meas_skel', 'nymeria', 'xsens_andy'))}° → {f2(hv('A+Nym+public_train', 'spare1', 'xsens_andy'))}° with the sets' own vector) "
             f"and not where they are a different group (Virginia Tech workers: {f2(hv('A+Nym_meas_skel', 'nymeria', 'xsens_virginia'))}° → {f2(hv('A+Nym+public_train', 'nymeria', 'xsens_virginia'))}°). On DIP-IMU test the same addition costs 0.3° after adaptation (table above). ")
          + ("" if "mix_meas_skel_twist|nymeria|xsens_andy" not in ph else
             f"The twist-only rotations, which help TotalCapture, cost angular accuracy on these well-calibrated recordings ({f2(hv('mix_meas_skel', 'nymeria', 'xsens_andy', 'ang'))}° → {f2(hv('mix_meas_skel_twist', 'nymeria', 'xsens_andy', 'ang'))}° on AnDy, {f2(hv('mix_meas_skel', 'nymeria', 'xsens_virginia', 'ang'))}° → {f2(hv('mix_meas_skel_twist', 'nymeria', 'xsens_virginia', 'ang'))}° on Virginia Tech) with SIP unchanged.")
          + ("" if "romo_tw25|nymeria|xsens_andy" not in ph else
             (lambda ms: f" <b>Larger models, RoMo and the twist (added 10 December):</b> on these recordings none of them moves SIP. Every measured-mix model from 4.8 M to 25 M reads {f2(min(hv(m, 'nymeria', 'xsens_andy') for m in ms))}–{f2(max(hv(m, 'nymeria', 'xsens_andy') for m in ms))}° on AnDy and {f2(min(hv(m, 'nymeria', 'xsens_virginia') for m in ms))}–{f2(max(hv(m, 'nymeria', 'xsens_virginia') for m in ms))}° on the Virginia Tech workers; only the small Emokine set improves with size ({f2(hv('mix_meas_skel', 'nymeria', 'xsens_emokine'))}° at 4.8 M, {f2(hv('mix10', 'nymeria', 'xsens_emokine'))}° at 10.7 M, {f2(hv('romo25', 'nymeria', 'xsens_emokine'))}° at 25 M with RoMo). "
              f"The twist costs angular accuracy at every size: {f2(hv('mix10', 'nymeria', 'xsens_andy', 'ang'))}° → {f2(hv('tw10', 'nymeria', 'xsens_andy', 'ang'))}° at 10.7 M and {f2(hv('romo25', 'nymeria', 'xsens_andy', 'ang'))}° → {f2(hv('romo_tw25', 'nymeria', 'xsens_andy', 'ang'))}° at 25 M on AnDy, {f2(hv('romo25', 'nymeria', 'xsens_virginia', 'ang'))}° → {f2(hv('romo_tw25', 'nymeria', 'xsens_virginia', 'ang'))}° on Virginia Tech. "
              "So the twist is a trade: it buys 0.4–0.6° SIP where sensors are not aligned to the bones (TotalCapture) and costs 1.1–2.5° of mean angular error where they are (these recordings; 0.2° on DIP-IMU test after the fine-tune).")(
                 [m for m in ["mix_meas_skel", "mix_meas_skel_twist", "tw4_s2", "tw4_180k", "romo_tw5", "mix10", "tw10", "tw10_s2", "tw10_s3", "tw10_180k", "romo_tw10", "romo25", "romo_tw25", "romo_tw25_s2", "tw25"]
                  if f"{m}|nymeria|xsens_andy" in ph]))
          + ("" if "tw10_180k|nymeria|xsens_andy" not in ph or "tw4_180k|nymeria|xsens_andy" not in ph else
             (lambda rng, s4, s10: " <b>The longer schedule (added 11 December):</b> on AnDy and the Virginia Tech workers the 180,000-step models sit among the 90,000-step seeds "
                f"(10.7 M: {f2(hv('tw10_180k', 'nymeria', 'xsens_andy'))}° against {rng(s10, 'xsens_andy')}° and {f2(hv('tw10_180k', 'nymeria', 'xsens_virginia'))}° against {rng(s10, 'xsens_virginia')}°; "
                f"4.8 M: {f2(hv('tw4_180k', 'nymeria', 'xsens_andy'))}° against {rng(s4, 'xsens_andy')}° and {f2(hv('tw4_180k', 'nymeria', 'xsens_virginia'))}° against {rng(s4, 'xsens_virginia')}°). "
                f"On Emokine, the small set (63 clips), they are better at both sizes: {f2(hv('tw4_180k', 'nymeria', 'xsens_emokine'))}° against {rng(s4, 'xsens_emokine')}° at 4.8 M and "
                f"{f2(hv('tw10_180k', 'nymeria', 'xsens_emokine'))}° against {rng(s10, 'xsens_emokine')}° at 10.7 M. One long run per size.")(
                 lambda ms, g: f"{f2(min(hv(m, 'nymeria', g) for m in ms))}–{f2(max(hv(m, 'nymeria', g) for m in ms))}",
                 [m for m in ("mix_meas_skel_twist", "tw4_s2") if f"{m}|nymeria|xsens_andy" in ph], [m for m in ("tw10", "tw10_s2", "tw10_s3") if f"{m}|nymeria|xsens_andy" in ph]))
          + "</p>")

    A("<h3>The same question under every protocol</h3>")
    A("<p>918 h against AMASS alone on DIP-IMU test, 4.8 M model. Negative means the larger data is better.</p>")
    d = lambda a, b, k="sip": f2(mval(b, "dip", k) - mval(a, "dip", k))
    sg = lambda s: s if s.startswith("-") or s == "–" else "+" + s
    rows = [["standard fine-tune, 30,000 steps (seed means)", sg(d(REF, FT_M)), sg(d(REF, FT_M, "pos_cm")), sg(d(REF, FT_M, "mesh_cm")), chip("wait", "no gain")],
            ["standard fine-tune, 90,000 steps", sg(d(["ft_d256x6_90k"], ["ft_d256x6_ANBE_90k"])), sg(d(["ft_d256x6_90k"], ["ft_d256x6_ANBE_90k"], "pos_cm")), sg(d(["ft_d256x6_90k"], ["ft_d256x6_ANBE_90k"], "mesh_cm")), chip("wait", "one seed spread")],
            ["joint training after 30,000 steps (seed means)", sg(d(JT_A, JT_M)), sg(d(JT_A, JT_M, "pos_cm")), sg(d(JT_A, JT_M, "mesh_cm")), chip("ok", "small gain")],
            ["joint training after 90,000 steps, both pretrained without tokens", sg(d(["jt_d256x6_90k"], ["jt_d256x6_ANBE_90k"])), sg(d(["jt_d256x6_90k"], ["jt_d256x6_ANBE_90k"], "pos_cm")), sg(d(["jt_d256x6_90k"], ["jt_d256x6_ANBE_90k"], "mesh_cm")), chip("ok", "small gain")],
            ["joint training after 90,000 steps, 918 h pretrained with tokens", sg(d(["jt_d256x6_90k"], ["jt_d256x6_noTC_ANBE_tok_90k"])), sg(d(["jt_d256x6_90k"], ["jt_d256x6_noTC_ANBE_tok_90k"], "pos_cm")), sg(d(["jt_d256x6_90k"], ["jt_d256x6_noTC_ANBE_tok_90k"], "mesh_cm")), chip("ok", "clear gain")],
            ["joint training from scratch, 30,000 steps", sg(d(["sj_d256x6_noTC"], ["sj_d256x6_noTC_ANBE"])), sg(d(["sj_d256x6_noTC"], ["sj_d256x6_noTC_ANBE"], "pos_cm")), sg(d(["sj_d256x6_noTC"], ["sj_d256x6_noTC_ANBE"], "mesh_cm")), chip("ok", "small gain")],
            ["only the output layer and input bias adapted", sg(d(["la_bo_noTC"], ["la_bo_noTC_ANBE_tok"])), sg(d(["la_bo_noTC"], ["la_bo_noTC_ANBE_tok"], "pos_cm")), sg(d(["la_bo_noTC"], ["la_bo_noTC_ANBE_tok"], "mesh_cm")), chip("ok", "large")]]
    A(table(["how the model is adapted to DIP-IMU", "SIP °", "position cm", "mesh cm", "reading"], rows, num=(1, 2, 3)))
    A("<p>The pattern is consistent: the lighter the adaptation, the more the broader pretraining shows. The standard fine-tune rewrites all 4.8 M parameters on 1.1 h of data and erases it.</p>")

    # ---------------- scaling at fixed compute: loss against model size, one curve per compute budget (the IsoFLOP view of Hoffmann et al. 2022)
    FLOPS = lambda n, st: 6 * n * st * 256 * 120                  # training compute: 6 x parameters x frames seen (256 windows of 120 frames per step)
    C0 = FLOPS(4782938, 90000); RB = 2.24            # budgets a factor 2.24 apart, the ratio between neighbouring model sizes
    def iso_grid(IREC, main):
        """One data rung of the fixed-compute grid: the two panels, their reading and the table of runs. main: the first rung, with the section's
        heading, introduction and hours chart. Returns what the comparison between rungs needs, or None while the rung has too few cells."""
        icell = {}
        for k_, e_ in R.items():
            m_ = re.match(rf"s6_(d\d+x\d+)_noTC_{IREC}_(\d+(?:\.\d+)?)k(_s\d)?$", k_)
            if m_ and e_.get("log"):
                icell.setdefault((e_["params"], int(float(m_.group(2)) * 1000)), []).append(k_)
        if len(icell) <= 3:
            return None
        hl = (lambda e: f"{e['hours']:,.0f} h" if e else "")(R.get(f"s6_d256x6_noTC_{IREC}_90k"))   # hours of the rung, as loaded for its 4.8 M run
        sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
        def blab(c):
            ex = math.floor(math.log10(c)); return f"{c / 10 ** ex:.1f}".rstrip("0").rstrip(".") + "×10" + str(ex).translate(sup)
        bins = {}
        for (n_, st_), rs_ in icell.items():
            bins.setdefault(round(math.log(FLOPS(n_, st_) / C0) / math.log(RB)), []).append((n_, st_, rs_))
        kb = sorted(bins); nfin = lambda k: len([1 for n_, st_, rs_ in bins[k] if any(done(r) for r in rs_)])
        def icurves(sc, key):
            out = []
            for qi, k in enumerate(kb):
                pts = []
                for n_, st_, rs_ in sorted(bins[k]):
                    ok = [r for r in rs_ if done(r)]; tip0 = f"{n_ / 1e6:.1f} M parameters, {st_:,} steps\n{blab(FLOPS(n_, st_))} FLOPs (budget {blab(C0 * RB ** k)})"
                    if ok:
                        pts.append((n_ / 1e6, mval(ok, sc, key), tip0 + f"\nvalidation {quad(ok, 'val')}\nTotalCapture {quad(ok, 'tc')}" + (f"\nmean of {len(ok)} seeds" if len(ok) > 1 else "\none seed")))
                    else:
                        l = last(rs_[0])
                        if l and l[4] is not None and l[0] * 3 >= l[1] * 2:
                            pts.append((n_ / 1e6, l[2] if sc == "val" else l[4], tip0 + f"\nstill training: step {l[0]:,} of {l[1]:,}, latest evaluation", True))
                if pts:
                    out.append({"name": blab(C0 * RB ** k), "q": min(qi + 1 + max(0, 4 - len(kb)), 6), "pts": pts})
            return out
        if main:
            A("<h2>Scaling at fixed compute</h2>")
            A("<p>The usual way to state a scaling law (Hoffmann et al. 2022 for language models; Cartwheel's 2026 study for motion generation) is to fix the training compute, vary the model size, and find the size with the lowest held-out loss: "
              "a small model trained for long, or a large one trained briefly. The curves below do that with this study's runs on the measured mix with the 10° twist (950 h). Compute is 6 × parameters × frames seen in training; "
              "each curve joins finished runs whose compute is within a quarter of one budget, and budgets are a factor 2.24 apart, the ratio between neighbouring model sizes.</p>")
            A(f"<h3>Measured mix with the 10° twist, {hl}</h3>")
        else:                                                     # a further data rung: same budgets, same code, its own pair of panels
            A(f"<h3>The same mix with RoMo added, {hl}</h3>")
            A("<p>The same grid of sizes and budgets, trained on the mix with RoMo's video-estimated motion added; everything else as above.</p>")
        A("<div class='grid2'><div><h4>Held-out validation error</h4>")
        ixt = ([(1.21, "1.2")] if any(n_ < 2e6 for (n_, _) in icell) else []) + ([(2.70, "2.7")] if any(2e6 < n_ < 4e6 for (n_, _) in icell) else []) + [(4.78, "4.8"), (10.7, "10.7"), (25.3, "25")] + ([(56.8, "57")] if any(n_ > 5e7 for (n_, _), rs_ in icell.items() if any(done(r) for r in rs_)) else [])
        A(chart_iso(icurves("val", "ang"), "validation angular error, °", ixt))
        A("</div><div><h4>Held-out TotalCapture (real sensors, not adapted)</h4>")
        A(chart_iso(icurves("tc", "sip"), "TotalCapture SIP, °", ixt))
        A("</div></div>")
        A("<div class='legend'><span class='leg' style='color:var(--muted)'>compute, FLOPs:</span>" + "".join(f"<span class='leg'><i style='background:var(--q{c['q']})'></i>{esc(c['name'])}</span>" for c in icurves("val", "ang"))
          + "<span class='leg'><b>×</b>&nbsp;best size at that compute</span></div>")
        g2c = lambda k, sc, key: sorted((n_, mval([r for r in rs_ if done(r)], sc, key), st_) for n_, st_, rs_ in bins[k] if any(done(r) for r in rs_))
        two = [k for k in kb if nfin(k) > 1]; three = [k for k in kb if nfin(k) > 2]
        def iread(k):
            v, t = g2c(k, "val", "ang"), g2c(k, "tc", "sip"); bv, bt = min(v, key=lambda z: z[1]), min(t, key=lambda z: z[1])
            return (f"At about {blab(C0 * RB ** k)} FLOPs: " + "; ".join(f"{n_ / 1e6:.1f} M for {st_:,} steps reads {f2(a_)}° on validation and {f2(next(z[1] for z in t if z[0] == n_))}° on TotalCapture" for n_, a_, st_ in v)
                    + f". Lowest: {bv[0] / 1e6:.1f} M on validation, {bt[0] / 1e6:.1f} M on TotalCapture. ")
        def iedge(k):
            v, t = g2c(k, "val", "ang"), g2c(k, "tc", "sip"); bv, bt = min(v, key=lambda z: z[1]), min(t, key=lambda z: z[1])
            pos = lambda b, z: "smallest" if b[0] == z[0][0] else "largest" if b[0] == z[-1][0] else None
            pv, pt = pos(bv, v), pos(bt, t)
            if pv and pv == pt:
                sv, stc = sorted(v, key=lambda z: z[1]), sorted(t, key=lambda z: z[1])
                if stc[1][1] - stc[0][1] < 0.03:                  # a tie on TotalCapture is not "best on both"
                    return (f"<b>At {blab(C0 * RB ** k)} FLOPs the {pv} of the {len(v)} sizes is still the best on validation</b> ({f2(sv[0][1])}° against {f2(sv[1][1])}° for {sv[1][0] / 1e6:.1f} M), "
                            f"and TotalCapture is level between {min(stc[0][0], stc[1][0]) / 1e6:.1f} M and {max(stc[0][0], stc[1][0]) / 1e6:.1f} M ({f2(stc[0][1])}° and {f2(stc[1][1])}°): the curve flattens towards that end and has not turned. ")
                return (f"<b>At {blab(C0 * RB ** k)} FLOPs the {pv} of the {len(v)} sizes is the best on both measures</b>, so the best size at this compute is at or {'below' if pv == 'smallest' else 'above'} {bv[0] / 1e6:.1f} M "
                        "and the curve has not turned. ")
            if not pv and not pt:
                return f"<b>At {blab(C0 * RB ** k)} FLOPs the curve turns</b>: the best size is {bv[0] / 1e6:.1f} M on validation and {bt[0] / 1e6:.1f} M on TotalCapture, with a smaller and a larger model both worse. "
            sv, stc = sorted(v, key=lambda z: z[1]), sorted(t, key=lambda z: z[1])
            return (f"<b>At {blab(C0 * RB ** k)} FLOPs the two measures put the best size in different places:</b> validation is lowest at {bv[0] / 1e6:.1f} M ({f2(sv[0][1])}° against {f2(sv[1][1])}° for {sv[1][0] / 1e6:.1f} M), "
                    f"TotalCapture at {bt[0] / 1e6:.1f} M ({f2(stc[0][1])}° against {f2(stc[1][1])}° for the next best size)"
                    + ("; on TotalCapture the curve turns inside the measured sizes, with a smaller and a larger model both worse. " if not pt else ". "))
        def ivert(k, sc, key, drop=None):                      # lowest point of the fitted parabola, in parameters, if it lies inside the measured sizes
            pts = [z for z in g2c(k, sc, key) if z[0] != drop]
            if len(pts) < 3:
                return None
            f_ = quadfit([math.log10(z[0] / 1e6) for z in pts], [z[1] for z in pts])
            if not f_ or f_[0] <= 0:
                return None
            u = -f_[1] / (2 * f_[0])
            return 10 ** u * 1e6 if math.log10(pts[0][0] / 1e6) < u < math.log10(pts[-1][0] / 1e6) else None
        def islope(v):
            xs = [math.log10(C0 * RB ** k) for k, _ in v]; ys = [math.log10(n) for _, n in v]; mx, my = mean(xs), mean(ys)
            return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        inner = lambda k, sc, key: (lambda v: len(v) > 2 and min(v, key=lambda z: z[1])[0] not in (v[0][0], v[-1][0]))(g2c(k, sc, key))   # a smaller and a larger finished size are both worse
        def iexp():
            vt = [(k, n) for k, n in ((k, ivert(k, "tc", "sip")) for k in three if inner(k, "tc", "sip")) if n]
            if len(vt) < 3:
                return ""
            j = next((i for i in range(1, len(vt)) if vt[i][1] <= 1.3 * vt[i - 1][1]), len(vt))   # first budget whose fitted best size is no longer clearly above the one before
            rise, flat = vt[:j], (vt[j - 1:] if j < len(vt) else [])
            jack = []                                               # the exponent with any one cell left out (budgets with four or more sizes)
            for k, _ in rise:
                for n_, _, _ in g2c(k, "tc", "sip"):
                    alt = [(kk, ivert(kk, "tc", "sip", drop=n_ if kk == k else None)) for kk, _ in rise]
                    if all(n for _, n in alt) and len(g2c(k, "tc", "sip")) > 3:
                        jack.append(islope(alt))
            later = [(k, min(g2c(k, "tc", "sip"), key=lambda z: z[1])) for k in kb if k > max(k_ for k_, _ in vt) and nfin(k) > 1]
            stall = [z for z in later if z[1][0] <= 1.3 * vt[-1][1]]; stall = stall if len(stall) == len(later) else []
            vv = [(k, n) for k, n in ((k, ivert(k, "val", "ang")) for k in three if inner(k, "val", "ang")) if n]
            stp = lambda k, n: round(C0 * RB ** k / FLOPS(n, 1), -3)
            out = "<b>Fitted best size on TotalCapture:</b> " + "; ".join(f"{n / 1e6:.1f} M at {blab(C0 * RB ** k)} FLOPs (about {stp(k, n):,.0f} steps)" for k, n in vt) + ". "
            if len(rise) > 2:
                out += (f"Over {'these' if len(rise) == len(vt) else 'the first'} {len(rise)} budgets the best size grows as compute to the power {islope(rise):.2f}"
                        + (f" ({min(jack):.2f} to {max(jack):.2f} with any one cell left out)" if len(jack) > 1 else "")
                        + (f"; the validation curves give {islope(vv):.2f} from their {len(vv)} fitted budgets" if len(vv) > 2 else "")
                        + (". That is steeper than the 0.5 reported for language models and motion generation: here the best schedule stays near the same length while the model grows. " if islope(rise) > 0.5 else
                           ". That is not steeper than the 0.5 reported for language models and motion generation. "))
            if flat or stall:
                parts = ([("the fitted best size is " + " and ".join(f"{n / 1e6:.1f} M at {blab(C0 * RB ** k)}" for k, n in flat) + " FLOPs")] if flat else []) \
                    + ([f"at {' and '.join(blab(C0 * RB ** k) for k, _ in stall)} FLOPs the best finished size is "
                        + (f"{stall[0][1][0] / 1e6:.1f} M at each" if len({z[0] for _, z in stall}) == 1 and len(stall) > 1 else " and ".join(f"{z[0] / 1e6:.1f} M" for _, z in stall))
                        + ", ahead of the larger models trained there"] if stall else [])
                out += ("<b>The climb " + ("then stops" if flat else "does not continue") + ":</b> " + ", and ".join(parts) + ". "
                        + (f"So on {hl} the best size settles near {mean([n for _, n in flat]) / 1e6:.0f} M and the added compute goes into steps (about {stp(*flat[0]):,.0f} at {blab(C0 * RB ** flat[0][0])} against {stp(*flat[-1]):,.0f} at {blab(C0 * RB ** flat[-1][0])} FLOPs); "
                           f"one exponent over all {len(vt)} fitted budgets ({islope(vt):.2f}) would misstate the curve. " if flat else f"So on {hl} the best size stops near " + ("10" if main else f"{stall[-1][1][0] / 1e6:.0f}") + " M and a single exponent would misstate the curve. "))
            return out + "Most cells are one seed" + (", and a fit through exactly three sizes has no residual to judge it by. " if any(len(g2c(k, "tc", "sip")) == 3 for k, _ in vt) else ". ")
        turned = [k for k in three if (lambda v: min(v, key=lambda z: z[1])[0] not in (v[0][0], v[-1][0]))(g2c(k, "val", "ang"))]
        turned_tc = [k for k in three if (lambda v: min(v, key=lambda z: z[1])[0] not in (v[0][0], v[-1][0]))(g2c(k, "tc", "sip"))]
        A("<p class='muted'>" + ("Seed means of finished runs; hover a point for its steps, exact compute and all four measures. Validation is 285 held-out AMASS sequences with synthetic sensors (a fixed 2 % of AMASS, the same for every run and never trained on), the closest thing here to a held-out loss; "
          "TotalCapture is real sensors on motions never trained on and is noisier (seeds differ by about 0.1°). " if main else f"On {hl}, seed means of finished runs, read as above. ") + "".join(iread(k) for k in two)
          + "".join(iedge(k) for k in three) + iexp()
          + ("<b>What this does not show yet:</b> a compute-optimal size needs a curve that turns, with a smaller and a larger model both worse than the best one, and an exponent (optimal size ∝ compute to some power) needs that at several budgets. "
             f"{len(three)} of the {len(kb)} budgets {'has' if len(three) == 1 else 'have'} three finished sizes; the best size lies inside the measured ones at {len(turned)} of them on validation and at {len(turned_tc)} on TotalCapture. " if len(turned) < 3 else "")
          + "The remaining cells of the grid are training or queued and join these curves as they finish; runs past two thirds of their schedule appear as open markers. "
          + ("" if not main else "Two smaller sizes (2.7 M and 1.2 M: the 4.8 M model made narrower) were added on 14 December for the two lowest budgets, where the smallest model of the grid is the best one. "
          "One difference from the published figures: there every run's learning-rate schedule ends at its compute budget, which is also how the queued runs are set up; the finished long runs (180,000 steps) are 11–15 % under their budget.") + "</p>")
        irows = []
        for k in kb:
            for n_, st_, rs_ in sorted(bins[k]):
                ok = [r for r in rs_ if done(r)]; l = last(rs_[0])
                irows.append([blab(C0 * RB ** k), f"{n_ / 1e6:.1f} M", f"{st_:,}", blab(FLOPS(n_, st_)), str(len(ok)) if ok else "–", cell(ok, "val") if ok else (f"step {l[0]:,}" if l else "queued"), cell(ok, "tc") if ok else "–"])
        A("<details><summary>Table: every run on these curves</summary>" + table(["compute budget, FLOPs", "parameters", "steps", "its compute", "finished seeds", "validation", "TotalCapture, not adapted"], irows, num=(5, 6))
          + "<p class='muted'>SIP ° / angular ° / position cm / mesh cm; the validation chart plots the angular error.</p></details>")
        rung = {"hl": hl, "hours": R.get(f"s6_d256x6_noTC_{IREC}_90k", {}).get("hours"), "kb": kb, "g2c": g2c, "inner": inner, "ivert": ivert, "blab": blab}
        if not main:
            return rung
        hh = lambda k: R[k]["hours"] if k in R else None; h0 = hh("s6_d256x6_noTC_90k")
        hsets = [("This study: measured mix + RoMo", hh("s6_d256x6_noTC_AXdirBER_tok_mounttw10_90k"), True), ("This study: measured mix", hh("s6_d256x6_noTC_AXdirBE_tok_90k"), True),
                 ("RoMo (motion estimated from video)", (hh("s6_d256x6_noTC_ANBER_tok_90k") or 0) - (hh("s6_d256x6_noTC_ANBE_tok_90k") or 0), False),
                 ("Embody 3D (multi-camera tracking)", (hh("s6_d256x6_noTC_AE_tok_90k") or 0) - (h0 or 0), False),
                 ("Nymeria, measured Xsens sensors", (hh("s6_d256x6_noTC_AXdir_tok_90k") or 0) - (h0 or 0), False),
                 ("BONES-SEED (game-animation capture)", (hh("s6_d256x6_noTC_AB_tok_90k") or 0) - (h0 or 0), False),
                 ("AMASS subset of TransPose / PIP, no TotalCapture", h0, False)]
        hsets = [z for z in hsets if z[1] and z[1] > 0]
        if len(hsets) > 4:
            A("<h4>Hours of training motion</h4>")
            A(chart_bars([(n, v, f"{v:,.0f} h", st) for n, v, st in hsets] + [("DIP-IMU train (real sensors, used for adaptation)", 1.1, "1.1 h", False)], "hours at 60 fps"))
            A("<p class='muted'>Hours as loaded for training at 60 fps, TotalCapture's motions excluded from AMASS. The two blue bars are the mixes used on this page; the grey ones their parts. The two real-sensor test sets are 0.8 h (TotalCapture) and 0.24 h (DIP-IMU test).</p>")
        return rung

    def iso_compare(G):
        """Best finished size per compute budget on TotalCapture for each data rung, only at budgets where a smaller and a larger finished size are
        both worse on that rung (the minimum is bracketed); a table, a chart and one sentence on whether the larger rung moves the best size."""
        blab = G[0]["blab"]; bud = lambda k: blab(C0 * RB ** k)
        best = [{k: min(g["g2c"](k, "tc", "sip"), key=lambda z: z[1]) for k in g["kb"] if g["inner"](k, "tc", "sip")} for g in G]   # k -> (params, SIP, steps)
        ks = sorted(set(best[0]) | set(best[1]))
        A(f"<h3>Best size at each compute budget, {G[0]['hl']} against {G[1]['hl']}</h3>")
        if not ks:
            A("<p>No budget has its minimum bracketed on either rung yet (a smaller and a larger finished size both worse on TotalCapture); this comparison fills in as the grid finishes.</p>")
            return
        ent = lambda g, b, k: f"{b[k][0] / 1e6:.1f} M, {b[k][2]:,} steps: {f2(b[k][1])}°" if k in b else ("not bracketed yet" if k in g["kb"] else "no runs")
        A(table(["compute budget, FLOPs"] + [f"best finished size on {g['hl']}, TotalCapture SIP" for g in G], [[bud(k)] + [ent(g, b, k) for g, b in zip(G, best)] for k in ks]))
        tipf = lambda g, b, k: (f"{g['hl']}, about {bud(k)} FLOPs\nbest finished size {b[k][0] / 1e6:.1f} M ({b[k][2]:,} steps)\nTotalCapture SIP {f2(b[k][1])}°"
                                + (lambda v: f"\nlowest point of the fitted curve: {v / 1e6:.1f} M" if v else "")(g["ivert"](k, "tc", "sip")))
        bmax = max(b[k][0] for b in best for k in b) / 1e6
        A(chart_rows([(bud(k) + " FLOPs", [[(b[k][0] / 1e6, tipf(g, b, k)) if k in b else None for g, b in zip(G, best)]]) for k in ks],
                     [{"title": "Best finished size on TotalCapture", "xlabel": "millions of parameters", "series": [(g["hl"], sl) for g, sl in zip(G, (1, 2))], "lo": 0, "hi": 4 * math.ceil((bmax + 1) / 4)}], Lm=200))
        both = [k for k in ks if k in best[0] and k in best[1]]
        hr = (G[0]["hours"], G[1]["hours"]); ratio = hr[1] / hr[0] if all(hr) else None
        more = "more data" if not ratio else "twice the data" if abs(ratio - 2) < 0.1 else f"{ratio:.1f} times the data"
        if not both:
            txt = (f"No budget is bracketed on both rungs yet (" + "; ".join(f"{g['hl']}: " + (", ".join(bud(k) for k in sorted(b)) or "none") for g, b in zip(G, best))
                   + f" FLOPs), so whether {more} moves the best size cannot be read yet. ")
        else:
            mv = [(k, best[0][k][0], best[1][k][0]) for k in both]; up = [z for z in mv if z[2] > z[1]]; dn = [z for z in mv if z[2] < z[1]]
            at = lambda zs: "; ".join(f"{'up' if z[2] > z[1] else 'down'} from {z[1] / 1e6:.1f} M to {z[2] / 1e6:.1f} M at {bud(z[0])} FLOPs" for z in zs)
            gap = lambda zs: "".join((lambda o: f" On {G[1]['hl']} the {z[1] / 1e6:.1f} M model at {bud(z[0])} FLOPs reads {f2(o[1])}°, {f2(o[1] - best[1][z[0]][1])}° behind the best size there." if o else "")(
                next((y for y in G[1]["g2c"](z[0], "tc", "sip") if y[0] == z[1]), None)) for z in zs)
            where = f"At the {len(both)} budget{'s' if len(both) > 1 else ''} bracketed on both rungs ({', '.join(bud(k) for k in both)} FLOPs), "
            same = [z for z in mv if z[2] == z[1]]; stays = " and ".join(f"{z[1] / 1e6:.1f} M at {bud(z[0])} FLOPs" for z in same)
            txt = (where + (f"{more} does not move the best finished size: it stays at {stays}" if not (up or dn) else
                            f"{more} moves the best finished size at every one of them: {at(up + dn)}" if not same else
                            f"{more} moves the best finished size at {len(up + dn)} of them, {at(up + dn)}, and leaves it at {stays}")
                   + "." + gap(up + dn)
                   + " Neighbouring sizes are a factor 2.24 apart, so any move is a whole step of the grid, and most cells are one seed. ")
        A(f"<p>{txt}</p>")

    G0 = iso_grid("AXdirBE_tok_mounttw10", True); G1 =iso_grid("AXdirBER_tok_mounttw10", False) if G0 else None
    if G0 and G1:
        iso_compare([G0, G1])

    # ---------------- data against model size
    A("<h2>Data against model size</h2>")
    SZ = [("0.8 M", 0.81, "d128x4"), ("4.8 M", 4.78, "d256x6"), ("10.7 M", 10.7, "d384x6"), ("25 M", 25.3, "d512x8"), ("57 M", 56.8, "d768x8")]
    arm = lambda tag, mix, pre="s6": f"{pre}_{tag}_noTC_ANBE_tok_90k" if mix else f"{pre}_{tag}_noTC_90k"
    def tcpoint(tag, m, mix, name):
        r = arm(tag, mix); l = last(r)
        if done(r):
            rs = seeds(r)
            return (m, mval(rs, "tc"), f"{name}, {m} M parameters\nTotalCapture {quad(rs, 'tc')}" + (f"\nmean of {len(rs)} seeds" if len(rs) > 1 else "") + f"\nAMASS validation {f2(mval(rs, 'val', 'ang'))}°")
        if tag == "d256x6" and not mix and done("s6_d256x6_noTC"):       # the 90,000-step control is still training: show the 30,000-step run
            return (m, val("s6_d256x6_noTC", "tc"), f"{name}, {m} M parameters\n30,000-step run: {quad('s6_d256x6_noTC', 'tc')}" + (f"\n90,000-step control at step {l[0]:,}: {f2(l[4])}°" if l else ""), True)
        return None if not l or l[4] is None or l[0] < 30000 else (m, l[4], f"{name}, {m} M parameters\nstill training: step {l[0]:,} of {l[1]:,}", True)
    sa = [q for q in (tcpoint(t, m, False, "AMASS alone") for _, m, t in SZ) if q]; sm = [q for q in (tcpoint(t, m, True, "918 h with tokens") for _, m, t in SZ) if q]
    # the same mix with Nymeria's measured Xsens set (950 h), without and with the 10° twist; the 25 M runs of it also contain RoMo
    used = {}                                                    # which 25 M run each line shows: "" = the same 950 h recipe, "R" = with RoMo
    def xpoint(tag, m, tw):
        cands = {"d512x8": ["", "R"] if tw else ["R"], "d768x8": []}.get(tag, [""])      # the 57 M run has RoMo: it is on the chart below, not on these lines
        for sfx in cands:
            r = f"s6_{tag}_noTC_AXdirBE{sfx}_tok{'_mounttw10' if tw else ''}_90k"; l = last(r)
            nm = "Mix with measured Nymeria" + (" + RoMo (1,908 h)" if sfx else " (950 h)") + (", 10° twist" if tw else "")
            if done(r) or (l and l[4] is not None and l[0] * 3 >= l[1] * 2):
                if tag == "d512x8":
                    used[tw] = sfx
                if done(r):
                    rs = seeds(r)
                    return (m, mval(rs, "tc"), f"{nm}, {m} M parameters\nTotalCapture {quad(rs, 'tc')}" + (f"\nmean of {len(rs)} seeds" if len(rs) > 1 else ""))
                return (m, l[4], f"{nm}, {m} M parameters\nstill training: step {l[0]:,} of {l[1]:,}", True)
        return None
    sx = [q for q in (xpoint(t, m, False) for _, m, t in SZ) if q]; sw = [q for q in (xpoint(t, m, True) for _, m, t in SZ) if q]
    A("<p>The same comparison across model sizes: AMASS alone against the 918 h mix with dataset tokens, 90,000 steps, TotalCapture's motions held out. "
      + ("On TotalCapture, which none of these models saw, AMASS alone does not improve with model size, and the mix does. " if not done("s6_d768x8_noTC_90k") else
         f"On TotalCapture, which none of these models saw, AMASS alone improves little with model size ({f2(val('s6_d128x4_noTC_90k', 'tc') - val('s6_d768x8_noTC_90k', 'tc'))}° over seventy times the parameters, most of it in the last step to 57 M), while the mix improves by more than a degree. ") +
      ("The gap between them is nothing at 0.8 M and about three quarters of a degree at 4.8 M and at 25 M: more data pays once the model is large enough to use it, and a larger model pays once it has the data. " if not d57 else
         f"The gap between them is nothing at 0.8 M and 0.65–0.83° at every size from 4.8 M to 57 M: it appears between 0.8 M and 4.8 M and does not grow after that. On the mix, twelve times the parameters (4.8 M to 57 M) are worth {f2(mval(seeds('s6_d256x6_noTC_ANBE_tok_90k'), 'tc') - val('s6_d768x8_noTC_ANBE_tok_90k', 'tc'))}° and {f2(mval(seeds('s6_d256x6_noTC_ANBE_tok_90k'), 'tc', 'mesh_cm') - val('s6_d768x8_noTC_ANBE_tok_90k', 'tc', 'mesh_cm'))} cm of mesh error; the larger models are mainly smoother. ") +
      "On AMASS alone, training three times longer makes TotalCapture slightly worse (12.28° at 30,000 steps, 12.69° at 90,000, 4.8 M), while its fit to held-out AMASS keeps improving.</p>")
    A(chart_xy([{"name": "AMASS, 48 h", "long": "AMASS alone, 48 h", "slot": 2, "pts": sa}, {"name": "918 h, tokens", "long": "918 h mix, Nymeria with synthetic sensors", "slot": 1, "pts": sm}]
               + ([{"name": "measured", "long": "the mix with Nymeria's measured Xsens set, 950 h", "slot": 3, "pts": sx}] if sx else [])
               + ([{"name": "+ 10° twist", "long": "the same, trained with a random 10° twist on the limb sensors", "slot": 3, "dash": True, "pts": sw}] if sw else []),
               "parameters, millions (log scale)", "TotalCapture SIP, not adapted, °", [(1, "1"), (5, "5")] + ([(10.7, "11")] if any(9 < q[0] < 12 for q in sa + sm) else []) + [(25, "25")] + ([(57, "57")] if any(q[0] > 50 for q in sa + sm) else []), w=680, h=350, right=120))
    if sx:
        g2 = lambda pts, m: next((q[1] for q in pts if abs(q[0] - m) < 0.1 and not (len(q) > 3 and q[3])), None)
        A("<p class='muted'>Added 8 December: the two lower lines are the same four-set mix with Nymeria's measured Xsens set in place of the synthetic one (950 h; section “Measured Xsens sensors” above), without and with a random 10° twist on the limb sensors in training. "
          + ("" if g2(sx, 10.7) is None or g2(sw, 10.7) is None else
             f"At 4.8 M and 10.7 M they read {f2(g2(sx, 4.78))}° and {f2(g2(sx, 10.7))}°, and {f2(g2(sw, 4.78))}° and {f2(g2(sw, 10.7))}° with the twist, against {f2(g2(sm, 4.78))}° and {f2(g2(sm, 10.7))}° for the mix before: the step to 10.7 M reads {f2(g2(sx, 4.78) - g2(sx, 10.7))}° and {f2(g2(sw, 4.78) - g2(sw, 10.7))}° here against {f2(g2(sm, 4.78) - g2(sm, 10.7))}° on the synthetic mix. "
             + (lambda nx, nw: "The 10.7 M points are one seed each and seeds differ by up to 0.18°, so a larger gain from size on this data is not established yet. " if nx < 2 and nw < 2 else
                f"The 10.7 M point of the line without the twist is a mean of two seeds ({' and '.join(f2(val(r, 'tc')) for r in seeds('s6_d384x6_noTC_AXdirBE_tok_90k'))}°), and its step is no larger than on the synthetic mix; the twist line's 10.7 M point is still one seed, so its larger step is not established. " if nw < 2 else
                "Both 10.7 M points are seed means. ")(len([r for r in seeds("s6_d384x6_noTC_AXdirBE_tok_90k") if done(r)]), len([r for r in seeds("s6_d384x6_noTC_AXdirBE_tok_mounttw10_90k") if done(r)])))
          + ("The 25 M point of the line without the twist has RoMo in the mix (1,908 h); no 25 M run of it without RoMo exists. " if used.get(False) == "R" else "")
          + ("The twist line's 25 M point also has RoMo in the mix; its run without RoMo is training. " if used.get(True) == "R" else "The twist line's 25 M point is the same 950 h recipe. " if used.get(True) == "" else "The 25 M twist runs are too early in training to draw. ")
          + ("An open marker is the latest evaluation of a run past two thirds of its schedule, and can still move by a few tenths of a degree. " if any(len(q) > 3 and q[3] for q in sx + sw) else "")
          + "No 0.8 M run of them exists; the 57 M run has RoMo in the mix and is on the next chart.</p>")
    RT = lambda tag, pre="s6_": f"{pre}{tag}_noTC_AXdirBER_tok_mounttw10_90k"
    if done(RT("d768x8")) or done(RT("d512x8")):
        def rpts(pre, sc, what):
            out = []
            for lab_, m_, tag in SZ[1:]:
                rs = [r for r in seeds(RT(tag, pre)) if done(r)]
                if rs:
                    out.append((m_, mval(rs, sc), f"{lab_} parameters, {what}\n{quad(rs, sc)}" + (f"\nmean of {len(rs)} seeds" if len(rs) > 1 else "\none seed")))
            return out
        rser = [z for z in [{"name": "TotalCapture", "long": "TotalCapture, not adapted", "slot": 3, "pts": rpts("s6_", "tc", "TotalCapture, not adapted")},
                            {"name": "DIP-IMU, fine-tuned", "long": "DIP-IMU test, standard fine-tune", "slot": 2, "pts": rpts("ft_", "dip", "DIP-IMU test, standard fine-tune")},
                            {"name": "DIP-IMU, joint", "long": "DIP-IMU test, joint training", "slot": 1, "pts": rpts("jt_", "dip", "DIP-IMU test, joint training")}] if z["pts"]]
        A("<h4>The current recipe against model size: measured mix + RoMo + 10° twist (1,908 h), 90,000 steps</h4>")
        A(chart_xy(rser, "parameters, millions (log scale)", "SIP error, °", [(4.78, "4.8"), (10.7, "10.7"), (25.3, "25"), (56.8, "57")], w=680, h=350, right=150))
        n57 = len([r for r in seeds(RT("d768x8")) if done(r)])
        g3 = lambda pre, sc, tag: mval([r for r in seeds(RT(tag, pre)) if done(r)], sc)
        fsd = lambda pre, sc, tag: [val(r, sc) for r in seeds(RT(tag, pre)) if done(r)]
        SZT = ("d256x6", "d384x6", "d512x8", "d768x8"); arrow = lambda v: " → ".join(f2(x) + "°" for x in v)
        def rt_ft():                                          # "each step pays more" only while the seed means say so
            v = [g3("ft_", "dip", t_) for t_ in SZT]; st = [v[i_] - v[i_ + 1] for i_ in range(3)]; s57 = fsd("ft_", "dip", "d768x8")
            if st[0] < st[1] < st[2]:
                return f"After the standard fine-tune each step in size pays more than the one before ({arrow(v)}). "
            return (f"After the standard fine-tune the curve reads {arrow(v)}" + (": every step in size pays" if min(st) > 0 else "")
                    + (f", though the two 57 M seeds ({f2(min(s57))} and {f2(max(s57))}°) are further apart than the last step. " if len(s57) > 1 and max(s57) - min(s57) > abs(st[2]) else ". "))
        def rt_tc():                                          # TotalCapture before adaptation, and whether a longer schedule changes the picture
            v = [g3("s6_", "tc", t_) for t_ in SZT]
            l10 = [r for r in seeds("s6_d384x6_noTC_AXdirBER_tok_mounttw10_180k") if done(r)]; l25 = [r for r in seeds("s6_d512x8_noTC_AXdirBER_tok_mounttw10_180k") if done(r)]
            d950 = mval([r for r in seeds("s6_d384x6_noTC_AXdirBE_tok_mounttw10_90k") if done(r)], "tc") - mval([r for r in seeds("s6_d384x6_noTC_AXdirBE_tok_mounttw10_180k") if done(r)], "tc")
            head = (f"On TotalCapture before adaptation the curve flattens at 25 M and the 57 M model is back at the 4.8 M level ({arrow(v)}). " if abs(v[3] - v[0]) < 0.1 and v[2] < v[1]
                    else f"On TotalCapture before adaptation the curve reads {arrow(v)}. ")
            if not (l10 and l25):
                return head + f"All four were trained for 90,000 steps; at 10.7 M on 950 h doubling the schedule was worth {f2(d950)}° on this measure. "
            a_, b_ = mval(l10, "tc"), mval(l25, "tc")
            return (head + "All four were trained for 90,000 steps. "
                    + ("<b>A longer schedule does not explain the flattening:</b> with RoMo, " if max(v[1] - a_, v[2] - b_) < 0.1 else "With RoMo, ")
                    + f"180,000 steps read {f2(a_)}° at 10.7 M and {f2(b_)}° at 25 M against {f2(v[1])}° and {f2(v[2])}° at 90,000 (on 950 h the same doubling was worth {f2(d950)}° at 10.7 M). The 57 M model has not been trained longer. ")
        def rt_jt():
            v = [g3("jt_", "dip", t_) for t_ in SZT]; j57, j25, f57 = fsd("jt_", "dip", "d768x8"), fsd("jt_", "dip", "d512x8"), fsd("ft_", "dip", "d768x8")
            if abs(v[3] - v[2]) >= 0.1:
                return f"Under joint training the curve reads {arrow(v)}."
            d_ = g3("ft_", "dip", "d512x8") - g3("ft_", "dip", "d768x8")
            return (f"Under joint training the curve reads {arrow(v)}: the 57 M model is level with the 25 M one there" + (" (two seeds each)" if len(j57) > 1 and len(j25) > 1 else "")
                    + f"; after the fine-tune it is {f2(abs(d_))}° {'ahead' if d_ > 0 else 'behind'}" + (f" in the mean, with its two seeds {f2(max(f57) - min(f57))}° apart." if len(f57) > 1 else " (one seed)."))
        A("<p class='muted'>The one recipe with a run at every size from 4.8 M to 57 M; " + ("two pretraining seeds at every size" if n57 > 1 else "two pretraining seeds at 4.8 M, 10.7 M and 25 M, one at 57 M") + "; hover a point for all four measures. "
          + ("" if not done(RT("d768x8", "ft_")) else rt_ft() + rt_tc())
          + ("The 57 M joint run is still training." if not done(RT("d768x8", "jt_")) else rt_jt())
          + "</p>")
        DT = lambda tag, pre="s6_": f"{pre}{tag}_noTC_AXdirBE_tok_mounttw10_90k"
        def dpts(fn, pre, sc, what):
            out = []
            for lab_, m_, tag in SZ[1:]:
                rs = [r for r in seeds(fn(tag, pre)) if done(r)]; l = last(fn(tag, pre)) if pre == "s6_" else None
                if rs:
                    out.append((m_, mval(rs, sc), f"{lab_} parameters, {what}\n{quad(rs, sc)}" + (f"\nmean of {len(rs)} seeds" if len(rs) > 1 else "\none seed")))
                elif l and l[4] is not None and l[0] * 3 >= l[1] * 2:
                    out.append((m_, l[4], f"{lab_} parameters, {what}\nstill training: step {l[0]:,} of {l[1]:,}", True))
            return out
        dmk = lambda pre, sc: [z for z in [{"name": "950 h", "long": "measured mix + 10° twist, 950 h", "slot": 1, "pts": dpts(DT, pre, sc, "950 h")},
                                           {"name": "1,908 h", "long": "the same with RoMo added, 1,908 h", "slot": 3, "pts": dpts(RT, pre, sc, "1,908 h")}] if z["pts"]]
        dxt = [(4.78, "4.8"), (10.7, "10.7"), (25.3, "25"), (56.8, "57")]
        A("<div class='grid2'><div><h4>Twice the data, by model size: TotalCapture, not adapted</h4>")
        A(chart_xy(dmk("s6_", "tc"), "parameters, millions (log scale)", "TotalCapture SIP, °", dxt, w=540, right=80))
        A("</div><div><h4>Twice the data, by model size: DIP-IMU test, joint training</h4>")
        A(chart_xy(dmk("jt_", "dip"), "parameters, millions (log scale)", "DIP-IMU test SIP, °", dxt, w=540, right=80))
        A("</div></div>")
        sg = lambda x: ("−" if x < 0 else "") + f2(abs(x))
        gd = lambda pre, sc, tag: (lambda a_, b_: None if not a_ or not b_ else mval(a_, sc) - mval(b_, sc))([r for r in seeds(DT(tag, pre)) if done(r)], [r for r in seeds(RT(tag, pre)) if done(r)])
        apart = lambda pre, sc, tag: (lambda a_, b_: bool(a_ and b_ and len(a_) > 1 and len(b_) > 1 and min(val(r, sc) for r in a_) > max(val(r, sc) for r in b_)))([r for r in seeds(DT(tag, pre)) if done(r)], [r for r in seeds(RT(tag, pre)) if done(r)])
        if gd("jt_", "dip", "d512x8") is not None:
            A("<p class='muted'>The same recipe on 950 h and on 1,908 h (RoMo added), 90,000 steps, seed means. "
              f"What the doubled data is worth, by size: {sg(gd('s6_', 'tc', 'd256x6'))}°, {sg(gd('s6_', 'tc', 'd384x6'))}° and {sg(gd('s6_', 'tc', 'd512x8'))}° on TotalCapture before adaptation at 4.8 M, 10.7 M and 25 M; "
              f"{sg(gd('jt_', 'dip', 'd256x6'))}°, {sg(gd('jt_', 'dip', 'd384x6'))}° and {sg(gd('jt_', 'dip', 'd512x8'))}° on DIP-IMU test under joint training (a minus sign means the larger set is behind). "
              + ("<b>Under joint training the added data pays at 25 M and not below it</b>: there the two seeds on 1,908 h are both under the two on 950 h. " if apart("jt_", "dip", "d512x8") and not apart("jt_", "dip", "d384x6") else "")
              + ("On TotalCapture the seed ranges are apart at 25 M as well. " if apart("s6_", "tc", "d512x8") else "")
              + ((lambda na, nb: f"At 57 M the same comparison reads {sg(gd('s6_', 'tc', 'd768x8'))}° on TotalCapture and {sg(gd('jt_', 'dip', 'd768x8'))}° under joint training, from {na} seed{'s' if na > 1 else ''} on 950 h and {nb} on 1,908 h"
                                  + ("; a second 950 h seed is training. " if na == 1 else ". "))(len([r for r in seeds(DT("d768x8", "jt_")) if done(r)]), len([r for r in seeds(RT("d768x8", "jt_")) if done(r)])) if gd("jt_", "dip", "d768x8") is not None else "")
              + ("The 57 M model exists on 1,908 h only; its 950 h run is training.</p>" if not done(DT("d768x8")) else "</p>"))

    rows = []
    for n, m, t in SZ:
        ra, rm = arm(t, False), arm(t, True)
        if not (last(ra) or last(rm)):
            continue
        def c(r, fb=None):
            if done(r):
                return quad(seeds(r), "tc")
            l = last(r)
            if fb and done(fb):
                return quad(fb, "tc") + " <span class='muted'>(30,000 steps; 90,000-step run at step " + (f"{l[0]:,}" if l else "0") + ")</span>"
            return chip("run", f"step {l[0]:,}") if l else chip("wait", "queued")
        fa = "s6_d256x6_noTC" if t == "d256x6" else None; va = mval(seeds(ra), "tc") if done(ra) else (val(fa, "tc") if fa else None); vm = mval(seeds(rm), "tc") if done(rm) else None
        ma = mval(seeds(ra), "tc", "mesh_cm") if done(ra) else (val(fa, "tc", "mesh_cm") if fa else None); mm = mval(seeds(rm), "tc", "mesh_cm") if done(rm) else None
        rows.append([n, c(ra, fa), c(rm), "–" if va is None or vm is None else f"{vm - va:+.2f}", "–" if ma is None or mm is None else f"{mm - ma:+.2f}"])
    A("<h4>TotalCapture, not adapted: SIP ° / angular ° / position cm / mesh cm</h4>")
    A(table(["model", "AMASS, 48 h", "918 h with tokens", "SIP difference °", "mesh difference cm"], rows, num=(3, 4)))
    rows = []
    for n, m, t in SZ:
        cells = []
        for pre in ("ft", "jt"):
            for mix in (False, True):
                r = arm(t, mix, pre); l = last(r)
                cells.append(quad(seeds(r)) if done(r) else (chip("run", f"step {l[0]:,}") if l else chip("wait", "queued")))
        if any(done(arm(t, mix, pre)) for pre in ("ft", "jt") for mix in (False, True)):
            rows.append([n] + cells)
    A("<h4>DIP-IMU test after adaptation: SIP ° / angular ° / position cm / mesh cm</h4>")
    A(table(["model", "AMASS, fine-tuned", "918 h, fine-tuned", "AMASS, joint training", "918 h, joint training"], rows))
    A("<p>Under the standard fine-tune the two are level at every size: what separates them on TotalCapture does not survive rewriting the model on DIP-IMU train. "
      "Joint training keeps TotalCapture usable and shows a difference, but it flatters the 918 h models in SIP: they already had dataset vectors, while the AMASS models have to learn them during the short joint phase. "
      "A control with vectors on both sides from the first step put the data effect on DIP-IMU test at about 0.4° and 0.2 cm at 4.8 M. "
      "The 4.8 M rows are means of two seeds a side; the other sizes are one run each.</p>")

    # ---------------- model types
    A("<h2>Model types</h2>")
    A("<p>Asked on 1 December: are TransPose's intermediate joint positions and PIP's velocities needed, and how does an LSTM compare? "
      "All at about 4.8 M parameters on AMASS, 30,000 steps, same fine-tune. The band is the range of three training seeds of the reference.</p>")
    mt = [("Direct transformer (reference, seed mean)", ref_mean, REF, True), ("Positions predicted part-way and fed forward", val("ft_a6_tf_e2e"), ["ft_a6_tf_e2e"]),
          ("Input noise 0.03", val("ft_a6_tf_noise0.03"), ["ft_a6_tf_noise0.03"]), ("Positions, velocities, contacts as targets", val("ft_a6_tf_auxposvel"), ["ft_a6_tf_auxposvel"]),
          ("Positions as a second output", val("ft_a6_tf_auxpos"), ["ft_a6_tf_auxpos"]), ("Input noise 0.1", val("ft_a6_tf_noise0.1"), ["ft_a6_tf_noise0.1"]),
          ("Three separately trained stages", val("ft_a6_tf_casc"), ["ft_a6_tf_casc"]), ("Bidirectional LSTM", val("ft_a6_lstm_h344"), ["ft_a6_lstm_h344"]),
          ("Causal transformer (no look-ahead)", val("ft_a6_tf_causal"), ["ft_a6_tf_causal"]), ("LSTM at the transformer's learning rate", val("ft_a6_lstm_h344_lr3e-4"), ["ft_a6_lstm_h344_lr3e-4"]),
          ("TransPose's LSTM cascade as published (3.5 M)", val("ft_a6_tp_lstm"), ["ft_a6_tp_lstm"])]
    mt = [m for m in mt if m[1] is not None]
    A(chart_dots([(m[0], m[1], f"{m[0]}\nSIP {f2(m[1])}°, angular {f2(mval(m[2], 'dip', 'ang'))}°\nposition {f2(mval(m[2], 'dip', 'pos_cm'))} cm, mesh {f2(mval(m[2], 'dip', 'mesh_cm'))} cm", len(m) > 3) for m in mt],
                 "DIP-IMU test SIP after fine-tune, °", band=(min(ref), max(ref), "seed range"), lo=12.6, hi=15.0))
    A("<ul><li><b>Intermediate positions are not needed.</b> Predicted part-way, added as a second output, or with velocities and contacts, the model lands inside or next to the seed range; as separately trained stages it is worse, because later stages learn to trust positions the earlier stage cannot deliver.</li>"
      "<li><b>LSTMs are less accurate at equal size and do not scale.</b> Their one advantage is smoothness (about half the jitter on TotalCapture).</li>"
      f"<li><b>Smoothness can be bought on the transformer:</b> Hann-weighting the overlapping windows at inference lowers jitter at no cost; input noise 0.03 lowers it by about a fifth for 0.1 cm; noise 0.1 reaches the LSTM's level for about 0.35° SIP.</li>"
      "<li><b>Seeing the future is worth about 1°.</b></li></ul>")
    A("<details><summary>Table: all model-type runs</summary>" + table(["model", "DIP-IMU before adaptation", "TotalCapture", "TotalCapture jitter", "DIP-IMU test, fine-tuned"],
      [[m[0], quad([r.replace("ft_", "s6_") if r.startswith("ft_d") else r.replace("ft_", "") for r in m[2]][:1] if m[2] != REF else ["s6_d256x6", "s6_d256x6_s2", "s6_d256x6_s3"], "dip"),
        quad([r.replace("ft_", "") for r in m[2]][:1] if m[2] != REF else ["s6_d256x6", "s6_d256x6_s2", "s6_d256x6_s3"], "tc"),
        f2(mval([r.replace("ft_", "") for r in m[2]][:1] if m[2] != REF else ["s6_d256x6", "s6_d256x6_s2", "s6_d256x6_s3"], "tc", "jitter"), 1), f"<b>{quad(m[2])}</b>"] for m in mt], num=(3,)) +
      "<p class='muted'>SIP ° / angular ° / position cm / mesh cm. TotalCapture's motions are in AMASS for these runs.</p></details>")

    # ---------------- online version of the 918 h recipe
    ON = "d256x6_noTC_ANBE_tok_causal_90k"
    if done("s6_" + ON):
        OFF = "d256x6_noTC_ANBE_tok_90k"; jit = lambda runs, s: f2(mval([r for r in runs if done(r)], s, "jitter"), 1)
        ns = lambda z: f" ({len(z)} seeds)" if len(z) > 1 else ""; C = "d256x6_noTC_causal_90k"
        A("<h3>The online version of the 918 h recipe</h3>")
        A("<p>TransPose and PIP run online. The same 4.8 M model, data, tokens and 90,000 steps, but with a causal transformer: every frame is predicted from the past only.</p>")
        rows = [["offline, 918 h, up to 2 s of future (2 seeds)", cell(seeds("s6_" + OFF), "tc"), jit(seeds("s6_" + OFF), "tc"), cell(seeds("ft_" + OFF)), cell(seeds("jt_" + OFF), bold=True), cell(seeds("jt_" + OFF), "tc"), jit(seeds("jt_" + OFF), "tc")],
                ["online, 918 h, past only" + ns(seeds("s6_" + ON)), cell(seeds("s6_" + ON), "tc"), jit(seeds("s6_" + ON), "tc"), cell(seeds("ft_" + ON)), cell(seeds("jt_" + ON), bold=True), cell(seeds("jt_" + ON), "tc"), jit(seeds("jt_" + ON), "tc")]]
        if last("s6_d256x6_noTC_causal_90k"):
            rows.append(["online, AMASS only (control)" + ns(seeds("s6_" + C)), cell(seeds("s6_" + C), "tc"), jit(seeds("s6_" + C), "tc"), cell(seeds("ft_" + C)), cell(seeds("jt_" + C), bold=True), cell(seeds("jt_" + C), "tc"), jit(seeds("jt_" + C), "tc")])
        if last("s6_d384x6_noTC_ANBE_tok_causal_90k"):
            C2 = "d384x6_noTC_ANBE_tok_causal_90k"
            rows.append(["online, 918 h, 10.7 M model" + ns(seeds("s6_" + C2)), cell(seeds("s6_" + C2), "tc"), jit(seeds("s6_" + C2), "tc"), cell(seeds("ft_" + C2)), cell(seeds("jt_" + C2), bold=True), cell(seeds("jt_" + C2), "tc"), jit(seeds("jt_" + C2), "tc")])
        for lab, CX in (("online, measured mix (950 h; started 8 December)", "d256x6_noTC_AXdirBE_tok_causal_90k"), ("online, measured mix + 10° twist", "d256x6_noTC_AXdirBE_tok_causal_mounttw10_90k"),
                        ("online, measured mix + 10° twist, 10.7 M model", "d384x6_noTC_AXdirBE_tok_causal_mounttw10_90k"),
                        ("online, measured mix + 10° twist, 25 M model", "d512x8_noTC_AXdirBE_tok_causal_mounttw10_90k")):
            if last("s6_" + CX):
                rows.append([lab + ns([r for r in seeds("s6_" + CX) if done(r)]), cell(seeds("s6_" + CX), "tc"), jit(seeds("s6_" + CX), "tc"), cell(seeds("ft_" + CX)), cell(seeds("jt_" + CX), bold=True), cell(seeds("jt_" + CX), "tc"), jit(seeds("jt_" + CX), "tc")])
        A(table(["4.8 M model unless noted, 90,000 steps", "TotalCapture, not adapted", "jitter", "DIP-IMU test, fine-tuned", "DIP-IMU test, joint", "TotalCapture after joint", "jitter"], rows, num=(2, 6)))
        OSZ = [("4.8 M", 4.78, "d256x6"), ("10.7 M", 10.7, "d384x6"), ("25 M", 25.3, "d512x8")]
        def opts(fmt, pre, sc):
            out = []
            for lab_, par, n_ in OSZ:
                rs = [r for r in seeds(pre + fmt.format(n=n_)) if done(r)]
                if rs:
                    out.append((par, mval(rs, sc), f"{lab_}\n{quad(rs, sc)}" + (f"\nmean of {len(rs)} seeds" if len(rs) > 1 else "\none seed")))
            return out
        omk = lambda pre, sc: [z for z in [
            {"name": "918 h, online", "long": "online, four-set mix with synthetic Nymeria sensors (918 h)", "slot": 1, "pts": opts("{n}_noTC_ANBE_tok_causal_90k", pre, sc)},
            {"name": "measured + twist", "long": "online, measured mix + 10° twist (950 h)", "slot": 3, "pts": opts("{n}_noTC_AXdirBE_tok_causal_mounttw10_90k", pre, sc)},
            {"name": "offline", "long": "the same recipe offline (up to 2 s of future)", "slot": 3, "dash": True, "pts": opts("{n}_noTC_AXdirBE_tok_mounttw10_90k", pre, sc)}] if z["pts"]]
        opx = [(4.78, "4.8"), (10.7, "10.7"), (25.3, "25")]
        A("<div class='grid2'><div><h4>Online models against size: TotalCapture, not adapted</h4>")
        A(chart_xy(omk("s6_", "tc"), "parameters, millions (log scale)", "TotalCapture SIP, °", opx, w=540, right=118))
        A("</div><div><h4>Online models against size: DIP-IMU test, joint training</h4>")
        A(chart_xy(omk("jt_", "dip"), "parameters, millions (log scale)", "DIP-IMU test SIP, °", opx, w=540, right=118))
        A("</div></div>")
        A("<p class='muted'>Past-only (online) models at 90,000 steps, seed means; hover a point for all four measures and the number of seeds. Blue is the mix with synthetic Nymeria sensors, aqua the measured mix with the 10° twist, "
          "and the dashed line the same recipe with up to two seconds of future, for the cost of running online. Joint training is shown because it is the steadier protocol for the online models (seeds of one recipe 0.0–0.2° apart, against up to 0.5° after the fine-tune).</p>")
        if done("jt_" + ON):
            d = lambda k, s="dip": f2(mval(seeds("jt_" + ON), s, k) - mval(seeds("jt_" + OFF), s, k))
            each = lambda z, s="dip": " and ".join(f2(val(r, s)) for r in z)
            A(f"<p>SIP ° / angular ° / position cm / mesh cm; rows with more than one finished seed are means. Giving up the future costs {f2(mval(seeds('s6_' + ON), 'tc') - mval(seeds('s6_' + OFF), 'tc'))}° SIP on held-out TotalCapture before adaptation and, after joint training, "
              f"{d('sip')}° and {d('pos_cm')} cm on DIP-IMU test and {d('sip', 'tc')}° on TotalCapture. The online output is also about twice as jittery. "
              f"For orientation only, since the pipelines differ: TransPose reports about 16.7° / 8.9° / 6.0 cm and PIP about 15.0° / 8.7° / 5.0 cm on DIP-IMU test (SIP / angular / position), both online and both far smoother than this model. "
              + ("An AMASS-only online model at the same schedule is training, to separate the data from the schedule in the online setting.</p>" if not done("s6_d256x6_noTC_causal_90k") else
                 f"The same online model trained on AMASS alone scores {quad(seeds('s6_' + C), 'tc')} on TotalCapture before adaptation ({each(seeds('s6_' + C), 'tc')}° by seed, against {each(seeds('s6_' + ON), 'tc')}° for the mix), "
                 f"so the 918 h mix is worth {f2(mval(seeds('s6_' + C), 'tc') - mval(seeds('s6_' + ON), 'tc'))}° to the online model, more than the {f2(a90 - m90)}° it is worth offline. "
                 + ("Its adaptation runs are in progress.</p>" if not done("ft_" + C) else
                    f"After the standard fine-tune the mix is ahead by {f2(mval(seeds('ft_' + C)) - mval(seeds('ft_' + ON)))}° on DIP-IMU test, but the seeds of the two sides meet ({each(seeds('ft_' + C))}° against {each(seeds('ft_' + ON))}°): as offline, the fine-tune hides most of the gain. "
                    + ("</p>" if not done("jt_" + C) else f"Under joint training it is ahead by {f2(mval(seeds('jt_' + C)) - mval(seeds('jt_' + ON)))}° ({each(seeds('jt_' + C))}° against {each(seeds('jt_' + ON))}°) and keeps its lead on TotalCapture.</p>"))))

        CXT, CXN = "d256x6_noTC_AXdirBE_tok_causal_mounttw10_90k", "d256x6_noTC_AXdirBE_tok_causal_90k"
        if done("s6_" + CXT):
            OM = "s6_d256x6_noTC_ANBE_tok_causal_mount_90k"
            T6, TF, TJ = seeds("s6_" + CXT), seeds("ft_" + CXT), seeds("jt_" + CXT)
            A(f"<p><b>Online, with the measured mix (8 December):</b> trained with the 10° twist, the online 4.8 M model reaches {quad(T6, 'tc')} on TotalCapture before adaptation, against {quad(seeds('s6_' + ON), 'tc')} for the online 918 h mix"
              + ("" if not done(OM) else f" and {quad(OM, 'tc')} for that mix with mounting rotations")
              + ". "
              + ("" if not done("ft_" + CXT) else f"Fine-tuned: {quad(TF)} on DIP-IMU test against {quad(seeds('ft_' + ON))}. ")
              + ("" if not done("jt_" + CXT) else f"Joint training: {quad(TJ)} (TotalCapture {f2(mval(TJ, 'tc'))}°) against {quad(seeds('jt_' + ON))} ({f2(mval(seeds('jt_' + ON), 'tc'))}°; its two seeds read {' and '.join(f2(val(r)) for r in seeds('jt_' + ON))}°). ")
              + ("The online model without the twist, which separates the twist from the measured data, is still training. " if not done("s6_" + CXN) else
                 f"Without the twist the online measured mix reaches {quad('s6_' + CXN, 'tc')}: on TotalCapture the measured data is worth {f2(mval(seeds('s6_' + ON), 'tc') - val('s6_' + CXN, 'tc'))}° to the online model and the twist {f2(val('s6_' + CXN, 'tc') - mval(T6, 'tc'))}°. ")
              + ("One pretraining seed for each new model; a second seed of the twist model is training, and adapted scores should be read with that in mind (0.2–0.4° between pretraining seeds)." if len(T6) < 2 else "Two seeds for the twist model.")
              + "</p>")
            # the same comparison at 10.7 M, by seed: the 918 h mix's two pretraining seeds end 0.5° apart after the fine-tune
            C2, X2 = "d384x6_noTC_ANBE_tok_causal_90k", "d384x6_noTC_AXdirBE_tok_causal_mounttw10_90k"
            if done("ft_" + C2) and done("ft_" + X2):
                e = lambda z, s="dip": " and ".join(f2(val(r, s)) for r in z); sp = lambda z: max(val(r) for r in z) - min(val(r) for r in z)
                o6, oF, oJ = seeds("s6_" + C2), seeds("ft_" + C2), seeds("jt_" + C2); x6, xF, xJ = seeds("s6_" + X2), seeds("ft_" + X2), seeds("jt_" + X2)
                A(f"<p><b>Online at 10.7 M:</b> the measured mix with the twist reaches {f2(mval(x6, 'tc'))}° on TotalCapture before adaptation against {f2(mval(o6, 'tc'))}° for the online 918 h mix "
                  f"({e(x6, 'tc')}° against {e(o6, 'tc')}° by seed), a gain of {f2(mval(o6, 'tc') - mval(x6, 'tc'))}°. Fine-tuned it is at {f2(mval(xF))}° against {f2(mval(oF))}° on DIP-IMU test ({e(xF)}° against {e(oF)}°)"
                  + (f"; the 918 h mix's seeds end {f2(sp(oF))}° apart after the fine-tune, so the size of that gain is known only roughly" if len(oF) > 1 and sp(oF) > 0.3 else "") + ". "
                  + ("" if not (done("jt_" + C2) and done("jt_" + X2)) else
                     f"Joint training: {f2(mval(xJ))}° against {f2(mval(oJ))}° ({e(xJ)}° against {e(oJ)}°), TotalCapture afterwards {f2(mval(xJ, 'tc'))}° against {f2(mval(oJ, 'tc'))}°"
                     + ("" if len(oJ) > 1 else "; one finished joint seed for the 918 h mix") + "."
                     + (f" Under joint training the nearest seeds of the two sides are {f2(min(val(r) for r in oJ) - max(val(r) for r in xJ))}° apart, so there the gain is established."
                        if len(oJ) > 1 and len(xJ) > 1 and min(val(r) for r in oJ) - max(val(r) for r in xJ) > 0.2 else ""))
                  + "</p>")

    # ---------------- adaptation
    A("<h2>Adapting to DIP-IMU: fine-tune or joint training</h2>")
    A("<p>DIP-IMU's labels follow a different convention from AMASS's (upper arms 20–30° apart), so some adaptation is needed. "
      "The standard recipe fine-tunes the whole model on DIP-IMU train. The alternative, which PIP also uses, treats DIP-IMU train as one more dataset with its own vector and continues training on everything together.</p>")
    rows = [["AMASS, 48 h", "fine-tune", quad(REF), f2(mval(["ft_d256x6_noTC"], "tc"), 1)], ["AMASS, 48 h", "joint training", f"<b>{quad(JT_A)}</b>", f2(val("jt_d256x6_noTC", "tc"), 1)],
            ["918 h with tokens", "fine-tune", quad(FT_M), f2(mval(FT_M, "tc"), 1)], ["918 h with tokens", "joint training", f"<b>{quad(JT_M)}</b>", f2(mval(JT_M, "tc"), 1)]]
    A(table(["pretraining data", "adapted by", "DIP-IMU test: SIP ° / angular ° / position cm / mesh cm", "TotalCapture SIP ° afterwards"], rows, num=(3,)))
    A("<p>Joint training matches the fine-tune in SIP for the AMASS model and beats it on the other metrics; for the 918 h model it is better on all four. "
      "In both cases the model stays usable on TotalCapture, where a fine-tuned model collapses to 27–28°. Seed means over the finished runs.</p>")

    # ---------------- running
    A("<h2>Running now</h2>")
    run = [(r, last(r)) for r in sorted(R) if not done(r) and last(r)]
    A(table(["run", "progress", "AMASS validation °", "DIP-IMU SIP °", "TotalCapture SIP °"],
            [[f"<span class='mono'>{esc(r)}</span>", f"step {l[0]:,} of {l[1]:,}", f2(l[2]), f2(l[3]), f2(l[4])] for r, l in run], num=(2, 3, 4)) if run else "<p>Nothing is training.</p>")
    A("<p class='muted'>All training is on fig3, cards 1 to 5. Each pretraining run is followed by its fine-tune and its joint training. "
      "New since 4 December: the 918 h recipe trained with random mounting rotations of the sensors, second seeds of the 421 h rung and of the single additions, 10.7 M and 25 M models on the five-set mix with RoMo, online models (AMASS only at 4.8 M, 918 h at 10.7 M), and AMASS with 15 h and 56 h of Nymeria (how few hours of a second source carry the gain).</p>")

    # ---------------- setting
    A("""<h2>Setting and caveats</h2>
<ul>
<li><b>Sensors and input:</b> six IMUs at TransPose's vertex and joint positions; accelerations and orientations of the five leaf sensors relative to the pelvis, 72 numbers per frame at 60 Hz. Output: rotations of 15 joints relative to the root.</li>
<li><b>Model:</b> a bidirectional transformer over 120-frame windows (2 s), overlapping windows averaged. Offline; TransPose and PIP report online numbers.</li>
<li><b>Training data:</b> AMASS 49 h, Nymeria 232 h, BONES-SEED 141 h, Embody 3D 497 h, RoMo 958 h (clips shorter than one 2 s window are not used), all with synthetic sensors computed from the poses. Each added set's labels are aligned to AMASS's convention by a constant per joint.</li>
<li><b>Test sets:</b> DIP-IMU test (18 sequences, 0.24 h; its labels come from a 17-sensor optimisation, not optical capture) and TotalCapture (45 takes, 0.82 h, optical labels).</li>
<li><b>One run each</b> unless a row says seed mean. TotalCapture and DIP-IMU have no root translation in the files used here, so global translation is not scored.</li>
</ul>
<p class="muted">Source: <code>autoresearch/SIX_IMU_SCALING.md</code> and <code>scripts/3. Evaluation/six_report.py</code> on branch <code>newdata</code>.</p>
</div>
<div id="tip" hidden></div>
<script>
(function(){var t=document.getElementById('tip');function show(e){var el=e.target.closest('[data-tip]');if(!el){t.hidden=true;return}
t.textContent=el.getAttribute('data-tip');t.hidden=false;var r=el.getBoundingClientRect(),w=t.offsetWidth,h=t.offsetHeight;
var x=Math.min(Math.max(8,r.left+r.width/2-w/2),window.innerWidth-w-8),y=r.top-h-10;if(y<8)y=r.bottom+10;t.style.left=x+'px';t.style.top=y+'px'}
document.addEventListener('pointerover',show);document.addEventListener('focusin',show);
document.addEventListener('pointerout',function(e){if(e.target.closest&&e.target.closest('[data-tip]'))t.hidden=true});
document.addEventListener('focusout',function(){t.hidden=true});window.addEventListener('scroll',function(){t.hidden=true},{passive:true})})();
</script>
</body>
</html>""")
    out = Path(os.environ.get("SIX_REPORT_OUT") or REPO / "autoresearch/six_imu_report.html"); out.write_text("\n".join(P)); print("wrote", out, len("\n".join(P)), "bytes")


if __name__ == "__main__":
    build()
