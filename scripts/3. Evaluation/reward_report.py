"""Results page of the reward-tuning study (REINFORCE, arXiv 2302.08242, on IMUPoser with 1-3 devices): static HTML built from
autoresearch/REWARD_TUNING.md, which stays the single source of the numbers. No libraries, no build step.

  python "scripts/3. Evaluation/reward_report.py"      writes autoresearch/reward_tuning_report.html

The page uses the style block of the 6-IMU page (autoresearch/six_imu_report.html), so build that one first if it is missing.
Markdown subset handled: #/##/### headings, paragraphs, nested "-" and "1." lists (continuation lines indented by the marker
width), pipe tables, **bold**, *italic*, `code`."""
import datetime, html, re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "autoresearch/REWARD_TUNING.md"; OUT = REPO / "autoresearch/reward_tuning_report.html"
ITEM = re.compile(r"^(- |\d+\. )(.*)")


def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    return re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])", r"<i>\1</i>", t)


def slug(t): return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", t.lower())).strip("-")[:48]


def blocks(lines, heads=None):
    """Markdown lines -> list of HTML strings. heads collects (level, text, id) of the headings met."""
    out = []; i = 0; n = len(lines)
    while i < n:
        ln = lines[i]
        if not ln.strip():
            i += 1; continue
        m = re.match(r"^(#{1,3}) (.*)", ln)
        if m:
            lvl = len(m.group(1)); text = m.group(2).strip(); sid = slug(text)
            if heads is not None:
                heads.append((lvl, text, sid))
            out.append((lvl, text, sid)); i += 1; continue
        if ln.startswith("|"):
            rows = []
            while i < n and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            head, body = rows[0], [r for r in rows[1:] if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
            th = "".join(f"<th>{inline(c)}</th>" for c in head)
            cell = lambda j, c: inline(c) if j == 0 or len(c) > 30 else f"<span class='nw'>{inline(c)}</span>"       # short value cells stay on one line
            tb = "".join("<tr>" + "".join(f"<td>{cell(j, c)}</td>" for j, c in enumerate(r + [""] * (len(head) - len(r)))) + "</tr>" for r in body)
            out.append(f"<div class='tablewrap'><table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div>"); continue
        m = ITEM.match(ln)
        if m:
            tag = "ol" if m.group(1)[0].isdigit() else "ul"; items = []
            while i < n:
                m = ITEM.match(lines[i])
                if not m or ("ol" if m.group(1)[0].isdigit() else "ul") != tag:
                    break
                w = len(m.group(1)); body = [m.group(2)]; i += 1
                while i < n and (not lines[i].strip() or lines[i].startswith(" " * w)):
                    if not lines[i].strip() and not (i + 1 < n and lines[i + 1].startswith(" " * w)):      # blank line that ends the item
                        break
                    body.append(lines[i][w:] if lines[i].strip() else ""); i += 1
                inner = blocks(body)
                if len(inner) == 1 and inner[0].startswith("<p>"):
                    inner = [inner[0][3:-4]]
                items.append("<li>" + "".join(inner) + "</li>")
                while i < n and not lines[i].strip() and i + 1 < n and ITEM.match(lines[i + 1]):          # blank line between items
                    i += 1
            out.append(f"<{tag}>" + "".join(items) + f"</{tag}>"); continue
        para = []
        while i < n and lines[i].strip() and not lines[i].startswith(("|", "#")) and not ITEM.match(lines[i]):
            para.append(lines[i].strip()); i += 1
        out.append("<p>" + inline(" ".join(para)) + "</p>")
    return out


def build():
    md = SRC.read_text().splitlines(); now = datetime.datetime.now().strftime("%-d %B %Y, %H:%M ET")
    six = (REPO / "autoresearch/six_imu_report.html").read_text(); style = six[six.index("<link rel=\"stylesheet\""):six.index("</style>") + 8]
    parts = blocks(md); title = next(p for p in parts if isinstance(p, tuple) and p[0] == 1)[1]
    # split into the intro (before the first ##) and the ## sections
    intro, secs = [], []
    for p in parts:
        if isinstance(p, tuple) and p[0] == 1:
            continue
        if isinstance(p, tuple) and p[0] == 2:
            secs.append([p, []])
        elif secs:
            secs[-1][1].append(f"<h3 id='{p[2]}'>{inline(p[1])}</h3>" if isinstance(p, tuple) else p)
        else:
            intro.append(p)
    P = []; A = P.append
    A("<title>Reward Tuning Study</title>\n<meta name=\"claude:viewport-fit-sides\" content=\"cover\">\n" + style)
    A("<style>.toc{columns:2 280px;font-size:.9rem;padding-left:1.2em;max-width:none} .toc li{break-inside:avoid} .toc a,.wrap p a{color:var(--accent)}"
      " .headline ul{max-width:none} section{scroll-margin-top:12px} td:first-child{white-space:normal;min-width:220px} table{min-width:560px}</style>")
    A("<div class='wrap'>")
    A(f"<div class='eyebrow'>IMUPoser · 1–3 devices · REINFORCE reward tuning (arXiv 2302.08242) · study closed 29 November 2026 · page generated {now}</div>")
    A("<h1>Does tuning a trained pose model with task rewards help sparse-IMU pose estimation?</h1>")
    A("".join(intro))
    A("""<div class="headline"><div class="eyebrow">the answer in three lines</div>
<p class="big">REINFORCE adds something only where an ordinary loss has no gradient to follow. The term that moves accuracy is the label-free IMU-consistency score, and it works better as a plain loss.</p>
<ul>
<li><b>REINFORCE against the same term as a loss</b> (one combination, <code>lw_rp_h</code>, joint error on DIP / the IMUPoser report participants, three seeds each): thresholded reward 9.92 / 9.41 cm against 10.45 / 10.15 cm for its smooth stand-in as a loss; −joint error 9.95 / 9.97 against 10.43 / 10.16 cm; IMU consistency the other way round, loss 9.74 / 8.91 against REINFORCE 10.60 / 9.21 cm.</li>
<li><b>Which reward helps:</b> label rewards are worth 0.1–1 cm. IMU consistency, which needs no labels, gave the largest gains on the study's own models (one device, all-combination generative model: 15.1 → 12.5 cm on DIP, 15.0 → 9.7 cm on the IMUPoser recordings) — and did not carry to the campaign's ensemble (12.38 → 13.09° SIP on the report participants; not adopted).</li>
<li><b>Calibration and drift:</b> tuning on uncalibrated input makes the model calibration-free, by REINFORCE and by the loss equally. The physics-tracking reward was not reached.</li>
</ul></div>""")
    A("<p class='muted'>Everything below is the study's results document (<code>autoresearch/REWARD_TUNING.md</code> on branch <code>newdata</code>), rendered as it stands; every number is from a completed run unless the text says otherwise. Joint error in cm and SIP in degrees, lower is better.</p>")
    A("<ul class='toc'>" + "".join(f"<li><a href='#{h[2]}'>{inline(h[1])}</a></li>" for h, _ in secs) + "</ul>")
    for h, body in secs:
        inner = "".join(body)
        if h[1].lower().startswith("appendix"):
            A(f"<section id='{h[2]}'><details><summary>{inline(h[1])}</summary>{inner}</details></section>")
        else:
            A(f"<section id='{h[2]}'><h2>{inline(h[1])}</h2>{inner}</section>")
    A("</div>")
    OUT.write_text("\n".join(P)); print("wrote", OUT, len("\n".join(P)), "bytes;", len(secs), "sections,", sum(b.count("<table>") for _, body in secs for b in body), "tables,", sum(b.count("<li>") for _, body in secs for b in body), "list items")


if __name__ == "__main__":
    build()
