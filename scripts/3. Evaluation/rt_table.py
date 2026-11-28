r"""Markdown tables for the reward-tuning study, straight from the eval_reward_tune.py json files (no hand copying).

  python rt_table.py <dir with eval_*.json> "<row label>=<model name in the json>" ... [--base <model name>]
A model name may carry the step suffix the evaluator used ("pck_rl_do", "pck_rl_do@2000"); every json in the directory
is searched.  Per row: joint error (cm) for 1 / 2 / 3 devices on DIP-IMU test and on the IMUPoser report participants,
SIP (deg), then for ONE device on the report participants: jitter, motion (predicted / labelled joint speed) and the
sensor mismatch (deg).  With --base the change of the one-device joint error against that row is added.
With --combo <name> (e.g. lw_rp_h) every column is that one device combination instead of the averages."""
import argparse, json, glob, os
from imuposer.config import amass_combos


def by_devices(per, q):
    out = []
    for k in (1, 2, 3):
        cs = [c for c in per if len(amass_combos[c]) == k]; out.append(sum(per[c][q] for c in cs) / len(cs))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("rows", nargs="+"); ap.add_argument("--base", default="")
    ap.add_argument("--files", default="dip_test,imuposer_test8"); ap.add_argument("--combo", default=""); a = ap.parse_args(); files = a.files.split(","); R = {}
    for f in sorted(glob.glob(os.path.join(a.dir, "eval_*.json")), key=os.path.getmtime):
        try: d = json.load(open(f))
        except Exception: continue
        for fn, models in d.items():
            for name, per in models.items(): R.setdefault(name, {})[fn] = per
    f3 = lambda v: " · ".join(f"{x:.2f}" for x in v); f1 = lambda v: " · ".join(f"{x:.1f}" for x in v)
    if a.combo:                                        # one device combination
        c = a.combo; b = {fn: R[a.base][fn][c]["je"] for fn in files} if a.base and a.base in R else None
        print(f"| run ({c}) | DIP joint cm | DIP SIP | report joint cm | report SIP | jitter | motion | sensor mismatch |" + (" Δ joint cm, DIP / report |" if b else ""))
        print("|---|---|---|---|---|---|---|---|" + ("---|" if b else ""))
        for kv in a.rows:
            label, name = kv.split("=", 1)
            if name not in R or any(fn not in R[name] for fn in files): print(f"| {label} | not finished | | | | | | |" + (" |" if b else "")); continue
            d, t = R[name][files[0]][c], R[name][files[1]][c]
            row = f"| {label} | {d['je']:.2f} | {d['sip']:.1f} | {t['je']:.2f} | {t['sip']:.1f} | {t['jit']:.2f} | {t['motion']:.2f} | {t['imu']:.1f} |"
            if b: row += f" {d['je'] - b[files[0]]:+.2f} / {t['je'] - b[files[1]]:+.2f} |"
            print(row)
        return
    b = {fn: by_devices(R[a.base][fn], "je")[0] for fn in files} if a.base and a.base in R else None
    print("| run | DIP joint cm (1 · 2 · 3) | report joint cm (1 · 2 · 3) | DIP SIP | report SIP | jitter | motion | sensor mismatch |" + (" Δ one device, DIP / report |" if b else ""))
    print("|---|---|---|---|---|---|---|---|" + ("---|" if b else ""))
    for kv in a.rows:
        label, name = kv.split("=", 1)
        if name not in R or any(fn not in R[name] for fn in files): print(f"| {label} | not finished | | | | | | |" + (" |" if b else "")); continue
        d, t = R[name][files[0]], R[name][files[1]]; je_d, je_t = by_devices(d, "je"), by_devices(t, "je")
        row = f"| {label} | {f3(je_d)} | {f3(je_t)} | {f1(by_devices(d, 'sip'))} | {f1(by_devices(t, 'sip'))} | {by_devices(t, 'jit')[0]:.2f} | {by_devices(t, 'motion')[0]:.2f} | {by_devices(t, 'imu')[0]:.1f} |"
        if b: row += f" {je_d[0] - b[files[0]]:+.2f} / {je_t[0] - b[files[1]]:+.2f} |"
        print(row)


if __name__ == "__main__":
    main()
