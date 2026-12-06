"""Public Xsens recordings (MVNX files: AnDy, Emokine, UNIPD-BPE, Virginia Tech Natural Motion, ...) as 6-IMU training data
with the suit's MEASURED trackers, in the same way as Nymeria's (nymeria_xsens_convert.py, labels `dir`):

  sensors  tracker orientation times one constant per tracker and recording (fitted against the label bones), free
           acceleration averaged over the samples of one 60 fps frame; packet-loss gaps repaired first.
  labels   every SMPL joint turns as its Xsens segment does from the T-pose, times one constant per joint that puts it on
           the convention of Nymeria's SMPL fit.  These recordings have no SMPL fit of their own, so the constants are
           the mean over Nymeria sequences (`consts`), the same for every recording here; hands are left at rest and the
           body shape is the mean shape.  --label_fix then brings them to the AMASS convention like the Nymeria sets.

  python xsens_mvnx_convert.py consts  --raw <nymeria_real dir> --out <json> [--every 5]
  python xsens_mvnx_convert.py convert --src <zip or folder with .mvnx> --name <set name> --out <six60 dir> --const <json>
                                       [--label_fix <json>] [--part i/n] [--device cpu]
Writes <out>/xsens_<name>/<recording>.pt (acc, ori, pose, tran, shape, names, fps) and <out>/xsens_<name>/_stats/<recording>.json."""
import argparse, io, json, os, sys, time, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nymeria_xsens_convert as C                                # noqa: E402
P, M = C.P, C.M

SEGMENTS = ["Pelvis", "L5", "L3", "T12", "T8", "Neck", "Head", "RightShoulder", "RightUpperArm", "RightForeArm", "RightHand", "LeftShoulder", "LeftUpperArm",
            "LeftForeArm", "LeftHand", "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToe", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToe"]
SIX = ["LeftForeArm", "RightForeArm", "LeftLowerLeg", "RightLowerLeg", "Head", "Pelvis"]
FIELDS = ("orientation", "position", "sensorFreeAcceleration", "sensorOrientation")


def read_mvnx(f):
    """One MVNX file (path or file object) -> dict(rate, segments, sensors, tpose (23,4), seg_q (T,23,4), pelvis (T,3),
    sen_q (T,S,4), sen_fa (T,S,3)), or a string saying why it cannot be used."""
    seg, sen, rate, cal = [], [], 240.0, {}; fr = {k: [] for k in FIELDS}; missing = 0; it = ET.iterparse(f, events=("start", "end")); damaged = ""
    while True:
        try:
            ev, el = next(it)
        except StopIteration:
            break
        except ET.ParseError as e:                               # a truncated or damaged file: keep the frames before the damage
            damaged = str(e); break
        tag = el.tag.rsplit("}", 1)[-1]
        if ev == "start":
            if tag == "subject":
                rate = float(el.attrib.get("frameRate", 240))
            continue
        if tag == "segment" and "label" in el.attrib:
            seg.append(el.attrib["label"])
        elif tag == "sensor" and "label" in el.attrib:
            sen.append(el.attrib["label"])
        elif tag == "frame":
            typ = el.attrib.get("type"); d = {c.tag.rsplit("}", 1)[-1]: c.text for c in el}
            if typ == "normal":
                if all(d.get(k) for k in FIELDS):
                    for k in FIELDS:
                        fr[k].append(np.array(d[k].split(), dtype=np.float32))
                else:
                    missing += 1
            elif typ in ("tpose", "identity", "tpose-isb") and d.get("orientation"):
                cal[typ] = np.array(d["orientation"].split(), dtype=np.float32)
            el.clear()
    T = len(fr["orientation"])
    if T < 600 or "tpose" not in cal:
        return f"no usable frames ({T} with sensor data, {missing} without, T-pose {'yes' if 'tpose' in cal else 'no'})"
    if seg[:23] != SEGMENTS or any(s not in sen for s in SIX):
        return f"unexpected skeleton ({len(seg)} segments, {len(sen)} sensors)"
    S = len(sen); sq = np.stack(fr["sensorOrientation"]); sa = np.stack(fr["sensorFreeAcceleration"])
    if sq.shape[1] != 4 * S or sa.shape[1] != 3 * S:
        return f"sensor arrays do not match the sensor list ({sq.shape[1]}, {sa.shape[1]} numbers for {S} sensors)"
    return dict(rate=rate, sensors=sen, damaged=damaged, tpose=cal["tpose"].reshape(23, 4), seg_q=np.stack(fr["orientation"]).reshape(T, 23, 4), pelvis=np.stack(fr["position"])[:, :3],
                sen_q=sq.reshape(T, S, 4), sen_fa=sa.reshape(T, S, 3))


def convert(rec, name, Cbar, body, fix, dev):
    step = int(round(rec["rate"] / 60))
    if abs(rec["rate"] / 60 - step) > 0.02 or step < 1:
        return None, {"skip": f"frame rate {rec['rate']}"}
    six = [rec["sensors"].index(s) for s in SIX]; q = rec["sen_q"][:, six].copy(); fa = rec["sen_fa"][:, six].copy(); T = len(q)
    if not (np.isfinite(q).all() and np.isfinite(fa).all() and np.isfinite(rec["seg_q"]).all()):
        return None, {"skip": "non-finite data"}
    q, fa, bad = C.repair(q, fa)
    if bad.max() > 0.1:
        return None, {"skip": "a tracker has more than 10 % invalid frames", "bad_pct": [float(v * 100) for v in bad]}
    h = step // 2; f = np.arange(h, T - h - 1, step)
    if len(f) < 300:
        return None, {"skip": "less than 5 s"}
    W = C.XB.double(); Rs = W @ C.q2m(torch.from_numpy(q[f]).double()); fd = torch.from_numpy(fa).double()
    if step == 1:
        acc = fd[f]
    else:                                                          # mean over one 60 fps frame, centred (half weights at the ends)
        acc = (0.5 * fd[f - h] + sum(fd[f + k] for k in range(-h + 1, h)) + 0.5 * fd[f + h]) / step
    acc = (acc @ W.T).float()
    Rg = C.q2m(torch.from_numpy(rec["seg_q"][f]).double()); Tp = C.q2m(torch.from_numpy(rec["tpose"]).double())
    Gb = (W @ Rg @ Tp.transpose(-1, -2) @ W.T)[:, C.SEG_OF_JOINT] @ Cbar; Pb = C.local_of(Gb).float(); Pb[:, 22:] = torch.eye(3)
    if fix is not None:
        Pb = fix[1] @ Pb @ fix[0]
    pose = M.rotation_matrix_to_axis_angle(Pb.reshape(-1, 3, 3)).view(-1, 24, 3); tran = torch.from_numpy(rec["pelvis"][f]).float() @ C.XB.T; shape = torch.zeros(10)
    Rb, vert = P.fk_sensors(body, pose, shape, tran, dev)
    D, H, res = C.fit_heading(Rb.double(), Rs); ori = (Rs @ D).float(); acc_syn = P.syn_acc(vert); asm = C.tri(acc.double())
    st = {"frames": int(len(f)), "hours": len(f) / 216000, "rate": rec["rate"], "damaged": rec.get("damaged", ""), "bad_pct": [float(v * 100) for v in bad], "offset_deg": [float(v) for v in C.ang(D)],
          "res_median": [float(v) for v in res.median(0).values], "res_p90": [float(v) for v in res.quantile(0.9, dim=0)],
          "heading_range_deg": float(torch.rad2deg(torch.atan2(H[:, 0, 2], H[:, 0, 0])).max() - torch.rad2deg(torch.atan2(H[:, 0, 2], H[:, 0, 0])).min()),
          "acc_corr": [C.corr(asm[20:-20, i], acc_syn[20:-20, i].double()) for i in range(6)], "acc_rms_real": [float(v) for v in acc.pow(2).sum(-1).mean(0).sqrt()],
          "acc_rms_syn": [float(v) for v in acc_syn.pow(2).sum(-1).mean(0).sqrt()], "acc_free_mean": [float(v) for v in fd.mean((0, 1))]}
    return dict(acc=[acc], ori=[ori], pose=[pose], tran=[tran], shape=[shape], names=[name], fps=60), st


def consts(a):
    """Mean over Nymeria sequences of the per-joint constant between the suit's skeleton (from the T-pose) and the SMPL fit."""
    raw = Path(a.raw); names = sorted(p.stem for p in (raw / "xsens").glob("*.npz") if (raw / "smpl" / p.name).exists())[::a.every]; W = C.XB.double(); Cs = []
    for n in names:
        try:
            x = np.load(raw / "xsens" / f"{n}.npz"); s = np.load(raw / "smpl" / f"{n}.npz"); tx, ts = x["timestamps_us"].astype(np.float64), s["timestamps"].astype(np.float64)
            if (np.diff(ts) <= 0).any():
                continue
            f = x["segment_index"]; j, ok, err = C.align(tx, ts, f); keep = np.where(ok)[0][::6]                # 10 fps is plenty for a constant
            if len(keep) < 600:
                continue
            aa = torch.from_numpy(np.concatenate([s["global_orient"], s["body_pose"]], 1)[j[keep]]).float().view(-1, 24, 3)
            Pa = M.axis_angle_to_rotation_matrix(aa.reshape(-1, 3)).view(-1, 24, 3, 3); Pa[:, 0] = C.A @ Pa[:, 0]; Ga = C.global_of(Pa.double())
            Rg = C.q2m(torch.from_numpy(x["segment_qWXYZ"][keep]).double().view(-1, 23, 4)); Tp = C.q2m(torch.from_numpy(x["tpose_segment_qWXYZ"]).double().view(23, 4))
            Cj, _, rl = C.fit_heading(Ga, (W @ Rg @ Tp.transpose(-1, -2) @ W.T)[:, C.SEG_OF_JOINT], win=10)
            if float(rl.median()) < 30:
                Cs.append(Cj)
            print(f"{n}: residual median {float(rl.median()):.1f} deg ({len(Cs)} used)", flush=True)
        except Exception as e:
            print(f"{n}: {type(e).__name__}: {e}"[:200], flush=True)
    Cs = torch.stack(Cs); Cbar = C.proj(Cs.sum(0)); spread = C.ang(Cbar.transpose(-1, -2) @ Cs)
    Path(a.out).write_text(json.dumps({"C": Cbar.tolist(), "sequences": len(Cs), "angle_deg": [float(v) for v in C.ang(Cbar)], "spread_median_deg": [float(v) for v in spread.median(0).values],
                                       "spread_p90_deg": [float(v) for v in spread.quantile(0.9, dim=0)]}))
    print("constant per joint (deg):", [round(float(v), 1) for v in C.ang(Cbar)]); print("spread across sequences, median (deg):", [round(float(v), 1) for v in spread.median(0).values])
    print("XSENS CONSTS DONE", flush=True)


def select(a):
    """Move recordings that are unusable (tracker more than 3 deg from the suit's skeleton, or measured acceleration not
    following the skeleton: correlation below 0.5) to <set>/_rejected.  Idempotent."""
    import shutil
    out = Path(a.out) / f"xsens_{a.name}"; keep = rej = 0; hk = hr = 0.0
    for f in sorted((out / "_stats").glob("*.json")):
        s = json.loads(f.read_text())
        if "skip" in s:
            continue
        bad = np.mean(s["res_median"]) > 3 or np.mean(s["acc_corr"]) < 0.5; src = [p for p in (out / f"{f.stem}.pt", out / "_rejected" / f"{f.stem}.pt") if p.exists()]
        if src:
            dst = (out / "_rejected" if bad else out) / f"{f.stem}.pt"
            if dst != src[0]:
                dst.parent.mkdir(exist_ok=True); shutil.move(str(src[0]), str(dst))
                for ext in (".x.f16", ".y.f16", ".idx.json"):
                    q = Path(str(src[0]) + ext)
                    if q.exists():
                        q.unlink()
        keep += not bad; rej += bad; hk += 0 if bad else s["hours"]; hr += s["hours"] if bad else 0
    print(f"xsens_{a.name}: kept {keep} recordings ({hk:.2f} h), rejected {rej} ({hr:.2f} h)"); print("XSENS SELECT DONE", flush=True)


def members(src):
    """(recording name, opener) for every .mvnx under a folder, inside a zip, or inside the zips of a folder."""
    def of_zip(zp, prefix=""):
        try:
            names = sorted(k for k in zipfile.ZipFile(zp).namelist() if k.lower().endswith(".mvnx"))
        except zipfile.BadZipFile:
            return
        for n in names:
            yield prefix + Path(n).with_suffix("").as_posix().replace("/", "__"), (lambda n=n: zipfile.ZipFile(zp).open(n))
    if os.path.isdir(src):
        for p in sorted(Path(src).rglob("*.mvnx")):
            yield p.relative_to(src).with_suffix("").as_posix().replace("/", "__"), (lambda p=p: open(p, "rb"))
        for zp in sorted(Path(src).rglob("*.zip")):
            yield from of_zip(zp)
    else:
        yield from of_zip(src)


def run(a):
    dev = torch.device(a.device); torch.set_num_threads(a.threads); body = P.ParametricModel(str(P.SMPL), device=dev)
    Cbar = torch.tensor(json.loads(Path(a.const).read_text())["C"], dtype=torch.float64); fix = P.label_fix_of(a.label_fix, a.fix_key) if a.label_fix else None
    out = Path(a.out) / f"xsens_{a.name}"; (out / "_stats").mkdir(parents=True, exist_ok=True); pi, pn = (int(v) for v in a.part.split("/")); done = 0; hours = 0.0; t0 = time.time()
    for k, (name, opener) in enumerate(members(a.src)):
        if k % pn != pi or (out / "_stats" / f"{name}.json").exists():
            continue
        try:
            with opener() as f:
                rec = read_mvnx(f)
            res, st = (None, {"skip": rec}) if isinstance(rec, str) else convert(rec, name, Cbar, body, fix, dev)
        except Exception as e:
            res, st = None, {"skip": f"{type(e).__name__}: {e}"[:300]}
        if res is not None:
            tmp = out / f"{name}.pt.tmp{os.getpid()}"; torch.save(res, tmp); os.replace(tmp, out / f"{name}.pt"); done += 1; hours += st["hours"]
        (out / "_stats" / f"{name}.json").write_text(json.dumps(st))
        print(f"{name}: " + (f"skipped ({st['skip']})" if res is None else f"{st['hours'] * 60:.1f} min at {st['rate']:.0f} Hz, tracker vs label bone {np.mean(st['res_median']):.1f} deg, acc corr {np.mean(st['acc_corr']):.2f}")
              + f" | {done} written, {hours:.2f} h, {(time.time() - t0) / max(done, 1):.0f} s each", flush=True)
    print("XSENS MVNX CONVERT DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("consts"); c.add_argument("--raw", required=True); c.add_argument("--out", required=True); c.add_argument("--every", type=int, default=5)
    r = sub.add_parser("convert"); r.add_argument("--src", required=True); r.add_argument("--name", required=True); r.add_argument("--out", required=True); r.add_argument("--const", required=True)
    r.add_argument("--label_fix", default=""); r.add_argument("--fix_key", default="nymeria"); r.add_argument("--part", default="0/1"); r.add_argument("--device", default="cpu"); r.add_argument("--threads", type=int, default=4)
    q = sub.add_parser("select"); q.add_argument("--name", required=True); q.add_argument("--out", required=True)
    a = ap.parse_args(); torch.set_num_threads(8)
    {"consts": consts, "convert": run, "select": select}[a.cmd](a)
