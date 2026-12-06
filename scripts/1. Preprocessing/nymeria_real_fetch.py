"""Nymeria: download the measured sensor data of every sequence (run on fig3).

  stage xsens    from each body_raw zip (1.2 GB) only body/xdata.npz is transferred, by HTTP range request, and kept as
                 <out>/xsens/<sequence>.npz: the suit's 17 trackers at the full 240 Hz (sensor_qWXYZ, sensor_freeAcceleration,
                 timestamps_us, frame_index, foot_contacts), Xsens's own skeleton at 60 Hz (segment_qWXYZ, segment_tXYZ at every
                 fourth frame, segment_index) and its calibration poses.  Dropped: segment velocities / accelerations and joint
                 angles (derived from the skeleton).  From each body_processed zip body/xdata_smpl_neutral.npz (the labels) is
                 kept as it is in <out>/smpl/<sequence>.npz.
  stage devices  from each timesync_and_imu zip the motion.vrs of the glasses and the two wristbands (not the observer's):
                 <out>/devices/<sequence>/recording_{head,lwrist,rwrist}_motion.vrs

Resumable (finished files are skipped; temporary file + rename).  Stops when the disk has less than --min_free_gb left.
The link file is read from --urls; no link is printed or written anywhere.

  python nymeria_real_fetch.py --urls <link json> --out <dir> [--stage xsens|devices|both] [--workers 8] [--seq <substring>]"""
import argparse, io, json, os, shutil, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

KEEP_FULL = ["sensor_qWXYZ", "sensor_freeAcceleration", "timestamps_us", "frame_index", "foot_contacts"]
KEEP_60 = ["segment_qWXYZ", "segment_tXYZ"]
DROP = ["segment_velocity", "segment_acceleration", "segment_angularVelocity", "segment_angularAcceleration", "joint_angleEulerZXY"]
DEVICES = ("recording_head", "recording_lwrist", "recording_rwrist")
LOCK = threading.Lock(); TOT = {"bytes": 0, "ok": 0, "fail": 0, "skip": 0, "t0": time.time()}


class RangeFile(io.RawIOBase):
    """Random-access file over HTTP range requests."""

    def __init__(self, url, size):
        self.url, self.size, self.pos, self.nbytes = url, size, 0, 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        data = self.read(len(b)); b[:len(data)] = data
        return len(data)

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=300) as f:
                    data = f.read()
                if len(data) != end - self.pos + 1:
                    raise IOError("short read")
                break
            except Exception as e:
                if attempt == 5:
                    raise RuntimeError(f"range request failed: {type(e).__name__} {getattr(e, 'code', '')}") from None      # never the link
                time.sleep(3 * (attempt + 1))
        self.pos += len(data); self.nbytes += len(data)
        return data


def remote_zip(entry, buf=16 << 20):
    rf = RangeFile(entry["download_url"], entry["file_size_bytes"])
    return zipfile.ZipFile(io.BufferedReader(rf, buffer_size=buf)), rf


def put(path, write):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def xsens(name, e, out):
    fx = out / "xsens" / f"{name}.npz"; fs = out / "smpl" / f"{name}.npz"; n = 0; frames = 0
    if not fx.exists():
        zf, rf = remote_zip(e["body_raw"])
        with zf.open("body/xdata.npz") as f:
            x = np.load(io.BytesIO(f.read()), allow_pickle=False)
        T = len(x["timestamps_us"]); idx = np.arange(0, T, 4); d = {k: x[k] for k in KEEP_FULL}
        for k in KEEP_60:
            d[k] = x[k][idx]
        d["segment_index"] = idx
        for k in x.files:                                         # calibration poses, counts, and anything not known to be derived
            if k not in d and k not in DROP:
                d[k] = x[k]
        put(fx, lambda f: np.savez(f, **d)); n += rf.nbytes; frames = T
    if not fs.exists():
        zf, rf = remote_zip(e["body_processed"], buf=8 << 20)
        with zf.open("body/xdata_smpl_neutral.npz") as f:
            raw = f.read()
        np.load(io.BytesIO(raw), allow_pickle=False).files         # readable
        put(fs, lambda f: f.write(raw)); n += rf.nbytes
    return n, frames


def devices(name, e, out):
    dst = out / "devices" / name; n = 0
    want = [f"{r}/data/motion.vrs" for r in DEVICES]
    if all((dst / (w.split("/")[0] + "_motion.vrs")).exists() for w in want):
        return 0, 0
    dst.mkdir(parents=True, exist_ok=True); zf, rf = remote_zip(e["timesync_and_imu"])
    have = {i.filename for i in zf.infolist()}
    for w in want:
        dstf = dst / (w.split("/")[0] + "_motion.vrs")
        if dstf.exists() or w not in have:
            continue
        with zf.open(w) as src:
            put(dstf, lambda f: shutil.copyfileobj(src, f, 8 << 20))
    return rf.nbytes, 0


def work(job):
    stage, name, e, out, min_free = job
    if shutil.disk_usage(out).free < min_free:
        return "disk"
    t = time.time()
    for attempt in range(3):
        try:
            n, frames = (xsens if stage == "xsens" else devices)(name, e, out); break
        except Exception as ex:
            msg = f"{type(ex).__name__}: {ex}"; msg = msg if "http" not in msg.lower() else type(ex).__name__
            if attempt == 2:
                with LOCK:
                    TOT["fail"] += 1; print(f"FAILED {stage} {name}: {msg}", flush=True)
                return "fail"
            time.sleep(10)
    with LOCK:
        TOT["bytes"] += n; TOT["ok" if n else "skip"] += 1; el = time.time() - TOT["t0"]
        if n:
            print(f"{stage} {name}: {n / 1e6:.0f} MB in {time.time() - t:.0f} s" + (f", {frames} frames" if frames else "")
                  + f" | done {TOT['ok']} skipped {TOT['skip']} failed {TOT['fail']} | {TOT['bytes'] / 1e9:.1f} GB at {TOT['bytes'] / 1e6 / max(el, 1):.1f} MB/s | free {shutil.disk_usage(out).free / 1e9:.0f} GB", flush=True)
    return "ok"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--urls", required=True); ap.add_argument("--out", required=True); ap.add_argument("--stage", default="both", choices=["xsens", "devices", "both"])
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--seq", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--min_free_gb", type=float, default=150)
    a = ap.parse_args(); out = Path(a.out)
    for s in ("xsens", "smpl", "devices"):
        (out / s).mkdir(parents=True, exist_ok=True)
    S = json.load(open(a.urls))["sequences"]; names = sorted(k for k in S if a.seq in k); names = names[:a.limit] if a.limit else names
    for stage in (("xsens", "devices") if a.stage == "both" else (a.stage,)):
        TOT.update(bytes=0, ok=0, fail=0, skip=0, t0=time.time()); print(f"STAGE {stage}: {len(names)} sequences, {a.workers} workers", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(work, [(stage, n, S[n], out, a.min_free_gb * 1e9) for n in names]))
        print(f"STAGE {stage} DONE: fetched {TOT['ok']} already there {TOT['skip']} failed {TOT['fail']} stopped by disk guard {res.count('disk')} | {TOT['bytes'] / 1e9:.1f} GB in {(time.time() - TOT['t0']) / 3600:.2f} h", flush=True)
    print("NYMERIA REAL FETCH DONE", flush=True)
