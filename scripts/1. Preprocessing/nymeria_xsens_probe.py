"""Nymeria: what is in the raw Xsens files?  Pulls single members out of the remote body_raw / body_processed zips of ONE
sequence by HTTP range request (the zips are 1.2 GB and 0.3 GB; only the members asked for are transferred) and prints
their structure.  The link file is read from --urls; no link is ever printed or written anywhere.

  python nymeria_xsens_probe.py --urls <link json> [--seq <substring of the sequence name>] [--out <dir to keep the npz files>]"""
import argparse, io, json, re, time, urllib.request, zipfile
from pathlib import Path
import numpy as np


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
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=180) as f:
                    data = f.read()
                break
            except Exception as e:
                if attempt == 4:
                    raise RuntimeError(f"range request failed: {type(e).__name__}") from None     # never the link
                time.sleep(2 * (attempt + 1))
        self.pos += len(data); self.nbytes += len(data)
        return data


def remote_zip(entry):
    rf = RangeFile(entry["download_url"], entry["file_size_bytes"])
    return zipfile.ZipFile(io.BufferedReader(rf, buffer_size=4 << 20)), rf


def describe_npz(z, label):
    print(f"--- {label}: {len(z.files)} arrays")
    for k in z.files:
        a = z[k]
        extra = ""
        if a.ndim == 0 or a.size <= 4:
            extra = f"  = {a.tolist()}"
        elif np.issubdtype(a.dtype, np.number):
            extra = f"  min {np.nanmin(a):.4g} max {np.nanmax(a):.4g}" + ("  HAS NaN" if np.isnan(a.astype(np.float64)).any() else "")
        print(f"   {k:34s} {str(a.dtype):10s} {str(a.shape):22s}{extra}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--urls", required=True); ap.add_argument("--seq", default=""); ap.add_argument("--out", default="")
    ap.add_argument("--mvnx_bytes", type=int, default=6 << 20, help="how much of the decompressed MVNX to read for its structure")
    a = ap.parse_args()
    S = json.load(open(a.urls))["sequences"]; name = sorted(k for k in S if a.seq in k)[0]; e = S[name]
    print("sequence:", name, "| groups:", sorted(e.keys()))
    out = Path(a.out) / name if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    zf, rf = remote_zip(e["body_raw"])
    print("body_raw members:")
    for i in zf.infolist():
        print(f"   {i.filename:28s} {i.file_size / 1e6:9.1f} MB  ({i.compress_size / 1e6:.1f} MB in the zip, method {i.compress_type})")
    with zf.open("body/xdata.npz") as f:
        raw = f.read()
    if out:
        (out / "xdata.npz").write_bytes(raw)
    x = np.load(io.BytesIO(raw), allow_pickle=False); describe_npz(x, "body/xdata.npz")
    with zf.open("body/xdata.mvnx") as f:
        head = f.read(a.mvnx_bytes).decode("utf-8", "replace")
    if out:
        (out / "xdata_head.mvnx").write_text(head)
    print(f"--- body/xdata.mvnx, first {len(head) / 1e6:.1f} MB of text")
    m = re.search(r"<mvn [^>]*>", head); print("   ", m.group(0) if m else "(no <mvn> tag)")
    m = re.search(r"<subject [^>]*>", head); print("   ", re.sub(r'label="[^"]*"', 'label="..."', m.group(0)) if m else "(no <subject> tag)")
    sens = re.findall(r'<sensor label="([^"]+)"', head); print(f"    sensors ({len(sens)}):", ", ".join(sens))
    fr = re.findall(r"<frame [^>]*type=\"normal\"[^>]*>(.*?)</frame>", head, flags=re.S)
    print("    normal frames in this part:", len(fr))
    if fr:
        for tag, body in re.findall(r"<(\w+)>(.*?)</\1>", fr[0], flags=re.S):
            print(f"       {tag:28s} {len(body.split()):5d} numbers")
        m = re.search(r"<frame [^>]*type=\"normal\"[^>]*>", head); print("    first frame tag:", m.group(0))
    for tag in ("sensorFreeAcceleration", "sensorOrientation", "sensorMagneticField", "sensorAngularVelocity", "sensorAcceleration"):
        print(f"    {tag:24s} {'present' if '<' + tag + '>' in head else 'absent'}")
    print(f"    transferred for body_raw: {rf.nbytes / 1e6:.1f} MB of {rf.size / 1e6:.0f} MB")

    zf, rf = remote_zip(e["body_processed"])
    print("body_processed members:")
    for i in zf.infolist():
        print(f"   {i.filename:28s} {i.file_size / 1e6:9.1f} MB  ({i.compress_size / 1e6:.1f} MB in the zip)")
    with zf.open("body/xdata_smpl_neutral.npz") as f:
        raw = f.read()
    if out:
        (out / "xdata_smpl_neutral.npz").write_bytes(raw)
    describe_npz(np.load(io.BytesIO(raw), allow_pickle=False), "body/xdata_smpl_neutral.npz")
    print(f"    transferred for body_processed: {rf.nbytes / 1e6:.1f} MB of {rf.size / 1e6:.0f} MB")
    print("NYMERIA XSENS PROBE DONE")
