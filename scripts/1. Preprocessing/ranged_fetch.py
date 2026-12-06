"""Download one large file over several HTTP range requests at once (for servers that are slow per connection).
Resumable: finished chunks are remembered in <out>.parts.json.

  python ranged_fetch.py --url <url> --out <file> [--conn 8] [--chunk_mb 16]"""
import argparse, json, os, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

UA = "curl/8.5.0"


def fetch(url, a, b, tries=12):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=300) as f:
                data = f.read()
            if len(data) == b - a + 1:
                return data
            raise IOError(f"short read {len(data)}")
        except Exception as e:
            if t == tries - 1:
                raise
            time.sleep(min(60, 5 * (t + 1)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--url", required=True); ap.add_argument("--out", required=True); ap.add_argument("--conn", type=int, default=8); ap.add_argument("--chunk_mb", type=int, default=16)
    a = ap.parse_args()
    req = urllib.request.Request(a.url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=300) as f:
        size = int(f.headers["Content-Range"].split("/")[1])
    C = a.chunk_mb << 20; n = (size + C - 1) // C; state = a.out + ".parts.json"
    done = set(json.load(open(state))) if os.path.exists(state) and os.path.exists(a.out) and os.path.getsize(a.out) == size else set()
    fd = os.open(a.out, os.O_RDWR | os.O_CREAT); os.ftruncate(fd, size); lock = threading.Lock(); t0 = time.time(); got = [0]
    print(f"{os.path.basename(a.out)}: {size / 1e9:.2f} GB in {n} chunks, {len(done)} already there, {a.conn} connections", flush=True)

    def work(i):
        s = i * C; e = min(size, s + C) - 1; data = fetch(a.url, s, e); os.pwrite(fd, data, s)
        with lock:
            done.add(i); got[0] += len(data); json.dump(sorted(done), open(state + ".tmp", "w")); os.replace(state + ".tmp", state)
            if len(done) % 8 == 0 or len(done) == n:
                print(f"  {len(done)}/{n} chunks, {got[0] / 1e6 / max(time.time() - t0, 1):.2f} MB/s", flush=True)

    with ThreadPoolExecutor(a.conn) as ex:
        list(ex.map(work, [i for i in range(n) if i not in done]))
    os.close(fd); print("RANGED FETCH DONE", flush=True)
