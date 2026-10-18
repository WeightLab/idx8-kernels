"""Download a Hugging Face repo revision with parallel exact-size range requests and check every file.

    python hf_fetch.py REPO REVISION DIR [--include '*.json' 'model*.safetensors'] [--chunk-mb 128] [--workers 12]

Why not snapshot_download: on 2026-10-18 it stalled for an hour at 6.2 of 8.7 GB on a rented pod while
fresh connections ran at tens of MB/s. Here every range is fetched on its own connection with a stall
limit and its size is checked; a whole file is checked against the sha256 the Hub lists for it (LFS
files) or its size (others). A file that fails is fetched again. Progress is printed every 10 s.
Environment HF_FETCH_FAULT=1 corrupts one chunk of the first attempt, to test the retry path.
"""
import argparse, concurrent.futures as cf, fnmatch, hashlib, json, os, subprocess, sys, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("revision"); ap.add_argument("dir")
ap.add_argument("--include", nargs="*", default=["*"])
ap.add_argument("--chunk-mb", type=int, default=128)
ap.add_argument("--workers", type=int, default=12)
a = ap.parse_args()

API = f"https://huggingface.co/api/models/{a.repo}/tree/{a.revision}?recursive=true"
with urllib.request.urlopen(API, timeout=60) as r:
    tree = json.load(r)
files = [f for f in tree if f["type"] == "file" and any(fnmatch.fnmatch(f["path"], p) for p in a.include)]
if not files:
    sys.exit("no files match")
os.makedirs(a.dir, exist_ok=True)
total = sum(f["size"] for f in files)
done = 0; lock = threading.Lock(); fault = [os.environ.get("HF_FETCH_FAULT") == "1"]


def url(path):
    return f"https://huggingface.co/{a.repo}/resolve/{a.revision}/{path}"


def fetch_chunk(path, start, end, out):
    global done
    want = end - start + 1
    for _ in range(8):
        try: os.remove(out)
        except FileNotFoundError: pass
        subprocess.run(["curl", "-sL", "--connect-timeout", "10", "--speed-limit", "300000", "--speed-time", "10",
                        "-r", f"{start}-{end}", "-o", out, url(path)], check=False)
        if os.path.exists(out) and os.path.getsize(out) == want:
            if fault[0] and want > 1:
                fault[0] = False
                with open(out, "r+b") as fh: fh.write(bytes([fh.read(1)[0] ^ 0xFF]))   # one flipped byte, same size
            with lock:
                done += want                    # counted as each range finishes, so the progress line moves
            return want
    raise RuntimeError(f"chunk {path} {start}-{end} failed 8 times")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def one_file(f, pool):
    global done
    path, size = f["path"], f["size"]; dst = os.path.join(a.dir, path); os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    want_sha = f.get("lfs", {}).get("oid")
    if os.path.exists(dst) and os.path.getsize(dst) == size and (want_sha is None or sha256_of(dst) == want_sha):
        with lock: done += size
        return "kept"
    cs = a.chunk_mb << 20
    for attempt in (1, 2, 3):
        parts = [(i, s, min(s + cs, size) - 1) for i, s in enumerate(range(0, size, cs))] or [(0, 0, -1)]
        tmp = [f"{dst}.part{i:05d}" for i, _, _ in parts]
        futs = [pool.submit(fetch_chunk, path, s, e, t) for (i, s, e), t in zip(parts, tmp)] if size else []
        got = 0
        for fu in futs:
            got += fu.result()
        with open(dst, "wb") as out:
            for t in tmp:
                with open(t, "rb") as src:
                    for b in iter(lambda: src.read(1 << 24), b""): out.write(b)
                os.remove(t)
        if os.path.getsize(dst) == size and (want_sha is None or sha256_of(dst) == want_sha):
            return "ok"
        with lock: done -= got
        print(f"CHECK FAILED {path} (attempt {attempt}); fetching again", flush=True)
    raise RuntimeError(f"{path}: size or sha256 mismatch after 3 attempts")


def progress():
    while True:
        time.sleep(10)
        print(f"fetch {done/1e9:.2f} of {total/1e9:.2f} GB", flush=True)


threading.Thread(target=progress, daemon=True).start()
with cf.ThreadPoolExecutor(a.workers) as pool, cf.ThreadPoolExecutor(2) as files_pool:
    res = list(files_pool.map(lambda f: (f["path"], one_file(f, pool)), files))
for p, s in res: print(s, p)
print(f"fetched {len(files)} files, {total/1e9:.2f} GB, every file checked")
