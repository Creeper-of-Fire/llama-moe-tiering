"""Fetch the missing tail of a large file with many small HTTP Range chunks.

The mirror CDN stalls on very large Range requests (500 MB+ hangs at 0 bytes),
but 20-32 MB ranges transfer fine. So the missing window is split into small
chunks that are fetched concurrently and appended in order.

  python fetch_tail_chunks.py <url> <outfile> <remote_size> [chunk_mb] [workers]
"""
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

url, outfile = sys.argv[1], sys.argv[2]
remote_size = int(sys.argv[3])
chunk = int(sys.argv[4]) * (1 << 20) if len(sys.argv) > 4 else 32 * (1 << 20)
workers = int(sys.argv[5]) if len(sys.argv) > 5 else 16

have = os.path.getsize(outfile)
if have >= remote_size:
    print("already complete")
    sys.exit(0)

# gated repos need an Authorization header; the mirror 308-redirects to
# huggingface.co, so curl has to forward the header across the redirect
AUTH = []
tokfile = r"C:\src\qwen38\logs\hf-token.txt"
if os.path.exists(tokfile):
    tok = open(tokfile).read().strip()
    if tok:
        AUTH = ["-H", "Authorization: Bearer " + tok, "--location-trusted"]
        print("using HF token from " + tokfile, flush=True)

part_dir = outfile + ".chunks"
os.makedirs(part_dir, exist_ok=True)

missing = remote_size - have
n_chunks = (missing + chunk - 1) // chunk
chunks = []
for i in range(n_chunks):
    s = have + i * chunk
    e = min(remote_size - 1, s + chunk - 1)
    chunks.append((i, s, e, e - s + 1))
print("have %d  missing %d  chunks %d x %.1f MiB  workers %d"
      % (have, missing, n_chunks, chunk / (1 << 20), workers), flush=True)

lock = threading.Lock()
done_bytes = [0]
t0 = time.time()
failed = []


def fetch(item):
    i, s, e, want = item
    pf = os.path.join(part_dir, "c-%05d.bin" % i)
    for attempt in range(6):
        if os.path.exists(pf) and os.path.getsize(pf) == want:
            with lock:
                done_bytes[0] += want
            return True
        if os.path.exists(pf):
            os.remove(pf)
        cmd = ["curl.exe", "-sS", "-L", "--max-time", "900",
               "--connect-timeout", "20", "--speed-time", "45", "--speed-limit", "10240"] + AUTH + [
               "-r", "%d-%d" % (s, e), "-o", pf, url]
        try:
            subprocess.run(cmd, timeout=960, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            pass
        if os.path.exists(pf) and os.path.getsize(pf) == want:
            with lock:
                done_bytes[0] += want
            return True
        time.sleep(2)
    with lock:
        failed.append(i)
    return False


with ThreadPoolExecutor(max_workers=workers) as ex:
    list(ex.map(fetch, chunks))

el = time.time() - t0
print("fetch phase done in %.1fs, %.2f MB/s, failed=%s"
      % (el, missing / (1 << 20) / max(el, 0.001), failed), flush=True)

if failed:
    print("ABORT: %d chunks failed" % len(failed))
    sys.exit(1)

# append in order
with open(outfile, "ab") as dst:
    for i, s, e, want in chunks:
        p = os.path.join(part_dir, "c-%05d.bin" % i)
        with open(p, "rb") as src:
            while True:
                b = src.read(16 << 20)
                if not b:
                    break
                dst.write(b)
        print("  + chunk %d -> %d bytes" % (i, os.path.getsize(outfile)), flush=True)

final = os.path.getsize(outfile)
print("final size %d (expect %d)" % (final, remote_size))
if final != remote_size:
    print("SIZE MISMATCH")
    sys.exit(1)
print("OK")
