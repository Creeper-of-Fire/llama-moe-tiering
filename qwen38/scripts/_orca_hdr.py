"""Per-quant GGUF header accounting for the gated orcarouter uncensored repo.

The mirror 308-redirects to huggingface.co, so the Authorization header has to
survive the cross-host redirect: urllib needs a custom opener for that.
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, r"C:\src\qwen38")
from _gguf_hdr import parse_header, cat

MIRROR = "https://hf-mirror.com"
REPO = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF"
TOK = open(r"C:\src\qwen38\logs\hf-token.txt").read().strip()

AUTH = "Bearer " + TOK


class KeepAuth(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.add_unredirected_header("Authorization", AUTH)
        return new


OPENER = urllib.request.build_opener(KeepAuth)


def get(url, nbytes=0):
    headers = {"Authorization": AUTH, "User-Agent": "qwen38-probe"}
    if nbytes:
        headers["Range"] = "bytes=0-%d" % (nbytes - 1)
    req = urllib.request.Request(url, headers=headers)
    with OPENER.open(req, timeout=240) as resp:
        return resp.read(), resp.status


def api_files():
    url = "%s/api/models/%s?blobs=true" % (MIRROR, REPO)
    data, _ = get(url)
    j = json.loads(data.decode("utf-8", "replace"))
    out = []
    for s in (j.get("siblings") or []):
        fn = s["rfilename"]
        if not fn.lower().endswith(".gguf"):
            continue
        if "mtp" in fn.lower() or "mmproj" in fn.lower():
            continue
        sz = s.get("size")
        sha = None
        if s.get("lfs"):
            sz = s["lfs"].get("size", sz)
            sha = s["lfs"].get("sha256")
        m = re.match(r"Qwen3\.8-Flash-Next-Uncensored-([A-Z0-9_]+)-\d{5}-of-\d{5}\.gguf$", fn)
        q = m.group(1) if m else fn
        out.append((q, fn, sz, sha))
    return out


def report(quant, files):
    agg = {}
    types = {}
    nt = 0
    for q, fn, sz, sha in files:
        if q != quant:
            continue
        url = "%s/%s/resolve/main/%s" % (MIRROR, REPO, urllib.parse.quote(fn))
        buf, st = get(url, 24 << 20)
        ver, tens = parse_header(buf)
        nt += len(tens)
        for tname, tn, ne, nb in tens:
            c = cat(tname)
            a = agg.setdefault(c, [0, 0, 0])
            a[0] += ne
            a[1] += nb
            a[2] += 1
            types[tn] = types.get(tn, 0) + 1
        print("   shard %-52s %d tensors" % (fn[-52:], len(tens)))
    te = sum(v[0] for v in agg.values())
    tb = sum(v[1] for v in agg.values())
    fs = sum(z for q, fn, z, sha in files if q == quant and z)
    print("=" * 92)
    print("%s   tensors=%d" % (quant, nt))
    print("types: %s" % dict(sorted(types.items(), key=lambda kv: -kv[1])))
    print("%-12s %16s %16s %9s %8s %6s" % ("category", "elements", "bytes", "GiB", "bpw", "cnt"))
    for c, v in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        print("%-12s %16d %16d %9.3f %8.3f %6d" % (c, v[0], v[1], v[1] / (1 << 30), v[1] * 8.0 / v[0], v[2]))
    print("%-12s %16d %16d %9.3f %8.3f" % ("TOTAL", te, tb, tb / (1 << 30), tb * 8.0 / te))
    print("published bytes = %d (%.2f GiB)  parsed/file = %.3f" % (fs, fs / (1 << 30), tb / fs if fs else 0))
    print()


files = api_files()
qs = sorted(set(q for q, fn, sz, sha in files))
print("quants: %s" % qs)
for q in qs:
    print("   %-10s %6.2f GiB  (%d shards)" % (q, sum(z for qq, fn, z, sha in files if qq == q and z) / (1 << 30),
                                              len([1 for qq, fn, z, sha in files if qq == q])))
print()
for q in sys.argv[1:]:
    try:
        report(q, files)
    except Exception as e:
        print("FAILED %s: %s" % (q, e))
