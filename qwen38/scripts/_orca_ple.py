"""Find the per_layer_token_embd tensor entry in a GGUF header and report its type.

Scans the raw header bytes for the tensor name, then decodes the entry that
follows (n_dims, dims, ggml type) - no full header walk needed.
"""
import json
import re
import struct
import sys
import urllib.parse
import urllib.request

MIRROR = "https://hf-mirror.com"
REPO = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF"
TOK = open(r"C:\src\qwen38\logs\hf-token.txt").read().strip()

TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 6: ("Q5_0", 32, 22),
    8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17), 40: ("NVFP4", 32, 17), 41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
}


class KeepAuth(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.add_unredirected_header("Authorization", "Bearer " + TOK)
        return new


op = urllib.request.build_opener(KeepAuth)


def get(url, nbytes):
    req = urllib.request.Request(url, headers={
        "Authorization": "Bearer " + TOK, "User-Agent": "qwen38-probe",
        "Range": "bytes=0-%d" % (nbytes - 1)})
    return op.open(req, timeout=240).read()


def find_ple(buf):
    key = b"per_layer_token_embd.weight"
    pos = buf.find(key)
    if pos < 0:
        return None
    p = pos + len(key)
    nd = struct.unpack_from("<I", buf, p)[0]
    p += 4
    dims = []
    for _ in range(nd):
        dims.append(struct.unpack_from("<Q", buf, p)[0])
        p += 8
    tt = struct.unpack_from("<I", buf, p)[0]
    off = struct.unpack_from("<Q", buf, p + 4)[0]
    return nd, dims, tt, off


req = urllib.request.Request("%s/api/models/%s?blobs=true" % (MIRROR, REPO),
                             headers={"Authorization": "Bearer " + TOK, "User-Agent": "qwen38-probe"})
j = json.loads(op.open(req, timeout=180).read().decode("utf-8", "replace"))
files = []
for s in j.get("siblings", []):
    fn = s["rfilename"]
    if not fn.lower().endswith(".gguf") or "mtp" in fn.lower() or "mmproj" in fn.lower():
        continue
    sz = s.get("size") or (s.get("lfs") or {}).get("size")
    m = re.match(r"Qwen3\.8-Flash-Next-Uncensored-([A-Z0-9_]+)-(\d{5})-of-(\d{5})\.gguf$", fn)
    if m:
        files.append((m.group(1), int(m.group(2)), fn, sz))

by = {}
for q, no, fn, sz in files:
    by.setdefault(q, []).append((no, fn, sz))

PLE_ELEMS = 51200245760
for q in sorted(by):
    arr = sorted(by[q])
    found = None
    for no, fn, sz in arr:
        url = "%s/%s/resolve/main/%s" % (MIRROR, REPO, urllib.parse.quote(fn))
        buf = get(url, 24 << 20)
        r = find_ple(buf)
        if r:
            nd, dims, tt, off = r
            nm, bs, ts = TYPES.get(tt, ("T%d" % tt, 1, 8))
            ne = 1
            for d in dims:
                ne *= d
            nb = (ne // bs) * ts if bs > 1 else ne * ts
            found = (nm, ne, nb, nd, dims, tt)
            break
    total = sum(z for _, _, z in arr)
    if found:
        nm, ne, nb, nd, dims, tt = found
        rest = total - nb
        print("%-9s total %8.2f GiB   PLE: %-8s %14d el  %8.3f GiB  dims=%s   rest %8.2f GiB"
              % (q, total / (1 << 30), nm, ne, nb / (1 << 30), dims, rest / (1 << 30)))
    else:
        print("%-9s total %8.2f GiB   PLE: not found in first 24MB" % (q, total / (1 << 30)))
