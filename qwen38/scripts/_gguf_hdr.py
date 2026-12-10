"""Read GGUF tensor headers over HTTP Range and report per-category byte cost.

  python _gguf_hdr.py <repo> <quant-dir> [<quant-dir> ...]

Only the header of every shard is fetched (a few MB each); the header holds
tensor name, type, shape and offset, which is enough to size experts / PLE /
the rest without downloading the weights.
"""
import json
import sys
import urllib.parse
import urllib.request

MIRROR = "https://hf-mirror.com"

TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 32, 17),
    41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18),
}


class R:
    def __init__(self, b):
        self.b = b
        self.p = 0

    def u32(self):
        v = int.from_bytes(self.b[self.p:self.p + 4], "little")
        self.p += 4
        return v

    def u64(self):
        v = int.from_bytes(self.b[self.p:self.p + 8], "little")
        self.p += 8
        return v

    def s(self):
        n = self.u64()
        v = self.b[self.p:self.p + n].decode("utf-8", "replace")
        self.p += n
        return v


def skip_val(r, t):
    if t == 8:
        r.p += r.u64()
    elif t == 9:
        et = r.u32()
        n = r.u64()
        for _ in range(n):
            skip_val(r, et)
    else:
        r.p += {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[t]


def parse_header(buf):
    r = R(buf)
    magic = r.u32()
    if magic != 0x46554747:
        raise ValueError("not a GGUF: %s" % hex(magic))
    ver = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    for _ in range(n_kv):
        r.s()
        skip_val(r, r.u32())
    tens = []
    for _ in range(n_tensors):
        name = r.s()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        tt = r.u32()
        r.u64()
        ne = 1
        for d in dims:
            ne *= d
        tn, bs, ts = TYPES.get(tt, ("T%d" % tt, 1, 8))
        nb = (ne // bs) * ts if bs > 1 else ne * ts
        tens.append((name, tn, ne, nb))
    return ver, tens


def cat(n):
    x = n.lower()
    if "exps" in x:
        return "experts"
    if "per_layer_token_embd" in x:
        return "ple"
    if "attn" in x:
        return "attention"
    if "token_embd" in x or "output" in x:
        return "embed"
    if "norm" in x:
        return "norms"
    return "other"


def fetch_head(repo, path, nbytes=32 << 20):
    import time
    url = "%s/%s/resolve/main/%s" % (MIRROR, repo, urllib.parse.quote(path))
    last = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=0-%d" % (nbytes - 1),
                                                       "User-Agent": "qwen38-probe"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                buf = resp.read()
            if len(buf) >= nbytes:
                return buf
            time.sleep(3)
        except Exception as e:
            last = e
            time.sleep(4 + attempt * 3)
    raise RuntimeError("fetch failed for %s: %s" % (path, last))


CACHE = r"C:\src\qwen38\_huihui_files.json"


def api_files(repo):
    """Use the cached HF file listing; the mirror API rate-limits repeated hits."""
    try:
        with open(CACHE, "r") as f:
            cached = json.load(f)
        return [(c["n"], c.get("sz")) for c in cached]
    except Exception:
        pass
    url = "%s/api/models/%s?blobs=true" % (MIRROR, repo)
    req = urllib.request.Request(url, headers={"User-Agent": "qwen38-probe"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        j = json.loads(resp.read().decode("utf-8", "replace"))
    out = []
    for s in (j.get("siblings") or []):
        if not s["rfilename"].lower().endswith(".gguf"):
            continue
        if "mtp" in s["rfilename"].lower() or "mmproj" in s["rfilename"].lower():
            continue
        sz = s.get("size")
        if sz is None and s.get("lfs"):
            sz = s["lfs"].get("size")
        out.append((s["rfilename"], sz))
    return out


def report(repo, quant):
    files = [(n, z) for n, z in api_files(repo)
             if (n.split("/")[0] if "/" in n else "root") == quant]
    files.sort()
    agg = {}
    types = {}
    ntensors = 0
    for name, sz in files:
        buf = fetch_head(repo, name)
        ver, tens = parse_header(buf)
        ntensors += len(tens)
        for tname, tn, ne, nb in tens:
            c = cat(tname)
            a = agg.setdefault(c, [0, 0, 0])
            a[0] += ne
            a[1] += nb
            a[2] += 1
            types[tn] = types.get(tn, 0) + 1
    print("=" * 96)
    print("%s :: %s   (%d shard(s))" % (repo, quant, len(files)))
    print("tensors=%d  types=%s" % (ntensors, dict(sorted(types.items(), key=lambda kv: -kv[1]))))
    te = sum(v[0] for v in agg.values())
    tb = sum(v[1] for v in agg.values())
    print("%-12s %16s %16s %9s %8s %6s" % ("category", "elements", "bytes", "GiB", "bpw", "cnt"))
    for c, v in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        print("%-12s %16d %16d %9.3f %8.3f %6d" % (c, v[0], v[1], v[1] / (1 << 30), v[1] * 8.0 / v[0], v[2]))
    print("%-12s %16d %16d %9.3f %8.3f" % ("TOTAL", te, tb, tb / (1 << 30), tb * 8.0 / te))
    print()


if __name__ == "__main__":
    a = sys.argv[1:]
    for i in range(0, len(a) - 1):
        report(a[i], a[i + 1])
