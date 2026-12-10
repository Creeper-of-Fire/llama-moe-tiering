import json, re, sys, urllib.parse, urllib.request

MIRROR = "https://hf-mirror.com"
REPO = "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF"
TOK = open(r"C:\src\qwen38\logs\hf-token.txt").read().strip()

class KeepAuth(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.add_unredirected_header("Authorization", "Bearer " + TOK)
        return new

op = urllib.request.build_opener(KeepAuth)
req = urllib.request.Request("%s/api/models/%s?blobs=true" % (MIRROR, REPO),
                             headers={"Authorization": "Bearer " + TOK, "User-Agent": "qwen38-probe"})
j = json.loads(op.open(req, timeout=180).read().decode("utf-8", "replace"))

PLE_IQ4NL = 28800138432
PLE_Q8    = 54400261120

rows = []
for s in j.get("siblings", []):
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
    m = re.match(r"Qwen3\.8-Flash-Next-Uncensored-([A-Z0-9_]+)-(\d{5})-of-(\d{5})\.gguf$", fn)
    if not m:
        continue
    rows.append((m.group(1), int(m.group(2)), int(m.group(3)), sz, sha, fn))

by = {}
for q, no, cnt, sz, sha, fn in rows:
    by.setdefault(q, []).append((no, cnt, sz, sha, fn))

print("%-9s %10s %12s %12s %12s  %s" % ("quant", "totalGiB", "minShardGiB", "maxShardGiB", "PLE?", "sha256(shard1)"))
for q in sorted(by, key=lambda k: sum(s for _, _, s, _, _ in by[k])):
    arr = sorted(by[q])
    tot = sum(s for _, _, s, _, _ in arr)
    sizes = [s for _, _, s, _, _ in arr]
    ple = "IQ4_NL" if PLE_IQ4NL in sizes else ("Q8_0" if PLE_Q8 in sizes else "?")
    print("%-9s %10.2f %12.2f %12.2f  %-7s  %s" % (
        q, tot / (1 << 30), min(sizes) / (1 << 30), max(sizes) / (1 << 30), ple, arr[0][3][:16]))
print()
print("--- detail for candidates ---")
for q in ("IQ4_XS", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0"):
    if q not in by:
        continue
    print("%s:" % q)
    for no, cnt, sz, sha, fn in sorted(by[q]):
        print("   %-52s %13d  %6.2f GiB  %s" % (fn[-52:], sz, sz / (1 << 30), (sha or "")[:16]))
