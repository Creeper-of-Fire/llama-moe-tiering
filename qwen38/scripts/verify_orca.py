"""Verify the downloaded orca IQ4_XS shards against the HF LFS sha256.

  python verify_orca.py
"""
import hashlib
import json
import os
import sys

OUT = r"F:\models\qwen38-fn-uncensored-orca\IQ4_XS"
# _dl_orca.py writes the manifest next to the model dir, not inside it
_meta_candidates = [
    os.path.join(os.path.dirname(OUT), os.path.basename(OUT) + ".sha256.json"),
    os.path.join(OUT, ".sha256.json"),
]
meta = next((p for p in _meta_candidates if os.path.exists(p)), _meta_candidates[0])
files = json.load(open(meta))

ok = True
for name, size, sha in files:
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        print("MISSING %s" % name)
        ok = False
        continue
    sz = os.path.getsize(p)
    if sz != size:
        print("SIZE MISMATCH %s: %d != %d" % (name, sz, size))
        ok = False
        continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            h.update(b)
    got = h.hexdigest()
    same = got == sha
    ok = ok and same
    print("%-52s %s  %s" % (name[-52:], got[:16], "OK" if same else "MISMATCH expected " + sha[:16]))
    sys.stdout.flush()

print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
