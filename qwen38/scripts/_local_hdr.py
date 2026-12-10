"""Parse only the GGUF header of a (possibly partial) file and size it.

  python _local_hdr.py <file> [<file> ...]

The file may be truncated: the header is fully parsed, tensor data is never
touched, so the first chunk of a split download is enough.
"""
import collections
import os
import sys

TYPES = {
    0: ("F32", 4), 1: ("F16", 2), 2: ("Q4_0", 18), 3: ("Q4_1", 20),
    6: ("Q5_0", 22), 7: ("Q5_1", 24), 8: ("Q8_0", 34), 9: ("Q8_1", 36),
    10: ("Q2_K", 84), 11: ("Q3_K", 110), 12: ("Q4_K", 144),
    13: ("Q5_K", 176), 14: ("Q6_K", 210), 15: ("Q8_K", 292),
    16: ("IQ2_XXS", 66), 17: ("IQ2_XS", 74), 18: ("IQ3_XXS", 98),
    19: ("IQ1_S", 50), 20: ("IQ4_NL", 18), 21: ("IQ3_S", 110),
    22: ("IQ2_S", 82), 23: ("IQ4_XS", 136), 24: ("I8", 1), 25: ("I16", 2),
    26: ("I32", 4), 27: ("I64", 8), 28: ("F64", 8),
    29: ("IQ1_M", 56), 30: ("BF16", 2), 34: ("TQ1_0", 54),
    35: ("TQ2_0", 66), 39: ("MXFP4", 17), 40: ("NVFP4", 17),
    41: ("Q1_0", 18), 42: ("Q2_0", 18),
}
# (block elements, bytes per block) for the k-quants
BLK = {
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q8_1": (32, 36), "IQ4_NL": (32, 18),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
    "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98),
    "IQ1_S": (256, 50), "IQ3_S": (256, 110), "IQ2_S": (256, 82),
    "IQ4_XS": (256, 136), "IQ1_M": (256, 56),
    "TQ1_0": (256, 54), "TQ2_0": (256, 66), "Q1_0": (128, 18),
    "Q2_0": (64, 18), "MXFP4": (32, 17), "NVFP4": (32, 17),
}
VT = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32",
      6: "f32", 7: "bool", 8: "str", 9: "arr", 10: "u64", 11: "i64", 12: "f64"}
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class R:
    def __init__(self, b):
        self.b = b
        self.p = 0

    def take(self, n):
        v = self.b[self.p:self.p + n]
        self.p += n
        return v

    def u32(self):
        return int.from_bytes(self.take(4), "little")

    def u64(self):
        return int.from_bytes(self.take(8), "little")

    def i64(self):
        return int.from_bytes(self.take(8), "little", signed=True)

    def string(self):
        n = self.u64()
        return self.take(n).decode("utf-8", "replace")

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et = self.u32()
            n = self.u64()
            return [self.value(et) for _ in range(n)]
        if t == 7:
            return bool(self.take(1)[0])
        if t == 6:
            return int.from_bytes(self.take(4), "little", signed=False)
        if t == 12:
            return self.i64()
        if t in (4, 5):
            return int.from_bytes(self.take(4), "little", signed=(t == 5))
        if t in (0, 1, 2, 3, 10, 11):
            return int.from_bytes(self.take(SZ[t]), "little", signed=(t in (1, 3, 11)))
        raise ValueError("bad type %d" % t)


def cat(name):
    n = name.lower()
    if "exps" in n:
        return "experts"
    if "per_layer_token_embd" in n:
        return "ple"
    if "attn" in n or "attention" in n:
        return "attention"
    if "token_embd" in n or "output" in n:
        return "embed"
    if "norm" in n:
        return "norms"
    return "other"


def nbytes_for(tname, nelem):
    if tname not in BLK:
        return nelem * TYPES.get(0, ("F32", 4))[1]
    blk, pb = BLK[tname]
    if nelem % blk:
        return -1
    return nelem // blk * pb


def report(path):
    with open(path, "rb") as f:
        b = f.read(64 << 20)
    r = R(b)
    magic = r.take(4)
    if magic != b"GGUF":
        raise SystemExit("not a GGUF: %r" % magic)
    ver = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    kv = {}
    for _ in range(n_kv):
        k = r.string()
        t = r.u32()
        v = r.value(t)
        kv[k] = v
    agg = collections.defaultdict(lambda: [0, 0, 0])
    types = collections.Counter()
    qtypes = collections.defaultdict(collections.Counter)
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        tt = r.u32()
        r.u64()  # offset
        nelem = 1
        for d in dims:
            nelem *= d
        tname = TYPES.get(tt, ("?%d" % tt, 0))[0]
        nb = nbytes_for(tname, nelem)
        c = cat(name)
        agg[c][0] += nelem
        agg[c][1] += max(nb, 0)
        agg[c][2] += 1
        types[tname] += 1
        qtypes[c][tname] += 1
    print("=" * 78)
    print("file: %s" % path)
    print("gguf v%d  tensors=%d  kv=%d  header=%d bytes" % (ver, n_tensors, n_kv, r.p))
    for k in sorted(kv):
        if k.startswith("qwen4exp") or k.startswith("general.quantization") \
                or k.startswith("general.file_type") or "ple" in k.lower() \
                or k.startswith("qwen3next") or "mtp" in k.lower():
            print("  KV %-46s = %s" % (k, str(kv[k])[:160]))
    print("%-12s %16s %16s %8s %8s" % ("category", "elements", "bytes", "GiB", "bpw"))
    for c, v in sorted(agg.items(), key=lambda kv2: -kv2[1][1]):
        print("%-12s %16d %16d %8.3f %8.3f  %s"
              % (c, v[0], v[1], v[1] / (1 << 30), v[1] * 8.0 / max(v[0], 1),
                 dict(qtypes[c])))
    te = sum(v[0] for v in agg.values())
    tb = sum(v[1] for v in agg.values())
    print("%-12s %16d %16d %8.3f %8.3f" % ("TOTAL", te, tb, tb / (1 << 30), tb * 8.0 / max(te, 1)))
    print()


for p in sys.argv[1:]:
    try:
        report(p)
    except Exception as e:
        print("FAILED %s: %s" % (p, e))
