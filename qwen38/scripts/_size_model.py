"""Per-category parameter/byte accounting for a GGUF file.

  python _size_model.py <file.gguf> [more.gguf ...]
"""
import collections
import sys

sys.path.insert(0, r"C:\src\llama.cpp\gguf-py")
import gguf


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


def report(path):
    r = gguf.GGUFReader(path, "r")
    agg = collections.defaultdict(lambda: [0, 0, 0])  # elements, bytes, tensors
    types = collections.Counter()
    for t in r.tensors:
        c = cat(str(t.name))
        el = 1
        for d in t.shape:
            el *= int(d)
        agg[c][0] += el
        agg[c][1] += int(t.n_bytes)
        agg[c][2] += 1
        types[str(t.tensor_type)] += 1
    print("=" * 78)
    print("file: %s" % path)
    print("tensors: %d   types: %s" % (len(r.tensors), dict(types)))
    tot_e = sum(v[0] for v in agg.values())
    tot_b = sum(v[1] for v in agg.values())
    print("%-12s %16s %16s %8s %8s" % ("category", "elements", "bytes", "GiB", "bpw"))
    for c, v in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        print("%-12s %16d %16d %8.3f %8.3f" % (c, v[0], v[1], v[1] / (1 << 30), v[1] * 8.0 / v[0]))
    print("%-12s %16d %16d %8.3f %8.3f" % ("TOTAL", tot_e, tot_b, tot_b / (1 << 30), tot_b * 8.0 / tot_e))
    print()


for p in sys.argv[1:]:
    report(p)
