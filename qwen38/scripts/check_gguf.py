"""Summarise a converted GGUF: architecture, file type, tensor inventory.

  python check_gguf.py <file.gguf>
"""
import collections
import sys

sys.path.insert(0, r"C:\src\llama.cpp\gguf-py")
import gguf

path = sys.argv[1]
r = gguf.GGUFReader(path, "r")

print("file      : %s" % path)
print("tensors   : %d" % len(r.tensors))
for key in ("general.architecture", "general.file_type", "general.name",
            "qwen4exp.block_count", "qwen4exp.embedding_length",
            "qwen4exp.ple.layers", "qwen4exp.embedding_length_per_layer_input",
            "qwen4exp.context_length", "split.count", "split.tensors.count"):
    f = r.get_field(key)
    if f is None:
        continue
    v = f.parts[-1]
    try:
        v = v.tolist()
    except Exception:
        try:
            v = bytes(v).decode("utf-8", "replace")
        except Exception:
            v = str(v)
    print("%-42s = %s" % (key, v))

hist = collections.Counter()
for t in r.tensors:
    hist[str(t.tensor_type)] += 1
print("\ntype histogram:")
for k, v in sorted(hist.items(), key=lambda kv: -kv[1]):
    print("   %-6s %d" % (k, v))

print("\ninteresting tensors:")
for t in r.tensors:
    n = str(t.name)
    if ("ffn_gate_exps" in n or "ffn_up_exps" in n or "ffn_down_exps" in n
            or "per_layer_token_embd" in n or n in ("token_embd.weight", "output.weight")
            or n.endswith("attn_qkv.weight")):
        print("   %-46s type %-3d shape %-22s %d bytes"
              % (n, int(t.tensor_type), list(t.shape), t.n_bytes))

total = sum(t.n_bytes for t in r.tensors)
print("\ntotal tensor bytes: %d (%.2f GiB)" % (total, total / (1 << 30)))
