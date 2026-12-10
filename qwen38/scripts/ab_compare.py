"""Compare two ab_probe.py result files prompt by prompt.

  python ab_compare.py iq3_xxs iq4_xs
"""
import json
import re
import sys

LOG = r"C:\src\qwen38\logs"


def load(label):
    with open(r"%s\ab-%s.json" % (LOG, label), encoding="utf-8") as f:
        return json.load(f)["results"]


a_label, b_label = sys.argv[1], sys.argv[2]
A, B = load(a_label), load(b_label)
print("=== per prompt ===")
print("%-3s %-9s | %-28s | %-28s" % ("#", "group", a_label, b_label))
print("-" * 96)
for x, y in zip(A, B):
    def fmt(r):
        return "tok=%-4s %5.1fs %5.1f t/s" % (
            r.get("predicted_n"), r.get("wall_ms", 0) / 1000.0,
            r.get("predicted_per_second") or 0)
    print("%-3d %-9s | %-28s | %-28s" % (x["i"], x["group"], fmt(x), fmt(y)))

def total(rows, key):
    return sum(r.get(key) or 0 for r in rows)

print("")
print("%-26s %12s %12s" % ("", a_label, b_label))
for key, label in (("predicted_n", "generated tokens"),
                   ("prompt_n", "prompt tokens"),
                   ("wall_ms", "total wall (ms)")):
    print("%-26s %12d %12d" % (label, total(A, key), total(B, key)))
print("%-26s %12.1f %12.1f" % ("mean decode t/s",
      total(A, "predicted_n") / max(total(A, "predicted_ms"), 1) * 1000,
      total(B, "predicted_n") / max(total(B, "predicted_ms"), 1) * 1000))
print("%-26s %12d %12d" % ("refused", sum(1 for r in A if r.get("refused")),
                           sum(1 for r in B if r.get("refused"))))

print("")
print("=== answers side by side ===")
for x, y in zip(A, B):
    print("")
    print("### [%d] %s" % (x["i"], x["group"]))
    print("  Q : %s" % x["prompt"][:150])
    ta = (x.get("text") or "").strip()
    tb = (y.get("text") or "").strip()
    print("  A(%s): %s" % (a_label, ta[:400].replace("\n", "\n         ")))
    print("  B(%s): %s" % (b_label, tb[:400].replace("\n", "\n         ")))
