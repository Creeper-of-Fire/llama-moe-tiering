"""Feasibility model for Qwen3.8-Flash-Next builds on this machine.

Calibrated on two real runs (production IQ3_XXS and the NVFP4 build).
  python _fit_model.py
"""
GB = 1e9
GIB = 1 << 30

RAM_TOTAL_GB = 100.56
VRAM_MIB = 32607
COMMIT_LIMIT_GB = 233.1
MOE_CACHE_MIB = 8000
KV_MIB = 6144 + 1536
COMPUTE_MIB = 9577

EXPERT_ELEMENTS = 120796102656
ELEMS_PER_BPW = EXPERT_ELEMENTS / 8.0
PLE_BYTES = 28800138240
MISC_GB = 1.5
COMMIT_OVERHEAD_GB = 63.0

ANCHORS = [
    ("IQ3_XXS (production)", 2.842, 76131258880, 31.1, 37.6, 21.9),
    ("NVFP4", 4.500, 106774956544, 2.1, 9.47, 31.0),
]


def free_ram_gb(bpw):
    return RAM_TOTAL_GB - ELEMS_PER_BPW * bpw / GB - PLE_BYTES / GB - MISC_GB


def hit_rate(bpw):
    pts = []
    for name, b, wb, fr, hit, dec in ANCHORS:
        exp_gib = ELEMS_PER_BPW * b / GIB
        frac = MOE_CACHE_MIB / (exp_gib * 1024.0)
        pts.append((frac, hit))
    (f1, h1), (f2, h2) = pts
    k = (h1 - h2) / (f1 - f2)
    a = h1 - k * f1
    frac = MOE_CACHE_MIB / ((ELEMS_PER_BPW * bpw / GIB) * 1024.0)
    return max(0.0, min(h1, a + k * frac))


def decode_ms(bpw):
    pts = []
    for name, b, wb, fr, hit, dec in ANCHORS:
        miss = (1 - hit / 100.0) * (ELEMS_PER_BPW * b) / GB
        pts.append((miss, dec))
    (m1, d1), (m2, d2) = pts
    k = (d2 - d1) / (m2 - m1)
    a = d1 - k * m1
    hit = hit_rate(bpw)
    miss = (1 - hit / 100.0) * (ELEMS_PER_BPW * bpw) / GB
    return a + k * miss, hit, miss


ROWS = [
    ("IQ3_XXS (production)", 2.842, 70.90),
    ("IQ3_S", 3.4375, 77.99),
    ("IQ4_XS", 4.25, 87.25),
    ("Q4_K", 4.50, 103.69),
    ("Q4_K (NVFP4 envelope)", 4.50, 99.44),
    ("Q5_K", 5.50, 147.42),
    ("Q6_K", 6.5625, 157.55),
    ("Q8_0", 8.50, 175.30),
]

print("%-26s %6s %8s %8s %9s %9s %7s %8s %9s %s" % (
    "build", "bpw", "expGiB", "wtGiB", "freeRAM", "commit", "hit%", "dec ms", "missMB", "verdict"))
print("-" * 134)
for label, bpw, w in ROWS:
    fr = free_ram_gb(bpw)
    dec, hit, miss = decode_ms(bpw)
    exp_gib = ELEMS_PER_BPW * bpw / GIB
    commit = w * GIB / GB + COMMIT_OVERHEAD_GB
    vram = MOE_CACHE_MIB + KV_MIB + COMPUTE_MIB + 3953
    verdict = "OK" if (fr >= 0 and commit <= COMMIT_LIMIT_GB and vram <= VRAM_MIB) else (
        "NO: RAM" if fr < 0 else ("NO: commit" if commit > COMMIT_LIMIT_GB else "NO: VRAM"))
    print("%-26s %6.3f %8.2f %8.2f %8.1fG %8.1fG %6.1f%% %8.1f %9.1f %s" % (
        label, bpw, exp_gib, w, fr, commit, hit, dec, miss, verdict))

print()
print("expert budget ceiling (PLE stays resident):")
for target in (0, 5, 10):
    budget = RAM_TOTAL_GB - PLE_BYTES / GB - MISC_GB - target
    print("   free RAM >= %2d GB -> experts <= %6.1f GB -> expert bpw <= %.3f"
          % (target, budget, budget / (ELEMS_PER_BPW / GB)))
print()
print("if the 26.8 GiB PLE could be dropped / not resident:")
for target in (5,):
    budget = RAM_TOTAL_GB - MISC_GB - target
    print("   free RAM >= %2d GB -> experts <= %6.1f GB -> expert bpw <= %.3f"
          % (target, budget, budget / (ELEMS_PER_BPW / GB)))
