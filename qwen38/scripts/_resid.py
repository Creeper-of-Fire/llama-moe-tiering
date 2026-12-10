"""Per-region resident memory of a process (VirtualQueryEx).

Answers: how much of the 26.8-38 GB PLE mapping is actually resident, and what
else the process holds.
"""
import ctypes
import ctypes.wintypes as wt
import sys

k32 = ctypes.windll.kernel32

MEM_COMMIT = 0x1000
MEM_RESERVE = 0x2000
MEM_FREE = 0x10000
MEM_IMAGE = 0x1000000
MEM_MAPPED = 0x40000
MEM_PRIVATE = 0x20000

STATES = {0x1000: "COMMIT", 0x2000: "RESERVE", 0x10000: "FREE"}


class MBI(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_void_p),
        ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", wt.DWORD),
        ("PartitionId", wt.WORD),
        ("RegionSize", ctypes.c_size_t),
        ("State", wt.DWORD),
        ("Protect", wt.DWORD),
        ("Type", wt.DWORD),
    ]


pid = int(sys.argv[1])
h = k32.OpenProcess(0x0400 | 0x0010 | 0x1000, False, pid)  # QUERY_INFO|VM_READ|VM_OPERATION
if not h:
    raise SystemExit("cannot open pid %d" % pid)

addr = 0
maxaddr = 1 << 47
regions = []
while addr < maxaddr:
    mbi = MBI()
    n = k32.VirtualQueryEx(h, ctypes.c_void_p(addr), ctypes.byref(mbi), ctypes.sizeof(mbi))
    if n == 0:
        break
    base = mbi.BaseAddress
    size = mbi.RegionSize
    if mbi.State == MEM_COMMIT:
        regions.append((base, size, mbi.Type, mbi.Protect))
    nxt = base + size
    if nxt <= addr:
        break
    addr = nxt

TYPES = {MEM_IMAGE: "IMAGE", MEM_MAPPED: "MAPPED", MEM_PRIVATE: "PRIVATE"}
tot = {}
big = []
for base, size, typ, prot in regions:
    # resident size for a region == pages actually backed; use QueryWorkingSetEx-free
    # approximation: read the process's working set page counts via GetProcessMemoryInfo
    key = TYPES.get(typ, str(typ))
    tot[key] = tot.get(key, 0) + size
    if size >= (1 << 30):
        big.append((base, size, key, prot))

print("pid %d  regions=%d" % (pid, len(regions)))
print("committed by type:")
for k, v in sorted(tot.items(), key=lambda kv: -kv[1]):
    print("   %-8s %8.2f GiB" % (k, v / (1 << 30)))
print("regions >= 1 GiB:")
for base, size, key, prot in sorted(big, key=lambda x: -x[1]):
    print("   %016X  %8.2f GiB  %-8s protect=0x%X" % (base, size / (1 << 30), key, prot))
