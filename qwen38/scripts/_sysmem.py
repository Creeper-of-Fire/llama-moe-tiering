import ctypes
from ctypes import wintypes

psapi = ctypes.WinDLL("psapi")


class PERF_INFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCacheTotal", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("PageCount", ctypes.c_size_t),
        ("ResidualPageCount", ctypes.c_size_t),
        ("FreePageCount", ctypes.c_size_t),
        ("TotalPageCount", ctypes.c_size_t),
    ]


pi = PERF_INFO()
pi.cbSize = ctypes.sizeof(PERF_INFO)
ok = psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cbSize)
GB = 1024.0 ** 3
print("GetPerformanceInfo ok:", bool(ok))
print("page size          : %d" % pi.PageSize)
print("commit total       : %8.2f GB" % (pi.CommitTotal * pi.PageSize / GB))
print("commit limit       : %8.2f GB" % (pi.CommitLimit * pi.PageSize / GB))
print("commit peak        : %8.2f GB" % (pi.CommitPeak * pi.PageSize / GB))
print("physical total     : %8.2f GB" % (pi.PhysicalTotal * pi.PageSize / GB))
print("physical available : %8.2f GB" % (pi.PhysicalAvailable * pi.PageSize / GB))
print("system cache       : %8.2f GB   (standby+modified, reclaimable)" % (pi.SystemCacheTotal * pi.PageSize / GB))
print("kernel total       : %8.2f GB" % (pi.KernelTotal * pi.PageSize / GB))
print("kernel paged       : %8.2f GB" % (pi.KernelPaged * pi.PageSize / GB))
print("kernel nonpaged    : %8.2f GB" % (pi.KernelNonpaged * pi.PageSize / GB))
