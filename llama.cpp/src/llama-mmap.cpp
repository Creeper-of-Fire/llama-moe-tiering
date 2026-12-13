#include "llama-mmap.h"

#include "llama-impl.h"

#include "ggml.h"

#include <cstring>
#include <climits>
#include <cstdlib>
#include <stdexcept>
#include <cerrno>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <malloc.h>

    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #ifndef PATH_MAX
        #define PATH_MAX MAX_PATH
    #endif
    #include <io.h>

#    define llama_mmap_ftell _ftelli64
#    define llama_mmap_fseek _fseeki64

// TODO: consider moving to llama-impl.h if needed in more places
static std::string llama_format_win_err(DWORD err) {
    LPSTR buf;
    size_t size = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                 NULL, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&buf, 0, NULL);
    if (!size) {
        return "FormatMessageA failed";
    }
    std::string ret(buf, size);
    LocalFree(buf);
    return ret;
}

// llama_file

struct llama_file::impl {
    HANDLE fp_win32;
    HANDLE h_unbuffered = INVALID_HANDLE_VALUE;
    void * unbuf_stage  = nullptr;
    size_t unbuf_cap    = 0;
    size_t unbuf_align  = 4096;
    bool   unbuf_tried  = false;
    std::string fname_utf8;

    std::string GetErrorMessageWin32(DWORD error_code) const {
        std::string ret;
        LPSTR lpMsgBuf = NULL;
        DWORD bufLen = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                    NULL, error_code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&lpMsgBuf, 0, NULL);
        if (!bufLen) {
            ret = format("Win32 error code: %lx", error_code);
        } else {
            ret = lpMsgBuf;
            LocalFree(lpMsgBuf);
        }

        return ret;
    }

    impl(const char * fname, const char * mode, [[maybe_unused]] const bool use_direct_io = false)
        : fname_utf8(fname ? fname : "") {
        fp = ggml_fopen(fname, mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname, strerror(errno)));
        }
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : owns_fp(false) {
        fp = file;
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        LARGE_INTEGER li;
        li.QuadPart = 0;
        BOOL ret = SetFilePointerEx(fp_win32, li, &li, FILE_CURRENT);
        if (!ret) {
            throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }

        return li.QuadPart;
    }

    void seek(size_t offset, int whence) const {
        static_assert(SEEK_SET == FILE_BEGIN, "SEEK_SET != FILE_BEGIN");
        static_assert(SEEK_CUR == FILE_CURRENT, "SEEK_CUR != FILE_CURRENT");
        static_assert(SEEK_END == FILE_END, "SEEK_END != FILE_END");

        LARGE_INTEGER li;
        li.QuadPart = offset;
        BOOL ret = SetFilePointerEx(fp_win32, li, NULL, whence);
        if (!ret) {
            throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }
    }

    void read_raw(void * ptr, size_t len) {
        size_t bytes_read = 0;
        while (bytes_read < len) {
            size_t chunk_size = std::min<size_t>(len - bytes_read, 64*1024*1024);
            DWORD chunk_read = 0;
            BOOL result = ReadFile(fp_win32, reinterpret_cast<char*>(ptr) + bytes_read, chunk_size, &chunk_read, NULL);
            if (!result) {
                throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
            }
            if (chunk_read < chunk_size || chunk_read == 0) {
                throw std::runtime_error("unexpectedly reached end of file");
            }

            bytes_read += chunk_read;
        }
    }

    uint32_t read_u32() {
        uint32_t val;
        read_raw(&val, sizeof(val));
        return val;
    }

    void write_raw(const void * ptr, size_t len) const {
        size_t bytes_written = 0;
        while (bytes_written < len) {
            size_t chunk_size = std::min<size_t>(len - bytes_written, 64*1024*1024);
            DWORD chunk_written = 0;
            BOOL result = WriteFile(fp_win32, reinterpret_cast<char const*>(ptr) + bytes_written, chunk_size, &chunk_written, NULL);
            if (!result) {
                throw std::runtime_error(format("write error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
            }
            if (chunk_written < chunk_size || chunk_written == 0) {
                throw std::runtime_error("unexpectedly failed to write bytes");
            }

            bytes_written += chunk_written;
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
        return true;
    }

    void release_unbuffered() {
        if (unbuf_stage != nullptr) {
            VirtualFree(unbuf_stage, 0, MEM_RELEASE);
            unbuf_stage = nullptr;
            unbuf_cap   = 0;
        }
        if (h_unbuffered != INVALID_HANDLE_VALUE) {
            CloseHandle(h_unbuffered);
            h_unbuffered = INVALID_HANDLE_VALUE;
        }
    }

    bool ensure_unbuffered() {
        if (h_unbuffered != INVALID_HANDLE_VALUE && unbuf_stage != nullptr) {
            return true;
        }
        if (unbuf_tried || fname_utf8.empty()) {
            return false;
        }
        unbuf_tried = true;

        int wlen = MultiByteToWideChar(CP_UTF8, 0, fname_utf8.c_str(), -1, nullptr, 0);
        if (wlen <= 0) {
            return false;
        }
        std::wstring wpath((size_t) wlen, L'\0');
        if (MultiByteToWideChar(CP_UTF8, 0, fname_utf8.c_str(), -1, wpath.data(), wlen) <= 0) {
            return false;
        }

        HANDLE h = CreateFileW(
            wpath.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_WARN("%s: CreateFileW(FILE_FLAG_NO_BUFFERING) failed for '%s': %s; falling back to buffered IO\n",
                    __func__, fname_utf8.c_str(), GetErrorMessageWin32(GetLastError()).c_str());
            return false;
        }

        size_t align = 4096;
        FILE_STORAGE_INFO sinfo{};
        if (GetFileInformationByHandleEx(h, FileStorageInfo, &sinfo, sizeof(sinfo))) {
            if (sinfo.PhysicalBytesPerSectorForPerformance > align) {
                align = sinfo.PhysicalBytesPerSectorForPerformance;
            }
            if (sinfo.LogicalBytesPerSector > align) {
                align = sinfo.LogicalBytesPerSector;
            }
        }
        // round align up to power of two if needed
        size_t pow2 = 4096;
        while (pow2 < align) {
            pow2 <<= 1;
        }
        align = pow2;

        const size_t cap = ((size_t) LLAMA_DIRECT_IO_BUFFER_SIZE + align - 1) & ~(align - 1);
        void * stage = VirtualAlloc(nullptr, cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (stage == nullptr) {
            CloseHandle(h);
            return false;
        }

        h_unbuffered = h;
        unbuf_stage  = stage;
        unbuf_cap    = cap;
        unbuf_align  = align;
        LLAMA_LOG_INFO("%s: opened unbuffered reader for '%s' (align=%zu, stage=%.1f MiB)\n",
                __func__, fname_utf8.c_str(), unbuf_align, unbuf_cap / (1024.0 * 1024.0));
        return true;
    }

    void read_at_unbuffered(size_t offset, void * ptr, size_t len) {
        if (len == 0) {
            return;
        }
        if (offset + len > size) {
            throw std::runtime_error("unexpectedly reached end of file");
        }
        if (!ensure_unbuffered()) {
            seek(offset, SEEK_SET);
            read_raw(ptr, len);
            return;
        }

        const size_t align        = unbuf_align;
        const size_t aligned_off  = offset & ~(align - 1);
        const size_t head_skip    = offset - aligned_off;
        const size_t total_span   = head_skip + len;
        const size_t aligned_span = (total_span + align - 1) & ~(align - 1);

        LARGE_INTEGER li;
        li.QuadPart = (LONGLONG) aligned_off;
        if (!SetFilePointerEx(h_unbuffered, li, nullptr, FILE_BEGIN)) {
            throw std::runtime_error(format("unbuffered seek error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }

        size_t file_done = 0;
        size_t copied    = 0;
        size_t skip      = head_skip;
        while (copied < len) {
            const size_t rem_aligned = aligned_span - file_done;
            const size_t want        = std::min<size_t>(unbuf_cap, rem_aligned);
            DWORD got = 0;
            if (!ReadFile(h_unbuffered, unbuf_stage, (DWORD) want, &got, nullptr)) {
                throw std::runtime_error(format("unbuffered read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
            }
            if (got == 0) {
                throw std::runtime_error("unexpectedly reached end of file during unbuffered read");
            }
            if ((size_t) got <= skip) {
                throw std::runtime_error("unexpectedly short unbuffered read before payload");
            }
            const size_t avail      = (size_t) got - skip;
            const size_t to_copy    = std::min(avail, len - copied);
            std::memcpy(reinterpret_cast<char *>(ptr) + copied,
                        reinterpret_cast<const char *>(unbuf_stage) + skip,
                        to_copy);
            copied    += to_copy;
            file_done += (size_t) got;
            skip       = 0;
        }
    }

    ~impl() {
        release_unbuffered();
        if (fp && owns_fp) {
            std::fclose(fp);
        }
    }


    size_t read_alignment() const {
        return alignment;
    }

    size_t alignment = 1;

    FILE * fp{};
    size_t size{};
    bool owns_fp = true;
};

llama_file::llama_file(const char * fname, const char * mode, const bool use_direct_io) :
    pimpl(std::make_unique<impl>(fname, mode, use_direct_io)) {}

llama_file::llama_file(FILE * file) : pimpl(std::make_unique<impl>(file)) {}

llama_file::~llama_file() = default;

size_t llama_file::tell() const { return pimpl->tell(); }
size_t llama_file::size() const { return pimpl->size; }

size_t llama_file::read_alignment() const { return pimpl->read_alignment(); }
bool llama_file::has_direct_io() const { return pimpl->has_direct_io(); }

int llama_file::file_id() const {
    return _fileno(pimpl->fp);
}

void llama_file::seek(size_t offset, int whence) const { pimpl->seek(offset, whence); }
void llama_file::read_raw(void * ptr, size_t len) { pimpl->read_raw(ptr, len); }
void llama_file::read_raw_unsafe(void * ptr, size_t len) { pimpl->read_raw(ptr, len); }
void llama_file::read_at_unbuffered(size_t offset, void * ptr, size_t len) { pimpl->read_at_unbuffered(offset, ptr, len); }
void llama_file::release_unbuffered() { pimpl->release_unbuffered(); }

uint32_t llama_file::read_u32() { return pimpl->read_u32(); }

void llama_file::write_raw(const void * ptr, size_t len) const { pimpl->write_raw(ptr, len); }
void llama_file::write_u32(uint32_t val) const { pimpl->write_u32(val); }

// llama_mmap

// merge `ranges` and return their complement within [0, limit)
static llama_mmap::ranges ranges_complement(llama_mmap::ranges ranges, size_t limit) {
    llama_mmap::ranges res;
    std::sort(ranges.begin(), ranges.end());

    size_t pos = 0;
    for (const auto & range : ranges) {
        const size_t beg = std::min(range.first,  limit);
        const size_t end = std::min(range.second, limit);
        if (beg > pos) {
            res.emplace_back(pos, beg);
        }
        pos = std::max(pos, end);
    }
    if (pos < limit) {
        res.emplace_back(pos, limit);
    }

    return res;
}

struct llama_mmap::impl {
    HANDLE hMapping = nullptr;

    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges) {
        GGML_UNUSED(numa);

        size = file->size();

        HANDLE hFile = (HANDLE) _get_osfhandle(file->file_id());

        hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);

        if (hMapping == NULL) {
            DWORD error = GetLastError();
            throw std::runtime_error(format("CreateFileMappingA failed: %s", llama_format_win_err(error).c_str()));
        }

        addr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
        DWORD error = GetLastError();

        if (addr == NULL) {
            CloseHandle(hMapping);
            throw std::runtime_error(format("MapViewOfFile failed: %s", llama_format_win_err(error).c_str()));
        }

        if (prefetch > 0) {
            BOOL (WINAPI *pPrefetchVirtualMemory) (HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
            HMODULE hKernel32 = GetModuleHandleW(L"kernel32.dll");

            pPrefetchVirtualMemory = (decltype(pPrefetchVirtualMemory))(void *) GetProcAddress(hKernel32, "PrefetchVirtualMemory");

            if (pPrefetchVirtualMemory) {
                std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
                for (const auto & range : ranges_complement(lazy_ranges, std::min(size, prefetch))) {
                    WIN32_MEMORY_RANGE_ENTRY entry;
                    entry.VirtualAddress = (char *) addr + range.first;
                    entry.NumberOfBytes  = (SIZE_T) (range.second - range.first);
                    entries.push_back(entry);
                }
                if (!entries.empty() &&
                        !pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0)) {
                    LLAMA_LOG_WARN("warning: PrefetchVirtualMemory failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
        }
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);
    }

    ~impl() {
        if (hMapping) {
            if (addr) {
                if (!UnmapViewOfFile(addr)) {
                    LLAMA_LOG_WARN("warning: UnmapViewOfFile failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
            if (!CloseHandle(hMapping)) {
                LLAMA_LOG_WARN("warning: CloseHandle failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
            }
        }
    }

    void * addr;
    size_t size;
};

llama_mmap::llama_mmap(struct llama_file * file, size_t prefetch, bool numa,
        const ranges & lazy_ranges) : pimpl(std::make_unique<impl>(file, prefetch, numa, lazy_ranges)) {}
llama_mmap::~llama_mmap() = default;

size_t llama_mmap::size() const { return pimpl->size; }
void * llama_mmap::addr() const { return pimpl->addr; }

void llama_mmap::unmap_fragment(size_t first, size_t last) { pimpl->unmap_fragment(first, last); }

const bool llama_mmap::SUPPORTED  = true;

// llama_mlock

struct llama_mlock::impl {
    static size_t lock_granularity() {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
    }

    bool raw_lock(void * ptr, size_t len) const {
        for (int tries = 1; ; tries++) {
            if (VirtualLock(ptr, len)) {
                return true;
            }
            if (tries == 2) {
                LLAMA_LOG_WARN("warning: failed to VirtualLock %zu-byte buffer (after previously locking %zu bytes): %s\n",
                    len, size, llama_format_win_err(GetLastError()).c_str());
                return false;
            }

            SIZE_T min_ws_size, max_ws_size;
            if (!GetProcessWorkingSetSize(GetCurrentProcess(), &min_ws_size, &max_ws_size)) {
                LLAMA_LOG_WARN("warning: GetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
            size_t increment = len + 1048576;
            min_ws_size += increment;
            max_ws_size += increment;
            if (!SetProcessWorkingSetSize(GetCurrentProcess(), min_ws_size, max_ws_size)) {
                LLAMA_LOG_WARN("warning: SetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
        }
    }

    static void raw_unlock(void * ptr, size_t len) {
        if (!VirtualUnlock(ptr, len)) {
            LLAMA_LOG_WARN("warning: failed to VirtualUnlock buffer: %s\n",
                    llama_format_win_err(GetLastError()).c_str());
        }
    }

    impl() : addr(NULL), size(0), failed_already(false) {}

    void init(void * ptr) {
        GGML_ASSERT(addr == NULL && size == 0);
        addr = ptr;
    }

    void grow_to(size_t target_size) {
        GGML_ASSERT(addr);
        if (failed_already) {
            return;
        }
        size_t granularity = lock_granularity();
        target_size = (target_size + granularity - 1) & ~(granularity - 1);
        if (target_size > size) {
            if (raw_lock((uint8_t *) addr + size, target_size - size)) {
                size = target_size;
            } else {
                failed_already = true;
            }
        }
    }

    void * addr;
    size_t size;

    bool failed_already;
};

llama_mlock::llama_mlock() : pimpl(std::make_unique<impl>()) {}
llama_mlock::~llama_mlock() = default;

void llama_mlock::init(void * ptr) { pimpl->init(ptr); }
void llama_mlock::grow_to(size_t target_size) { pimpl->grow_to(target_size); }

const bool llama_mlock::SUPPORTED = true;

void llama_prefetch(llama_memory_ranges mr) {
    if (mr.empty()) {
        return;
    }

    using prefetch_virtual_memory_t = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const auto pPrefetchVirtualMemory = (prefetch_virtual_memory_t) (void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    if (!pPrefetchVirtualMemory) {
        return;
    }

    static const long page_size = [] {
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return (long) info.dwPageSize;
    }();
    if (page_size <= 0) {
        return;
    }

    const size_t page = (size_t) page_size;
    std::sort(mr.begin(), mr.end(), [](const llama_memory_range & a, const llama_memory_range & b) {
        return (uintptr_t) a.addr < (uintptr_t) b.addr;
    });

    uintptr_t begin = 0, end = 0;
    // collect the mr and prefetch them in one call, so the reads can be issued concurrently
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    auto prefetch = [&]() {
        entries.push_back({ (PVOID) begin, (SIZE_T) (end - begin) });
        return true;
    };
    for (const auto & range : mr) {
        if (!range.addr || range.size == 0) {
            continue;
        }
        const uintptr_t pointer = (uintptr_t) range.addr;
        const uintptr_t first = pointer / page * page;
        const uintptr_t last = (pointer + range.size + page - 1) / page * page;
        if (end && first > end) {
            if (!prefetch()) {
                return;
            }
            end = 0;
        }
        if (!end) {
            begin = first;
        }
        end = std::max(end, last);
    }
    if (end) {
        prefetch();
    }
    if (!entries.empty() && !pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0)) {
        LLAMA_LOG_WARN("llama_prefetch: PrefetchVirtualMemory failed: %s\n",
                llama_format_win_err(GetLastError()).c_str());
    }
}

size_t llama_path_max() {
    return PATH_MAX;
}

const std::string & llama_file::path() const { return pimpl->fname_utf8; }

// ---- fork: 并发无缓冲读 ----

struct llama_io_pending::impl {
    std::vector<OVERLAPPED>   ov;
    std::vector<HANDLE>       ev;
    std::vector<llama_io_req> reqs;
    std::vector<size_t>       heads;   // 每个请求在对齐 slot 里的起始偏移
    char *  stage     = nullptr;
    size_t stage_cap = 0;
    size_t max_span  = 0;
    bool   submitted = false;

    // 多线程提交时不能抛异常，失败记在这里由 submit() 统一报
    std::atomic<bool>   failed{false};
    std::atomic<DWORD>  err_code{0};

    ~impl() {
        for (HANDLE e : ev) {
            if (e) {
                CloseHandle(e);
            }
        }
        if (stage) {
            _aligned_free(stage);
        }
    }
};

llama_io_pending::llama_io_pending() : pimpl(std::make_unique<impl>()) {}
llama_io_pending::~llama_io_pending() = default;
llama_io_pending::llama_io_pending(llama_io_pending &&) noexcept = default;
llama_io_pending & llama_io_pending::operator=(llama_io_pending &&) noexcept = default;

struct llama_direct_reader::impl {
    HANDLE      h     = INVALID_HANDLE_VALUE;
    size_t      align = 4096;
    std::string path;

    // staging 预算
    static size_t stage_budget() {
        static const size_t mib = [] {
            const char * e = getenv("LLAMA_PLE_DIRECT_STAGE_MIB");
            const long   v = e ? atol(e) : 0;
            return (size_t) (v > 0 ? v : 128);
        }();
        return mib * 1024 * 1024;
    }

    // 单批提交上限。实测两头都不行：
    //   QD 64    -> prefill 分 350 批，每批之间有同步点，NVMe 队列在批次边界被排空
    //   QD 22368 -> 一次交给驱动 2 万多个 OVERLAPPED，内核为每个分配 IRP，反而更慢
    //              （decode 102.84 -> 98.9 t/s，TTFT 2409 -> 2675 ms）
    // 512 是实测甜点。LLAMA_PLE_DIRECT_QD 可覆盖。
    static size_t batch_cap() {
        static const size_t cap = [] {
            const char * e = getenv("LLAMA_PLE_DIRECT_QD");
            const long   v = e ? atol(e) : 0;
            return (size_t) (v > 0 ? v : 512);
        }();
        return cap;
    }

    // 并行提交的线程数。独立 probe 实测：同一句柄 4 线程提交 15.5 -> 5.9 us/read，
    // 句柄数不影响（1 句柄 5.9 vs 4 句柄 5.7），所以内核没有锁多线程提交。
    // 之前实现里 4 线程反而慢 2.6 倍，是因为每个批次都新建 4 个 std::thread 再 join，
    // prefill 53 批就是 212 次线程创建。改成常驻线程池后这个问题消失。
    // 两条路径分开给旋钮，默认值各自有实测依据（RTX 4080 SUPER + Predator GM7 NVMe）：
    //   decode  16 行：4 线程 0.21 ms；2 线程 0.276 ms；池开到 8 仍被 n/4 封在 4
    //   verify  32 行：8 线程中位 0.255 ms；4 线程 0.30 ms
    //   prefill 2 万+行：8 线程 90 ms；4 线程 105 ms；2 线程 173 ms
    static size_t threads_decode() {
        static const size_t n = [] {
            const char * e = getenv("LLAMA_PLE_DIRECT_THREADS_DECODE");
            const long   v = e ? atol(e) : 0;
            return (size_t) (v > 0 ? v : 4);
        }();
        return n;
    }

    static size_t threads_prefill() {
        static const size_t n = [] {
            const char * e = getenv("LLAMA_PLE_DIRECT_THREADS_PREFILL");
            const long   v = e ? atol(e) : 0;
            return (size_t) (v > 0 ? v : 8);
        }();
        return n;
    }

    static size_t pool_size() {
        return std::max(threads_decode(), threads_prefill());
    }

    // 线程数按规模封顶：每线程至少 4 行。16 行 -> 最多 4 线程，32 行 -> 最多 8。
    static size_t cap_threads(size_t want, size_t n) {
        return std::max<size_t>(1, std::min({ want, pool_size(), n / 4 }));
    }

    // 常驻线程池：submit 时只发任务，不建线程
    struct pool_t {
        std::vector<std::thread>    threads;
        std::mutex                  mtx;
        std::condition_variable     cv_work;
        std::condition_variable     cv_done;

        llama_io_pending::impl * p        = nullptr;
        size_t                  n        = 0;   // 本轮请求总数
        size_t                  n_th     = 0;   // 本轮参与的线程数
        size_t                  n_active = 0;
        uint64_t                generation = 0;
        bool                    stop       = false;
    } pool;

    impl() {
        const size_t n = pool_size();
        if (n <= 1) {
            return;
        }
        pool.threads.reserve(n);
        for (size_t t = 0; t < n; ++t) {
            pool.threads.emplace_back([this, t]() { pool_worker(t); });
        }
    }

    ~impl() {
        if (!pool.threads.empty()) {
            {
                std::lock_guard<std::mutex> lock(pool.mtx);
                pool.stop = true;
            }
            pool.cv_work.notify_all();
            for (auto & th : pool.threads) {
                th.join();
            }
        }
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
            h = INVALID_HANDLE_VALUE;
        }
    }

    void pool_worker(size_t tid) {
        uint64_t seen = 0;

        std::unique_lock<std::mutex> lock(pool.mtx);
        while (true) {
            pool.cv_work.wait(lock, [&]() { return pool.stop || pool.generation != seen; });
            if (pool.stop) {
                return;
            }
            seen = pool.generation;

            const size_t n    = pool.n;
            const size_t n_th = pool.n_th;
            if (tid >= n_th) {
                continue;   // 本轮用不到这个线程，n_active 也不该由它递减
            }

            llama_io_pending::impl * p = pool.p;
            const size_t beg = n * tid / n_th;
            const size_t end = n * (tid + 1) / n_th;

            lock.unlock();
            submit_range(*p, beg, end);
            lock.lock();

            if (--pool.n_active == 0) {
                pool.cv_done.notify_all();
            }
        }
    }

    // 这批请求对齐后的 span 上界。PLE 的一行只有 72 bytes，但 NO_BUFFERING 要求 offset 和
    // size 都落在扇区边界上，所以每行至少读一个扇区，行跨扇区时读两个。
    static size_t span_of(const std::vector<llama_io_req> & reqs, size_t align) {
        size_t max_span = 0;
        for (const auto & r : reqs) {
            const size_t head = r.offset - (r.offset & ~(align - 1));
            max_span = std::max(max_span, (head + r.len + align - 1) & ~(align - 1));
        }
        return max_span;
    }

    bool open(const std::string & p) {
        path = p;
        if (p.empty()) {
            return false;
        }

        int wlen = MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, nullptr, 0);
        if (wlen <= 0) {
            return false;
        }
        std::wstring wpath((size_t) wlen, L'\0');
        if (MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, wpath.data(), wlen) <= 0) {
            return false;
        }

        // 与 llama_file 的同步无缓冲读不同，这里是随机读：不带 FILE_FLAG_SEQUENTIAL_SCAN，
        // 否则系统会按顺序访问的假设做预读，而行号是 XOR hash，段内完全随机。
        HANDLE handle = CreateFileW(wpath.c_str(), GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr, OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_WARN("%s: CreateFileW(FILE_FLAG_NO_BUFFERING) failed for '%s': %s\n",
                    __func__, p.c_str(), llama_format_win_err(GetLastError()).c_str());
            return false;
        }

        size_t a = 4096;
        FILE_STORAGE_INFO sinfo{};
        if (GetFileInformationByHandleEx(handle, FileStorageInfo, &sinfo, sizeof(sinfo))) {
            a = std::max<size_t>(a, sinfo.PhysicalBytesPerSectorForPerformance);
            a = std::max<size_t>(a, sinfo.LogicalBytesPerSector);
        }
        size_t pow2 = 4096;
        while (pow2 < a) {
            pow2 <<= 1;
        }
        align = pow2;
        h     = handle;

        // loader 路径只有 WARN 级输出，INFO 会看不见
        LLAMA_LOG_WARN("%s: opened direct reader for '%s' (align=%zu, stage budget=%zu MiB)\n",
                __func__, p.c_str(), align, stage_budget() / (1024*1024));
        return true;
    }

    // 提交后立即返回，IO 在飞行中。staging / event 挂在 out 上，跨调用复用，
    // decode 每 token 调一次也不会反复 CreateEventW。
    void submit(const std::vector<llama_io_req> & reqs, llama_io_pending & out, size_t n_th) {
        if (reqs.empty()) {
            return;
        }
        if (h == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("direct reader: submit on a closed reader");
        }

        const size_t A = align;
        auto & p = *out.pimpl;

        p.reqs     = reqs;
        p.max_span = span_of(reqs, A);
        p.heads.assign(reqs.size(), 0);
        for (size_t i = 0; i < reqs.size(); ++i) {
            p.heads[i] = reqs[i].offset - (reqs[i].offset & ~(A - 1));
        }

        const size_t stage_bytes = reqs.size() * p.max_span;
        if (p.stage_cap < stage_bytes) {
            if (p.stage) {
                _aligned_free(p.stage);
                p.stage = nullptr;
            }
            p.stage = (char *) _aligned_malloc(stage_bytes, A);
            if (p.stage == nullptr) {
                throw std::runtime_error("direct reader: staging alloc failed");
            }
            p.stage_cap = stage_bytes;
        }

        if (p.ev.size() < reqs.size()) {
            const size_t old = p.ev.size();
            p.ev.resize(reqs.size(), nullptr);
            for (size_t i = old; i < reqs.size(); ++i) {
                p.ev[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (p.ev[i] == nullptr) {
                    throw std::runtime_error(format("direct reader: CreateEventW failed: %s",
                            llama_format_win_err(GetLastError()).c_str()));
                }
            }
        }
        p.ov.resize(reqs.size());
        p.failed   = false;
        p.err_code = 0;

        // 一次性全部提交，IO 在驱动队列里并发；提交本身交给常驻线程池摊开。
        if (n_th <= 1 || pool.threads.empty()) {
            submit_range(p, 0, reqs.size());
        } else {
            {
                std::lock_guard<std::mutex> lock(pool.mtx);
                pool.p        = &p;
                pool.n        = reqs.size();
                pool.n_th     = n_th;
                pool.n_active = n_th;
                pool.generation++;
            }
            pool.cv_work.notify_all();

            std::unique_lock<std::mutex> lock(pool.mtx);
            pool.cv_done.wait(lock, [&]() { return pool.n_active == 0; });
        }

        if (p.failed) {
            p.submitted = false;
            throw std::runtime_error(format("direct read submit failed: %s",
                    llama_format_win_err(p.err_code).c_str()));
        }
        p.submitted = true;
    }

    // 提交 [beg, end) 这一段。线程里不能抛异常，失败记在 p 上由调用方统一报。
    void submit_range(llama_io_pending::impl & p, size_t beg, size_t end) {
        const size_t A = align;
        for (size_t i = beg; i < end; ++i) {
            const size_t aligned = p.reqs[i].offset & ~(A - 1);
            OVERLAPPED & o = p.ov[i];

            std::memset(&o, 0, sizeof(o));
            o.Offset     = (DWORD) (aligned & 0xFFFFFFFFull);
            o.OffsetHigh = (DWORD) (aligned >> 32);
            o.hEvent     = p.ev[i];
            // 不需要 ResetEvent：ReadFile 在开始操作时会自己把 event 置成 nonsignaled。

            DWORD got = 0;
            if (!ReadFile(h, p.stage + i*p.max_span, (DWORD) p.max_span, &got, &o)) {
                const DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) {
                    p.failed   = true;
                    p.err_code = err;
                    return;
                }
            }
        }
    }

    // 等这一批全部落盘并拷到各自 dst
    void collect(llama_io_pending & out) {
        auto & p = *out.pimpl;
        if (!p.submitted) {
            return;
        }

        for (size_t i = 0; i < p.reqs.size(); ++i) {
            DWORD got = 0;
            if (!GetOverlappedResult(h, &p.ov[i], &got, TRUE)) {
                p.submitted = false;
                throw std::runtime_error(format("direct read failed: %s",
                        llama_format_win_err(GetLastError()).c_str()));
            }
            if (got < p.heads[i] + p.reqs[i].len) {
                p.submitted = false;
                throw std::runtime_error("direct read returned a short span");
            }
            std::memcpy(p.reqs[i].dst, p.stage + i*p.max_span + p.heads[i], p.reqs[i].len);
        }
        p.submitted = false;
    }

    void cancel(llama_io_pending & out) {
        auto & p = *out.pimpl;
        if (!p.submitted) {
            return;
        }

        // 逐个取消而不是 CancelIoEx(h, NULL)：同一个句柄上可能有别的 pending 在飞
        for (size_t i = 0; i < p.reqs.size(); ++i) {
            CancelIoEx(h, &p.ov[i]);
        }
        // 取消也要等内核收尾，否则 OVERLAPPED 提前复用会和仍在完成的 IO 打架
        for (size_t i = 0; i < p.reqs.size(); ++i) {
            DWORD got = 0;
            GetOverlappedResult(h, &p.ov[i], &got, TRUE);
        }
        p.submitted = false;
    }

    // ---- 两条独立的读路径 ----

    // decode：每 token 16 行。一次提交不拆批，threads_decode 个线程。
    // 实测 4 线程 0.21 ms；2 线程 0.276 ms；8 线程被 cap_threads 封回 4。
    void read_decode(const std::vector<llama_io_req> & reqs) {
        llama_io_pending pending;
        const size_t n_th = cap_threads(threads_decode(), reqs.size());
        submit(reqs, pending, n_th);
        collect(pending);
    }

    // prefill / verify：上万行。实测 8 线程 90 ms；4 线程 105 ms；2 线程 173 ms。
    // 按 batch_cap 分批让 staging 有界，每批 threads_prefill 个线程。
    void read_prefill(const std::vector<llama_io_req> & reqs) {
        if (reqs.empty()) {
            return;
        }

        const size_t max_span = span_of(reqs, align);
        const size_t qd       = std::max<size_t>(1,
                std::min({ reqs.size(), stage_budget() / max_span, batch_cap() }));

        static const bool log_t = getenv("LLAMA_PLE_DIRECT_LOG") != nullptr;
        const int64_t t_beg = log_t ? ggml_time_us() : 0;
        int64_t t_submit = 0, t_collect = 0, t_worst_batch = 0;
        size_t  n_batches = 0;

        llama_io_pending pending;
        for (size_t base = 0; base < reqs.size(); base += qd) {
            const size_t cnt = std::min(qd, reqs.size() - base);
            std::vector<llama_io_req> part(reqs.begin() + base, reqs.begin() + base + cnt);
            const size_t n_th = cap_threads(threads_prefill(), part.size());

            const int64_t t0 = log_t ? ggml_time_us() : 0;
            submit(part, pending, n_th);
            const int64_t t1 = log_t ? ggml_time_us() : 0;
            collect(pending);
            const int64_t t2 = log_t ? ggml_time_us() : 0;

            if (log_t) {
                t_submit      += t1 - t0;
                t_collect     += t2 - t1;
                t_worst_batch  = std::max(t_worst_batch, t2 - t0);
                n_batches++;
            }
        }

        if (log_t) {
            const int64_t t_all = ggml_time_us() - t_beg;
            LLAMA_LOG_WARN("%s: prefill %zu rows, qd=%zu, %zu batches: total %.2f ms | submit %.2f ms | collect %.2f ms | "
                           "worst batch %.2f ms | %.1f us/row\n",
                    __func__, reqs.size(), qd, n_batches,
                    t_all / 1000.0, t_submit / 1000.0, t_collect / 1000.0, t_worst_batch / 1000.0,
                    (double) t_all / (double) reqs.size());
        }
    }
};

llama_direct_reader::llama_direct_reader() : pimpl(std::make_unique<impl>()) {}
llama_direct_reader::~llama_direct_reader() = default;

bool llama_direct_reader::open(const std::string & path) { return pimpl->open(path); }
void llama_direct_reader::read_decode(const std::vector<llama_io_req> & reqs) { pimpl->read_decode(reqs); }
void llama_direct_reader::read_prefill(const std::vector<llama_io_req> & reqs) { pimpl->read_prefill(reqs); }
void llama_direct_reader::submit(const std::vector<llama_io_req> & reqs, llama_io_pending & out, size_t n_threads) { pimpl->submit(reqs, out, n_threads); }
void llama_direct_reader::collect(llama_io_pending & p) { pimpl->collect(p); }
void llama_direct_reader::cancel(llama_io_pending & p) { pimpl->cancel(p); }
size_t llama_direct_reader::alignment() const { return pimpl->align; }
const std::string & llama_direct_reader::path() const { return pimpl->path; }
