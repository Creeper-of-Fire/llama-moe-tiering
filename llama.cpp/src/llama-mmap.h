#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <cstdio>

// staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    void read_at_unbuffered(size_t offset, void * ptr, size_t len);
    void release_unbuffered();
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    bool has_direct_io() const;
    const std::string & path() const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_memory_range {
    const void * addr;
    size_t size;
};

using llama_memory_ranges = std::vector<llama_memory_range>;

// Prefetch the host pages covering these memory ranges.
void llama_prefetch(llama_memory_ranges mr);

size_t llama_path_max();

// fork: 一次并发无缓冲读里的一项。offset/len 不要求对齐，reader 内部按扇区对齐后读再拷贝。
struct llama_io_req {
    size_t offset;
    void * dst;
    size_t len;
};

// fork: 一次异步提交的句柄。不透明：OVERLAPPED / event / staging 都藏在 .cpp 里，
// 免得把 windows.h 带进 llama-mmap.h 的每个包含者。
struct llama_io_pending {
    llama_io_pending();
    ~llama_io_pending();
    llama_io_pending(llama_io_pending &&) noexcept;
    llama_io_pending & operator=(llama_io_pending &&) noexcept;

    struct impl;
    std::unique_ptr<impl> pimpl;
};

// fork: 并发无缓冲读。PLE 表的 gather 每次要 16 行（decode）到 21840 行（prefill），散落在整个
// 10 GiB 表里，行号是 XOR hash，段内完全随机。走 mmap + PrefetchVirtualMemory 时，只要系统
// 内存见底，OS 就把预取的页回收掉，gather 退化成逐行 page fault：实测 1869 page reads/sec、
// 磁盘队列长度 0.43-0.58（QD≈1 串行），每 token 16 次串行 4K 读挂在关键路径上。
//
// 这里把同一批行用 OVERLAPPED 一次性提交给 NVMe 队列，句柄与扇区对齐逻辑与
// llama_file::read_at_unbuffered 相同，区别只在并发：read_at_unbuffered 一次读一个。
class llama_direct_reader {
public:
    llama_direct_reader();
    ~llama_direct_reader();

    llama_direct_reader(const llama_direct_reader &) = delete;
    llama_direct_reader & operator=(const llama_direct_reader &) = delete;

    // 打开 FILE_FLAG_NO_BUFFERING 句柄。失败返回 false，调用方回退到 mmap 路径。
    bool open(const std::string & path);

    // 两条独立的读路径，策略各自决定（线程数、是否分批），底层提交/收割机制共用。
    // 调用方按 n_tokens 选（decode 是 n_tokens == 1），不要用行数阈值去猜。
    //   decode  : 每 token 16 行，一次提交，threads_decode 个线程
    //   prefill : 上万行，按 batch_cap 分批，每批 threads_prefill 个线程
    void read_decode(const std::vector<llama_io_req> & reqs);
    void read_prefill(const std::vector<llama_io_req> & reqs);

    // 提交后立即返回，IO 在飞行中，之后用 collect() 收割。
    // 给"先提交 IO，再让 GPU 算别的"用。n_threads 是参与提交的常驻线程数。
    void submit(const std::vector<llama_io_req> & reqs, llama_io_pending & out, size_t n_threads);
    void collect(llama_io_pending & p);

    // 丢弃一批在飞的 IO（MTP 预读猜错时用），等它们真正结束才返回，之后 pending 可安全复用
    void cancel(llama_io_pending & p);

    size_t alignment() const;
    const std::string & path() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
