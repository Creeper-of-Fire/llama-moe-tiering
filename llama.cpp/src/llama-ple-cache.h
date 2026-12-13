#pragma once

#include "llama-mmap.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

struct ggml_type_traits;

// fork: PLE n-gram 表的页级缓存。
//
// 直读档每读一行就要发一次扇区对齐的无缓冲 IO，而一行只有 72 bytes：读 4 KB（行跨扇区时
// 8 KB）只取 72。这里把读的单位从「行」改成「页」——一页是 rows_per_page = floor(扇区 /
// row_bytes) 行，一次 IO 顺带驻留整页，之后命中同一页的行完全不走 IO。
//
// 行号由 n-gram XOR hash 决定，段内完全随机，所以命中率约等于 预算 / 表大小，淘汰用 clock
// （二次机会）就够，任何策略在这里都近似随机。
//
// 默认关闭（LLAMA_PLE_CACHE_MIB=0）：本机（RTX 4080 SUPER + Predator GM7 NVMe）上缓存是净负收益。
// 同一份二进制、同一批 12 条真实改写请求、每臂两轮独立 server 进程的配对 A/B：
//   decode  -1.19 t/s（-0.99%），CI95 [-1.49, -0.89]，12 个样本全部更慢；
//   prefill +6.45 t/s（+0.40%），CI95 [-7.08, +19.98]，无显著差异；
//   TTFT    -8.58 ms（-0.99%），CI95 [-25.50, +8.33]，无显著差异；
//   缓存开启时 run-to-run 方差更大（decode 平均绝对差 1.341 vs 关闭时 0.997）。
// 机理：decode 每 token 8.4 ms，其中 PLE IO 只有 0.21 ms，命中率的收益上限就是 2.5%，抵不过
// 缓存自身的管理开销（页查找、slot 分配、clock 淘汰、mutex，以及页级 4032 B 的 staging->slot
// 拷贝 vs 行级 72 B）。
//
// 什么时候该开：慢盘（HDD / 慢 SATA / 低端 NVMe），IO 延迟远高于本机的 0.21 ms——IO 从 0.21 ms
// 放大到毫秒级后收益上限完全不同。旋钮因此保留，只把默认值关掉。
//
// 命中率预期：约等于 预算 / 表大小。本表 11.5 GB：2 GiB -> 17%，4 GiB -> 35%，8 GiB -> 70%。
//
// 页几何（本表）：56 行/页（4032 B），IO 粒度 4096 B，页数 2,857,207，索引约 21 MiB。
//
// 已知局限：prefill 档（n_tokens > 1）故意不接缓存——2 万行散在 286 万页里几乎全 miss，页级
// 去重不如行级（行级实测省 14.7%），还会多 ~80 MB 拷贝。
//
// 驻留池是普通 pageable 内存（VirtualAlloc），绝不进锁页池、绝不 cudaMallocHost：本机锁页
// 上限 14.60 GiB，MoE 专家已经锁了 13.92 GiB，只剩 0.68 GiB。
//
// 线程安全：llama_ple_gather() 会被 look-ahead 的 worker 线程和主线程同时调用。索引查找、槽
// 分配、淘汰、统计都在 mtx 下；IO 和反量化在锁外做，靠 slot_pin 挡住淘汰——槽从分配到
// commit() 之前一直 pin 住，clock 扫到它直接跳过。
class llama_ple_cache {
public:
    // 一次采集（gather 或 MTP 预读）的工作集。
    struct job {
        std::vector<const char *> row_src;   // 每行的数据指针，commit()/abort() 之前有效
        std::vector<uint32_t>    fill_page;  // 需要 IO 的页
        std::vector<uint32_t>    fill_slot;  // 对应的槽
        std::vector<uint32_t>    pinned;     // 本次 pin 住的槽
        uint64_t                 n_hit   = 0;
        uint64_t                 n_miss  = 0;
        uint64_t                 n_evict = 0;
    };

    llama_ple_cache() = default;
    ~llama_ple_cache();

    llama_ple_cache(const llama_ple_cache &) = delete;
    llama_ple_cache & operator=(const llama_ple_cache &) = delete;

    // 预算来自 LLAMA_PLE_CACHE_MIB（默认 0 = 关闭，单位 MiB）。返回 nullptr 表示不启用：预算为 0
    // （默认，PLE 表走并发无缓冲直读）、一行放不进一个扇区、页数放不进 32 位索引、驻留池分配失败。
    // 默认关闭的实测理由与该开的场景见文件顶部注释。
    static std::unique_ptr<llama_ple_cache> create(llama_direct_reader * reader, size_t file_offs,
                                                   size_t row_bytes, int64_t n_rows);

    bool enabled() const { return n_slots > 0; }

    // decode 档的一次 gather：命中走内存，miss 走 reader->submit()/collect()（线程数自算，见 .cpp）。
    // 返回 false 表示这一批不适合走缓存（撞上尾部页，或槽池全被 pin 住），调用方回退行级直读。
    bool gather(const int32_t * idx, size_t n_rows, const ggml_type_traits * tt, int64_t ne0, float * dst);

    // MTP 预读：提交页级 IO 后立即返回，命中的页只标记、不发 IO。
    // 之后要么 collect()（猜中），要么 drop()（猜错），语义与原来的行级预读一致。
    bool prefetch(const int32_t * idx, size_t n_rows, job & j, llama_io_pending & pending);
    void collect(job & j, size_t n_rows, const ggml_type_traits * tt, int64_t ne0, float * dst, llama_io_pending & pending);
    void drop(job & j, llama_io_pending & pending);

private:
    bool begin(const int32_t * idx, size_t n_rows, job & j);
    void make_reqs(const job & j, std::vector<llama_io_req> & out) const;
    void commit(job & j);
    void abort(job & j);
    void release_locked(job & j);
    void unpin_locked(job & j);
    uint32_t alloc_slot_locked(uint32_t page, uint64_t & n_evict);
    void log_stats(const job & j, size_t n_rows) const;

    llama_direct_reader * reader    = nullptr;
    size_t                file_offs = 0;
    size_t                row_bytes = 0;
    int64_t               n_rows    = 0;
    size_t                align     = 0;   // 扇区，与 llama_direct_reader::alignment() 一致
    size_t                rows_per_page = 0;
    size_t                page_bytes    = 0;   // rows_per_page * row_bytes，<= align
    size_t                n_pages       = 0;
    size_t                n_cache_pages = 0;   // 前多少页的 span 完全落在文件内
    size_t                n_slots       = 0;
    char *                pool          = nullptr;   // n_slots * page_bytes，pageable

    // 以下全部由 mtx 保护
    std::mutex            mtx;
    std::vector<uint32_t> page_to_slot;   // 页 -> 槽，SLOT_NONE = 未驻留
    std::vector<uint32_t> slot_page;      // 槽 -> 页
    std::vector<uint8_t>  slot_state;     // SLOT_FREE / SLOT_FILLING / SLOT_RESIDENT
    std::vector<uint8_t>  slot_ref;       // clock 的二次机会位
    std::vector<uint32_t> slot_pin;       // 正在被某个 job 使用，淘汰必须跳过
    size_t                hand = 0;       // clock 指针

    std::atomic<uint64_t> tot_hit{0};
    std::atomic<uint64_t> tot_miss{0};
    std::atomic<uint64_t> tot_evict{0};
};
