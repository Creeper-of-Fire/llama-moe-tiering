#include "llama-ple-cache.h"

#include "llama-impl.h"

#include "ggml.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>

    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>

// fork: PLE 表的页级缓存。设计意图、默认关闭的理由与页几何见 llama-ple-cache.h 顶部。
// 旋钮：LLAMA_PLE_CACHE_MIB 默认 0（关闭，PLE 表走并发无缓冲直读）；慢盘上设成预算 MiB 打开，
// 命中率约等于 预算 / 表大小（本表 11.5 GB：2 GiB -> 17%，4 GiB -> 35%，8 GiB -> 70%）。
// 已知局限：prefill 档（n_tokens > 1）不接缓存，理由同样见头文件。

namespace {
    constexpr uint32_t SLOT_NONE = 0xFFFFFFFFu;

    enum : uint8_t {
        SLOT_FREE     = 0,
        SLOT_FILLING  = 1,   // 已分配、IO 在飞，谁都不能读也不能回收
        SLOT_RESIDENT = 2,
    };

    // fork: miss 页的并发度上限。沿用行级 decode 的旋钮，不另开 LLAMA_PLE_CACHE_THREADS_DECODE：
    // llama_direct_reader 的常驻线程池大小 = max(threads_decode, threads_prefill)，而 submit() 的
    // n_threads 一旦超过池里的线程数，pool_worker 只有 tid < n_th 的线程递减 n_active，n_active 永远
    // 减不到 0，submit 里的等待会死锁。复用同一个变量保证 n_th <= 池大小。
    size_t threads_decode() {
        static const size_t n = [] {
            const char * e = getenv("LLAMA_PLE_DIRECT_THREADS_DECODE");
            const long   v = e ? atol(e) : 0;
            return (size_t) (v > 0 ? v : 4);
        }();
        return n;
    }
}

llama_ple_cache::~llama_ple_cache() {
    if (pool != nullptr) {
        VirtualFree(pool, 0, MEM_RELEASE);
        pool = nullptr;
    }
}

std::unique_ptr<llama_ple_cache> llama_ple_cache::create(llama_direct_reader * reader, size_t file_offs,
                                                         size_t row_bytes, int64_t n_rows) {
    if (reader == nullptr || row_bytes == 0 || n_rows <= 0) {
        return nullptr;
    }

    // 默认关闭（0）：本机实测页级缓存是净负收益，理由与适用场景见 llama-ple-cache.h 顶部。
    const char * env = getenv("LLAMA_PLE_CACHE_MIB");
    const long   mib = env ? atol(env) : 0;
    if (mib <= 0) {
        // loader 路径只有 WARN 级输出，INFO 会看不见
        LLAMA_LOG_WARN("%s: PLE page cache is off by default (LLAMA_PLE_CACHE_MIB=%s): the PLE table is read "
                       "with the concurrent unbuffered direct reader; set LLAMA_PLE_CACHE_MIB=<MiB> to enable "
                       "the page cache for slow disks\n", __func__, env ? env : "0");
        return nullptr;
    }

    const size_t align = reader->alignment();
    if (row_bytes > align) {
        LLAMA_LOG_WARN("%s: PLE page cache off: a row is %zu bytes, more than one %zu-byte sector\n",
                __func__, row_bytes, align);
        return nullptr;
    }

    std::unique_ptr<llama_ple_cache> c(new llama_ple_cache());
    c->reader        = reader;
    c->file_offs     = file_offs;
    c->row_bytes     = row_bytes;
    c->n_rows        = n_rows;
    c->align         = align;
    c->rows_per_page = align / row_bytes;
    c->page_bytes    = c->rows_per_page * row_bytes;
    c->n_pages       = (size_t) (((int64_t) c->rows_per_page - 1 + n_rows) / (int64_t) c->rows_per_page);

    if (c->n_pages >= (size_t) SLOT_NONE) {
        LLAMA_LOG_WARN("%s: PLE page cache off: %zu pages do not fit a 32-bit index\n", __func__, c->n_pages);
        return nullptr;
    }

    // 槽数 = 预算 / 扇区。槽里只放 page_bytes（<= 扇区），所以实际驻留略小于预算。
    // 表比预算小的时候不必多开槽：整张表都驻留，槽数封顶在页数上。
    const size_t budget  = (size_t) mib * 1024 * 1024;
    size_t       n_slots = budget / align;
    if (n_slots > c->n_pages) {
        n_slots = c->n_pages;
    }
    if (n_slots >= (size_t) SLOT_NONE) {
        n_slots = (size_t) SLOT_NONE - 1;
    }
    if (n_slots == 0) {
        LLAMA_LOG_WARN("%s: PLE page cache off: a budget of %ld MiB holds no page\n", __func__, mib);
        return nullptr;
    }

    // NO_BUFFERING 读的是整个扇区对齐的 span：head < align、page_bytes <= align，所以 span <= 2*align。
    // 越过文件尾的 span 会让 ReadFile 直接失败（ERROR_HANDLE_EOF），所以只把 span 完全落在文件内的
    // 页交给缓存，撞上尾部页的那一批直接回退行级直读。拿不到文件大小时用表尾当保守下界。
    size_t file_size = 0;
    std::error_code ec;
    const auto fs = std::filesystem::file_size(reader->path(), ec);
    if (!ec) {
        file_size = (size_t) fs;
    }
    const size_t table_end = file_offs + (size_t) n_rows * row_bytes;
    if (file_size < table_end) {
        file_size = table_end;
    }

    const size_t safe_end = file_size >= 2*align ? file_size - 2*align : 0;
    const size_t safe_lim = safe_end + align;   // 页偏移 < safe_lim 才安全
    const size_t reach    = safe_lim > file_offs ? safe_lim - file_offs : 0;
    size_t       n_safe   = (reach + c->page_bytes - 1) / c->page_bytes;
    if (n_safe > c->n_pages) {
        n_safe = c->n_pages;
    }
    if (n_safe == 0) {
        LLAMA_LOG_WARN("%s: PLE page cache off: no page lies fully inside '%s'\n", __func__, reader->path().c_str());
        return nullptr;
    }
    c->n_cache_pages = n_safe;

    // 普通 pageable 内存。绝不进锁页池：本机锁页上限 14.60 GiB，MoE 专家已经锁了 13.92 GiB。
    const size_t pool_bytes = n_slots * c->page_bytes;
    c->pool = (char *) VirtualAlloc(nullptr, pool_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (c->pool == nullptr) {
        LLAMA_LOG_WARN("%s: PLE page cache off: VirtualAlloc(%zu bytes) failed\n", __func__, pool_bytes);
        return nullptr;
    }
    c->n_slots = n_slots;

    c->page_to_slot.assign(n_safe, SLOT_NONE);
    c->slot_page.assign(n_slots, SLOT_NONE);
    c->slot_state.assign(n_slots, SLOT_FREE);
    c->slot_ref.assign(n_slots, 0);
    c->slot_pin.assign(n_slots, 0);

    // loader 路径只有 WARN 级输出，INFO 会看不见
    const size_t index_bytes = n_safe * sizeof(uint32_t)
                             + n_slots * (2*sizeof(uint32_t) + 2*sizeof(uint8_t));
    LLAMA_LOG_WARN("%s: PLE page cache: budget %ld MiB -> %zu slots x %zu bytes = %.1f MiB, "
                   "%zu rows/page, %zu pages (%zu cacheable), index %.1f MiB\n",
            __func__, mib, n_slots, c->page_bytes, pool_bytes / 1048576.0,
            c->rows_per_page, c->n_pages, n_safe, index_bytes / 1048576.0);

    return c;
}

// clock（二次机会）。行号是 XOR hash，完全随机，任何淘汰策略都近似随机，clock 足够。
// 正在填充和被 pin 住的槽一律跳过，所以 IO 里的槽和反量化要读的槽都不会被回收。
uint32_t llama_ple_cache::alloc_slot_locked(uint32_t page, uint64_t & n_evict) {
    // 一圈清 ref_bit，第二圈必然能回收；两圈还找不到说明池里全是 pin 住的槽
    const size_t max_scan = 2 * n_slots;

    for (size_t n = 0; n < max_scan; ++n) {
        const uint32_t s = (uint32_t) hand;
        hand = (hand + 1) % n_slots;

        if (slot_state[s] == SLOT_FILLING || slot_pin[s] > 0) {
            continue;
        }

        if (slot_state[s] == SLOT_RESIDENT) {
            if (slot_ref[s]) {
                slot_ref[s] = 0;
                continue;
            }
            // 两个 job 同时填同一页时索引只指向后 commit 的那个，另一个槽成了孤儿：
            // 索引不属于它就不动索引，直接回收槽。
            const uint32_t old = slot_page[s];
            if (page_to_slot[old] == s) {
                page_to_slot[old] = SLOT_NONE;
            }
            n_evict++;
        }

        slot_state[s] = SLOT_FILLING;
        slot_page[s]  = page;
        slot_ref[s]   = 0;
        return s;
    }

    return SLOT_NONE;
}

// 锁内：页级去重后逐页查索引 / 分配槽，并把这些槽 pin 住。
// 返回 false 表示这一批不适合走缓存，已经做的分配和 pin 全部回滚。
bool llama_ple_cache::begin(const int32_t * idx, size_t n_rows, job & j) {
    j.row_src.assign(n_rows, nullptr);
    j.fill_page.clear();
    j.fill_slot.clear();
    j.pinned.clear();
    j.n_hit   = 0;
    j.n_miss  = 0;
    j.n_evict = 0;

    std::vector<uint32_t> pages(n_rows);
    for (size_t i = 0; i < n_rows; ++i) {
        const int64_t row = idx[i];
        GGML_ASSERT(row >= 0 && row < this->n_rows);
        pages[i] = (uint32_t) ((size_t) row / rows_per_page);
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());

    std::vector<uint32_t> slot_of(pages.size(), SLOT_NONE);

    {
        std::lock_guard<std::mutex> lock(mtx);

        bool ok = true;
        for (size_t k = 0; k < pages.size(); ++k) {
            const uint32_t page = pages[k];

            // 尾部页的 span 会越过文件尾，整页读不下来
            if (page >= n_cache_pages) {
                ok = false;
                break;
            }

            uint32_t s = page_to_slot[page];
            if (s != SLOT_NONE) {
                slot_ref[s] = 1;
                j.n_hit++;
            } else {
                s = alloc_slot_locked(page, j.n_evict);
                if (s == SLOT_NONE) {
                    ok = false;
                    break;
                }
                j.fill_page.push_back(page);
                j.fill_slot.push_back(s);
                j.n_miss++;
            }

            slot_pin[s]++;
            j.pinned.push_back(s);
            slot_of[k] = s;
        }

        if (!ok) {
            release_locked(j);
            j.fill_page.clear();
            j.fill_slot.clear();
            j.pinned.clear();
            return false;
        }
    }

    // 槽被 pin 住之后才能在锁外拿数据指针
    for (size_t i = 0; i < n_rows; ++i) {
        const size_t   row  = (size_t) idx[i];
        const uint32_t page = (uint32_t) (row / rows_per_page);
        const size_t   off  = (row % rows_per_page) * row_bytes;
        const size_t   k    = (size_t) (std::lower_bound(pages.begin(), pages.end(), page) - pages.begin());
        j.row_src[i] = pool + (size_t) slot_of[k] * page_bytes + off;
    }

    return true;
}

// 未命中的页整页读进各自的槽。offset 落在扇区边界上时 reader 读 4 KB，否则读 8 KB。
void llama_ple_cache::make_reqs(const job & j, std::vector<llama_io_req> & out) const {
    out.resize(j.fill_page.size());
    for (size_t k = 0; k < j.fill_page.size(); ++k) {
        out[k].offset = file_offs + (size_t) j.fill_page[k] * page_bytes;
        out[k].dst    = pool + (size_t) j.fill_slot[k] * page_bytes;
        out[k].len    = page_bytes;
    }
}

void llama_ple_cache::unpin_locked(job & j) {
    for (uint32_t s : j.pinned) {
        if (slot_pin[s] > 0) {
            slot_pin[s]--;
        }
    }
}

// 丢弃一次采集里还在填充的槽（IO 失败，或者 MTP 预读猜错）。已驻留的槽原样留下。
void llama_ple_cache::release_locked(job & j) {
    for (size_t k = 0; k < j.fill_page.size(); ++k) {
        const uint32_t s = j.fill_slot[k];
        if (slot_state[s] == SLOT_FILLING && slot_page[s] == j.fill_page[k]) {
            slot_state[s] = SLOT_FREE;
            slot_page[s]  = SLOT_NONE;
        }
    }
    unpin_locked(j);
}

void llama_ple_cache::abort(job & j) {
    std::lock_guard<std::mutex> lock(mtx);
    release_locked(j);
}

// IO 落盘之后才把页登记进索引：填充期间索引仍是「未驻留」，别的线程撞上同一页会自己再读一次，
// 而不会去读一块还在飞的内存。
void llama_ple_cache::commit(job & j) {
    std::lock_guard<std::mutex> lock(mtx);

    for (size_t k = 0; k < j.fill_page.size(); ++k) {
        const uint32_t s = j.fill_slot[k];
        if (slot_state[s] == SLOT_FILLING && slot_page[s] == j.fill_page[k]) {
            page_to_slot[j.fill_page[k]] = s;
            slot_state[s] = SLOT_RESIDENT;
            slot_ref[s]   = 1;
        }
    }
    unpin_locked(j);

    tot_hit   += j.n_hit;
    tot_miss  += j.n_miss;
    tot_evict += j.n_evict;
}

bool llama_ple_cache::gather(const int32_t * idx, size_t n_rows, const ggml_type_traits * tt, int64_t ne0, float * dst) {
    job j;
    if (!begin(idx, n_rows, j)) {
        return false;
    }

    try {
        std::vector<llama_io_req> reqs;
        make_reqs(j, reqs);
        if (!reqs.empty()) {
            // fork: 不用 read_decode()——它内部的 cap_threads 要求每线程至少 4 个请求，miss 页一少
            // 并发度就被压下去（10 页 -> 2 线程，5 页 -> 1 线程），而实测 2 线程比 4 线程慢 31%，
            // 命中率越高 IO 反而越慢。这里每线程至少 1 个请求；命中页不发 IO，不参与计数。
            llama_io_pending pending;
            const size_t n_th = std::max<size_t>(1, std::min(threads_decode(), reqs.size()));
            reader->submit(reqs, pending, n_th);
            reader->collect(pending);
        }
        // 槽被 pin 住，反量化可以放心在锁外读
        for (size_t i = 0; i < n_rows; ++i) {
            tt->to_float(j.row_src[i], dst + i*ne0, ne0);
        }
    } catch (...) {
        abort(j);
        throw;
    }

    commit(j);
    log_stats(j, n_rows);
    return true;
}

bool llama_ple_cache::prefetch(const int32_t * idx, size_t n_rows, job & j, llama_io_pending & pending) {
    if (!begin(idx, n_rows, j)) {
        return false;
    }

    try {
        std::vector<llama_io_req> reqs;
        make_reqs(j, reqs);
        if (!reqs.empty()) {
            reader->submit(reqs, pending, 1);
        }
    } catch (...) {
        abort(j);
        throw;
    }

    return true;
}

void llama_ple_cache::collect(job & j, size_t n_rows, const ggml_type_traits * tt, int64_t ne0, float * dst, llama_io_pending & pending) {
    try {
        reader->collect(pending);
        for (size_t i = 0; i < n_rows; ++i) {
            tt->to_float(j.row_src[i], dst + i*ne0, ne0);
        }
    } catch (...) {
        abort(j);
        throw;
    }

    commit(j);
    log_stats(j, n_rows);
}

void llama_ple_cache::drop(job & j, llama_io_pending & pending) {
    reader->cancel(pending);
    abort(j);
}

void llama_ple_cache::log_stats(const job & j, size_t n_rows) const {
    static const bool log = getenv("LLAMA_PLE_DIRECT_LOG") != nullptr;
    if (!log) {
        return;
    }

    const uint64_t hit  = tot_hit.load();
    const uint64_t miss = tot_miss.load();
    const double   rate = (hit + miss) > 0 ? 100.0 * (double) hit / (double) (hit + miss) : 0.0;

    LLAMA_LOG_WARN("%s: page cache %zu rows -> %llu hit, %llu miss, %llu evicted "
                   "(cumulative hit rate %.2f%% over %llu pages)\n",
            __func__, n_rows, (unsigned long long) j.n_hit, (unsigned long long) j.n_miss,
            (unsigned long long) j.n_evict, rate, (unsigned long long) (hit + miss));
}
