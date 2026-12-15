#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

struct llama_model;

// fork: host_segments 一次最多返回的段数。2a 的初始布局下一层只有 2 段（锁页 arena 段 + pageable 段）；
// 段内 LRU 换区之后，段内「专家编号顺序」与「物理 slot 顺序」不再一致，按「编号连续且地址连续」切段
// 最多可以切出 n_expert 段（每个专家一段），所以调用点的数组必须开得下 n_expert。n_expert 超过这个上限
// 的模型不启用换区（见 init_tier），保持 2a 的两段布局，调用点退回原来的单段算术仍然是正确的。
#define LLAMA_MOE_MAX_SEGS 512

// fork: the host memory of the experts must be page-locked for the dma uploads of the prefill.
// the reliable way to get page-locked memory is to allocate it with cudaMallocHost (the buffer type
// of the cuda backend for host memory). cudaHostRegister on an existing malloc range works too
// (measured on an RTX 4080 SUPER with CUDA 13.5: lazy, 4 GiB in 0.2 ms, bit-exact reads through the
// device pointer in a kernel, zero-copy 21.3 GB/s), but it competes with cudaMallocHost for the same
// driver page-locking quota, so it cannot be used on top of a full page-locking budget.
// nullptr if the backend does not provide such a buffer type.
ggml_backend_buffer_type_t llama_moe_pinned_host_buffer_type();

// fork: 锁页预算封顶（--moe-pin-mib）。专家张量的 host 内存由这个 buffer type 分配：预算内的部分走
// cudaMallocHost（锁页），超出预算的部分走普通 malloc（pageable），加载不再因为超过驱动锁页上限而失败。
// 预算 0 = 不限，此时 loader 根本不会用到这个 buffer type（直接返回 llama_moe_pinned_host_buffer_type()），
// 行为与之前完全一致。alloc_buffer 返回的 buffer 保留 CUDA_Host / CPU_Private 的身份，所以
// pin_host_experts_for_model 里「wt == llama_moe_pinned_host_buffer_type()」的判断继续成立。
ggml_backend_buffer_type_t llama_moe_expert_host_buffer_type();
// 专家张量的锁页预算（字节），0 = 不限。必须在分配任何专家 buffer 之前设置；设置时计数清零。
void llama_moe_expert_host_set_budget(size_t bytes);
// 走 host 的权重的锁页字节数（预算 = 0 时专家走原来的单一 context，不经过本 buffer type 的
// alloc_buffer，由 loader 按张量字节累加），只用于加载完成时的分布日志。
void llama_moe_expert_host_add_pinned(size_t bytes);
// 显存常驻的专家（LLAMA_MOE_PRIVATE_EXPERTS 之外的层）的字节数，只用于加载完成时的分布日志。
void llama_moe_expert_host_add_resident(size_t bytes);
// fork: 专家 slot 的分配与登记。loader 分配每层的专家 context 时调用：一个 (层, 专家, 张量) = 一个 slot，
// 一份内存 —— 要么在锁页 arena 段里，要么在 pageable 段里，绝不两份。登记进全局表之后，moe cache 的
// per-expert host 指针表、per-expert device 地址表和 prefill 的 staging ring 都查这张表，不再假设
// 「一层的专家在主机内存里连续」。
// 两块都按层分段：层 il 在 arena 里有一段、在 pageable 里有一段，段内按 (张量, 专家) 顺序地址连续。
struct llama_moe_expert_layer_bufs {
    ggml_backend_buffer_t arena    = nullptr; // 锁页 arena 段（cudaMallocHost），nullptr = 该层全在 pageable
    ggml_backend_buffer_t pageable = nullptr; // pageable 段（malloc），nullptr = 该层全在 arena
};
// 规划：arena 总字节数（0 = 不限，该层的全部专家进 arena）与 host 专家层数。必须在 alloc_layer 之前调用。
// host_total_bytes / expert_bytes_max 是这次加载的全部 host 专家字节数与单专家最大字节数（loader 扫一遍
// ctx_map 得到）：写回的 L2 预留空位要从锁页预算里先划走，剩下的才给专家 arena —— 总量守恒，不扩容。
void llama_moe_expert_slots_plan(size_t arena_bytes, int32_t n_host_layer, size_t host_total_bytes, size_t expert_bytes_max);
// fork: 写回 L2 预留空位的分配与交接。L2 预留是 cudaMemcpyAsync D2H 的目标，必须 page-locked
// （D2H 到 pageable 会退化成同步拷贝、挡住 decode），所以它和专家 arena 一起在 model load 阶段分配，
// 趁锁页配额最空的时候。alloc 在所有专家层分配之前调用；owner 是这次加载的 model 指针。
//   plan  返回 L2 预留的字节数（0 = 不预留：写回关闭 / LLAMA_MOE_WB_PIN=0 / R2 = 0）
//   alloc 真正 cudaMallocHost 出来，失败返回 nullptr（调用方退回 pageable 的延迟分配）
//   take  moe cache 按 model 指针取走这块 buffer，所有权转移给 wb_state；没有则返回 nullptr
size_t llama_moe_expert_l2_reserve_plan(size_t expert_bytes_max);
ggml_backend_buffer_t llama_moe_expert_l2_reserve_alloc(const void * owner, size_t bytes, int32_t n_slots);
ggml_backend_buffer_t llama_moe_expert_l2_reserve_take(const void * owner, int32_t * n_slots);
// 分配一层 context 的全部专家 slot 并登记。ctx 里是该层的专家张量（gate/up/down），il 是层号。
llama_moe_expert_layer_bufs llama_moe_expert_slots_alloc_layer(struct ggml_context * ctx, int32_t il);
// 该张量的 per-expert host 指针表（[ne[2]]），nullptr = 不在表里（no_alloc / 非 host 专家层）
const std::vector<const uint8_t *> * llama_moe_expert_slots_of(const struct ggml_tensor * t);
// 该张量前多少个专家在锁页 arena 段里（其余在 pageable 段）
int64_t llama_moe_expert_slots_n_arena(const struct ggml_tensor * t);
void llama_moe_expert_slots_reset();
// 加载完成时打印分布：host 权重的锁页 / pageable、显存常驻的专家，以及预算值。
// 注意口径：只有 LLAMA_MOE_PRIVATE_EXPERTS=N>0 的前 N 层专家走 host，所以这里的锁页 / pageable
// 就是这些专家；env unset / 0 时专家按正常 buft 选择，一个字节都不进这里。
// 专家口径的锁页 / pageable（按 register 的实际结果）见 pin_host_experts_for_model 的日志。
void llama_moe_expert_host_log_stats();

// keeps the most recently used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // a range of host memory that is page-locked for the dma of the experts
    struct pinned_range {
        void * addr;
        size_t size;
        void (*unregister_fn)(void *);
    };

    // fork: page-locking the host experts does not belong to the cache. the prefill streams the
    // experts through the staging ring (FSDP/ZeRO-3 style) and never reads the cache banks, so the
    // experts must be page-locked even when there is no cache at all (--moe-cache-mib 0). the pin used
    // to be a side effect of the constructor of the cache, so a run without a cache uploaded the
    // experts from unpinned memory: 3.7 GB/s instead of 28 GB/s, and the prefill was 3x slower.
    // the ranges must be unregistered when the memory is released.
    static void pin_host_experts(const llama_model & model, const std::vector<ggml_backend_t> & backends, std::vector<pinned_range> & pinned);
    static void unpin_host_experts(std::vector<pinned_range> & pinned);

    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // pinned_in: the ranges that are already page-locked (the context pins them), nullptr to pin them here
    llama_moe_cache(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, std::vector<pinned_range> * pinned_in = nullptr, bool resident = true);
    ~llama_moe_cache();

    // rebuilds the device banks with a new dynamic budget (size is in bytes, like the ctor). the cached experts are
    // lost, so the caller invalidates the graphs that hold the old views (get_experts) and synchronizes first.
    // the old banks are freed before the new ones are created: if the new budget does not fit, the old one is
    // restored. returns false if even that fails, in which case the cache is disabled until the next call
    bool resize(size_t size, bool resident = true);
    void release_banks();
    size_t size() const;

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const;

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;

    // the experts of layer il stay in VRAM: they are read from the cache without any PCIe traffic,
    // the slot of an expert is the expert itself
    bool is_resident(int32_t il) const;
    bool has_resident() const;
    bool resident_configured() const;
    bool resident_released() const;

    // GPU-side lookup (LLAMA_MOE_CACHE_FETCH=1): whether layer il looks up its experts on the GPU for n_tokens tokens, the slots
    // of ids (I32, contiguous) computed by GGML_OP_MOE_FETCH, and the host work between forwards (trace, LRU, free slots)
    bool fetch_enabled(int32_t il, int64_t n_tokens) const;
    // x (f32 [n_embd, n_tokens], contiguous, or nullptr): the MoE input, for the CPU help (LLAMA_MOE_CPU=1, see ggml_moe_fetch_set_cpu)
    ggml_tensor * fetch_slots(ggml_context * ctx, int32_t il, ggml_tensor * ids, ggml_tensor * x = nullptr) const;
    bool cpu_enabled(int32_t il) const;
    // in place on the expert outputs (before the router weights): adds the experts the CPU computed
    ggml_tensor * cpu_recv(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * slots) const;
    void begin_forward();

    // fork: prefill 专家统计（LLAMA_MOE_HEAT_STATS=1，默认关闭）。prefill 的大 batch 走 staging ring，
    // 不经过 cache lookup（见 llama_moe_cache::heat_stats 的说明），所以选择结果要另外读回。读回点选在
    // sched_copy_experts（staging ring 真正搬运专家的地方）：那里的 ids 已经算完且可读，现有的 readback
    // 路径就是证明。不要在图构建时登记张量指针、等 forward 结束再读回——ggml 会复用 context 建两张图，
    // 登记下来的指针到那时已经失效（data 是 NULL）。
    // 关闭时 heat 是空指针，这几个调用都只有一次空指针判断，不分配、不加任何同步点；开启时才会同步
    // backend 读回 ids（会改变性能，仅统计时发生）。
    bool heat_prefill_enabled() const;
    void heat_prefill_reset() const;   // forward 开头：清空本 forward 的「已统计」标记
    void heat_prefill_add(ggml_backend_t backend, int32_t il, const ggml_tensor * ids) const;
    void heat_prefill_flush() const;   // forward 末尾：开了 LLAMA_MOE_HEAT_STATS_DUMP 就打印

    // fork: the share of the distinct experts of the last forward that the GPU side lookup did not find
    // in the cache, and whether that number is known at all. it is the predictor of the misses of the next
    // forward: a batch whose new tokens miss a lot is served by the bulk upload of the prefill path, a batch
    // that mostly hits is served by the cache. only the forwards that used the GPU side lookup (the decode
    // path, n_tokens <= 8) produce a trace, so the value is only known after such a forward.
    double miss_rate() const;
    bool   miss_rate_valid() const;

    // prefetch (LLAMA_MOE_CACHE_PREFETCH=K): whether layer il should compute the predicted experts of layer il+1, K, and the
    // tensor (I32 [K, n_tokens]) of the graph being built that holds them
    bool want_pred(int32_t il) const;
    int32_t pred_k() const;
    void set_pred(int32_t il, ggml_tensor * t) const;

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // fork: the host pointer of expert e of the w-th expert tensor of layer il, read from a per-expert table
    // (the host side twin of the device address table of the GPU-side lookup: same layout, host pointers
    // instead of device addresses). w is the index of the expert tensor inside the layer, in the order of
    // gate_up, gate, up, down. nullptr if (il, w) is not in the table, the caller falls back to data + e*nb[2].
    const uint8_t * host_expert(int32_t il, int64_t e, int32_t w) const;

    // fork: (il, w) 的 [e0, e1) 区间在 host 内存里由几段连续内存组成。一次 H2D 上传必须按段切分，否则会
    // 越过段的边界读到别的专家。段内保证：编号连续（first, first+1, ...）且 host 地址连续（每段一次传输）。
    // 2a 的初始布局下这个切分与「按 arena / pageable 标记切」等价（一层两段）；段内 LRU 换区之后段内编号
    // 顺序不再等于 slot 顺序，所以切分改为按地址连续性，段数上限是 n_expert（见 LLAMA_MOE_MAX_SEGS）。
    // 返回段数，0 = 表里没有这一项（调用方退回 data + e*nb[2] 的单段算术）。
    struct host_segment {
        const uint8_t * ptr;   // 段内第 first 个专家的 host 地址
        int64_t        first;  // 段内第一个专家的编号
        int64_t        n;      // 段内专家数
    };
    int32_t host_segments(int32_t il, int32_t w, int64_t e0, int64_t e1, host_segment * out, int32_t max) const;

    // fork: 段内 LRU（锁页 arena 段 <-> pageable 段之间按热度交换专家的 slot）的两个入口，调用点在
    // llama_context::decode 的 moe_cache->begin_forward() 之前：
    //   tier_prepare()：推进 forward 计数并判定本 forward 开头是否要换区。纯统计，不同步、不分配。
    //   tier_swap()   ：tier_prepare() 返回 true 之后调用，真正换区。调用方必须先让所有正在读 host slot 的
    //                   DMA 结束：decode 的 miss 上传与 prefill 的 staging ring 上传都是 ggml_backend_tensor_set_async
    //                   的异步 DMA，moe cache 内部只同步自己的 backends，prefill 的 upload stream 由调用方同步。
    bool tier_prepare();
    // tier_prepare() 返回 true 时，是否真的要换区（LLAMA_MOE_LRU=0 时只统计不换区，返回 false）：
    // 只有真要换区时调用方才需要同步 upload stream
    bool tier_wants_swap() const;
    void tier_swap();

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    // fork: 专家热度统计（LLAMA_MOE_HEAT_STATS=1，默认关闭）。状态放在外层而不是 impl 里：banks 重建
    // （resize）会销毁 impl，放在外层统计才不会丢，进程退出时只打印一次
    struct heat_stats;
    std::unique_ptr<heat_stats> heat;
    void log_heat_stats() const;
    struct pinned_store {
        std::vector<pinned_range> ranges;
        ~pinned_store() {
            for (const auto & p : ranges) {
                if (p.unregister_fn && p.addr) {
                    p.unregister_fn(p.addr);
                }
            }
        }
    };
    pinned_store pinned;
    std::vector<pinned_range> * pinned_ref = nullptr;

    // fork: per-expert host 指针表，布局 [(il*host_n_expert + e)*host_ptr_stride + w]，与 impl 里那张 device
    //   地址表布局相同、值不同：那张存 device address（给 GPU kernel 零拷贝读），这张存 host 指针（给 CPU 的
    //   memcpy / ggml_backend_tensor_set）。只有 CPU 读，普通 host memory 就够，不需要 page-locked。
    //   放在外层而不是 impl 里：banks 重建（resize，以及 prefill 时 llama_context 主动 release_banks）会销毁
    //   impl，而 prefill 走 staging ring 恰恰是最需要这张表的路径（与 heat 放在外层的理由相同）。
    //   声明在 pimpl 之前：成员按声明逆序析构，这样 impl（和它持有的 CPU help worker 线程）先于这张表析构。
    std::vector<const uint8_t *> host_ptr;
    // fork: 与 host_ptr 同布局的标记：1 = 该 (il, e, w) 在锁页 arena 段里，0 = 在 pageable 段里。
    // host_segments 用它把一次上传切成连续内存的段；device 地址表用它决定填 device address 还是填 0。
    std::vector<uint8_t> host_arena;
    int32_t host_ptr_stride = 0; // 每层的专家张量数，各层相同，取最大值 (max over layers)
    int32_t host_n_expert   = 0;
    void init_host_ptr(const llama_model & model);

    // fork: 段内 LRU 的状态。放外层而不是 impl 里（与 host_ptr / heat 同理）：prefill 时 llama_context 主动
    //   release_banks() 会销毁 impl，而换区状态跨 forward 存活。声明在 pimpl 之前，成员按声明逆序析构，
    //   这样 impl（和它持有的 CPU help worker 线程）先于这份状态析构。
    struct tier_lru;
    std::unique_ptr<tier_lru> tier;
    void init_tier(const llama_model & model);

    // fork: 排他式级联写回的状态（L1 banks -> L2 host 预留空位 -> L3 -> L4 文件）。放外层而不是 impl 里：
    //   prefill 时 llama_context 主动 release_banks() 会销毁 impl，而写回的 pending、L2 / L3 的预留空位、
    //   L2 -> L3 的 worker 线程都必须跨 forward 存活（与 heat / host_ptr / tier 同理）。
    //   声明在 pimpl 之前：成员按声明逆序析构，这样 impl（和它持有的 CPU help worker 线程）先于这份状态析构。
    struct wb_state;
    std::unique_ptr<wb_state> wb;
    void init_wb(const llama_model & model);
    // banks 没了（release_banks / resize 重建）：L1 的全部 slot 连同它们的内容一起消失，所有 pending 的写回
    // 作废，L2 的写回副本也一起丢弃（这一步 host 仍装全集，L2 的全集 slot 是权威副本）。
    void wb_abort_all();

    std::unique_ptr<impl> pimpl;

    static void pin_host_experts_for_model(
            const llama_model & model,
            const std::vector<ggml_backend_t> & backends,
            std::vector<pinned_range> & pinned);

    // kept for resize: the banks are rebuilt from the same inputs
    const llama_model * model;
    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> bufts;
    size_t size_bytes = 0;
    bool   resident_active = false;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
