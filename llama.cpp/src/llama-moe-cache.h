#pragma once

#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct llama_model;
class llama_direct_reader; // fork: 排他式的 L4 读入用（llama-mmap.h），这里只要前向声明

// fork: host_segments 一次最多返回的段数。排他式下一层的 host 落脚点来自三处（锁页 arena 段 / pageable 段 /
// late 区），按「编号连续且地址连续」切段最多可以切出 n_expert 段（每个专家一段），所以调用点的数组必须开得下
// n_expert。装不下时 host_segments 返回 0，调用方退回「t->data + e*nb[2]」的单段算术 —— 那个算术在排他式下是
// 错的（专家不在 host 连续），所以 n_expert 超过这个上限的模型直接失败（见 init_host_ptr），不让它静默算错。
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
// fork: L3（pageable host RAM）的字节预算。0 = 默认 = L3 禁用。与 set_budget 不同，它不清零任何计数：
// wb_state 在构造时快照一次，之后的加载不再影响它；主模型与 draft 各自独立按这个值分配。
void llama_moe_expert_host_set_pageable_budget(size_t bytes);
size_t llama_moe_expert_host_pageable_budget();
// 走 host 的权重的锁页字节数（预算 = 0 时专家走原来的单一 context，不经过本 buffer type 的
// alloc_buffer，由 loader 按张量字节累加），只用于加载完成时的分布日志。
void llama_moe_expert_host_add_pinned(size_t bytes);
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
// fork: 排他式（l1_bytes > 0）：每层按专家编号顺序把前 n1 个留在 L4（不读进 host，等 auto_resident 换入），
// 其余的按编号顺序先进锁页 arena（L2）、再进 pageable（L3）。
// layers / n_layers 是每层的（层号, 专家数, 单专家字节），n_layer_model 是模型的层数。
struct llama_moe_expert_layer_info {
    int32_t il;
    int32_t n_expert;
    size_t  leb;
};
// il_draft_first：第一个「draft（MTP）context 会跑且专家走 host」的层号，-1 = 没有这样的层。draft context 没有
//   auto_resident（speculative.cpp 把它的 moe_cache_size 设成 0），它的 MoE 层走普通 mul_mat_id 直接读权重张量，
//   排他式下这个算术只在「物理 slot 号 = 专家编号」且「全部专家都在 host」时成立，所以这些层按编号顺序填、
//   全部进 host 且全部锁页（pageable 内存没有 device address，零拷贝读不到）。
//   注意 MTP 层的专家现在常驻显存（见 loader 的 llama_moe_mtp_experts_in_vram），它们根本不进 host，
//   所以当前模型上这个参数是 -1：留着它是为了「某层专家在 host 且布局是恒等」这个一般情形。
void llama_moe_expert_slots_plan(size_t arena_bytes, int32_t n_host_layer, size_t host_total_bytes, size_t expert_bytes_max,
                                 const llama_moe_expert_layer_info * layers, size_t n_layers, size_t l1_bytes, int32_t n_layer_model,
                                 int32_t il_draft_first);
// 分配一层 context 的全部专家 slot 并登记。ctx 里是该层的专家张量（gate/up/down），il 是层号。
llama_moe_expert_layer_bufs llama_moe_expert_slots_alloc_layer(struct ggml_context * ctx, int32_t il);
// 该张量的 per-expert host 指针表（[ne[2]]），nullptr = 不在表里（no_alloc / 非 host 专家层）
const std::vector<const uint8_t *> * llama_moe_expert_slots_of(const struct ggml_tensor * t);
// 该张量前多少个专家在锁页 arena 段里（其余在 pageable 段）。排他式下这个前缀关系不成立，用下面那张表。
int64_t llama_moe_expert_slots_n_arena(const struct ggml_tensor * t);
// fork: 该张量每个专家是否在锁页 arena 段里（[ne[2]]，1 = arena，0 = pageable 或不在 host）
const std::vector<uint8_t> * llama_moe_expert_slots_arena_of(const struct ggml_tensor * t);
// fork: 排他式是否生效（loader 按 L1 预算把一部分专家留在了 L4）。生效时 host 指针表里的 nullptr
// 表示「这个专家不在 host，要从 GGUF 读」，调用方不能再退回 data + e*nb[2] 的算术。
bool llama_moe_expert_slots_exclusive();
// fork: 登记专家张量在 GGUF 文件里的位置（排他式的 L4 读入要用）。loader 在 load_all_data 里登记。
void llama_moe_expert_slots_set_src(const struct ggml_tensor * t, const char * path, size_t offs);
void llama_moe_expert_slots_reset();
// 加载完成时打印分布：host 权重的锁页 / pageable，以及预算值。
// 注意口径：所有层的专家都走 host，所以这里的锁页 / pageable 就是全部专家。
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
    // experts through the staging ring (FSDP/ZeRO-3 style) and only reads the auto_resident storage for the
    // experts that are already in it, so the
    // experts must be page-locked even when there is no cache at all (--moe-cache-mib 0). the pin used
    // to be a side effect of the constructor of the cache, so a run without a cache uploaded the
    // experts from unpinned memory: 3.7 GB/s instead of 28 GB/s, and the prefill was 3x slower.
    // the ranges must be unregistered when the memory is released.
    static void pin_host_experts(const llama_model & model, const std::vector<ggml_backend_t> & backends, std::vector<pinned_range> & pinned);
    static void unpin_host_experts(std::vector<pinned_range> & pinned);

    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // pinned_in: the ranges that are already page-locked (the context pins them), nullptr to pin them here
    llama_moe_cache(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, std::vector<pinned_range> * pinned_in = nullptr);
    ~llama_moe_cache();

    // rebuilds the device auto_resident storage with a new dynamic budget (size is in bytes, like the ctor). the cached experts are
    // lost, so the caller invalidates the graphs that hold the old views (get_experts) and synchronizes first.
    // the old auto_resident storage is freed before the new one is created: if the new budget does not fit, the old one is
    // restored. returns false if even that fails, in which case the cache is disabled until the next call
    bool resize(size_t size);
    void release_auto_resident();
    size_t size() const;

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const;

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const;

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

    // fork: 直接读权重张量本身（ggml_mul_mat_id(ctx0, w, cur, ids)）对这一层是否合法。合法只有两种情况：
    //   这一层的专家不在 host —— 常驻显存（MTP / draft 层），张量本身就在 GPU；或者它在 host 且布局是
    //   「物理 slot 号 = 专家编号、全部专家都在 host」（ident 层与非排他式）。
    //   排他式下其余的层 slot 按热度顺序填、只装一部分专家，src0->data + e*nb[2] 既会读错专家也会越界，
    //   所以这些层的 MoE 算子必须钉在 GPU 上（auto_resident 的 view，或者 auto_resident 不存在时 staging ring 的副本）。
    bool host_layout_identity(int32_t il) const;
    // fork: 这个 context 的 GPU backend。auto_resident 不存在时 backend(il) 返回 nullptr，而把 MoE 算子钉在 GPU
    //   上恰恰是 auto_resident 不存在时才需要，所以单独给一个不依赖 impl 的入口。
    ggml_backend_t device_backend() const { return gpu_backend; }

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

    // fork: 排他式的 L4 读入。L1 / L2 / L3 都没有的专家从 GGUF 文件读进一块 host staging，再同步上传到 dst。
    //   exclusive()            排他式是否生效（loader 按 L1 预算把一部分专家留在了 L4）
    //   l4_upload(...)         (il, w) 的 [e0, e1) 里不在 host 的专家读进 dst（布局与 t 相同：第 e 个专家在 e*nb[2]），
    //                          返回读入的专家数。dst 可以是 prefill 的 staging ring 槽，也可以是 auto_resident
    //   l4_upload_at(...)      同上，但由调用方给出专家编号与它们在 dst 里的字节偏移（auto_resident 的 slot 号不是专家号）
    //   l4_read(...)           读 (il, w) 第 e 个专家的 [off, off+len) 字节到 out（prefill 的 padding 用）
    // 读与上传都是同步的：staging 缓冲在调用返回后可以立刻复用，不会有在飞的 DMA 读它。
    bool exclusive() const { return excl; }
    int64_t l4_upload(ggml_backend_t backend, const ggml_tensor * t, ggml_tensor * dst, int32_t il, int32_t w, int64_t e0, int64_t e1);
    void l4_upload_at(ggml_backend_t backend, const ggml_tensor * t, ggml_tensor * dst, int32_t il, int32_t w,
                      const std::vector<int64_t> & experts, const std::vector<size_t> & dst_off);
    bool l4_read(int32_t il, int32_t w, int64_t e, size_t off, size_t len, void * out);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    // fork: 专家热度统计（LLAMA_MOE_HEAT_STATS=1，默认关闭）。状态放在外层而不是 impl 里：auto_resident 重建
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
    //   放在外层而不是 impl 里：auto_resident 重建（resize，以及 llama_context 主动 release_auto_resident）会销毁
    //   impl，而 prefill 走 staging ring 恰恰是最需要这张表的路径（与 heat 放在外层的理由相同）。
    //   声明在 pimpl 之前：成员按声明逆序析构，这样 impl（和它持有的 CPU help worker 线程）先于这张表析构。
    std::vector<const uint8_t *> host_ptr;
    // fork: host_ptr 每被改一次就 +1（clear_home / set_home_slot / excl_reconcile）。impl 的
    //   rebuild_addr_table() 靠它判断 per-expert device 地址表要不要重填：稳态下命中接近 100%，落脚点
    //   几乎不变，每轮无条件重填 41 x 256 x 3 项要 222 us/token（实测），是纯浪费。
    uint64_t host_ptr_epoch = 0;
    // fork: 与 host_ptr 同布局的标记：1 = 该 (il, e, w) 在锁页 arena 段里，0 = 在 pageable 段里。
    // host_segments 用它把一次上传切成连续内存的段；device 地址表用它决定填 device address 还是填 0。
    std::vector<uint8_t> host_arena;
    int32_t host_ptr_stride = 0; // 每层的专家张量数，各层相同，取最大值 (max over layers)
    int32_t host_n_expert   = 0;
    void init_host_ptr(const llama_model & model);

    // fork: host arena slot 的复用（排他式）。专家从 host 上传到 L1 之后，它在 per-layer 段里占的那个物理 slot
    //   并没有消失 —— host_ptr 的表项被 clear_home() 置空只是「没人指向它了」，内存还占着。复用这些 slot
    //   之后，L1 淘汰的专家才有地方写回（否则只有 L2 / L3 的 512 个预留空位，稳态下 2961 个只能丢 L4）。
    //   一个 slot 的物理地址永远不变（slot_ptr 按 (il, slot, 张量) 存），slot 只能同层复用
    //   （各层单专家字节数不同：1.69..1.95 MiB）。
    //   放在外层而不是 impl 里（与 host_ptr / wb 同理）：release_auto_resident() 会销毁 impl，而 slot 的归属
    //   跨 forward 存活。声明在 pimpl 之前，成员按声明逆序析构，impl 先于这张表析构。
    // fork: slot 的第 w 个专家张量的地址。必须按 (slot, 张量) 存，不能只存一个 base 再加偏移：
    //   arena / pageable 段的物理布局是「按 (张量, 专家) 顺序」—— 张量 0 的全部 slot 连续，然后才是张量 1 的，
    //   所以一个 slot 的三个张量在内存里并不首尾相接，各层的张量大小也不同（1.69..1.95 MiB 的差别就在这里）。
    std::vector<const uint8_t *> slot_ptr;   // [(il*slot_cap + s)*host_ptr_stride + w]
    std::vector<uint8_t>          slot_pin;   // 同布局，1 = 锁页 arena 段（有 device address，零拷贝），0 = pageable
    std::vector<int32_t>          slot_owner; // 同布局，il*n_expert + e，-1 = 空闲
    // fork: 同布局，该 slot 的专家进入 host 的序号（找最冷的 host 专家用），0 = 空闲。排他式下一个专家在
    // L1 之外只有一份落脚点，它要变热只有一个办法 —— 被换入 L1 然后离开 host；所以 host 里谁最冷就等于
    // 谁在这儿待得最久 = 序号最小。FIFO 就是 LRU，不需要热度统计。
    std::vector<uint64_t>         slot_seq;
    // fork: 同布局，1 = in-flight：host 锁页 -> pageable 的 memcpy 正在读它（源）或写它（目标）。
    // in-flight 的 slot 谁也不能分配、不能覆盖 —— 这让「memcpy 在锁外跑」成为结构上的性质。
    std::vector<uint8_t>          slot_busy;
    uint64_t slot_clock = 0;
    std::vector<int32_t>          key_slot;   // [il*n_expert + e] 该专家当前占的 slot，-1 = 不占任何 slot
    // 每层的空闲栈。锁页与 pageable 分开：写回是 cudaMemcpyAsync D2H，目标是 pageable 会退化成同步拷贝，
    // 所以先找锁页 slot，找不到再考虑 pageable slot（L3，box memcpy 182 us/专家）。
    std::vector<std::vector<int32_t>> slot_free_pin;
    std::vector<std::vector<int32_t>> slot_free_page;
    int32_t slot_cap = 0; // 每层 slot 数的上限（各层取最大值）
    void init_slots(const llama_model & model);

    // fork: 排他式级联写回的状态（L1 auto_resident -> L2 host 预留空位 -> L3 -> L4 文件）。放外层而不是 impl 里：
    //   llama_context 主动 release_auto_resident() 会销毁 impl，而写回的 pending、L2 / L3 的预留空位、
    //   L2 -> L3 的 worker 线程都必须跨 forward 存活（与 heat / host_ptr / tier 同理）。
    //   声明在 pimpl 之前：成员按声明逆序析构，这样 impl（和它持有的 CPU help worker 线程）先于这份状态析构。
    struct wb_state;
    std::unique_ptr<wb_state> wb;
    void init_wb(const llama_model & model);
    // fork: 排他式 load 期预填 L1：把 plan 里不进 host 的 n1 个专家（host_ptr 为 nullptr，此刻只在 GGUF 文件里）
    //   从 L4 读进 L1 的 slot。必须在 impl 构造之后调用（要 L1 的 bank 与 slot map）。
    void prefill_l1();
    // auto_resident 没了（release_auto_resident / resize 重建）：L1 的全部 slot 连同它们的内容一起消失。
    // 包含式：pending 的写回作废，L2 的写回副本也一起丢弃（host 的全集 slot 才是权威副本）。
    // 排他式：先把 L1 写回 L2 / L3（wb_state::flush_all），pending 收尾转正，L2 / L3 的副本是唯一副本，绝不丢弃。
    void wb_abort_all();

    // fork: 排他式的 L4 读入状态。放外层而不是 impl 里：release_auto_resident() 会销毁 impl，而 L4 读入
    // 在 prefill（staging ring）与 decode（auto_resident 的 miss 换入）两条路径上都要用。声明在 pimpl 之前，
    // 成员按声明逆序析构，impl 先于这份状态析构。
    bool excl = false;
    // fork: 排他式：auto_resident 建好之后与加载期的预排对账（只做一次），补读多出来的 L1 专家到一块 late host 区
    bool reconciled = false;
    // late 区按锁页 / pageable 分成两块：预算内的那部分由 cudaMallocHost 分配（有 device address，GPU 侧零拷贝读），
    // 预算用完的那部分才落 pageable（无 device address，换入走 box）。
    ggml_backend_buffer_t late_buf      = nullptr; // 锁页的那块
    ggml_backend_buffer_t late_buf_page = nullptr; // pageable 的那块
    void excl_reconcile();
    // fork: 加载期全局量的快照。loader 的全局表会被下一次模型加载清空（投机解码的 draft 模型也走
    // llama_model_load -> set_budget -> slots_reset），而 moe cache 是在主模型加载完、draft 加载之前构造的：
    // 快照之后，draft 的加载不会让 L4 读入与对账失去文件偏移和分级计划。
    std::map<const ggml_tensor *, std::pair<std::string, size_t>> l4_src; // 专家张量 -> (GGUF 路径, 文件偏移)
    std::vector<int32_t> plan_il;    // [n_host_layer] 层号
    std::vector<int32_t> plan_n1;    // [n_host_layer] 每层计划进 L1 的专家数
    std::vector<int32_t> plan_order; // [n_host_layer*n_expert] 每层按热度降序的专家编号
    std::vector<uint8_t> plan_ident; // [n_host_layer] 该层的 host slot 按专家编号顺序填（draft 层）
    int32_t plan_n_expert = 0;
    // fork: 这个 context 的 GPU backend（见 device_backend）。放在外层：auto_resident 重建 / 释放会销毁 impl。
    ggml_backend_t gpu_backend = nullptr;
    size_t  host_pinned_bytes   = 0; // 加载期账目的快照（对账日志用）
    size_t  host_pageable_bytes = 0;
    // fork: 锁页预算与已锁页字节的加载期快照（late 区的预算判断用）。必须快照：draft（MTP）模型的加载会走
    // llama_model_load -> set_budget 把 loader 的全局计数器清零重记，而 excl_reconcile 发生在第一次 decode，
    // 那时全局量已经属于 draft 模型。已锁页字节 = host 专家的锁页段 + 写回的 L2 预留（同样占锁页配额）。
    size_t  host_pin_budget     = 0; // 0 = 不限
    size_t  host_pin_used       = 0;
    std::vector<std::string> l4_paths;
    std::vector<std::unique_ptr<llama_direct_reader>> l4_readers;
    std::vector<uint8_t> l4_stage; // 单次 L4 读入的 staging，按需扩容；读与上传都同步，所以可以立刻复用
    // fork: L4 读入的互斥锁。box 路径的 CPU worker 线程（moe_box_worker）也会调 l4_read，与主线程的
    //   l4_upload_at / l4_read 共用 l4_readers（懒打开会 push_back）和 l4_stage，不加锁会竞争。
    std::mutex l4_mtx;
    uint64_t l4_reads = 0;
    uint64_t l4_bytes = 0;
    llama_direct_reader * l4_reader(const std::string & path);

    std::unique_ptr<impl> pimpl;

    static void pin_host_experts_for_model(
            const llama_model & model,
            const std::vector<ggml_backend_t> & backends,
            std::vector<pinned_range> & pinned);

    // kept for resize: the auto_resident storage is rebuilt from the same inputs
    const llama_model * model;
    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> bufts;
    size_t size_bytes = 0;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
