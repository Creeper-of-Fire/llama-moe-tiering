#include "llama-moe-cache.h"

#include <chrono>
#include <cstdlib>

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

// LRU of the experts of a group of layers, the slot of each expert is kept in the slot map of its layer
struct moe_cache_lru {
    int32_t n_expert = 0;
    int32_t n_slots  = 0;

    std::vector<int32_t *> slot_map; // [n_layer] data of the slot maps, -1 if the expert is not cached
    std::vector<int32_t>   key_of;   // [n_slots] il*n_expert + expert, -1 if empty

    // doubly linked list of the slots, head is the least recently used
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    int32_t head = -1;
    int32_t tail = -1;

    std::vector<uint32_t> seen; // [n_expert]
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        head = 0;
        tail = n_slots - 1;
        seen.assign(n_expert, 0);
    }

    // move slot s to the tail (most recently used)
    void touch(int32_t s) {
        if (s == tail) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head = next[s];
        }
        prev[next[s]] = prev[s];

        prev[s] = tail;
        next[s] = -1;
        next[tail] = s;
        tail = s;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids in layer il, the misses evict the least recently used experts
    // returns false if the ids select more distinct experts than there are slots
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, std::vector<fill> & fills, size_t & n_hit) {
        fills.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // hits go to the tail first, so the head can be evicted below
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                touch(slots[e]);
                n_hit++;
            }
        }
        // sorted misses usually get consecutive slots, so the uploads can be merged
        std::sort(uniq.begin(), uniq.end());
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                continue;
            }
            const int32_t s = head;
            if (key_of[s] >= 0) {
                slot_map[key_of[s] / n_expert][key_of[s] % n_expert] = -1;
            }
            key_of[s] = il*n_expert + e;
            slots[e] = s;
            touch(s);
            fills.push_back({ e, s });
        }
        return true;
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, int32_t> layer_of; // slot map -> layer

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        fetch = getenv("LLAMA_MOE_CACHE_FETCH") && atoi(getenv("LLAMA_MOE_CACHE_FETCH")) != 0;
        if (getenv("LLAMA_MOE_FETCH_POOL")) {
            f_pool = std::max(8, atoi(getenv("LLAMA_MOE_FETCH_POOL")));
        }
        if (fetch && devices.size() != 1) {
            LLAMA_LOG_WARN("%s: the GPU-side lookup needs a single GPU, disabled\n", __func__);
            fetch = false;
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // one extra slot at the end, CUDA MMQ can read past the last expert
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            if (fetch && g.n_slots <= f_trans + 2*n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache too small for the transient slots of the GPU-side lookup, disabled\n", __func__);
                fetch = false;
            }
            // with the GPU-side lookup, the last f_trans slots are transient: misses beyond the free slots of a layer go there
            g.lru.init(model.layers.size(), n_expert, fetch ? g.n_slots - f_trans : g.n_slots);
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());
            n_tensors_host  += g.layers.size();
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }
        if (fetch) {
            n_tensors[0] += 3; // state, desc and pools
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = il;
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        if (fetch && devices[0].ctx) {
            f_n_expert = groups[0].ref[0]->ne[2];
            for (const group & g : groups) {
                GGML_ASSERT(g.ref[0]->ne[2] == f_n_expert);
            }
            f_row   = ggml_moe_fetch_state_size(f_n_expert, f_trace);
            f_state = ggml_new_tensor_2d(devices[0].ctx.get(), GGML_TYPE_I32, f_row, (int64_t) layers.size());
            f_desc  = ggml_new_tensor_2d(devices[0].ctx.get(), GGML_TYPE_I64, 16, (int64_t) layers.size());
            ggml_set_name(f_state, "moe_cache.fetch_state");
            f_pools = ggml_new_tensor_2d(devices[0].ctx.get(), GGML_TYPE_I32, 1 + f_pool, (int64_t) groups.size());
            ggml_set_name(f_pools, "moe_cache.fetch_pools");
            ggml_set_name(f_desc,  "moe_cache.fetch_desc");
        } else {
            fetch = false;
        }

        if (model.hparams.no_alloc) {
            // only used to measure the memory use, see llama_context::memory_breakdown
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.buf.reset(ggml_backend_buft_alloc_buffer(d.buft, 0));
                for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                    t->buffer = d.buf.get();
                }
            }
            buf_host.reset(ggml_backend_buft_alloc_buffer(buft_host, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx_host.get()); t != nullptr; t = ggml_get_next_tensor(ctx_host.get(), t)) {
                t->buffer = buf_host.get();
            }
        } else {
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), d.buft));
                if (!d.buf) {
                    throw std::runtime_error("failed to allocate the MoE cache buffers");
                }
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
            buf_host.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_host.get(), buft_host));
            if (!buf_host) {
                throw std::runtime_error("failed to allocate the MoE cache buffers");
            }
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // all slots are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        g.lru.slot_map[il] = (int32_t *) layers[il].slot_map->data;
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        init_prefetch();

        // optionally page-lock the host experts: the misses are then uploaded by DMA at full PCIe speed without blocking the host
        // (the GPU-side lookup reads them from the GPU, so it needs them page-locked too)
        if (fetch || (getenv("LLAMA_MOE_CACHE_PIN") && atoi(getenv("LLAMA_MOE_CACHE_PIN")) != 0)) {
            pin_host_experts();
        }
        if (fetch && !model.hparams.no_alloc) {
            init_fetch();
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]));
                }
            }
        }
    }

    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    ~impl() {
        log_stats();
        if (pf_event) {
            ggml_backend_event_free(pf_event);
        }
        if (pf_backend) {
            ggml_backend_free(pf_backend);
        }
        for (const auto & p : pinned) {
            p.unregister_fn(p.addr);
        }
    }

    typedef bool (*register_host_buffer_t)(void * buffer, size_t size);
    typedef void (*unregister_host_buffer_t)(void * buffer);
    struct pinned_range {
        void * addr;
        size_t size;
        unregister_host_buffer_t unregister_fn;
    };
    std::vector<pinned_range> pinned;

    // GPU-side lookup (LLAMA_MOE_CACHE_FETCH=1): see ggml_moe_fetch
    bool    fetch   = false;
    int32_t f_pool  = 256; // free slots per group, shared by its layers, refilled between forwards
    int32_t f_trace = 96; // distinct experts per layer and forward (8 tokens x 10 experts fit)
    int32_t f_trans = 24; // transient slots at the end of each group
    int32_t f_row   = 0;
    int32_t f_n_expert = 0;
    ggml_tensor * f_state = nullptr; // I32 [f_row, n_layer]
    ggml_tensor * f_desc  = nullptr; // I64 [16, n_layer]
    ggml_tensor * f_pools = nullptr; // I32 [1 + f_pool, n_group]
    std::vector<int32_t> f_pool_host;
    std::vector<float>   f_peak; // [group] decaying peak of the misses per forward
    FILE * f_trace_file = nullptr;
    size_t f_trace_fwd  = 0;
    std::vector<int32_t> f_host;
    std::vector<std::vector<uint8_t>> f_reserved; // [group][slot]: in the free pool
    size_t f_hit = 0, f_new = 0, f_tr = 0, f_evict = 0, f_forwards = 0, f_mismatch = 0, f_calls = 0;

    void init_fetch() {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[0].backend));
        typedef void * (*dev_ptr_t)(void *);
        auto dev_ptr = (dev_ptr_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_buffer_device_ptr");
        if (!dev_ptr || pinned.empty()) {
            LLAMA_LOG_WARN("%s: no device address for the page-locked experts, GPU-side lookup disabled\n", __func__);
            fetch = false;
            return;
        }
        std::vector<uintptr_t> dev_base(pinned.size());
        for (size_t i = 0; i < pinned.size(); ++i) {
            dev_base[i] = (uintptr_t) dev_ptr(pinned[i].addr);
        }
        auto dev_of = [&](const void * p) -> uintptr_t {
            for (size_t i = 0; i < pinned.size(); ++i) {
                const uintptr_t a = (uintptr_t) pinned[i].addr;
                if ((uintptr_t) p >= a && (uintptr_t) p < a + pinned[i].size && dev_base[i] != 0) {
                    return dev_base[i] + ((uintptr_t) p - a);
                }
            }
            return 0;
        };
        std::vector<int64_t> desc(16*layers.size(), 0);
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.ig < 0) {
                continue;
            }
            const group & g = groups[l.ig];
            GGML_ASSERT(l.experts.size() <= 3);
            desc[16*il + 0] = (int64_t) l.experts.size();
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const uintptr_t d = dev_of(l.experts[ip]->data);
                if (d == 0) {
                    LLAMA_LOG_WARN("%s: %s is not page-locked, GPU-side lookup disabled\n", __func__, l.experts[ip]->name);
                    fetch = false;
                    return;
                }
                desc[16*il + 1 + 3*ip] = (int64_t) d;
                desc[16*il + 2 + 3*ip] = (int64_t) l.experts[ip]->nb[2];
                desc[16*il + 3 + 3*ip] = (int64_t) (uintptr_t) g.banks[ip]->data;
                GGML_ASSERT(g.banks[ip]->nb[2] == l.experts[ip]->nb[2]);
            }
        }
        ggml_backend_tensor_set(f_desc, desc.data(), 0, ggml_nbytes(f_desc));

        f_host.assign((size_t) f_row*layers.size(), 0);
        f_pool_host.assign((size_t) (1 + f_pool)*groups.size(), 0);
        f_peak.assign(groups.size(), 8.0f);
        if (getenv("LLAMA_MOE_TRACE")) {
            f_trace_file = fopen(getenv("LLAMA_MOE_TRACE"), "a");
            if (f_trace_file) {
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    fprintf(f_trace_file, "# group %zu %d", ig, groups[ig].lru.n_slots);
                    for (int32_t il : groups[ig].layers) {
                        fprintf(f_trace_file, " %d", il);
                    }
                    fprintf(f_trace_file, "\n");
                }
            }
        }
        f_reserved.resize(groups.size());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            f_reserved[ig].assign(groups[ig].lru.n_slots, 0);
        }
        begin_forward_impl(/*read =*/ false);
        LLAMA_LOG_WARN("%s: GPU-side MoE cache lookup: %d free slots per group, %d transient slots, state %.1f KiB, %zu groups, %d + %d slots in group 0\n", __func__,
                f_pool, f_trans, ggml_nbytes(f_state)/1024.0, groups.size(), groups[0].lru.n_slots, groups.size() > 1 ? groups[1].lru.n_slots : 0);
    }

    bool fetch_enabled(int32_t il, int64_t n_tokens) const {
        return fetch && il >= 0 && il < (int32_t) layers.size() && layers[il].ig >= 0 && n_tokens <= 8 && n_tokens*n_expert_used <= f_trace;
    }

    ggml_tensor * fetch_slots(ggml_context * ctx, int32_t il, ggml_tensor * ids) const {
        const group & g = groups[layers[il].ig];
        ggml_tensor * st = ggml_view_1d(ctx, f_state, f_row, il*f_state->nb[1]);
        ggml_tensor * de = ggml_view_1d(ctx, f_desc, 16, il*f_desc->nb[1]);
        ggml_tensor * po = ggml_view_1d(ctx, f_pools, 1 + f_pool, layers[il].ig*f_pools->nb[1]);
        return ggml_moe_fetch(ctx, ids, st, de, po, f_n_expert, f_trace, g.lru.n_slots, f_trans);
    }

    void begin_forward() {
        if (fetch) {
            begin_forward_impl(/*read =*/ true);
        }
    }

    void begin_forward_impl(bool read) {
        ggml_backend_t be = devices[0].backend;
        const int32_t NE = f_n_expert;
        const int32_t o_nt = NE, o_tr = NE + 1, o_nm = o_tr + 2*f_trace;

        if (read) {
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(f_state, f_host.data(), 0, ggml_nbytes(f_state));
            ggml_backend_tensor_get(f_pools, f_pool_host.data(), 0, ggml_nbytes(f_pools));
            f_forwards++;
            f_trace_fwd++;
        }
        f_calls++;

        // 1. the trace of the last forward: the hits are touched, the new experts are bound to the slot the GPU gave them
        std::vector<int32_t> miss_g(groups.size(), 0);
        for (size_t il = 0; read && il < layers.size(); ++il) {
            if (layers[il].ig < 0) {
                continue;
            }
            group & g = groups[layers[il].ig];
            const int32_t * row = &f_host[(size_t) f_row*il];
            const int32_t nt = std::min(row[o_nt], f_trace);
            if (f_trace_file && nt > 0) {
                fprintf(f_trace_file, "%zu %zu %d", f_trace_fwd, il, layers[il].ig);
                for (int32_t t = 0; t < nt; ++t) {
                    fprintf(f_trace_file, " %d", row[o_tr + 2*t]);
                }
                fprintf(f_trace_file, "\n");
            }
            for (int32_t t = 0; t < nt; ++t) {
                const int32_t e = row[o_tr + 2*t];
                const int32_t v = row[o_tr + 2*t + 1];
                const int32_t s = v & ((1 << 29) - 1);
                if (v & ((1 << 29) | (1 << 30))) {
                    miss_g[layers[il].ig]++;
                }
                if (v & (1 << 29)) {
                    f_tr++;
                    continue;
                }
                if (s < 0 || s >= g.lru.n_slots || e < 0 || e >= NE) {
                    continue;
                }
                if (v & (1 << 30)) {
                    const int32_t key = (int32_t) il*NE + e;
                    if (g.lru.key_of[s] >= 0 && g.lru.key_of[s] != key) {
                        g.lru.slot_map[g.lru.key_of[s] / NE][g.lru.key_of[s] % NE] = -1;
                    }
                    if (g.lru.slot_map[il][e] >= 0 && g.lru.slot_map[il][e] != s) {
                        g.lru.key_of[g.lru.slot_map[il][e]] = -1;
                    }
                    g.lru.key_of[s]       = key;
                    g.lru.slot_map[il][e] = s;
                    g.lru.touch(s);
                    f_new++;
                } else if (g.lru.slot_map[il][e] == s) {
                    g.lru.touch(s);
                    f_hit++;
                } else {
                    f_mismatch++;
                }
            }
        }

        // 2. the free pool of each group: the slots the GPU did not take stay if nothing took them since, the rest are the least
        //    recently used slots (evicted now)
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            auto & reserved = f_reserved[ig];
            std::fill(reserved.begin(), reserved.end(), 0);
            int32_t * pl = &f_pool_host[(size_t) (1 + f_pool)*ig];
            int32_t n = 0;
            const int32_t left = read ? std::min(std::max(pl[0], 0), f_pool) : 0;
            for (int32_t i = 0; i < left; ++i) {
                const int32_t s = pl[1 + i];
                if (s >= 0 && s < g.lru.n_slots && g.lru.key_of[s] < 0 && !reserved[s]) {
                    reserved[s] = 1;
                    pl[1 + n++] = s;
                }
            }
            if (read) {
                f_peak[ig] = std::max((float) miss_g[ig], 0.9f*f_peak[ig]);
            }
            const int32_t want = std::min(f_pool, std::max(8, (int32_t) (1.5f*f_peak[ig]) + 4));
            for (int32_t guard = 0; n < want && guard < g.lru.n_slots; ++guard) {
                const int32_t v = g.lru.head;
                g.lru.touch(v);
                if (reserved[v]) {
                    continue;
                }
                const int32_t key = g.lru.key_of[v];
                if (key >= 0) {
                    g.lru.slot_map[key / NE][key % NE] = -1;
                    g.lru.key_of[v] = -1;
                    f_evict++;
                }
                reserved[v] = 1;
                pl[1 + n++] = v;
            }
            pl[0] = n;
        }

        // 3. the slot maps from the host (large batches may have changed them), empty trace and miss list
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].ig < 0) {
                continue;
            }
            int32_t * row = &f_host[(size_t) f_row*il];
            memcpy(row, groups[layers[il].ig].lru.slot_map[il], NE*sizeof(int32_t));
            row[o_nt] = 0;
            row[o_nm] = 0;
        }
        ggml_backend_tensor_set_async(be, f_state, f_host.data(), 0, ggml_nbytes(f_state));
        ggml_backend_tensor_set_async(be, f_pools, f_pool_host.data(), 0, ggml_nbytes(f_pools));

        static const int log_every = getenv("LLAMA_MOE_CACHE_LOG") ? atoi(getenv("LLAMA_MOE_CACHE_LOG")) : 0;
        if (read && log_every > 0 && f_forwards % (size_t) std::max(1, log_every/48) == 0) {
            LLAMA_LOG_WARN("moe_cache_fetch: %zu forwards: hit %zu, new %zu, transient %zu, evicted %zu, mismatched hits %zu, calls %zu (hit %.1f%%, %.2f misses per layer-forward)\n",
                    f_forwards, f_hit, f_new, f_tr, f_evict, f_mismatch, f_calls, 100.0*f_hit/std::max<size_t>(1, f_hit + f_new + f_tr),
                    (double) (f_new + f_tr)/std::max<size_t>(1, f_forwards*layers.size()));
            f_hit = f_new = f_tr = f_evict = f_mismatch = f_calls = 0; f_forwards = 0;
        }
    }

    // prefetch of the predicted experts of the next layer (LLAMA_MOE_CACHE_PREFETCH=K)
    int32_t pf_k = 0;
    mutable std::vector<ggml_tensor *> pred; // [n_layer] top-K router ids of layer il+1 computed from the MoE input of layer il
    ggml_backend_t       pf_backend = nullptr;
    ggml_backend_event_t pf_event   = nullptr;
    bool                 pf_pending = false;
    std::vector<int32_t> pf_ids;
    std::vector<moe_cache_lru::fill> pf_fills;
    size_t pf_bytes = 0, pf_n = 0;
    std::vector<std::vector<int32_t>> pf_last; // [n_layer] predicted ids for layer il (from layer il-1), per token
    size_t pr_sel = 0, pr_in = 0;              // selected (token, expert) pairs and those in the prediction of the same token
    size_t pr_miss = 0, pr_miss_in = 0;        // experts missing before this lookup (distinct) and those any token predicted

    void init_prefetch() {
        pf_k = getenv("LLAMA_MOE_CACHE_PREFETCH") ? atoi(getenv("LLAMA_MOE_CACHE_PREFETCH")) : 0;
        pred.assign(layers.size(), nullptr);
        if (pf_k <= 0) {
            return;
        }
        if (devices.size() != 1) {
            LLAMA_LOG_WARN("%s: prefetch needs a single GPU, disabled\n", __func__);
            pf_k = 0;
            return;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
        pf_backend = ggml_backend_dev_init(dev, nullptr);
        pf_event   = ggml_backend_event_new(dev);
        if (!pf_backend || !pf_event) {
            LLAMA_LOG_WARN("%s: no second stream or events on %s, prefetch disabled\n", __func__, ggml_backend_dev_name(dev));
            pf_k = 0;
            return;
        }
        LLAMA_LOG_WARN("%s: prefetching the top %d predicted experts of the next layer on a second stream\n", __func__, pf_k);
    }

    bool want_pred(int32_t il) const {
        return pf_k > 0 && il + 1 < (int32_t) layers.size() && layers[il].ig >= 0 && layers[il + 1].ig >= 0;
    }

    void set_pred(int32_t il, ggml_tensor * t) const {
        pred[il] = t;
    }

    void pin_host_experts() {
        const size_t page = 4096;
        for (device & d : devices) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(d.backend));
            auto reg_fn   = (register_host_buffer_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
            auto unreg_fn = (unregister_host_buffer_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
            if (!reg_fn || !unreg_fn) {
                LLAMA_LOG_WARN("%s: %s cannot page-lock host memory\n", __func__, ggml_backend_name(d.backend));
                continue;
            }
#ifndef _WIN32
            setenv("GGML_CUDA_REGISTER_HOST", "1", 0);
#else
            if (!getenv("GGML_CUDA_REGISTER_HOST")) {
                _putenv_s("GGML_CUDA_REGISTER_HOST", "1");
            }
#endif
            // the address ranges of the experts of the layers this device caches, merged and page aligned
            std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
            for (const group & g : groups) {
                if (&devices[g.id] != &d) {
                    continue;
                }
                for (int32_t il : g.layers) {
                    for (const ggml_tensor * w : layers[il].experts) {
                        const uintptr_t a = (uintptr_t) w->data & ~(uintptr_t) (page - 1);
                        const uintptr_t b = ((uintptr_t) w->data + ggml_nbytes(w) + page - 1) & ~(uintptr_t) (page - 1);
                        ranges.emplace_back(a, b);
                    }
                }
            }
            std::sort(ranges.begin(), ranges.end());
            std::vector<std::pair<uintptr_t, uintptr_t>> merged;
            for (const auto & r : ranges) {
                if (!merged.empty() && r.first <= merged.back().second) {
                    merged.back().second = std::max(merged.back().second, r.second);
                } else {
                    merged.push_back(r);
                }
            }
            size_t ok_bytes = 0, fail_bytes = 0;
            const int64_t t0 = ggml_time_us();
            for (const auto & r : merged) {
                if (reg_fn((void *) r.first, r.second - r.first)) {
                    pinned.push_back({ (void *) r.first, r.second - r.first, unreg_fn });
                    ok_bytes += r.second - r.first;
                } else {
                    fail_bytes += r.second - r.first;
                }
            }
            LLAMA_LOG_WARN("%s: page-locked %.2f GiB of host experts in %zu ranges (%.2f GiB failed) in %.2f s\n", __func__,
                    ok_bytes/1073741824.0, pinned.size(), fail_bytes/1073741824.0, (ggml_time_us() - t0)/1e6);
        }
    }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        return l.slot_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] < 0) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il = it->second;
        const layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, but only if the split already has inputs
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        static const int log_every = getenv("LLAMA_MOE_CACHE_LOG") ? atoi(getenv("LLAMA_MOE_CACHE_LOG")) : 0;
        const auto t0 = std::chrono::steady_clock::now();
        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);
        const auto t1 = std::chrono::steady_clock::now();

        // the prefetch stream may still be writing slots: the uploads and the MoE of this layer come after it
        if (pf_pending) {
            ggml_backend_event_wait(backend, pf_event);
            pf_pending = false;
        }

        // prediction quality against what the router selected
        if (pf_k > 0 && ids.size() <= (size_t) 8*n_expert_used && pf_last.size() == layers.size() && !pf_last[il].empty()) {
            const auto & pv = pf_last[il];
            const size_t n_tok = ids.size() / n_expert_used;
            if (pv.size() == n_tok * (size_t) pf_k) {
                for (size_t t = 0; t < n_tok; ++t) {
                    for (int32_t j = 0; j < n_expert_used; ++j) {
                        const int32_t e = ids[t*n_expert_used + j];
                        pr_sel++;
                        pr_in += std::find(pv.begin() + t*pf_k, pv.begin() + (t + 1)*pf_k, e) != pv.begin() + (t + 1)*pf_k;
                    }
                }
            }
        }

        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), fills, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                i += n;
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));

        // prefetch the predicted experts of the next layer on the second stream (small batches only)
        const int64_t n_tok_sel = sel->ne[1];
        ggml_tensor * pt = pred[il];
        if (pf_k > 0 && pt != nullptr && ids.size() <= (size_t) 8*n_expert_used && pt->ne[1] == n_tok_sel && pt->type == GGML_TYPE_I32 &&
                ggml_is_contiguous(pt) && il + 1 < (int32_t) layers.size() && layers[il + 1].ig >= 0) {
            pf_ids.resize(ggml_nelements(pt));
            ggml_backend_tensor_get(pt, pf_ids.data(), 0, ggml_nbytes(pt)); // computed in an earlier split, already synchronized
            if (pf_last.size() != layers.size()) {
                pf_last.resize(layers.size());
            }
            pf_last[il + 1] = pf_ids;
            const layer & ln = layers[il + 1];
            group & gn = groups[ln.ig];
            size_t n_hit_pf = 0;
            if (gn.lru.plan(il + 1, pf_ids.data(), pf_ids.size(), pf_fills, n_hit_pf) && !pf_fills.empty()) {
                for (size_t ip = 0; ip < ln.experts.size(); ++ip) {
                    const ggml_tensor * w    = ln.experts[ip];
                    ggml_tensor       * bank = gn.banks[ip];
                    const size_t expert_size = w->nb[2];
                    for (size_t i = 0; i < pf_fills.size();) {
                        size_t n = 1;
                        while (i + n < pf_fills.size() && pf_fills[i + n].expert == pf_fills[i].expert + (int32_t) n && pf_fills[i + n].slot == pf_fills[i].slot + (int32_t) n) {
                            n++;
                        }
                        ggml_backend_tensor_set_async(pf_backend, bank, (const uint8_t *) w->data + pf_fills[i].expert*expert_size, pf_fills[i].slot*expert_size, n*expert_size);
                        pf_bytes += n*expert_size;
                        i += n;
                    }
                }
                pf_n += pf_fills.size();
                ggml_backend_event_record(pf_event, pf_backend);
                pf_pending = true;
            }
        }

        if (log_every > 0 && ids.size() <= (size_t) 8*n_expert_used) {
            static double t_sync = 0, t_set = 0; static size_t n_call = 0, h0 = 0, m0 = 0, b0 = 0;
            const auto t2 = std::chrono::steady_clock::now();
            t_sync += std::chrono::duration<double, std::milli>(t1 - t0).count();
            t_set  += std::chrono::duration<double, std::milli>(t2 - t1).count();
            if (++n_call % log_every == 0) {
                const size_t h = stats_small.hits - h0, m = stats_small.misses - m0, b = stats_small.bytes - b0;
                LLAMA_LOG_WARN("moe_cache_time: %zu lookups: hit %.1f%%, uploaded %.1f MiB (%.2f MiB/lookup), sync %.1f ms (%.3f/lookup), set %.1f ms (%.3f/lookup)\n",
                        (size_t) log_every, 100.0*h/std::max<size_t>(1, h + m), b/1048576.0, b/1048576.0/log_every, t_sync, t_sync/log_every, t_set, t_set/log_every);
                if (pf_k > 0) {
                    LLAMA_LOG_WARN("moe_cache_time: prefetched %zu experts, %.1f MiB (%.2f MiB/lookup), selected in predicted top %d: %.1f%%\n",
                            pf_n, pf_bytes/1048576.0, pf_bytes/1048576.0/log_every, pf_k, 100.0*pr_in/std::max<size_t>(1, pr_sel));
                    pf_n = 0; pf_bytes = 0; pr_in = 0; pr_sel = 0;
                }
                t_sync = t_set = 0; h0 = stats_small.hits; m0 = stats_small.misses; b0 = stats_small.bytes;
            }
        }

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu, hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size) :
    pimpl(new impl(model, backends, bufts, size)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl->get_slot_map(il, n_tokens, n_expert_used);
}

bool llama_moe_cache::fetch_enabled(int32_t il, int64_t n_tokens) const {
    return pimpl->fetch_enabled(il, n_tokens);
}

ggml_tensor * llama_moe_cache::fetch_slots(ggml_context * ctx, int32_t il, ggml_tensor * ids) const {
    return pimpl->fetch_slots(ctx, il, ids);
}

void llama_moe_cache::begin_forward() {
    pimpl->begin_forward();
}

bool llama_moe_cache::want_pred(int32_t il) const {
    return pimpl->want_pred(il);
}

int32_t llama_moe_cache::pred_k() const {
    return pimpl->pf_k;
}

void llama_moe_cache::set_pred(int32_t il, ggml_tensor * t) const {
    pimpl->set_pred(il, t);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
