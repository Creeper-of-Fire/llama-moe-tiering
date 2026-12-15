#include "llama-context.h"
#include "llama-nvtx.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-ple-cache.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <time.h>

// fork: the predecessors of the tokens of the next ubatch for the PLE n-gram look-ahead
static bool ple_lookahead_prev(const llama_hparams & hparams, const llama_ubatch & cur, const llama_ubatch & next, std::vector<llama_token> & prev);

static double llama_host_mark_ms() {
    return ggml_time_us()/1e3;
}

//
// llama_context
//

// fork: the signature of the backend specific function that creates the upload backend
typedef ggml_backend_t (* ggml_backend_init_upload_t)(ggml_backend_dev_t device, ggml_backend_t main_backend);

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ar_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_AR,
    /*.name             =*/ "fused Gated Delta Net (autoregressive)",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ch_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_CH,
    /*.name             =*/ "fused Gated Delta Net (chunked)",
    /*.n_tokens_per_seq =*/ 16,
};

static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

// fork: 这个模型有没有把专家放在 host。41 层全走热度分层之后所有 MoE 层都是。
// 判据必须是「模型有 host 专家」而不是「这个 context 开了 cache」：MTP draft context 的
// cparams.moe_cache_size = 0（speculative.cpp 里写着「the MoE cache is only used by the target context」），
// 但它同样要跑 MoE 层 —— 没有 moe cache 对象，prefill 的 staging ring 就会退回「整张量在 host 连续」的
// 算术，而排他式下 host 只装「全集 - L1」，越界读直接 cudaMemcpyAsync invalid argument。
static bool llama_model_has_host_experts(const llama_model & model) {
    for (const llama_layer & layer : model.layers) {
        for (const ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
            if (t != nullptr && t->buffer != nullptr &&
                    ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                    ggml_backend_buffer_is_host(t->buffer)) {
                return true;
            }
        }
    }
    return false;
}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && !llm_arch_supports_rs_rollback(model.arch)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;
    cparams.warmup                  = false;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        }
    }

    // fork: MTP draft context 与主模型共享同一批专家权重（speculative.cpp 的 llama_init_from_model(model_tgt, …)），
    // 它的 graph 要引用主 context 的 MoE cache —— auto_resident buffer + slot map + host_ptr / host_arena 表 +
    // wb_state 都只有主 context 那一份。所以要留住对主 context 的引用。
    //
    // 但绝不能写进 cparams.ctx_other：speculative.cpp 用 llama_get_ctx_other(ctx_dft) == ctx_tgt 判定
    // is_mem_shared（gemma4 的「draft 与 target 共享 KV」模式）。一旦为真，catch-up 整块被跳过
    // （speculative.cpp 的 if (!is_mem_shared && !deferred && !skip_catchup)），draft 的 KV 永远是空的、
    // logits 从第一轮就是错的：实测 acceptance 0.804 -> 0.385，draft 的 pos_max 恒为 -1。
    // 上游只给 GEMMA4 / EAGLE3 / DFLASH 保留 ctx_other，MTP 走 ctx_peer。
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && params.ctx_other != nullptr) {
        ctx_peer = params.ctx_other;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = false;

    cparams.fused_lid = true;
    cparams.auto_flid = false;

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    // fork: 可选地把 prefill 的 ubatch 拆小，让 IO(k+1) 与 GPU(k) 流水线。
    // 默认关闭（LLAMA_PLE_DIRECT_UBATCH 未设或为 0）：实测拆成 512 后 TTFT 从 1147 ms 恶化到
    // 3100-4000 ms，prefill 从 1168 掉到 384-568 t/s。每个 ubatch 都要重走 sched/alloc/kernel launch，
    // 而且 MTP 的 catch-up 按 ubatch 触发，3 个 ubatch 就是 3 次串行 catch-up，代价远超 overlap 收益。
    // 留着这个开关是为了在没开 MTP、或 GPU prefill 时间远长于 IO 的机器上再试。
    {
        static const uint32_t cap = [] {
            const char * e = getenv("LLAMA_PLE_DIRECT_UBATCH");
            const long   v = e ? atol(e) : 0;
            return (uint32_t) (v > 0 ? v : 0);
        }();
        if (cap > 0 && cparams.n_ubatch > cap) {
            LLAMA_LOG_WARN("%s: n_ubatch %u -> %u for PLE direct read (LLAMA_PLE_DIRECT_UBATCH)\n",
                    __func__, cparams.n_ubatch, cap);
            cparams.n_ubatch = cap;
        }
    }

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload      = params.op_offload;
    cparams.kv_unified      = params.kv_unified;
    cparams.moe_cache_size   = params.moe_cache_size;
    cparams.moe_cache_margin = params.moe_cache_margin;

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // fork: MTP draft context 的 GPU backend 必须与主 context 共享同一个 cuda context。draft 的 graph 引用
        // 主 MoE cache 的 auto_resident device buffer，而两个独立的 backend 实例有两个 cuda context、两个地址
        // 空间（ggml-cuda.cu 的 ggml_backend_cuda_shares_context 注释），跨过去读就是无效指针、静默产生垃圾。
        // ggml_backend_init_upload 借主 backend 的 context、只用它的第二条 stream，正好是「同 context 的第二个
        // 实例」。拿不到就退回独立实例（此时 draft 不能共享主 L1，会在 set_tensor_backend 处 fail loud）。
        llama_context * ctx_share = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? ctx_peer : nullptr;

        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = nullptr;
            if (ctx_share != nullptr) {
                ggml_backend_t main_b = nullptr;
                for (const auto & b : ctx_share->backends) {
                    if (ggml_backend_get_device(b.get()) == dev.dev) {
                        main_b = b.get();
                        break;
                    }
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev.dev);
                auto init_upload = reg != nullptr ?
                    (ggml_backend_init_upload_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_init_upload") : nullptr;
                if (main_b != nullptr && init_upload != nullptr) {
                    backend = init_upload(dev.dev, main_b);
                    if (backend != nullptr) {
                        LLAMA_LOG_INFO("%s: the MTP draft backend shares the cuda context of the target's %s backend\n",
                                __func__, ggml_backend_dev_name(dev.dev));
                    }
                }
            }
            if (backend == nullptr) {
                backend = ggml_backend_dev_init(dev.dev, nullptr);
            }
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
        };

        memory.reset(model.create_memory(params_mem, cparams));
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // second stream for the upload of the host weights (FSDP/ZeRO-3 style streaming of the experts):
        // the upload of the experts of a layer overlaps with the compute of the previous layers
        {
            const char * env = getenv("LLAMA_MOE_STREAM_UPLOAD");
            const bool enable = env ? atoi(env) != 0 : true;

            ggml_backend_t   main_gpu = nullptr;
            ggml_backend_dev_t gpu_dev = nullptr;
            bool single_dev = true;
            for (auto & backend : backends) {
                const auto type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                    continue;
                }
                if (main_gpu == nullptr) {
                    main_gpu = backend.get();
                    gpu_dev  = ggml_backend_get_device(backend.get());
                } else if (ggml_backend_get_device(backend.get()) != gpu_dev) {
                    single_dev = false;
                }
            }

            if (enable && main_gpu != nullptr && single_dev) {
                // fork: prefer a backend that shares the cuda context of the main backend and uses a
                // second stream of it. a second backend instance creates a second cuda context, which
                // has its own address space: the device buffers and the page-locked host memory of the
                // main context are not addressable there and the copies read garbage.
                backend_upload = nullptr;
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(gpu_dev);
                if (reg != nullptr) {
                    auto init_upload = (ggml_backend_init_upload_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_init_upload");
                    if (init_upload != nullptr) {
                        backend_upload = init_upload(gpu_dev, main_gpu);
                        if (backend_upload != nullptr) {
                            LLAMA_LOG_DEBUG("%s: the host weights are uploaded on a second stream of %s\n",
                                    __func__, ggml_backend_dev_name(gpu_dev));
                        }
                    }
                }
                if (backend_upload == nullptr) {
                    backend_upload = ggml_backend_dev_init(gpu_dev, nullptr);
                }
                if (backend_upload == nullptr) {
                    LLAMA_LOG_WARN("%s: no second stream on %s, the host weights are uploaded on the compute stream\n",
                            __func__, ggml_backend_dev_name(gpu_dev));
                }
            } else if (enable) {
                LLAMA_LOG_WARN("%s: the host weights are uploaded on the compute stream (no second stream available)\n", __func__);
            }
        }

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        // fork: the experts must be page-locked whether there is a MoE cache or not: the prefill
        // streams them through the staging ring (FSDP/ZeRO-3 style) and reads the auto_resident storage
        // only for the experts it already holds.
        // the pin used to be a side effect of the constructor of the cache, so a run with
        // --moe-cache-mib 0 uploaded the experts from unpinned memory: 3.7 GB/s instead of 28 GB/s.
        llama_moe_cache::pin_host_experts(model, backend_ptrs, pinned_experts);

        const char * keep_env = getenv("LLAMA_MOE_CACHE_PREFILL_KEEP");
        const bool keep_init  = keep_env && atoi(keep_env) != 0;
        // fork: 模型有 host 专家就必须有 moe cache 对象（见 llama_model_has_host_experts 的说明）：
        // size 传 0 = 不建 auto_resident，行为与「这个 context 没开 cache」完全一致，只是让 staging ring 能查
        // per-expert host 指针表并从 GGUF 补读 L4。
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && ctx_peer != nullptr) {
            // fork: draft（MTP）context 与主模型共享同一批专家权重：直接引用主 context 的 MoE cache，
            // 不建自己的 —— 不占额外 VRAM、不建第二套 slot map / wb_state / L2 预留。
            // 主 context 先于 draft 创建（speculative.cpp 拿 model_tgt / ctx_tgt 建 draft），所以这里拿得到。
            moe_cache_shared = ctx_peer->moe_cache.get();
            LLAMA_LOG_INFO("%s: MTP draft context shares the target's MoE cache (auto_resident + slot map + "
                           "host expert tables + write-back chain): %s\n", __func__,
                    moe_cache_shared != nullptr ? "shared" : "the target has no MoE cache");
        } else if (cparams.moe_cache_size > 0 || llama_model_has_host_experts(model)) {
            // fork: 启动期不建 auto_resident：warmup 的 decode 会把整块空闲显存吃成常驻 VRAM，第一个 prompt
            // 之前进程的 commit 会跳涨一个常驻区的大小。auto_resident 在第一次 prompt 之后才建（见 decode 里
            // 的 sched_shrink / moe_cache_fit_to_free）。
            // fork: LLAMA_MOE_CACHE_PREFILL_KEEP=1 时 auto_resident 在 init 就按 cparams.moe_cache_size 建好并且
            // 全程固定（prefill 和 decode 都不释放），所以它天然不会超过 --moe-cache-mib-max 的上限，不需要额外封顶。
            moe_cache = std::make_unique<llama_moe_cache>(
                    model, backend_ptrs, backend_buft,
                    keep_init ? cparams.moe_cache_size : 0,
                    &pinned_experts);
        }

        // fork: the PLE n-gram look-ahead. only models with a per-layer token embedding table have one.
        // LLAMA_PLE_LOOKAHEAD=0 keeps the synchronous gather of set_input(), for A/B runs
        if (model.hparams.ple_n_heads > 0 && model.per_layer_tok_embd != nullptr) {
            static const char * ple_env = getenv("LLAMA_PLE_LOOKAHEAD");
            if (!ple_env || atoi(ple_env) != 0) {
                ple_lookahead = std::make_unique<llama_ple_lookahead>(model);
            }
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // the PLE look-ahead worker reads the ubatches and the table, stop it before anything else goes
    ple_lookahead.reset();

    // the MoE cache must go before the page-locked ranges it refers to
    moe_cache.reset();
    llama_moe_cache::unpin_host_experts(pinned_experts);

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.hparams.no_alloc && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);

    // the second stream of the host weight upload
    if (backend_upload) {
        ggml_backend_free(backend_upload);
        backend_upload = nullptr;
    }
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", func);
        resolve(llm_fused_op_gdn_ar_probe, cparams.fused_gdn_ar);
        resolve(llm_fused_op_gdn_ch_probe, cparams.fused_gdn_ch);
        cparams.auto_fgdn = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    // fork: a draft context (MTP/NextN) never processes a prompt batch. it runs the few tokens of one
    // draft step at a time, so reserving the worst case of a prompt batch for it holds gigabytes of
    // VRAM that the decode of the target model needs, and the two contexts run one after the other, not
    // at the same time. reserve a small worst case instead: if the draft ever gets a bigger batch, the
    // allocator grows the buffers on demand, exactly like it does for the target.
    const bool     draft_ctx = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
    const uint32_t n_tokens  = draft_ctx ? std::min<uint32_t>(cparams.n_ctx, 16)
                                         : std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes(n_tokens);

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    graph_cache.clear();

    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_reserve.reset(new llm_graph_result(max_nodes));
    gf_res_prev_active = nullptr;

    sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));
    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_copy_upload_backend(sched.get(), backend_upload);

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
                ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
                ggml_backend_sched_set_copy_upload_backend(sched.get(), backend_upload);
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.hparams.no_alloc);
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.hparams.no_alloc);
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    sched_pp_reserved = true;
    sched_pp_buffers  = true;

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

// fork: the reservation above is the worst case of the prompt phase, it is several times the memory the
// decode of one token needs. the prompt phase and the token generation phase do not overlap, so the
// buffers are released as soon as the batches become single tokens. the buffers are NOT reserved here:
// the next decode builds its own graph anyway, and ggml_backend_sched_alloc_splits reserves the buffers
// of that graph because the allocator has none. building a second graph here would only cost time.
// a later large batch reserves what it needs through the same path.
bool llama_context::sched_shrink(bool fit_moe_cache) {
    static const bool enabled = []() {
        const char * env = getenv("LLAMA_SCHED_SHRINK_AFTER_PREFILL");
        return env == nullptr || atoi(env) != 0; // on by default, set it to 0 to keep the prompt buffers
    }();
    if (!enabled || !sched || !sched_pp_buffers) {
        return false;
    }

    const int64_t t_start_us = ggml_time_us();

    // the graphs of the released buffers must not run again, and the tensors they hold must not be reused
    synchronize();

    auto compute_size = [this]() {
        size_t sum = 0;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            sum += ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
        }
        return sum;
    };

    const size_t size_before = compute_size();

    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_prev_active = nullptr;
    graph_cache.clear();

    ggml_backend_sched_release_buffers(sched.get());

    sched_pp_reserved = false;
    sched_pp_buffers  = false;

    LLAMA_LOG_INFO("%s: released %.2f MiB of compute buffers in %.2f ms, the next graph reserves what it needs\n",
            __func__, size_before/1024.0/1024.0, (ggml_time_us() - t_start_us)/1000.0);

    // the VRAM of the prompt phase is free again: it is the decode's VRAM, so the experts of the decode take
    // it instead of sitting in a cache sized by a number on the command line
    if (fit_moe_cache) {
        moe_cache_fit_to_free();
    }

    return true;
}

// fork: the auto_resident storage of the MoE cache is the one copy of the experts that the device reads, so
// their size is not a constant: it is whatever the phase that is running does not need.
// the graphs hold views of the auto_resident storage, hence the invalidation below: rebuilding it moves the views.
bool llama_context::moe_cache_resize(size_t size) {
    if (!moe_cache || !sched) {
        return false;
    }
    if (moe_cache->size() == size) {
        return true;
    }

    const int64_t t_start_us = ggml_time_us();

    ggml_backend_sched_synchronize(sched.get());

    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_prev_active = nullptr;
    graph_cache.clear();

    const size_t size_before = moe_cache->size();
    const bool ok = moe_cache->resize(size);
    LLAMA_LOG_INFO("%s: MoE cache auto_resident %.2f MiB -> %.2f MiB in %.2f ms%s\n", __func__,
            size_before/1024.0/1024.0, moe_cache->size()/1024.0/1024.0,
            (ggml_time_us() - t_start_us)/1000.0, ok ? "" : " (FAILED)");

    return ok;
}

// fork: grow the auto_resident storage into the free VRAM, keeping a margin for the small allocations of the decode,
// capped by the hard limit of --moe-cache-mib-max (cparams.moe_cache_size)
bool llama_context::moe_cache_fit_to_free() {
    // fork: LLAMA_MOE_CACHE_GROW_MARGIN_MIB 已退役，margin 改由 --moe-cache-mib-margin 驱动。
    // 环境变量保留只是为了不让旧脚本静默改变行为：这里说明而不是悄悄忽略。只打一次，避免每次 fit 都刷屏。
    static bool legacy_margin_warned = false;
    if (!legacy_margin_warned) {
        if (const char * env = getenv("LLAMA_MOE_CACHE_GROW_MARGIN_MIB")) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_GROW_MARGIN_MIB=%s has no effect: the margin is now driven by "
                           "--moe-cache-mib-margin (default 1536 MiB)\n", __func__, env);
        }
        legacy_margin_warned = true;
    }

    if (!moe_cache) {
        return false;
    }

    if (cparams.moe_cache_size == 0) {
        return false;
    }

    // fork: auto_resident 已经顶到 --moe-cache-mib-max（LLAMA_MOE_CACHE_PREFILL_KEEP=1 时启动就是这样），
    // 没有可增长的余地：直接返回。不打 capped 日志（那会让人以为发生了截断，而 decode 期间每个 forward
    // 都会走到这里），也省掉一次 ggml_backend_dev_memory()。
    // 注意这跟上面的 moe_cache_size == 0 不是一回事：那是禁用 cache，这是已经满了。
    // size() 返回的是请求值（resize() 成功后 size_bytes = size），所以 fit 到上限后这里恒成立。
    if (moe_cache->size() >= cparams.moe_cache_size) {
        return false;
    }

    // fork: margin 由 --moe-cache-mib-margin 驱动（默认 1536 MiB，0 = 不留余量）
    const size_t margin = cparams.moe_cache_margin;

    size_t free_max = 0;
    for (ggml_backend_t backend : backend_ptrs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        size_t free_mem = 0;
        size_t total    = 0;
        ggml_backend_dev_memory(dev, &free_mem, &total);
        free_max = std::max(free_max, free_mem);
    }

    if (free_max <= margin || free_max - margin < (size_t) 256*1024*1024) {
        // fork: 用户明明要了 cache（cparams.moe_cache_size > 0，== 0 的情况上面已经返回），auto_resident 却因为
        // margin 停在 0，整个 decode 的专家都要走 PCIe。这是配置问题而不是正常状态，所以 fail loud。
        // 不做「按 max 兜底」：margin 设大本身就是「给别的留这么多」的意图，悄悄兜底会吃掉这个意图。
        // fork: decode 期间每个 forward 都会走到这里（sched_shrink 也会调），真实负载是 4.2k–7.3k token，
        // 每次都打会把日志淹没，fail loud 反而变成 fail silent：只打一次，之后静默返回 false。
        static bool margin_error_logged = false;
        if (!margin_error_logged) {
            margin_error_logged = true;
            LLAMA_LOG_ERROR("%s: %.2f MiB free, %.2f MiB of margin: the auto_resident stays at %.2f MiB (%s)\n", __func__,
                    free_max/1024.0/1024.0, margin/1024.0/1024.0, moe_cache->size()/1024.0/1024.0,
                    free_max <= margin ? "the margin is larger than the free VRAM"
                                       : "less than 256 MiB would be left after the margin");
        }
        return false;
    }

    // fork: 目标值被 --moe-cache-mib-max 封顶：auto_resident = min(现有 + 空闲 - margin, 上限)
    const size_t want   = moe_cache->size() + free_max - margin;
    const size_t target = std::min(want, cparams.moe_cache_size);
    const bool   capped = want > cparams.moe_cache_size;

    // fork: 上限有没有生效要明说，否则用户看不出自己设的 --moe-cache-mib-max 起没起作用
    LLAMA_LOG_INFO("%s: %.2f MiB free, the auto_resident grows from %.2f MiB into %.2f MiB (margin %.2f MiB, max %.2f MiB): %s\n",
            __func__, free_max/1024.0/1024.0, moe_cache->size()/1024.0/1024.0, target/1024.0/1024.0,
            margin/1024.0/1024.0, cparams.moe_cache_size/1024.0/1024.0,
            capped ? "capped by --moe-cache-mib-max" : "the max was not reached, the free VRAM decides the size");

    return moe_cache_resize(target);
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            if (res) {
                res->reset();
            }
        }
        gf_res_prev_active = nullptr;

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.embeddings = value;

    // TODO: not sure yet if we want to reserve here
    //sched_need_reserve = true;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph
    //sched_need_reserve = true;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

#include <time.h>
static void llama_host_mark(const char * what, int n) {
    static const bool on = getenv("LLAMA_HOST_MARK") != nullptr;
    if (on) {
        fprintf(stderr, "host-mark: %s n=%d t=%.3f\n", what, n, llama_host_mark_ms());
    }
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    llama_host_mark("pu-start", (int) ubatch.n_tokens);
    LLAMA_NVTX_RANGE("ubatch", (int) ubatch.n_tokens);
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    llama_host_mark("applied", (int) ubatch.n_tokens);

    // fork: PLE 的行号只依赖 token 和它的 n-gram 前驱，KV 刚 apply 完就能算出来。
    // 这里把当前 ubatch 交给 look-ahead worker（hash + IO），主线程继续 build graph，
    // set_inputs() 时 take() 收割——IO 和 graph build 就重叠上了。
    //
    // 没有这段的话 prefill 一直是裸的同步 IO：decode() 里现有的提交只给"下一个 ubatch"，
    // 而 prefill 只有一个 ubatch，永远轮不到它自己，于是 22368 行（87 MB 随机读）全部
    // 挂在 set_inputs 里，GPU 空转。prefill 恰好走 graph rebuild 分支，窗口最宽。
    //
    // 单 token 的 decode 也提交：set_inputs 之前有 ggml_backend_sched_synchronize()，
    // 它等的是上一步 GPU 计算，IO 在 apply() 之后就已经在飞，正好和这段等待重叠。
    if (ple_lookahead && model.per_layer_tok_embd != nullptr) {
        const auto * hyb = dynamic_cast<const llama_memory_hybrid_idx_context *>(mctx);
        const llama_kv_cache_context * kv = hyb ? hyb->get_attn()
                                                : dynamic_cast<const llama_kv_cache_context *>(mctx);
        if (kv) {
            std::vector<llama_token> prev;
            const uint32_t n_prev = (uint32_t) (model.hparams.ple_ngram_size - 1);
            kv->get_prev_tokens(ubatch, n_prev, prev);
            if (getenv("LLAMA_PLE_DIRECT_LOG")) {
                LLAMA_LOG_WARN("%s: early submit %u tokens (n_prev=%u)\n", __func__, ubatch.n_tokens, n_prev);
            }
            ple_lookahead->submit(&ubatch, std::move(prev));
        } else if (getenv("LLAMA_PLE_DIRECT_LOG")) {
            LLAMA_LOG_WARN("%s: early submit skipped, no kv context for %u tokens\n", __func__, ubatch.n_tokens);
        }
    }

    auto * res = get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams)) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
        }

        n_reused++;
    } else {
        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        const auto t_start_us = ggml_time_us();
        LLAMA_NVTX_RANGE("build+alloc");

        gf = model.build_graph(gparams);
        const auto t_built_us = ggml_time_us();

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        if (getenv("LLAMA_GRAPH_TIME")) {
            size_t tot = 0;
            for (size_t ib = 0; ib < backend_ptrs.size(); ++ib) {
                tot += ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[ib]);
            }
            fprintf(stderr, "graph sched buffers: %.1f MiB (cache entries %zu)\n", tot/1048576.0, graph_cache.size());
            fprintf(stderr, "graph rebuild: n_tokens %d nodes %d build %.3f ms alloc %.3f ms\n", (int) ubatch.n_tokens, ggml_graph_n_nodes(gf),
                    (t_built_us - t_start_us)/1000.0, (ggml_time_us() - t_built_us)/1000.0);
        }

        gf_res_prev_active = res;
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        llama_host_mark("graph-ready", (int) ubatch.n_tokens);
        LLAMA_NVTX_RANGE("set_inputs");
        // the scheduler copies the inputs asynchronously (GGML_SCHED_ASYNC_INPUTS): the copies of the last compute must be done
        // before the host data is written again
        ggml_backend_sched_synchronize(sched.get());
        res->set_inputs(&ubatch);
        llama_host_mark("inputs-set", (int) ubatch.n_tokens);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    ggml_status status;
    {
        LLAMA_NVTX_RANGE("compute");
        status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we always output all tokens and skip position continuity checks (output_all=true)
    if (!balloc->init(batch_inp, model.vocab, true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_tokens*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_tokens*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    // fork: the PLE look-ahead must not outlive the ubatches of this batch, its worker reads them
    struct ple_scope {
        llama_ple_lookahead * pl;
        ~ple_scope() { if (pl) { pl->clear(); } }
    } ple_guard{ ple_lookahead.get() };

    llama_host_mark("decode-start", -1);
    LLAMA_NVTX_RANGE(model.hparams.n_layer() <= 4 ? "decode-dft" : "decode-tgt");
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    // fork: 排他式下 L1（auto_resident）是专家的唯一副本：释放它必须先 flush_all 把全部专家 D2H 写回
    // L2 / L3，prefill 跑完再从 host 读回 staging ring —— 一次纯往返（实测 6103 个专家 = 11.1 GiB，反推
    // 只有 3.6 GB/s，而 D2H 峰值 25 GB/s）。auto_resident（旧名 banks）覆盖到模型的一部分之后它已经不是
    // 「decode 专属的动态 cache」而是常驻 VRAM，prefill 直接读它：命中的专家由
    // llama_moe_cache::copy_experts 从 auto_resident D2D 拷进 staging ring（零 PCIe），miss 的才从 host
    // 上传。所以 prefill 不再释放 auto_resident。
    // LLAMA_MOE_CACHE_PREFILL_RELEASE=1 恢复旧行为（prefill 前把它缩到 0），只用于 A/B 对照。
    static const bool prefill_release = []() {
        const char * env = getenv("LLAMA_MOE_CACHE_PREFILL_RELEASE");
        return env && atoi(env) != 0;
    }();
    // fork: LLAMA_MOE_CACHE_PREFILL_KEEP 是上一版的「prefill 保留 banks」开关，现在这就是默认行为。
    // 这里只解析一次并说明，不让它静默改变行为：要恢复旧行为请用 LLAMA_MOE_CACHE_PREFILL_RELEASE=1。
    [[maybe_unused]] static const bool prefill_keep = []() {
        if (const char * env = getenv("LLAMA_MOE_CACHE_PREFILL_KEEP")) {
            LLAMA_LOG_WARN("llama_context::decode: LLAMA_MOE_CACHE_PREFILL_KEEP=%s no longer changes anything "
                           "here: the prefill keeps the auto_resident storage by default, use "
                           "LLAMA_MOE_CACHE_PREFILL_RELEASE=1 for the old behaviour\n", env);
        }
        return true;
    }();
    // fork: the threshold between the two paths. the prefill path unloads the cache and streams the experts
    // of the batch over PCIe (the bulk upload, ~28 GB/s), the cache path keeps the cache and splits the batch
    // into small ubatches that the MoE cache serves (the per expert fetch, ~3.7 GB/s). the predictor is the
    // share of the distinct experts of the last forward that the GPU side lookup did not find in the cache:
    // a batch whose new tokens miss a lot is served by the bulk upload, a batch that mostly hits is served
    // by the cache. LLAMA_MOE_MISS_THRESHOLD is the number of new tokens that are allowed to miss, 0 = off
    // (the shipped behaviour: every batch of more than 8 tokens takes the prefill path).
    static const int64_t miss_threshold = []() {
        const char * env = getenv("LLAMA_MOE_MISS_THRESHOLD");
        return env ? (int64_t) atoll(env) : (int64_t) 0;
    }();
    // the ubatch size of the cache path: it has to be small enough for the slot map to describe it
    static const int64_t cache_ubatch = []() {
        const char * env = getenv("LLAMA_MOE_CACHE_UBATCH");
        return env ? std::max<int64_t>(1, (int64_t) atoll(env)) : (int64_t) 8;
    }();
    // the cache path splits the batch into small ubatches, so a long prompt would need thousands of
    // them. this bounds the number of new tokens that the cache path may take.
    static const int64_t cache_max_tokens = []() {
        const char * env = getenv("LLAMA_MOE_CACHE_MAX_TOKENS");
        return env ? (int64_t) atoll(env) : (int64_t) 1024;
    }();

    bool moe_cache_path = false;
    if (n_tokens_all > 8 && moe_cache) {
        const double rate = moe_cache->miss_rate();
        // the number of new tokens that are expected to miss the cache
        const double predicted = (double) n_tokens_all * rate;
        moe_cache_path = miss_threshold > 0 && moe_cache->miss_rate_valid() &&
            predicted < (double) miss_threshold && n_tokens_all <= cache_max_tokens;
        if (miss_threshold > 0) {
            if (moe_cache->miss_rate_valid()) {
                LLAMA_LOG_INFO("%s: %lld new tokens, the last forward missed %.1f%% of its experts: the %s path\n",
                        __func__, (long long) n_tokens_all, 100.0*rate, moe_cache_path ? "cache" : "prefill");
            } else {
                LLAMA_LOG_INFO("%s: %lld new tokens, the misses of the last forward are not known yet: the %s path\n",
                        __func__, (long long) n_tokens_all, moe_cache_path ? "cache" : "prefill");
            }
        }
        // fork: prefill 不再释放 auto_resident（见上面 prefill_release 的说明）：staging ring 的 fast path
        // 会用 copy_experts 把命中的专家从 auto_resident D2D 拷过去，只有 miss 的才走 PCIe。只有显式要求
        // 旧行为时（LLAMA_MOE_CACHE_PREFILL_RELEASE=1）才在 prefill 前把它缩到 0。
        if (!moe_cache_path && prefill_release) {
            if (moe_cache->size() > 0) {
                moe_cache_resize(0);
            }
        }
    }

    sched_reserve();

    // fork: the prompt phase reserved the compute buffers for the whole ubatch, but the decode of a few
    // tokens needs a small fraction of that. once the batches are single tokens the buffers are released
    // and reserved again for the tg graph, so the memory of the prompt phase goes back to the device
    // during the whole decode instead of staying idle. a later large batch reserves what it needs again.
    if (n_tokens_all > 8) {
        sched_had_prefill = true;
        // the graph of a large batch holds the buffers of the prompt phase: they were reserved by
        // sched_reserve() on the first prompt, and allocated by the graph itself on the later ones
        sched_pp_buffers = true;
    } else if (!cparams.warmup && sched_had_prefill) {
        // fork: the gate is the prefill, not the state of the auto_resident storage. the warmup of the server
        // decodes a couple of tokens: the auto_resident storage does not exist yet at that moment, and one that
        // does not exist yet must not be built, or the whole free VRAM is taken by it before the first prompt and
        // the commit of the process jumps by its size. it is built after the first prompt, when the buffers of
        // the prompt phase are released and their VRAM becomes free.
        // fork: a resize rebuilds the auto_resident storage and wipes its LRU, so the experts that are already in
        // VRAM would be lost and the next request would miss them all
        if (!sched_shrink(!moe_cache_path) && moe_cache && !moe_cache_path &&
                (cparams.moe_cache_size > 0 && moe_cache->size() == 0)) {
            moe_cache_fit_to_free();
        }
    }

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    // fork: the cache path splits the batch into small ubatches, so the slot map can describe it and the
    // MoE cache serves the experts that are still in it
    const int64_t n_ubatch_eff = moe_cache_path ? std::min<int64_t>(cparams.n_ubatch, cache_ubatch) : cparams.n_ubatch;

    while (true) {
        mctx = memory->init_batch(*balloc, n_ubatch_eff, output_all);
        llama_host_mark("init-batch", -1);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        struct graph_cache_swap {
            llama_context * ctx;
            llama_context::graph_cache_entry * e;
            int slot;
            graph_cache_swap(llama_context * ctx, llama_context::graph_cache_entry * e, int slot) : ctx(ctx), e(e), slot(slot) {
                if (!e) {
                    return;
                }
                std::swap(ctx->sched, e->sched);
                std::swap(ctx->gf_res_prev[slot], e->res);
                std::swap(ctx->gf_res_prev_active, e->active_ptr);
            }
            ~graph_cache_swap() {
                if (!e) {
                    return;
                }
                std::swap(ctx->sched, e->sched);
                std::swap(ctx->gf_res_prev[slot], e->res);
                std::swap(ctx->gf_res_prev_active, e->active_ptr);
            }
        };

        llama_context::graph_cache_entry * gce = nullptr;
        if (ubatch.n_tokens <= 16 && ubatch.n_seqs_unq == 1) {
            const uint64_t key = (uint64_t) ubatch.n_tokens | ((uint64_t) n_outputs << 8) | ((uint64_t) ctx_type_to_graph_type(cparams.ctx_type) << 16) |
                                 ((uint64_t) (ubatch.embd != nullptr) << 24);
            gce = graph_cache_get(key);
        }
        graph_cache_swap gcs(this, gce, n_outputs > 0);

        static const int ub_time_every = getenv("LLAMA_UBATCH_TIME") ? atoi(getenv("LLAMA_UBATCH_TIME")) : 0;
        const int64_t t_ub0 = ub_time_every > 0 ? ggml_time_us() : 0;
        // fork: 只有拥有 cache 的 context 推进 wb_state。draft（MTP）共享主 context 的 cache，但它的 ident 层
        // 零拷贝读 host、不换入 L1（见 build_moe_cache_slots 的 ident 早退），所以它的 forward 不产生 L1 变化，
        // 不该触发主 context 的写回 / block_and_reap。
        if (moe_cache) {
            moe_cache->begin_forward();
        }
        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        // fork: start the PLE look-ahead of the next ubatch while this one is still on the GPU
        if (ple_lookahead) {
            const llama_ubatch * next = mctx->peek_ubatch(1);
            std::vector<llama_token> prev;
            if (next && ple_lookahead_prev(model.hparams, ubatch, *next, prev)) {
                ple_lookahead->submit(next, std::move(prev));
            }
        }
        if (ub_time_every > 0 && ubatch.n_tokens <= 16) {
            synchronize();
            ub_time_sum[ubatch.n_tokens] += (ggml_time_us() - t_ub0)/1000.0;
            ub_time_cnt[ubatch.n_tokens] += 1;
            if (++ub_time_n % ub_time_every == 0) {
                std::string line;
                for (int i = 1; i <= 16; ++i) {
                    if (ub_time_cnt[i] > 0) {
                        line += " B" + std::to_string(i) + "=" + std::to_string(ub_time_sum[i]/ub_time_cnt[i]).substr(0, 6) + "ms(x" + std::to_string(ub_time_cnt[i]) + ")";
                    }
                    ub_time_sum[i] = 0; ub_time_cnt[i] = 0;
                }
                LLAMA_LOG_WARN("ubatch_time ctx %p:%s\n", (void *) this, line.c_str());
            }
        }

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        LLAMA_NVTX_RANGE("outputs");
        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
                // fork: the read back of the logits is asynchronous and the caller reads logits.data as
                // soon as decode() returns. a staged upload of the expert weights can still be in flight
                // at that point: the pageable segment of a slot-ized layer goes through the staging
                // buffer of the driver, which is far slower than a page-locked copy, so the compute of
                // the last split is not finished when the host asks for the logits. wait for the copy.
                ggml_backend_synchronize(backend_res);
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = true;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il]) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    uint32_t res;
    if (model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_GLM5_NEXT) {
        // the n_tokens*40 budget below is exhausted at ubatch 3840
        res = std::max<uint32_t>(n_tokens * 160, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_HRM_TEXT) {
        // the 128-slot looped graph needs roughly one stack per token budget
        res = std::max<uint32_t>(n_tokens * 80, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_QWEN3NEXT ||
        model.arch == LLM_ARCH_KIMI_LINEAR ||
        model.arch == LLM_ARCH_BAILINGMOE3 ||
        model.arch == LLM_ARCH_QWEN35 ||
        model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_CLEF ||
        model.arch == LLM_ARCH_QWEN4EXP ||
        model.arch == LLM_ARCH_DEEPSEEK4 ||
        (model.arch == LLM_ARCH_DFLASH && model.hparams.dsv4_hc_mult > 0) ||
        model.arch == LLM_ARCH_NANBEIGE ||
        model.arch == LLM_ARCH_MINIMAX_01 ||
        model.arch == LLM_ARCH_MINIMAX_M3 ||
        model.arch == LLM_ARCH_HY_V4) {
        res = std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_selector_rank > 0) {
        // DFlash2's convolutions and selector are shape work rather than matmuls,
        // so they cost ~8.6 nodes per tensor against ~5.9 for a plain DFlash draft
        res = std::max<uint32_t>(1024u, 12u*model.n_tensors());
    } else {
        res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
        for (const auto & lora : model.loras) {
            res += lora->get_n_nodes();
        }
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llama_context::graph_cache_entry * llama_context::graph_cache_get(uint64_t key) {
    if (graph_cache_max < 0) {
        const char * env = getenv("LLAMA_GRAPH_CACHE");
        graph_cache_max = env ? atoi(env) : 0;
    }
    if (graph_cache_max <= 0) {
        return nullptr;
    }
    for (auto & e : graph_cache) {
        if (e.key == key) {
            e.last_use = ++graph_cache_tick;
            return &e;
        }
    }
    graph_cache_entry * e = nullptr;
    if ((int) graph_cache.size() < graph_cache_max) {
        graph_cache.emplace_back();
        e = &graph_cache.back();
    } else {
        e = &graph_cache[0];
        for (auto & x : graph_cache) {
            if (x.last_use < e->last_use) {
                e = &x;
            }
        }
    }
    e->key      = key;
    e->last_use = ++graph_cache_tick;
    e->active_ptr = nullptr;
    e->res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    e->sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), gf_res_reserve->get_max_nodes(), false, cparams.op_offload));
    ggml_backend_sched_set_copy_callback(e->sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_copy_upload_backend(e->sched.get(), backend_upload);
    return e;
}

llm_graph_result * llama_context::get_gf_res_prev() {
    auto & res = gf_res_prev[n_outputs > 0];
    if (!res) {
        res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    return res.get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    gf_res_prev_active = nullptr;

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

//
// PLE n-gram look-ahead
//

void llama_ple_hash_one(const llama_hparams & hparams, llama_token tok, const llama_token * prev, int64_t * ctx, int32_t * idx) {
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    // an EOS in the window resets everything at or before it
    // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
    // the EOS of the token itself does not cut its own context, as in the reference
    ctx[0] = tok;
    bool cut = false;
    for (int64_t s = 1; s < n_gram; ++s) {
        // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
        const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[n_prev - s];
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }

    for (int64_t n = 2; n <= n_gram; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
        for (int64_t j = 1; j < n; ++j) {
            mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
        }
        const int64_t base = (n - 2) * per_gram;
        for (int64_t g = 0; g < per_gram; ++g) {
            const int64_t h_i = base + g;
            idx[h_i] = (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
        }
    }
}

void llama_ple_hash(const llama_hparams & hparams, const llama_ubatch * ubatch, const llama_token * prev, int32_t * idx) {
    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t n_prev   = n_gram - 1;

    // the window of the current token, reused across the tokens instead of allocated per token
    std::vector<int64_t> ctx(n_gram);

    for (int64_t i = 0; i < n_tokens; ++i) {
        llama_ple_hash_one(hparams, tok_of(i), prev + i*n_prev, ctx.data(), idx + i*n_heads);
    }
}

void llama_ple_prefetch(const llama_model & model, llama_token tok, const llama_token * prev) {
    // 只在 decode 有意义：prefill 一次提交整批，用不着预测
    if (!model.ple_use_direct()) {
        return;
    }

    const auto & hparams = model.hparams;
    const ggml_tensor * table = model.per_layer_tok_embd;
    if (table == nullptr) {
        return;
    }

    auto & st = model.ple_pre;
    const int64_t n_heads = hparams.ple_n_heads;

    st.idx.resize(n_heads);
    std::vector<int64_t> ctx(hparams.ple_ngram_size);
    llama_ple_hash_one(hparams, tok, prev, ctx.data(), st.idx.data());

    // fork: 页级缓存——命中的页只标记、不发 IO，未命中的页整页读进槽。
    // 返回 false（撞上尾部页，或者槽池全被 pin 住）就退回下面的行级预读。
    st.cached = false;
    if (model.ple_cache && model.ple_cache->prefetch(st.idx.data(), (size_t) n_heads, st.job, st.pending)) {
        st.cached = true;
        st.tok    = tok;
        st.valid  = true;
        return;
    }

    const size_t row_bytes = ggml_row_size(table->type, table->ne[0]);
    st.raw.resize(n_heads * row_bytes);

    std::vector<llama_io_req> reqs(n_heads);
    for (int64_t i = 0; i < n_heads; ++i) {
        GGML_ASSERT(st.idx[i] >= 0 && st.idx[i] < table->ne[1]);
        reqs[i].offset = model.ple_direct_offs + (size_t) st.idx[i] * table->nb[1];
        reqs[i].dst    = st.raw.data() + i*row_bytes;
        reqs[i].len    = row_bytes;
    }

    model.ple_direct->submit(reqs, st.pending, 1);
    st.tok   = tok;
    st.valid = true;
}

void llama_ple_gather(const llama_model & model, const ggml_tensor * table, const int32_t * idx, size_t n_rows, float * dst, int64_t n_tokens, const llama_token * tokens) {
    const auto * tt  = ggml_get_type_traits(table->type);
    const int64_t ne0 = table->ne[0];

    static const bool ple_log = getenv("LLAMA_PLE_DIRECT_LOG") != nullptr;

    if (model.ple_use_direct()) {
        // fork: 并发直读。先把所有行读到一块连续 buffer，全部到齐后再反量化。
        // 一行只有 72 bytes，但 NO_BUFFERING 要求按扇区读，所以 reader 内部每次读 4 KB。
        const size_t row_bytes = ggml_row_size(table->type, table->ne[0]);

        // MTP 预读命中：token 对上了，IO 已经在 verify 的 GPU 时间里做完
        auto & pre = model.ple_pre;
        if (pre.valid) {
            if (n_tokens == 1 && tokens && pre.tok == tokens[0]) {
                if (pre.cached) {
                    model.ple_cache->collect(pre.job, n_rows, tt, ne0, dst, pre.pending);
                } else {
                    model.ple_direct->collect(pre.pending);
                    for (size_t i = 0; i < n_rows; ++i) {
                        tt->to_float(pre.raw.data() + i*row_bytes, dst + i*ne0, ne0);
                    }
                }
                pre.valid = false;
                return;
            }
            // 猜错了：取消在飞的那批，下面重新读正确的行
            if (pre.cached) {
                model.ple_cache->drop(pre.job, pre.pending);
            } else {
                model.ple_direct->cancel(pre.pending);
            }
            pre.valid = false;
        }

        // fork: 页级缓存——decode 档把读的单位从行改成页，命中时完全不走 IO。
        // prefill 档（n_tokens > 1）几乎全是 miss：2 万行散在 286 万页里，走缓存只会多出每页
        // 4032 bytes 的拷贝和更多的请求数（页级去重远不如行级去重省），所以那一档保持行级直读不动。
        // 返回 false（尾部页 / 槽池全被 pin）同样回退。
        if (n_tokens <= 1 && model.ple_cache && model.ple_cache->gather(idx, n_rows, tt, ne0, dst)) {
            return;
        }

        // fork: 去重。行号是 n-gram hash，自然语言里重复的 2/3-gram 不少，同一个行号只读一次，
        // gather 时多处复用。submit 是当前瓶颈（实测占 prefill IO 的 96%），而它正比于读的行数。
        const int64_t t_dd0 = ple_log ? ggml_time_us() : 0;

        std::vector<int32_t> uniq(idx, idx + n_rows);
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

        std::vector<uint32_t> slot_of(n_rows);
        for (size_t i = 0; i < n_rows; ++i) {
            GGML_ASSERT(idx[i] >= 0 && idx[i] < table->ne[1]);
            slot_of[i] = (uint32_t) (std::lower_bound(uniq.begin(), uniq.end(), idx[i]) - uniq.begin());
        }

        const int64_t t_dd1 = ple_log ? ggml_time_us() : 0;

        std::vector<char>          raw(uniq.size() * row_bytes);
        std::vector<llama_io_req>  reqs(uniq.size());
        for (size_t i = 0; i < uniq.size(); ++i) {
            reqs[i].offset = model.ple_direct_offs + (size_t) uniq[i] * table->nb[1];
            reqs[i].dst    = raw.data() + i*row_bytes;
            reqs[i].len    = row_bytes;
        }

        const int64_t t_io0 = ple_log ? ggml_time_us() : 0;
        // 两条路径由 n_tokens 决定，不猜行数：decode 恒为 1
        if (n_tokens <= 1) {
            model.ple_direct->read_decode(reqs);
        } else {
            model.ple_direct->read_prefill(reqs);
        }
        const int64_t t_io1 = ple_log ? ggml_time_us() : 0;

        for (size_t i = 0; i < n_rows; ++i) {
            tt->to_float(raw.data() + (size_t) slot_of[i] * row_bytes, dst + i*ne0, ne0);
        }

        if (ple_log) {
            const int64_t t_deq = ggml_time_us() - t_io1;
            LLAMA_LOG_WARN("%s: direct gather %zu rows (%zu unique, %.1f%% dup): dedup %.3f ms, io %.3f ms, dequant %.3f ms\n",
                    __func__, n_rows, uniq.size(), 100.0 * (1.0 - (double) uniq.size() / (double) n_rows),
                    (t_dd1 - t_dd0) / 1000.0, (t_io1 - t_io0) / 1000.0, t_deq / 1000.0);
        }
        return;
    }

    // fork: PLE 表整体驻留内存时的读法——lazy 被关掉，或者 auto 模式下表 ≤ 4 GiB 不 lazy，
    // 整张表由 load_all_data() 读进真实分配的 backend buffer（不是 mmap），直接按行从
    // table->data 反量化。直读档（model.ple_direct 非空）在上面的分支已经 return，走不到这里。
    const char * base = (const char *) table->data;
    const int64_t t_r0 = ple_log ? ggml_time_us() : 0;

    for (size_t i = 0; i < n_rows; ++i) {
        tt->to_float(base + (size_t) idx[i] * table->nb[1], dst + i*ne0, ne0);
    }

    if (ple_log) {
        LLAMA_LOG_WARN("%s: \x1b[7mresident gather\x1b[0m %zu rows: %.3f ms\n", __func__, n_rows, (ggml_time_us() - t_r0) / 1000.0);
    }
}

llama_ple_lookahead::llama_ple_lookahead(const llama_model & model) : model(model) {
    thread = std::thread(&llama_ple_lookahead::run, this);
}

llama_ple_lookahead::~llama_ple_lookahead() {
    {
        std::lock_guard<std::mutex> lock(mtx);
        stop = true;
    }

    cv_work.notify_all();

    if (thread.joinable()) {
        thread.join();
    }
}

void llama_ple_lookahead::submit(const llama_ubatch * ubatch, std::vector<llama_token> prev) {
    if (!ubatch) {
        return;
    }

    {
        std::unique_lock<std::mutex> lock(mtx);

        // a job that is still running owns the work plan
        cv_done.wait(lock, [this]() { return !job_pending; });

        plan_ready  = false;
        plan_ubatch = nullptr;
        job_ubatch  = ubatch;
        job_prev    = std::move(prev);
        job_pending = true;
    }

    cv_work.notify_one();
}

const llama_ple_plan * llama_ple_lookahead::take(const llama_ubatch * ubatch) {
    std::unique_lock<std::mutex> lock(mtx);

    if (job_pending && job_ubatch == ubatch) {
        cv_done.wait(lock, [this]() { return !job_pending; });
    }

    if (!plan_ready || plan_ubatch != ubatch) {
        return nullptr;
    }

    plan_ready = false;

    return &plan;
}

void llama_ple_lookahead::clear() {
    std::unique_lock<std::mutex> lock(mtx);

    cv_done.wait(lock, [this]() { return !job_pending; });

    plan_ready  = false;
    plan_ubatch = nullptr;
    job_ubatch  = nullptr;
    job_prev.clear();
}

void llama_ple_lookahead::run() {
    std::unique_lock<std::mutex> lock(mtx);

    while (true) {
        cv_work.wait(lock, [this]() { return stop || job_pending; });

        if (stop) {
            return;
        }

        const llama_ubatch * ub = job_ubatch;
        std::vector<llama_token> prev = std::move(job_prev);

        lock.unlock();

        const auto & hparams = model.hparams;
        const ggml_tensor * table = model.per_layer_tok_embd;

        // the plan is filled in place. nobody reads it while job_pending is set: take() waits for the
        // job of its own ubatch and returns nullptr for any other one, and submit() clears plan_ready
        plan.idx.resize(hparams.ple_n_heads * ub->n_tokens);
        llama_ple_hash(hparams, ub, prev.data(), plan.idx.data());

        plan.embd.resize(hparams.ple_head_dim * hparams.ple_n_heads * ub->n_tokens);
        llama_ple_gather(model, table, plan.idx.data(), plan.idx.size(), plan.embd.data(), ub->n_tokens, ub->token);

        lock.lock();

        plan_ubatch = ub;
        plan_ready  = true;
        job_pending = false;

        cv_done.notify_all();
    }
}

// fork: the predecessors of the tokens of next for the PLE n-gram window. the cells of next are not
// applied yet when the look-ahead is submitted, so the tokens of next itself come from the ubatch
// and only the ones before it from cur. returns false when the two ubatches are not one plain
// contiguous run of a single sequence, in which case the look-ahead is not used for them.
static bool ple_lookahead_prev(const llama_hparams & hparams, const llama_ubatch & cur, const llama_ubatch & next, std::vector<llama_token> & prev) {
    const int64_t n_prev = hparams.ple_ngram_size - 1;

    // only a plain run of token ids of one sequence, in one contiguous chunk. then the predecessors
    // of next are the tail of cur and the head of next, which is all this function can see.
    // get_prev_tokens() reads the KV cells instead and would also resolve a position before cur, so
    // cur must be long enough to hold every predecessor itself. pos[] is indexed like get_prev_tokens()
    // does it: entry i is section 0 (the sequential position) of token i, whatever n_pos is.
    if (!cur.token || !next.token || cur.is_mixed() || next.is_mixed()) {
        return false;
    }

    if (cur.n_seqs != 1 || next.n_seqs != 1) {
        return false;
    }

    if (cur.n_tokens == 0 || next.n_tokens == 0 || (int64_t) cur.n_tokens < n_prev) {
        return false;
    }

    const llama_seq_id seq = next.seq_id[0][0];

    for (uint32_t i = 0; i < next.n_tokens; ++i) {
        if (next.n_seq_id[i] != 1 || next.seq_id[i][0] != seq || next.pos[i] != next.pos[0] + (llama_pos) i) {
            return false;
        }
    }

    for (uint32_t i = 0; i < cur.n_tokens; ++i) {
        if (cur.n_seq_id[i] != 1 || cur.seq_id[i][0] != seq || cur.pos[i] != cur.pos[0] + (llama_pos) i) {
            return false;
        }
    }

    if (cur.pos[0] + (llama_pos) cur.n_tokens != next.pos[0]) {
        return false;
    }

    prev.assign((size_t) next.n_tokens * n_prev, LLAMA_TOKEN_NULL);

    for (uint32_t i = 0; i < next.n_tokens; ++i) {
        for (int64_t j = 0; j < n_prev; ++j) {
            // predecessor j positions back, oldest first, as get_prev_tokens() lays them out
            const int64_t k = (int64_t) i - (n_prev - j);

            // k >= 0: an earlier token of next. k < 0: cur is at least n_prev long, so it is inside
            // cur, and the position is never below cur.pos[0] - get_prev_tokens() keeps those
            prev[(size_t) i * n_prev + j] = k >= 0
                ? next.token[k]
                : cur.token[(int64_t) cur.n_tokens + k];
        }
    }

    return true;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.arch        =*/ model.arch,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache_ref(),
        /*.ple_lookahead =*/ ple_lookahead.get(),
        /*.prec_policy =*/ &model.prec_policy,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    // fork: prefill 热度统计（LLAMA_MOE_HEAT_STATS=1，默认关闭）。reset 清空本 forward 的已统计标记，
    // 真正的读回在 sched_copy_experts 里做（那里的 ids 才有效），flush 在 forward 末尾按需打印。
    // 关闭时三者都只有一次空指针判断，不分配、不加任何同步点。
    if (llama_moe_cache * mc = moe_cache_ref()) {
        mc->heat_prefill_reset();
    }

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    // fork: LLAMA_MOE_VERIFY_STAGING=1 —— fail loud 的运行期一半。图构建时钉 backend 只是意图，scheduler
    //   之后是否照办要在这里确认：排他式层的 MoE op 一旦落在直接读 host 张量的 backend 上，src0->data +
    //   e*nb[2] 这个算术就是无效的（host slot 按热度顺序填、只装一部分专家）。默认关闭：遍历整张图不便宜，
    //   它是验证手段而不是生产路径。
    static const bool verify_staging = getenv("LLAMA_MOE_VERIFY_STAGING") != nullptr;
    llama_moe_cache * mc_verify = moe_cache_ref();
    if (verify_staging && mc_verify != nullptr && gf != nullptr) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] == nullptr) {
                continue;
            }
            const ggml_tensor * w = node->src[0];
            if (w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer)) {
                continue;
            }
            int il_v = -1;
            if (sscanf(w->name, "blk.%d.", &il_v) != 1 || il_v < 0) {
                continue;
            }
            if (mc_verify->host_layout_identity(il_v)) {
                continue; // ident 层（draft / MTP）按设计零拷贝读 host
            }
            ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched.get(), node);
            const bool on_gpu = be != nullptr &&
                ggml_backend_dev_type(ggml_backend_get_device(be)) == GGML_BACKEND_DEVICE_TYPE_GPU;
            if (!on_gpu) {
                GGML_ABORT("layer %d (%s): the MoE op runs on %s, which reads the host expert tensor directly; "
                           "the exclusive layout makes src0->data + e*nb[2] invalid",
                           il_v, w->name, be ? ggml_backend_name(be) : "no backend");
            }
        }
    }

    if (llama_moe_cache * mc = moe_cache_ref()) {
        mc->heat_prefill_flush();
    }

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, ggml_backend_sched_copy_ctx * ctx, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (llama_moe_cache * mc = lctx->moe_cache_ref(); mc != nullptr && mc->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);

    static const bool upload_dbg = getenv("LLAMA_MOE_UPLOAD_DEBUG") != nullptr;
    static int upload_dbg_calls = 0;
    if (upload_dbg) {
        upload_dbg_calls++;   // 仅在调试开启时计数
        const ggml_tensor * ids_dbg = node->src[2];
        fprintf(stderr, "copy-experts: src=%-40s op=%d src0_is_dst=%d n_nodes=%d ids=[%lld,%lld,%lld] ntok=%lld\n",
                src->name, (int) node->op, node->src[0] == dst ? 1 : 0,
                ggml_graph_n_nodes(graph),
                (long long) ids_dbg->ne[0], (long long) ids_dbg->ne[1], (long long) ids_dbg->ne[2],
                (long long) (ids_dbg->ne[1]));
    }
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // fork: LLAMA_MOE_UPLOAD_DEBUG=2 dumps the nodes of the split graph
    static const bool dump_graph = getenv("LLAMA_MOE_UPLOAD_DEBUG") && atoi(getenv("LLAMA_MOE_UPLOAD_DEBUG")) == 2;
    static int dump_count = 0;
    if (dump_graph && dump_count < 2) {
        dump_count++;
        fprintf(stderr, "=== split graph dump: %d nodes ===\n", ggml_graph_n_nodes(graph));
        for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
            const ggml_tensor * n = ggml_graph_node(graph, i);
            fprintf(stderr, "  node %d: op=%-16s name=%-28s dst=%p", i, ggml_op_name(n->op), n->name, (void *) n->data);
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (n->src[s]) {
                    fprintf(stderr, " | src%d=%s data=%p", s, n->src[s]->name, (void *) n->src[s]->data);
                }
            }
            fprintf(stderr, "\n");
        }
    }

    const ggml_tensor * ids = node->src[2];

    // fork: prefill 热度统计（LLAMA_MOE_HEAT_STATS=1，默认关闭）。这里 ids 已经算完且可读（下面的
    // readback 路径就是证明），是最可靠的读回点；层号从专家张量的名字 blk.<il>.ffn_*_exps 解析。
    // 关闭时只有一次空指针判断，不分配、不加任何同步点。
    if (lctx->moe_cache && lctx->moe_cache->heat_prefill_enabled()) {
        int il_heat = -1;
        if (sscanf(src->name, "blk.%d.", &il_heat) == 1) {
            lctx->moe_cache->heat_prefill_add(backend, il_heat, ids);
        }
    }

    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    // fork: 主机内存里第 e 个专家的地址改查 per-expert host 指针表（llama_moe_cache::host_expert），不再
    //   假设一层的专家在主机内存里连续。层号从张量名 blk.<il>. 解析，w 由该层的专家张量指针比对得出
    //   （顺序与 llama_moe_cache_layer_experts 一致：gate_up, gate, up, down）。解析不到或表里没有这一项
    //   时退回 src->data + e*expert_size，行为与改动前完全一致。
    int32_t h_il = -1, h_w = -1;
    if (lctx->moe_cache && sscanf(src->name, "blk.%d.", &h_il) == 1 &&
            h_il >= 0 && h_il < (int32_t) lctx->model.layers.size()) {
        const llama_layer & ml = lctx->model.layers[h_il];
        if      (ml.ffn_gate_up_exps == src) { h_w = 0; }
        else if (ml.ffn_gate_exps    == src) { h_w = 0; }
        else if (ml.ffn_up_exps      == src) { h_w = 1; }
        else if (ml.ffn_down_exps    == src) { h_w = ml.ffn_gate_up_exps != nullptr ? 1 : 2; }
    }
    auto host_at = [&](int64_t e) -> const uint8_t * {
        const uint8_t * h = h_w >= 0 ? lctx->moe_cache->host_expert(h_il, e, h_w) : nullptr;
        return h ? h : (const uint8_t *) src->data + e*expert_size;
    };

    // fork: 上传 [a, b) 这段专家。slot 化之后一层的专家在 host 内存里最多两段（锁页 arena 段 +
    // pageable 段），必须按段切分，否则会越过段的边界读到别的专家。decoy_src 非空时保持从零缓冲算起。
    // 返回上传的字节数。fast path 与 slow path 共用，所以定义在两者的分叉之前。
    // fork: 排他式：这一段里不在 host 的专家（L1 计划内 / L4）从 GGUF 读进来（同步上传），在 host 的那些照常上传。
    const bool excl = lctx->moe_cache && lctx->moe_cache->exclusive() && h_w >= 0;
    auto upload_range = [&](ggml_backend_t be, int64_t a, int64_t b, size_t padding, const uint8_t * decoy_src) -> size_t {
        if (a >= b) {
            return 0;
        }
        const bool ex = excl && decoy_src == nullptr;
        if (ex) {
            lctx->moe_cache->l4_upload(be, src, dst, h_il, h_w, a, b);
        }
        llama_moe_cache::host_segment segs[LLAMA_MOE_MAX_SEGS];
        int32_t n_seg = (decoy_src == nullptr && lctx->moe_cache && h_w >= 0) ?
            lctx->moe_cache->host_segments(h_il, h_w, a, b, segs, LLAMA_MOE_MAX_SEGS) : 0;
        size_t bytes = 0;
        if (n_seg > 0) {
            for (int32_t s = 0; s < n_seg; ++s) {
                ggml_backend_tensor_set_async(be, dst, segs[s].ptr, (size_t) segs[s].first*expert_size, (size_t) segs[s].n*expert_size);
                bytes += (size_t) segs[s].n*expert_size;
            }
        } else if (ex) {
            // 排他式：逐专家上传在 host 的那些（L4 的已经由 l4_upload 上传）；不能退回 data + e*expert_size，
            // 排他式下 tensor->data 只指向该张量的第一个 host slot
            for (int64_t e = a; e < b; ++e) {
                const uint8_t * h = lctx->moe_cache->host_expert(h_il, e, h_w);
                if (h != nullptr) {
                    ggml_backend_tensor_set_async(be, dst, h, (size_t) e*expert_size, expert_size);
                    bytes += expert_size;
                }
            }
        } else {
            const uint8_t * src = decoy_src ? decoy_src + (size_t) a*expert_size : host_at(a);
            const size_t len = (size_t) (b - a)*expert_size + padding;
            ggml_backend_tensor_set_async(be, dst, src, (size_t) a*expert_size, len);
            return len;
        }
        if (padding > 0) {
            // fork: padding 不能从最后一个专家的末尾越界读（那可能是 arena / pageable 段的末尾），
            // 改为从最后一个专家的开头再读一次：真实权重，同样没有 NaN（MMQ 的要求）。
            const uint8_t * pad_src = host_at(b - 1);
            if (ex) {
                const uint8_t * h = lctx->moe_cache->host_expert(h_il, b - 1, h_w);
                if (h != nullptr) {
                    pad_src = h;
                } else {
                    // 排他式：这个专家只在 GGUF 文件里。padding 的源是块本地缓冲，所以这次上传用同步的
                    // ggml_backend_tensor_set（异步的话 DMA 会在缓冲析构后还读它）。
                    std::vector<uint8_t> pad_buf(padding);
                    if (lctx->moe_cache->l4_read(h_il, h_w, b - 1, 0, padding, pad_buf.data())) {
                        ggml_backend_tensor_set(dst, pad_buf.data(), (size_t) b*expert_size, padding);
                        bytes += padding;
                    }
                    return bytes;
                }
            }
            ggml_backend_tensor_set_async(be, dst, pad_src, (size_t) b*expert_size, padding);
            bytes += padding;
        }
        return bytes;
    };

    // number of tokens above which the ids of the experts are not read back and the layer is uploaded
    // as a whole. in a batch of that size practically every expert of the layer is selected, so the
    // readback is pure overhead: it forces a full device synchronization on every single layer, which
    // stalls the DMA engine and prevents the upload from running at the full PCIe bandwidth.
    // set to 0 to disable the fast path.
    static const int64_t upload_min_tokens = []() {
        const char * env = getenv("LLAMA_MOE_UPLOAD_MIN_TOKENS");
        return env ? (int64_t) atoll(env) : (int64_t) 256;
    }();

    static const bool copy_prof = getenv("LLAMA_MOE_COPY_PROF") != nullptr;
    static int64_t prof_readback_us = 0;
    static int64_t prof_upload_us   = 0;
    static int64_t prof_bytes       = 0;
    static int64_t prof_dev         = 0;
    static int64_t prof_calls       = 0;
    static int64_t prof_fast        = 0;

    const int64_t t_begin = copy_prof ? ggml_time_us() : 0;

    const int64_t n_tok = ids->ne[1];

    if (upload_min_tokens > 0 && n_tok >= upload_min_tokens) {
        // upload the whole layer of experts in a single transfer: the destination is fully overwritten,
        // so no padding needs to be copied and no ids readback is required.
        // experts that are resident in the MoE cache are copied device-to-device instead, which keeps
        // them off the PCIe bus completely. the slot map of the cache is static, so this needs no ids
        // readback either.
        const size_t nbytes = ggml_nbytes(src);
        static int64_t fast_calls = 0;
        if (upload_dbg) {
            fast_calls++;   // 仅在调试开启时计数，作为日志里的 #%lld 序号
            fprintf(stderr, "fast-upload: #%lld %-40s n_tok=%lld n_expert=%lld expert_size=%zu nbytes=%.2f MiB src=%p dst=%p\n",
                    (long long) fast_calls, src->name, (long long) n_tok, (long long) n_expert, expert_size, nbytes/1048576.0,
                    (void *) src->data, (void *) dst->data);
        }

        // fork: GGML_SCHED_STAGE_SIMPLE=1 is the plain model of the streaming, without any of the
        // machinery around it: one blocking transfer into the slot of the staging buffer, with a full
        // barrier in front of it so that the compute that read the slot before is done. no events and
        // no second stream are involved, so this is the reference implementation of the ordering.
        static const bool stage_simple = getenv("GGML_SCHED_STAGE_SIMPLE") != nullptr;
        if (stage_simple) {
            ggml_backend_synchronize(backend);
            // fork: slot 化之后一层的专家在 host 内存里最多两段（锁页 arena 段 + pageable 段），
            // 整层上传必须按段切分。查不到分段信息时退回原来的单段算术。
            if (excl) {
                lctx->moe_cache->l4_upload(backend, src, dst, h_il, h_w, 0, n_expert);
            }
            llama_moe_cache::host_segment segs[LLAMA_MOE_MAX_SEGS];
            const int32_t n_seg = (lctx->moe_cache && h_w >= 0) ?
                lctx->moe_cache->host_segments(h_il, h_w, 0, n_expert, segs, LLAMA_MOE_MAX_SEGS) : 0;
            if (n_seg > 0) {
                for (int32_t s = 0; s < n_seg; ++s) {
                    ggml_backend_tensor_set(dst, segs[s].ptr, (size_t) segs[s].first*expert_size, (size_t) segs[s].n*expert_size);
                }
            } else if (excl) {
                for (int64_t e = 0; e < n_expert; ++e) {
                    const uint8_t * h = lctx->moe_cache->host_expert(h_il, e, h_w);
                    if (h != nullptr) {
                        ggml_backend_tensor_set(dst, h, (size_t) e*expert_size, expert_size);
                    }
                }
            } else {
                ggml_backend_tensor_set(dst, host_at(0), 0, nbytes);
            }
            return true;
        }

        // fork: the upload is issued on a second stream, so that it overlaps with the compute of the
        // previous layers. the compute of this split waits for the upload event before it starts.
        // the upload can only be staged on the second stream if the destination of the copy lives on
        // the same device as the upload backend: a destination on another device (e.g. the cpu) must
        // not be routed through the cuda backend, it would assert in ggml_backend_cuda_set_tensor_async
        const bool same_device = ctx && ctx->upload_backend != NULL &&
            ggml_backend_get_device(backend) == ggml_backend_get_device(ctx->upload_backend);
        const bool streamed = same_device && ctx->upload_event != NULL;
        ggml_backend_t up = streamed ? ctx->upload_backend : backend;

        if (streamed && ctx->reuse_event) {
            // the destination buffer may still be in use by the compute of an older split
            ggml_backend_event_wait(up, ctx->reuse_event);
        }

        // fork: LLAMA_MOE_UPLOAD_PROBE=1 is a deterministic probe that tells three situations apart:
        //   (a) the upload did not land (the destination does not match the source right after the upload)
        //   (b) the destination was overwritten later on (it matches right after the upload but not after
        //       the compute of the split that used it has finished)
        //   (c) the destination is intact but the compute reads something else
        // the probe is fully ordered: the read back of the previous user of the destination happens
        // after the reuse event has fired, so the compute of that split is guaranteed to be done
        static const bool upload_probe = getenv("LLAMA_MOE_UPLOAD_PROBE") != nullptr;
        struct probe_entry {
            int64_t  split_id = -1;
            void *   dst_data = nullptr;
            const ggml_tensor * src = nullptr;
            size_t   nbytes = 0;
        };
        static std::vector<probe_entry> probe_ring(256);
        static int64_t probe_seq = 0;
        if (upload_probe) {
            const int64_t sid = ctx ? (int64_t) ctx->copy_split_id : -1;
            // (b) the previous user of this destination address (the same staging slot)
            for (auto & pe : probe_ring) {
                if (pe.dst_data == dst->data && pe.src != nullptr && pe.split_id >= 0 && pe.split_id != sid) {
                    // the compute of that split is done (the reuse event has fired)
                    if (ctx && ctx->reuse_event) {
                        ggml_backend_event_synchronize(ctx->reuse_event);
                    }
                    ggml_backend_synchronize(backend);
                    const size_t n = std::min((size_t) (256*1024), pe.nbytes);
                    std::vector<uint8_t> buf(n);
                    ggml_backend_tensor_get(dst, buf.data(), 0, n);
                    size_t bad = 0; size_t first_bad = 0;
                    for (size_t i = 0; i < n; i++) {
                        if (buf[i] != ((const uint8_t *) pe.src->data)[i]) {
                            if (!bad) first_bad = i;
                            bad++;
                        }
                    }
                    fprintf(stderr, "probe-after-compute: split %lld %-40s dst=%p bad=%zu/%zu first_bad=%zu\n",
                            (long long) pe.split_id, pe.src->name, (void *) dst->data, bad, n, first_bad);
                }
            }
            // register this split
            probe_ring[probe_seq % probe_ring.size()] = probe_entry{ sid, (void *) dst->data, src, (size_t) ggml_nbytes(src) };
            probe_seq++;
        }

        // fork: LLAMA_MOE_UPLOAD_HOST_SYNC=1 waits for the compute of all the previous splits before the
        // upload is issued. it is a diagnostic: it tells an insufficient event based ordering apart from
        // a corruption that has nothing to do with the expert weights
        static const bool host_sync = getenv("LLAMA_MOE_UPLOAD_HOST_SYNC") != nullptr;
        if (host_sync) {
            ggml_backend_synchronize(backend);
        }

        // fork: LLAMA_MOE_UPLOAD_EVT_PROF=1 measures how long the reuse event takes to fire and how much
        // compute is left after it, to check that the event really covers the compute of the older split
        static const bool evt_prof = getenv("LLAMA_MOE_UPLOAD_EVT_PROF") != nullptr;
        if (evt_prof && ctx && ctx->reuse_event) {
            const int64_t t0 = ggml_time_us();
            ggml_backend_event_synchronize(ctx->reuse_event);
            const int64_t t1 = ggml_time_us();
            ggml_backend_synchronize(backend);
            const int64_t t2 = ggml_time_us();
            fprintf(stderr, "evt-prof: split %d reuse event fired after %lld us, %lld us of compute left\n",
                    ctx->copy_split_id, (long long) (t1 - t0), (long long) (t2 - t1));
        }

        int64_t next    = 0;   // first expert that still has to be uploaded
        int64_t n_dev   = 0;   // number of experts copied from the device
        size_t  h2d     = 0;   // bytes uploaded over PCIe

        // fork: GGML_SCHED_STAGE_DECOY=1 uploads ZEROS instead of the weights, through exactly the same
        // transfers and with exactly the same ordering. if the output stays correct, the compute does
        // not read the destination; if it corrupts, the write itself is what damages the run.
        static const bool decoy = getenv("GGML_SCHED_STAGE_DECOY") != nullptr;
        // fork: GGML_SCHED_STAGE_SKIP=1 does not upload anything at all: the destination keeps whatever
        // the previous user of the slot left there. if the output of the model does not change, the
        // compute does not read the staged expert weights at all and the whole streaming path is dead.
        static const bool skip_upload = getenv("GGML_SCHED_STAGE_SKIP") != nullptr;
        if (skip_upload) {
            return true;
        }
        // fork: the zero source must never be reallocated while an upload still reads it, so it is
        // allocated once, zero filled, and big enough for every expert tensor of this model
        static std::vector<uint8_t> decoy_zeros(512ull << 20, 0);
        const uint8_t * payload = host_at(0);
        if (decoy && nbytes <= decoy_zeros.size()) {
            payload = decoy_zeros.data();
        }

        // fork: LLAMA_MOE_UPLOAD_CHECK=1 reads a sample of the destination back and compares it with
        // the source, to tell a wrong upload apart from a destination that is overwritten later on
        static const bool upload_check = getenv("LLAMA_MOE_UPLOAD_CHECK") != nullptr;

        // fork: LLAMA_MOE_UPLOAD_CHECK=1 poisons the destination before the upload, so that a read back
        // that shows the poison tells an upload that did not land apart from a destination that was
        // overwritten by something else
        if (upload_check) {
            static const uint8_t poison[256] = {0x5a};
            ggml_backend_tensor_set_async(up, dst, poison, 0, sizeof(poison));
        }

        for (int64_t e = 0; e < n_expert; ) {
            // fork: the device to device copies of the MoE cache are issued on the same stream as the
            // upload. the destination buffer of the split is reused by a later split, so all the writes
            // into it must be ordered with respect to each other: the upload of this split and the
            // device to device copy of the next split that reuses the buffer would otherwise race.
            const int64_t n = (!decoy && lctx->moe_cache_ref() != nullptr) ? lctx->moe_cache_ref()->copy_experts(up, src, dst, e, n_expert - 1) : 0;
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                // fork: 按 slot 段切分上传（decoy 时保持从零缓冲算起）
                h2d += upload_range(up, next, e, 0, decoy ? payload : nullptr);
            }
            e   += n;
            next = e;
            n_dev += n;
        }
        if (next < n_expert) {
            // fork: 按 slot 段切分上传（decoy 时保持从零缓冲算起）
            h2d += upload_range(up, next, n_expert, 0, decoy ? payload : nullptr);
        }

        // fork: GGML_SCHED_STAGE_HOSTPROBE=1 writes a pattern over the WHOLE staging buffer and checks
        // whether the bytes of the pinned host expert tensor or of a device weight tensor changed. it
        // detects an overlap of the staging buffer with the memory that the compute really reads.
        static const bool hostprobe = getenv("GGML_SCHED_STAGE_HOSTPROBE") != nullptr;
        if (hostprobe) {
            static bool done = false;
            if (!done) {
                done = true;
                const size_t nb_chk = 256*1024;
                const ggml_tensor * probe_dev = lctx->model.output;
                std::vector<uint8_t> host_before(nb_chk), dev_before(nb_chk);
                memcpy(host_before.data(), src->data, nb_chk);
                const bool has_dev = probe_dev && probe_dev->data && probe_dev->buffer &&
                                     !ggml_backend_buffer_is_host(probe_dev->buffer) &&
                                     ggml_nbytes(probe_dev) >= nb_chk;
                if (has_dev) {
                    ggml_backend_tensor_get((ggml_tensor *) probe_dev, dev_before.data(), 0, nb_chk);
                }
                const size_t nbuf = ggml_backend_buffer_get_size(dst->buffer);
                ggml_backend_tensor_memset(dst, 0x5b, 0, nbuf);
                ggml_backend_synchronize(backend);
                size_t dh = 0, dd = 0;
                const uint8_t * ha = (const uint8_t *) src->data;
                for (size_t i = 0; i < nb_chk; i++) {
                    if (ha[i] != host_before[i]) dh++;
                }
                if (has_dev) {
                    std::vector<uint8_t> dev_after(nb_chk);
                    ggml_backend_tensor_get((ggml_tensor *) probe_dev, dev_after.data(), 0, nb_chk);
                    for (size_t i = 0; i < nb_chk; i++) {
                        if (dev_after[i] != dev_before[i]) dd++;
                    }
                }
                fprintf(stderr, "hostprobe: staging %p size %.2f MiB | host src %p changed %zu/%zu | dev %s changed %zu/%zu\n",
                        (void *) dst->data, nbuf/1048576.0, (const void *) src->data, dh, nb_chk,
                        has_dev ? probe_dev->name : "-", dd, nb_chk);
            }
        }

        // fork: GGML_SCHED_STAGE_ALLSLOTS=1 writes the weights of this split into EVERY slot of the
        // staging buffer, so that the compute finds them whichever slot it reads. if the output becomes
        // correct, the compute reads a slot other than the one that was assigned to this split.
        static const bool allslots = getenv("GGML_SCHED_STAGE_ALLSLOTS") != nullptr;
        if (allslots) {
            static const size_t slot_bytes = []() {
                const char * e = getenv("GGML_SCHED_STAGE_SLOT_MIB");
                return e ? (size_t) atoll(e) << 20 : (size_t) (450ull << 20);
            }();
            uint8_t * const sbase = (uint8_t *) ggml_backend_buffer_get_base(dst->buffer);
            uint8_t * const saved = (uint8_t *) dst->data;
            for (int s = 0; s < 3; s++) {
                uint8_t * p = sbase + (size_t) s * slot_bytes;
                if (p == saved) {
                    continue;
                }
                dst->data = p;
                // fork: slot 化之后整层上传必须按段切分
                llama_moe_cache::host_segment segs[LLAMA_MOE_MAX_SEGS];
                const int32_t n_seg = (lctx->moe_cache && h_w >= 0) ?
                    lctx->moe_cache->host_segments(h_il, h_w, 0, n_expert, segs, LLAMA_MOE_MAX_SEGS) : 0;
                if (n_seg > 0) {
                    for (int32_t k = 0; k < n_seg; ++k) {
                        ggml_backend_tensor_set_async(up, dst, segs[k].ptr, (size_t) segs[k].first*expert_size, (size_t) segs[k].n*expert_size);
                    }
                } else {
                    ggml_backend_tensor_set_async(up, dst, payload, 0, nbytes);
                }
            }
            dst->data = saved;
        }

        if (streamed) {
            // the compute of this split waits for this event
            ggml_backend_event_record(ctx->upload_event, up);
            ctx->staged_event = ctx->upload_event;
        }

        // fork: LLAMA_MOE_UPLOAD_POISON=1 overwrites the first 64 KiB of the destination with a poison
        // pattern on the upload stream, BEFORE the upload event is recorded. the compute of the split waits
        // for that event, so the compute is guaranteed to see the poison. if the output of the model does
        // not change, the compute does not read the staged destination at all and the whole staging is
        // pointless. this is the deterministic version of LLAMA_MOE_UPLOAD_POISON_AFTER.
        static const bool poison = getenv("LLAMA_MOE_UPLOAD_POISON") != nullptr;
        if (poison) {
            static const uint8_t pat[64*1024] = {0x5b};
            ggml_backend_tensor_set_async(up, dst, pat, 0, sizeof(pat));
            if (streamed) {
                // the event must be recorded again, after the poison
                ggml_backend_event_record(ctx->upload_event, up);
                ctx->staged_event = ctx->upload_event;
            } else {
                ggml_backend_synchronize(up);
            }
        }

        // fork: LLAMA_MOE_UPLOAD_PROBE=1 checks that the upload landed (see the probe above)
        if (upload_probe) {
            ggml_backend_synchronize(up);
            const size_t n = std::min((size_t) (256*1024), nbytes);
            std::vector<uint8_t> buf(n);
            ggml_backend_tensor_get(dst, buf.data(), 0, n);
            size_t bad = 0; size_t first_bad = 0;
            for (size_t i = 0; i < n; i++) {
                if (buf[i] != ((const uint8_t *) src->data)[i]) {
                    if (!bad) first_bad = i;
                    bad++;
                }
            }
            fprintf(stderr, "probe-after-upload: split %lld %-40s dst=%p bad=%zu/%zu first_bad=%zu\n",
                    (long long) (ctx ? (int64_t) ctx->copy_split_id : -1), src->name, (void *) dst->data, bad, n, first_bad);
        }

        // fork: LLAMA_MOE_UPLOAD_SYNC=1 synchronizes the upload stream and the compute stream right
        // after the upload. the destination is then stable and the upload has landed, so any
        // corruption that survives this is not caused by the ordering of the upload
        static const bool upload_sync = getenv("LLAMA_MOE_UPLOAD_SYNC") != nullptr;
        if (upload_sync) {
            ggml_backend_synchronize(up);
            ggml_backend_synchronize(backend);
            fprintf(stderr, "upload-sync: %s dst=%p src=%p\n", src->name, (void *) dst->data, (void *) src->data);
        }

        // fork: LLAMA_MOE_UPLOAD_POISON_AFTER=1 overwrites the destination with a poison pattern
        // after the upload has landed. if the output changes, the compute reads the destination. if it
        // does not change, the compute does not read the destination at all and the whole staging is
        // pointless
        static const bool poison_after = getenv("LLAMA_MOE_UPLOAD_POISON_AFTER") != nullptr;
        if (poison_after) {
            // minimal poison: only the first kilobyte of the destination is overwritten, so that the
            // timing of the run is barely affected. if the output changes, the compute reads the
            // destination
            static uint8_t pat[1024];
            memset(pat, 0x5b, sizeof(pat));
            const size_t l = std::min(sizeof(pat), nbytes);
            ggml_backend_tensor_set_async(up, dst, pat, 0, l);
            ggml_backend_synchronize(up);
            {
                static std::vector<uint8_t> pb;
                pb.resize(64);
                ggml_backend_tensor_get_async(up, dst, pb.data(), 0, pb.size());
                ggml_backend_synchronize(up);
                size_t n_bad = 0;
                for (size_t i = 0; i < pb.size(); i++) {
                    if (pb[i] != 0x5b) {
                        n_bad++;
                    }
                }
                fprintf(stderr, "poison-after: %s dst=%p nbytes=%zu landed=%zu/64 first8: %02x %02x %02x %02x %02x %02x %02x %02x\n",
                        src->name, (void *) dst->data, nbytes, pb.size() - n_bad,
                        pb[0], pb[1], pb[2], pb[3], pb[4], pb[5], pb[6], pb[7]);
            }
        }

        // fork: LLAMA_MOE_UPLOAD_CHECK=1 reads a sample of the destination back and compares it with
        // the source, to tell a wrong upload apart from a destination that is overwritten later on
        if (upload_check) {
            static std::vector<uint8_t> check_buf;
            const size_t n_check = 256;
            check_buf.resize(n_check);
            int64_t n_bad = 0;
            for (int64_t off_c = 0; off_c < (int64_t) nbytes; off_c += (int64_t) (nbytes > 4 ? nbytes/4 : 1)) {
                const size_t len_c = std::min((size_t) (nbytes - off_c), n_check);
                ggml_backend_tensor_get_async(up, dst, check_buf.data(), off_c, len_c);
                ggml_backend_synchronize(up);
                // fork: slot 化之后 src->data 只指向第 0 个 slot，采样点要按专家查 host 指针表
                // （采样偏移是 nbytes/4 的倍数，正好落在专家边界上）。
                const int64_t  e_c  = off_c / (int64_t) expert_size;
                const size_t   in_e = (size_t) (off_c % (int64_t) expert_size);
                const uint8_t * h_c = host_at(e_c);
                size_t bad_i = 0;
                bool bad = false;
                for (size_t i = 0; i < len_c; i++) {
                    if (check_buf[i] != h_c[in_e + i]) {
                        bad_i = i;
                        bad = true;
                        break;
                    }
                }
                if (bad) {
                    // only report the first byte of the sample, but show a few bytes of both sides
                    fprintf(stderr, "moe-check: MISMATCH %s at offset %lld (dst %p src %p, byte %zu: %02x != %02x) [dst:",
                            src->name, (long long) off_c, (void *) dst->data, (void *) src->data,
                            bad_i, check_buf[bad_i], h_c[in_e + bad_i]);
                    for (size_t i = 0; i < 8 && i < len_c; i++) {
                        fprintf(stderr, " %02x", check_buf[i]);
                    }
                    fprintf(stderr, "] [src:");
                    for (size_t i = 0; i < 8 && i < len_c; i++) {
                        fprintf(stderr, " %02x", h_c[in_e + i]);
                    }
                    fprintf(stderr, "]\n");
                    n_bad++;
                }
            }
            if (n_bad == 0 && copy_prof && prof_calls % 48 == 0) {
                fprintf(stderr, "moe-check: %s ok\n", src->name);
            }
        }

        if (copy_prof) {
            prof_upload_us += ggml_time_us() - t_begin;
            prof_bytes    += (int64_t) h2d;
            prof_dev      += (int64_t) (nbytes - h2d);
            prof_calls    += 1;
            prof_fast     += 1;
            if (prof_calls % 48 == 0) {
                fprintf(stderr, "%s: moe-copy fast=%lld/%lld  upload=%.1f ms  h2d=%.2f GiB  d2d=%.2f GiB  (%.1f GB/s)\n",
                        __func__, (long long) prof_fast, (long long) prof_calls,
                        prof_upload_us/1000.0, prof_bytes/(1024.0*1024.0*1024.0), prof_dev/(1024.0*1024.0*1024.0),
                        prof_bytes/1e9/(prof_upload_us/1e6 > 0 ? prof_upload_us/1e6 : 1));
                prof_readback_us = 0; prof_upload_us = 0; prof_bytes = 0; prof_dev = 0; prof_calls = 0; prof_fast = 0;
            }
        }

        return true;
    }

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        const int64_t t_rb0 = copy_prof ? ggml_time_us() : 0;
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
        if (copy_prof) {
            prof_readback_us += ggml_time_us() - t_rb0;
        }
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache_ref() != nullptr ? lctx->moe_cache_ref()->copy_experts(backend, src, dst, e, last) : 0;
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                // fork: 按 slot 段切分上传
                upload_range(backend, next, e, 0, nullptr);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        // fork: 按 slot 段切分上传；padding 由 upload_range 从最后一个专家的开头再读一次，不越过段的末尾
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        upload_range(backend, next, last + 1, padding, nullptr);

        first = last + 1;
    }

    if (copy_prof) {
        prof_upload_us += ggml_time_us() - t_begin;
        prof_bytes    += (int64_t) ggml_nbytes(src);
        prof_calls    += 1;
        if (prof_calls % 192 == 0) {
            fprintf(stderr, "%s: moe-copy fast=%lld/%lld  readback=%.1f ms  total=%.1f ms  bytes=%.2f GiB\n",
                    __func__, (long long) prof_fast, (long long) prof_calls,
                    prof_readback_us/1000.0, prof_upload_us/1000.0,
                    prof_bytes/(1024.0*1024.0*1024.0));
            prof_readback_us = 0; prof_upload_us = 0; prof_bytes = 0; prof_calls = 0; prof_fast = 0;
        }
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        // TODO: add backend support to batch tensor_get? or some other way to speed this up
        for (const auto & winfo : winfos) {
            ggml_backend_tensor_get(winfo.tensor, winfo.ptr, winfo.offset, winfo.size);
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        // flush the reads
        for (const auto & rinfo : rinfos) {
            ggml_backend_tensor_set(rinfo.tensor, rinfo.ptr, rinfo.offset, rinfo.size);
        }
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            const int64_t n = winfo.size/ggml_element_size(winfo.tensor);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                ggml_backend_tensor_copy(mbuf_cur.org[i], mbuf_cur.cpy[i]);
            }
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            const int64_t n = rinfo.size/ggml_element_size(rinfo.tensor);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_tensor_copy(mbuf_cur.cpy[i], mbuf.org[i]);
                    }
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                const size_t   el   = ggml_element_size(src_t);
                const int64_t n_el = (int64_t) (n_copy / el);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                ggml_backend_tensor_copy(src_v, dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io = std::make_unique<llama_io_read_host>(src, size);
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        // TODO: use llama_batch_ext here
        {
            llama_batch_compat compat(this, batch);
            if (!balloc->init(*compat.batch_ext, model.vocab, true)) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_margin            =*/ 1536*1024*1024,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }
    LLAMA_NVTX_RANGE("seq_rm");

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
