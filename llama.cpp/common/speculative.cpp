#include "speculative.h"
#include "llama-nvtx.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include "../src/llama-ext.h" // staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith (used by MTP)

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <map>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",  COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",  COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",  COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"ngram-simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    bool    is_dflash2     = false;
    bool    is_mrope       = false;
    int32_t selector_top_k = 0;

    // draft-dspark: the draft carries a Markov head and uses an anchor-first block layout
    const bool is_dspark;

    // dspark speculators
    bool sample_from_anchor = true;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
        , is_dspark(type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        selector_top_k = llama_model_dflash_selector_top_k(model_dft);
        is_dflash2     = selector_top_k > 0;
        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        if (is_dspark && this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u, sample_from_anchor=%s\n", __func__,
                block_size, mask_token_id, target_layer_ids_n, sample_from_anchor ? "true" : "false");

        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most
        // block_size-1 draft tokens, anchor-first DSpark yields a full block_size draft tokens
        const int32_t n_draft_max = is_dspark && sample_from_anchor ? block_size : block_size - 1;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        // embd batches on an M-RoPE draft carry 4 position rows per token
        is_mrope = llama_model_rope_type(model_dft) == LLAMA_ROPE_TYPE_MROPE;

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && !is_dflash2) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits.
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ !is_dflash2);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode)
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;

            const int32_t n_block_tokens = n_draft + (is_dspark && sample_from_anchor ? 0 : 1);
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, !is_dflash2);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            if (is_dflash2) {
                const float * lattice = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

                int32_t predecessor = 0;
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                    const float * scores = row + selector_top_k + (size_t) predecessor * selector_top_k;

                    predecessor = (int32_t) std::distance(scores,
                            std::max_element(scores, scores + selector_top_k));
                    if (params.p_min > 0.0f) {
                        // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                        float sum = 0.0f;
                        for (int32_t k = 0; k < selector_top_k; ++k) {
                            sum += std::exp(scores[k] - scores[predecessor]);
                        }
                        if (1.0f / sum < params.p_min) {
                            break;
                        }
                    }
                    result.push_back((llama_token) row[predecessor]);
                }

                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
                continue;
            }

            if (is_dspark) {
                // DSpark: read from the first draft slot, truncate below the confidence threshold
                const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
                // bonus-anchor drafts read the mask positions only, like DFlash
                const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const int32_t idx = beg + i;

                    if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                        break;
                    }

                    common_sampler_sample(smpl, ctx_dft, idx, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                }
            } else {
                // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    common_sampler_sample(smpl, ctx_dft, beg + i, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    if (cur_p->data[0].p < params.p_min) {
                        break;
                    }

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


#ifndef _WIN32
#include <dlfcn.h>
#endif
// recursion adapter for chained MTP draft steps (LLAMA_SPEC_MTP_ADAPTER)
struct mtp_adapter {
    int ne = 0, r = 0, n_streams = 4;
    std::vector<float> mx, b, W, U, V, xc, t, y;
    typedef void (*sgemv_t)(int, int, int, int, float, const float *, int, const float *, int, float, float *, int);
    sgemv_t sgemv = nullptr;

    bool load(const char * path, int n_embd_out) {
        FILE * f = fopen(path, "rb");
        if (!f) return false;
        int32_t hdr[2];
        if (fread(hdr, 4, 2, f) != 2 || hdr[0] != n_embd_out) { fclose(f); return false; }
        ne = hdr[0]; r = hdr[1];
        mx.resize(ne); b.resize(ne);
        bool ok = fread(mx.data(), 4, ne, f) == (size_t) ne && fread(b.data(), 4, ne, f) == (size_t) ne;
        if (r == 0) {
            W.resize((size_t) ne*ne);
            ok = ok && fread(W.data(), 4, W.size(), f) == W.size();
        } else {
            U.resize((size_t) ne*r); V.resize((size_t) r*ne);
            ok = ok && fread(U.data(), 4, U.size(), f) == U.size() && fread(V.data(), 4, V.size(), f) == V.size();
        }
        fclose(f);
#ifndef _WIN32
        void * h = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY);
        sgemv = h ? (sgemv_t) dlsym(h, "cblas_sgemv") : nullptr;
#else
        sgemv = nullptr; // the adapter uses Accelerate (macOS only)
#endif
        xc.resize(ne); y.resize(ne); t.resize(std::max(r, 1));
        return ok && sgemv;
    }

    // in: MTP output residual (ne floats); out: adapted h
    void apply(const float * in, float * out) {
        const int ns = ne/n_streams;
        for (int s = 0; s < n_streams; ++s) {
            double ss = 0.0;
            for (int i = 0; i < ns; ++i) ss += (double) in[s*ns + i]*in[s*ns + i];
            const float sc = 1.0f/sqrtf((float) (ss/ns) + 1e-6f);
            for (int i = 0; i < ns; ++i) {
                out[s*ns + i] = in[s*ns + i]*sc;
                xc[s*ns + i]  = out[s*ns + i] - mx[s*ns + i];
            }
        }
        const int RowMajor = 101, Trans = 112;
        if (r == 0) {
            sgemv(RowMajor, Trans, ne, ne, 1.0f, W.data(), ne, xc.data(), 1, 0.0f, y.data(), 1);
        } else {
            sgemv(RowMajor, Trans, ne, r, 1.0f, U.data(), r, xc.data(), 1, 0.0f, t.data(), 1);
            sgemv(RowMajor, Trans, r, ne, 1.0f, V.data(), ne, t.data(), 1, 0.0f, y.data(), 1);
        }
        for (int i = 0; i < ne; ++i) out[i] += y[i] + b[i];
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // fork: LLAMA_MTP_LAZY_CATCHUP=1 把 prefill 期间的 catch-up 攒到 begin()，不在 prefill ubatch 上跑。
    // catch-up 要 draft context 自己的 compute buffer（16k 档约 3.9 GiB），它和主模型 prefill 的
    // compute buffer（9.3-9.8 GiB）同时存在时，16 GB 卡会被压到极限，prefill 明显变慢。
    // begin() 是 prefill 完成后才调的，那时主模型的 buffer 已被 sched_shrink 释放。
    // 攒下来的 h_nextn 放在 host：16k 档约 134 MB，64k 档约 537 MB。
    bool                     lazy_catchup = false;
    std::vector<llama_token>  stash_tok;
    std::vector<llama_pos>    stash_pos;
    std::vector<llama_seq_id> stash_seq;
    std::vector<float>        stash_h;   // n_tokens * n_embd

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // merged catch-up (LLAMA_SPEC_MTP_MERGE=1): the catch-up over a verify batch is deferred to the next draft() and
    // decoded together with the first draft step, over the accepted tokens only
    bool merge = false;
    mtp_adapter adapter;
    bool use_adapter = false;
    std::vector<std::vector<float>> h_adapt;
    FILE * dump_f = nullptr;
    std::vector<bool>                   gen;        // a draft() ran since begin()
    std::vector<bool>                   def_valid;
    std::vector<llama_tokens>           def_tok;
    std::vector<std::vector<llama_pos>> def_pos;
    std::vector<std::vector<float>>     def_h0;     // pending_h at process() time, pairs with def_tok[0]
    std::vector<int32_t>                def_nacc;
    std::vector<llama_pos>              def_pos0;   // pos0 of the last draft(): its verify batch starts there

    // run a deferred catch-up on its own (accepted prefix)
    void mtp_flush(llama_seq_id s) {
        def_valid[s] = false;
        const int n = std::min<int>((int) def_tok[s].size(), def_nacc[s] + 1);
        if (n <= 0) {
            return;
        }
        if (def_pos[s][0] > llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), s) + 1) {
            return;
        }
        batch.clear();
        for (int k = 0; k < n; ++k) {
            const int32_t idx = batch.add(def_tok[s][k], def_pos[s][k], s, false);
            const float * h_row = k == 0 ? def_h0[s].data() : verify_h[s].data() + (size_t) (k - 1)*n_embd;
            batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
        }
        const int32_t rc = llama_process(params.ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            SPC_ERR("deferred catch-up failed rc=%d\n", (int) rc);
        }
        batch.clear();
    }

    // ---- EV planner (LLAMA_SPEC_EV=1) ----
    struct ev_planner {
        bool enabled = false;
        std::vector<float> cost;          // verify ms for width 1..N (index = width)
        float draft_ms = 1.5f;
        static constexpr int NB = 20;     // probability buckets
        float acc_n[NB];
        float acc_k[NB];
        uint64_t rounds = 0;
        double sum_accepted = 0.0, sum_drafted = 0.0;

        void init() {
            const char * en = getenv("LLAMA_SPEC_EV");
            enabled = en && atoi(en) != 0;
            // measured on M4 Max (verify widths 1..8), ms
            cost = { 0.0f, 21.0f, 28.8f, 31.6f, 34.3f, 37.2f, 40.1f, 43.0f, 46.0f };
            if (const char * c = getenv("LLAMA_SPEC_EV_COST")) {
                std::vector<float> v = { 0.0f };
                std::string str(c);
                size_t pos = 0;
                while (pos < str.size()) {
                    size_t e = str.find(',', pos);
                    v.push_back(std::stof(str.substr(pos, e == std::string::npos ? std::string::npos : e - pos)));
                    if (e == std::string::npos) break;
                    pos = e + 1;
                }
                if (v.size() >= 3) cost = v;
            }
            if (const char * d = getenv("LLAMA_SPEC_EV_DRAFT_MS")) {
                draft_ms = std::stof(d);
            }
            for (int b = 0; b < NB; ++b) {
                const float pc = (b + 0.5f)/NB;   // prior: the head's own probability, weight 4
                acc_n[b] = 4.0f;
                acc_k[b] = 4.0f*pc;
            }
        }
        static int bucket(float p) { return std::min(NB - 1, std::max(0, (int) (p*NB))); }
        float calib(float p) const { const int b = bucket(p); return acc_k[b]/acc_n[b]; }
        float T(int width) const {
            if (width < (int) cost.size()) return cost[width];
            const float slope = cost.back() - cost[cost.size() - 2];
            return cost.back() + slope*(width - (int) cost.size() + 1);
        }
        // rate if the round verifies k drafted tokens after s draft steps, expected accepted E
        float rate(float E, int k, int s) const { return E/(T(k + 1) + draft_ms*s); }
    };
    ev_planner ev;

    // ---- adaptive depth controller (LLAMA_SPEC_DEPTH_CTL=1) ----
    // LLAMA_SPEC_STOP=1: stop drafting when one more draft no longer pays, from the MTP head's own confidence
    struct stop_rule {
        bool enabled = false;
        static constexpr int NF = 9;
        // S1 models (fit_s1.py on train.log, 48 prompts): post = draft k known, pre = before drafting step k
        float mu_post[NF] = { 0.298195f, 0.233429f, 0.166603f, 0.301772f, 1.1594f, 0.829856f, 4.18254f, 1.55277f, 2.51477f };
        float sd_post[NF] = { 0.457466f, 0.423013f, 0.372621f, 0.459027f, 0.889215f, 0.165111f, 3.5908f, 0.828812f, 3.13468f };
        float w_post[NF + 1] = { 0.260389f, -0.00761729f, -0.06875f, -0.196675f, 0.0883201f, -0.0497614f, 2.89242f, -0.455195f, 0.0654567f, 2.19465f };
        float mu_pre[NF] = { 0.298195f, 0.233429f, 0.166603f, 0.301772f, 1.1594f, 0.829856f, 3.71632f, 1.2723f, 2.51477f };
        float sd_pre[NF] = { 0.457466f, 0.423013f, 0.372621f, 0.459027f, 0.889215f, 0.165111f, 3.71476f, 1.03591f, 3.13468f };
        float w_pre[NF + 1] = { 0.178326f, -0.0654108f, -0.0691572f, -0.0613016f, 0.396043f, -0.030329f, 0.444108f, -0.243838f, 0.141795f, 1.09217f };
        float qbar[18] = { 1.0f, 0.7827f, 0.7136f, 0.6951f, 0.7031f, 0.7329f, 0.7491f, 0.7464f, 0.7f, 0.7f, 0.7f, 0.7f, 0.7f, 0.7f, 0.7f, 0.7f, 0.7f, 0.7f };
        // verify GPU+host ms by width (index = tokens in the verify batch)
        float tv[18] = { 0.0f, 17.9f, 21.85f, 25.8f, 28.63f, 31.47f, 34.3f, 37.65f, 41.0f, 44.0f, 47.0f, 50.0f, 53.0f, 56.0f, 59.0f, 62.0f, 65.0f, 68.0f };
        float c_draft = 1.3f;
        float lam     = 0.09f;          // long-run tokens per ms, slow EMA over rounds (fast tracking stops early after good rounds)
        float lam_a   = 0.01f;          // EMA weight per round (LLAMA_SPEC_STOP_LAM_A)
        float ema[18];                  // per-position acceptance EMA (0.9), reset per request
        int   cap = 7, dmin = 1;
        int64_t t_prev_us = 0;
        int   last_n = 0, last_acc = -1;
        // online verify times (LLAMA_SPEC_STOP_ONLINE, default on): the measured round time minus the draft steps updates tv at the
        // width of that round (EMA), kept non-decreasing in the width, so the rule follows the machine and the cache state
        bool  online = true;
        float tv_a   = 0.1f;
        bool  tv_seen[18] = {};
        // exploration: every explore_every rounds one stop decision is overruled, so the width above the usual one keeps being measured
        int   explore_every = 16;
        int   explore_left  = 0;
        bool  explore_now() {
            if (explore_left > 0) {
                explore_left--;
                return true;
            }
            return false;
        }
        void observe_round(int n_drafts, float ms) {
            const int w = std::min(n_drafts + 1, 17);
            float est = ms - c_draft*n_drafts;
            if (w < 1 || est <= 1.0f) {
                return;
            }
            // one round may include other work (a prompt, a cold expert burst): it moves the table by at most -40 % / +50 %
            if (tv[w] > 0.0f) {
                est = std::min(std::max(est, 0.6f*tv[w]), 1.5f*tv[w]);
            }
            tv[w] = tv_seen[w] ? (1.0f - tv_a)*tv[w] + tv_a*est : 0.5f*(tv[w] + est);
            tv_seen[w] = true;
            for (int j = w + 1; j < 18; ++j) {
                tv[j] = std::max(tv[j], tv[j - 1] + 0.3f);
            }
            for (int j = w - 1; j >= 1; --j) {
                tv[j] = std::min(tv[j], tv[j + 1] - 0.3f);
            }
        }
        bool  first_round = true;
        int   first_pos = -1;
        uint64_t rounds = 0, n_drafted = 0, n_stop_post = 0, n_stop_pre = 0;
        static float lg(float p) { p = std::min(std::max(p, 1e-4f), 1.0f - 1e-4f); return logf(p/(1.0f - p)); }
        // per-model parameters (LLAMA_SPEC_STOP_PARAMS): "<name> v1 v2 ..." per line; qbar from position 1, tv from width 0
        void load(const char * path) {
            FILE * fp = fopen(path, "r");
            if (!fp) { LOG_WRN("stop rule: cannot read %s, keeping the built-in parameters\n", path); return; }
            char line[4096];
            int n_set = 0;
            while (fgets(line, sizeof(line), fp)) {
                char name[32];
                int off = 0;
                if (sscanf(line, "%31s%n", name, &off) != 1) continue;
                float v[32];
                int n = 0, used = 0;
                const char * q = line + off;
                while (n < 32 && sscanf(q, "%f%n", &v[n], &used) == 1) { q += used; ++n; }
                auto put = [&](float * dst, int cap, int first) { for (int i = 0; i < n && first + i < cap; ++i) dst[first + i] = v[i]; ++n_set; };
                const std::string nm = name;
                if      (nm == "mu_post") put(mu_post, NF, 0);
                else if (nm == "sd_post") put(sd_post, NF, 0);
                else if (nm == "w_post")  put(w_post, NF + 1, 0);
                else if (nm == "mu_pre")  put(mu_pre, NF, 0);
                else if (nm == "sd_pre")  put(sd_pre, NF, 0);
                else if (nm == "w_pre")   put(w_pre, NF + 1, 0);
                else if (nm == "qbar")    put(qbar, 18, 1);
                else if (nm == "tv")      put(tv, 18, 0);
                else if (nm == "c_draft" && n > 0) { c_draft = v[0]; ++n_set; }
                else if (nm == "lam" && n > 0)     { lam = v[0]; ++n_set; }
            }
            fclose(fp);
            LOG_INF("stop rule: %d parameter sets from %s (draft %.2f ms, verify w=4 %.2f ms)\n", n_set, path, c_draft, tv[4]);
        }
        void reset_request() {
            for (int k = 0; k < 18; ++k) ema[k] = 0.7f;
            first_round = true; t_prev_us = 0; last_acc = -1; last_n = 0; first_pos = -1;
        }
        // k 1-based; p/lm: the draft's top-1 prob and top1-top2 logit margin (post: draft k, pre: draft k-1); minlg: min lg p of drafts 1..k-1
        float q(bool post, int k, float p, float lm, float minlg, int pos_rel) const {
            const float * mu = post ? mu_post : mu_pre;
            const float * sd = post ? sd_post : sd_pre;
            const float * w  = post ? w_post  : w_pre;
            float x[NF];
            const int kk = std::min(k, 4);
            for (int j = 0; j < 4; ++j) x[j] = kk == j + 1 ? 1.0f : 0.0f;
            x[4] = lg(ema[std::min(k, 17)]);
            x[5] = log1pf((float) std::max(pos_rel, 0))/6.0f;
            const bool has = post || k >= 2;
            x[6] = has ? lg(p) : 0.0f;
            x[7] = has ? log1pf(std::max(lm, 0.0f)) : 0.0f;
            x[8] = k >= 2 ? minlg : 0.0f;
            float z = w[NF];
            for (int j = 0; j < NF; ++j) z += (x[j] - mu[j])/sd[j]*w[j];
            z = std::max(-30.0f, std::min(30.0f, z));
            return 1.0f/(1.0f + expf(-z));
        }
        // value of drafts k..k+m-1 (best m >= 1): P_{k-1}*q*qbar... minus lam*(verify growth + draft steps not yet paid)
        float value(int k, float Pprev, float qk, bool step_paid) const {
            float acc = 0.0f, best = -1e30f, P = Pprev;
            for (int j = k; j <= cap; ++j) {
                P *= j == k ? qk : qbar[std::min(j, 17)];
                const float dtv = tv[std::min(j + 1, 17)] - tv[std::min(j, 17)];
                acc += P - lam*(dtv + ((j > k || !step_paid) ? c_draft : 0.0f));
                best = std::max(best, acc);
            }
            return best;
        }
    };

    // LLAMA_SPEC_PMIN_AUTO=1: the threshold of the confidence stop chosen online from the measured tokens per ms
    struct pmin_auto {
        bool enabled = false;
        static constexpr int NA = 5;
        float arm[NA]  = { 0.35f, 0.5f, 0.65f, 0.8f, 0.9f };
        float rate[NA] = { 0, 0, 0, 0, 0 };   // tokens per ms, EMA (0 = not tried)
        int   cur = 2;
        int   explore_every = 8;
        float a = 0.25f;
        int64_t t_prev_us = 0;
        int   warm = 0;      // rounds of the initial round-robin of this request
        int   n_warm = 3;    // each arm this many times first
        int   last_acc = -1;
        uint64_t rounds = 0;
        uint64_t played[NA] = {};
        void init() {
            enabled = getenv("LLAMA_SPEC_PMIN_AUTO") && atoi(getenv("LLAMA_SPEC_PMIN_AUTO")) != 0;
            if (const char * e = getenv("LLAMA_SPEC_PMIN_EXPLORE")) explore_every = std::max(2, atoi(e));
        }
        float threshold() const { return arm[cur]; }
        // a round begins: score the last one, pick the arm of this one
        void begin_round() {
            const int64_t now = ggml_time_us();
            if (t_prev_us > 0 && last_acc >= 0) {
                const float ms = (now - t_prev_us)/1000.0f;
                if (ms > 2.0f && ms < 150.0f) {
                    const float r = (last_acc + 1)/ms;
                    rate[cur] = rate[cur] > 0 ? (1.0f - a)*rate[cur] + a*r : r;
                }
            }
            t_prev_us = now;
            last_acc  = -1;
            int best = cur;
            for (int k = 0; k < NA; ++k) {
                if (rate[k] > rate[best]) best = k;
            }
            rounds++;
            if (warm < NA*n_warm) {
                // the initial round-robin of a request: every threshold measured on this text
                cur = warm % NA;
                warm++;
            } else if (rounds % explore_every == 0) {
                // a neighbour of the best arm, alternating sides; untried arms first
                int nb = -1;
                for (int k = 0; k < NA; ++k) if (rate[k] == 0) { nb = k; break; }
                if (nb < 0) nb = ((rounds / explore_every) % 2) ? std::min(best + 1, NA - 1) : std::max(best - 1, 0);
                cur = nb;
            } else {
                cur = best;
            }
            played[cur]++;
            if (rounds % 400 == 0) {
                LOG_WRN("pmin auto: rounds %llu, arm rates %.3f %.3f %.3f %.3f %.3f tok/ms, best %.2f\n", (unsigned long long) rounds,
                        rate[0], rate[1], rate[2], rate[3], rate[4], arm[best]);
            }
        }
        // a new request: what pays depends on the text, so the arms are measured again
        void reset_request() {
            t_prev_us = 0; last_acc = -1; warm = 0;
            for (int k = 0; k < NA; ++k) rate[k] = 0.0f;
        }
    };

    struct depth_ctl {
        bool enabled = false;
        int  cap = 3;
        int  depth = 3;                 // depth in use
        int  last_depth = 0;            // depth drafted in the previous round
        int  rounds_at = 0;
        bool exploring = false;
        float a[17];                    // conditional acceptance of position k given k-1 accepted
        float t[17];                    // round wall ms at depth d (0 = unknown)
        int   mode = 1;                 // 1 = model (a, T), 2 = bandit on measured rate
        float rate[17];                 // tokens per ms observed at depth d (0 = unknown)
        int   last_acc = -1;            // accepted count of the previous round
        int   probe_dir = 1;
        int   dmin = 3;                 // never draft shallower than this (LLAMA_SPEC_DEPTH_MIN)
        int64_t t_prev_us = 0;
        uint64_t rounds = 0;
        bool inited = false;
        bool stale[17] = {};   // kept from an earlier request: the first measurement of this request replaces it

        void init(int n_max) {
            const char * e = getenv("LLAMA_SPEC_DEPTH_CTL");
            enabled = e && atoi(e) != 0;
            mode = e ? atoi(e) : 1;
            if (const char * m = getenv("LLAMA_SPEC_DEPTH_MIN")) dmin = std::max(1, atoi(m));
            dmin = std::min(dmin, cap);
            for (int k = 0; k <= 16; ++k) rate[k] = 0.0f;
            cap = std::min(16, std::max(1, n_max));
            depth = std::min(cap, 3);
            // LLAMA_SPEC_DEPTH_KEEP_T=1 (opt-in): keep round times across requests (bench +10-20%, prose -6% on the fixed metric)
            static const bool keep_t = getenv("LLAMA_SPEC_DEPTH_KEEP_T") != nullptr && atoi(getenv("LLAMA_SPEC_DEPTH_KEEP_T")) != 0;
            const bool reset_t = !(fix() && keep_t && inited);
            for (int k = 0; k <= 16; ++k) { a[k] = 0.7f; if (reset_t && !bayes()) t[k] = 0.0f; stale[k] = true; bs[k] = 0.0f; bn[k] = 0.0f; }
            inited = true;
            if (fix()) { t_prev_us = 0; last_depth = 0; last_acc = -1; }
        }
        static bool fix() {
            static const bool v = getenv("LLAMA_SPEC_DEPTH_FIX") == nullptr || atoi(getenv("LLAMA_SPEC_DEPTH_FIX")) != 0;
            return v;
        }
        // prior round time of depth d: verify of d+1 tokens + d draft steps
        static float prior(int d) {
            if (fix()) {
                // verify GPU time by width (2026-10-11 fork, 16k ctx server) + host, and 1.3 ms per draft step
                static const float v[] = { 0.0f, 18.5f, 23.0f, 26.6f, 29.3f, 32.0f, 35.0f, 38.0f, 41.0f };
                const int w = d + 1;
                const float tv = w <= 8 ? v[w] : 41.0f + 3.0f*(w - 8);
                return tv + 1.3f*d + 0.8f;
            }
            static const float v[] = { 0.0f, 21.0f, 28.8f, 31.6f, 34.3f, 37.2f, 40.1f, 43.0f, 46.0f };
            const int w = d + 1;
            const float tv = w <= 8 ? v[w] : 46.0f + 3.0f*(w - 8);
            return tv + 1.5f*d;
        }
        // prior round time when unmeasured: measured verify table + 1.5 ms per draft step
        float T(int d) const {
            if (!fix()) {
                return t[d] > 0.0f ? t[d] : prior(d);
            }
            // monotone in d: each extra position costs at least 1 ms more
            float m = 0.0f;
            for (int k = 1; k <= d; ++k) {
                const float raw = t[k] > 0.0f ? t[k] : prior(k);
                m = std::max(raw, m + 1.0f);
            }
            return m;
        }
        static bool bayes() {
            static const bool v = getenv("LLAMA_SPEC_DEPTH_BAYES") != nullptr && atoi(getenv("LLAMA_SPEC_DEPTH_BAYES")) != 0;
            return v;
        }
        float bs[17] = {}, bn[17] = {};      // successes / trials per position (bayes)
        float acc_est(int k) const {
            if (!bayes()) return a[k];
            float prior = 0.7f;
            float est = 0.7f;
            for (int j = 1; j <= k; ++j) {
                est = (bs[j] + 4.0f*prior)/(bn[j] + 4.0f);
                prior = est;
            }
            return est;
        }
        float E(int d) const {
            float e = 1.0f, P = 1.0f;
            for (int k = 1; k <= d; ++k) { P *= acc_est(k); e += P; }
            return e;
        }
        int best() const {
            int bd = 1; float br = 0.0f;
            for (int d = 1; d <= cap; ++d) {
                const float r = E(d)/T(d);
                if (r > br) { br = r; bd = d; }
            }
            return bd;
        }
    };
    depth_ctl dctl;

    // ---- MTP-agreement-gated context lookup (LLAMA_SPEC_LOOKUP=1) ----
    bool    lk_enabled = false;
    int32_t mtp_depth  = 0;   // 0 = params.n_max
    int32_t lk_max     = 8;
    uint64_t lk_rounds = 0, lk_hits = 0;

    int32_t lk_mode = 0;                      // 1 = v1 (MTP-agreed 3/4-gram), 2 = v2 (longest match)
    int32_t lk_len  = 16;                     // adaptive draft length of v2
    std::vector<int32_t> lk_last;             // length of the lookup draft of the last round per seq (0 = MTP)
    uint64_t lk2_rounds = 0, lk2_drafted = 0, lk2_accepted = 0;

    // longest match of the suffix of (tok + id_last) that ends before the current position;
    // returns match length (0 if < 3) and the continuation start in `c0`
    static int32_t lookup_longest(const llama_tokens & tok, llama_token id_last, int64_t & c0) {
        const int64_t n = (int64_t) tok.size();
        int32_t best = 0;
        c0 = -1;
        // candidate end positions e (tok[e] == id_last), most recent first
        for (int64_t e = n - 1; e >= 1; --e) {
            if (tok[e] != id_last) continue;
            if (e + 1 >= n) continue;               // need a continuation
            int32_t m = 1;
            while (m < 32 && e - m >= 0 && n - m >= 0 && tok[e - m] == tok[n - m]) {
                m++;
            }
            if (m > best) {
                best = m;
                c0 = e + 1;
                if (best >= 32) break;
            }
        }
        return best >= 3 ? best : 0;
    }

    // history = tokens + id_last + d1 (virtual); returns d1 + continuation of the latest earlier match
    static bool lookup_find(const llama_tokens & tok, llama_token id_last, llama_token d1, int32_t n_max, llama_tokens & out) {
        const int64_t n = (int64_t) tok.size();
        for (int ng = 4; ng >= 3; --ng) {
            // pattern = tok[n-ng+2 .. n-1], id_last, d1
            if (n < ng + 1) {
                continue;
            }
            llama_token pat[4];
            int np = 0;
            for (int64_t j = n - (ng - 2); j < n; ++j) pat[np++] = tok[j];
            pat[np++] = id_last;
            pat[np++] = d1;
            // search backwards, the pattern must end before the current position
            for (int64_t j = n - ng; j >= 0; --j) {
                bool ok = true;
                for (int k = 0; k < ng; ++k) {
                    // positions j..j+ng-1 within tok (the virtual tail is not part of tok)
                    if (j + k >= n || tok[j + k] != pat[k]) { ok = false; break; }
                }
                if (!ok) continue;
                const int64_t c0 = j + ng;    // first token after the matched n-gram
                if (c0 >= n) continue;
                out.clear();
                out.push_back(d1);
                for (int64_t c = c0; c < n && (int32_t) out.size() < n_max; ++c) {
                    out.push_back(tok[c]);
                }
                if (out.size() >= 3) {
                    return true;
                }
            }
        }
        return false;
    }
    std::vector<std::vector<float>> ev_last_p;   // calibrated-input probabilities of the last draft, per seq
    std::vector<float> ev_P, ev_E;                // running chain acceptance and expected accepted, per seq
    stop_rule sr;
    pmin_auto pa;
    std::vector<float> sr_P, sr_minlg, sr_lastp, sr_lastlm;   // per seq: chain acceptance, weakest draft, last draft p / margin
    std::vector<int>   sr_n;                                   // per seq: drafts in the last round

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        ev.init();
        dctl.init(params.draft.n_max);
        if (dctl.enabled) {
            LOG_INF("%s: adaptive MTP depth on (cap %d)\n", __func__, dctl.cap);
        }
        if (const char * e = getenv("LLAMA_SPEC_LOOKUP")) { lk_mode = atoi(e); lk_enabled = lk_mode == 1; }
        lk_last.assign(n_seq, 0);
        if (lk_mode == 2) {
            LOG_INF("%s: context lookup v2 on (longest match, adaptive length, cap %d)\n", __func__, (int) params.draft.n_max);
        }
        if (const char * e = getenv("LLAMA_SPEC_LOOKUP_MAX")) lk_max = std::max(2, atoi(e));
        if (const char * e = getenv("LLAMA_SPEC_MTP_DEPTH")) mtp_depth = std::max(1, atoi(e));
        if (lk_enabled) {
            LOG_INF("%s: MTP-gated context lookup on (max %d)\n", __func__, lk_max);
        }
        ev_last_p.assign(n_seq, {});
        ev_P.assign(n_seq, 1.0f);
        sr.enabled = getenv("LLAMA_SPEC_STOP") != nullptr && atoi(getenv("LLAMA_SPEC_STOP")) != 0;
        if (sr.enabled) {
            sr.cap = params.draft.n_max;
            if (const char * m = getenv("LLAMA_SPEC_DEPTH_MIN")) sr.dmin = std::max(1, atoi(m));
            if (const char * f = getenv("LLAMA_SPEC_STOP_PARAMS")) sr.load(f);
            if (const char * e = getenv("LLAMA_SPEC_STOP_LAM")) sr.lam = (float) atof(e);
            if (const char * e = getenv("LLAMA_SPEC_STOP_LAM_A")) sr.lam_a = (float) atof(e);
            if (const char * e = getenv("LLAMA_SPEC_STOP_ONLINE")) sr.online = atoi(e) != 0;
        pa.init();
        if (pa.enabled) {
            LOG_INF("%s: confidence stop with an online threshold (LLAMA_SPEC_PMIN_AUTO)\n", __func__);
        }
            if (const char * e = getenv("LLAMA_SPEC_STOP_EXPLORE")) sr.explore_every = std::max(0, atoi(e));
            sr.reset_request();
            LOG_INF("%s: draft stop rule on (cap %d, min %d)\n", __func__, sr.cap, sr.dmin);
        }
        sr_n.assign(n_seq, 0); sr_P.assign(n_seq, 1.0f); sr_minlg.assign(n_seq, 0.0f); sr_lastp.assign(n_seq, 1.0f); sr_lastlm.assign(n_seq, 0.0f);
        ev_E.assign(n_seq, 1.0f);
        if (ev.enabled) {
            LOG_INF("%s: EV-planned MTP depth on (cap %d, draft %.2f ms)\n", __func__, (int) params.draft.n_max, ev.draft_ms);
        }
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        // fork: 见成员声明处的说明
        lazy_catchup = !is_mem_shared && getenv("LLAMA_MTP_LAZY_CATCHUP") &&
                       atoi(getenv("LLAMA_MTP_LAZY_CATCHUP")) != 0;
        if (lazy_catchup) {
            LOG_INF("%s: MTP catch-up deferred to begin() (LLAMA_MTP_LAZY_CATCHUP)\n", __func__);
        }

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        if (const char * dp = getenv("LLAMA_SPEC_MTP_DUMP")) {
            dump_f = fopen(dp, "ab");
            if (dump_f) {
                llama_set_embeddings_nextn(this->params.ctx_dft, true, /*masked*/ false);
                LOG_INF("%s: dumping (h_mtp, h_tgt) pairs to %s\n", __func__, dp);
            }
        }
        if (const char * ap = getenv("LLAMA_SPEC_MTP_ADAPTER")) {
            use_adapter = adapter.load(ap, n_embd);
            h_adapt.assign(n_seq, std::vector<float>(n_embd, 0.0f));
            LOG_INF("%s: MTP recursion adapter %s: %s (rank %d)\n", __func__, ap, use_adapter ? "loaded" : "FAILED", adapter.r);
        }
        merge = getenv("LLAMA_SPEC_MTP_MERGE") && atoi(getenv("LLAMA_SPEC_MTP_MERGE")) != 0 && !chain_heads && !is_mem_shared;
        gen.assign(n_seq, false);
        def_valid.assign(n_seq, false);
        def_tok.assign(n_seq, {});
        def_pos.assign(n_seq, {});
        def_h0.assign(n_seq, {});
        def_nacc.assign(n_seq, 0);
        def_pos0.assign(n_seq, -1);
        if (merge) {
            LOG_INF("%s: MTP catch-up merged into the first draft step\n", __func__);
        }
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());

        if (merge) {
            gen[seq_id]       = false;
            def_valid[seq_id] = false;
        }

        if (sr.enabled) {
            sr.reset_request();
        }
        pa.reset_request();

        // LLAMA_SPEC_DEPTH_RESET=1: the depth controller starts from its priors for every request
        if (dctl.enabled && getenv("LLAMA_SPEC_DEPTH_RESET") && atoi(getenv("LLAMA_SPEC_DEPTH_RESET")) != 0) {
            dctl.init(params.n_max);
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        // fork: lazy 模式下 catch-up 在 draft() 才做，这里的 pos_max 还是旧的，跳过警告
        if (pos_max < N - 1 && !is_mem_shared && !lazy_catchup) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // merged catch-up: during generation stash the verify batch, the catch-up runs in the next draft()
        bool deferred = false;
        if (merge) {
            // a batch that is not a small single-sequence token batch ends the generation phase of its sequences
            const bool small = batch_in.has_token() && !batch_in.has_embd() && n_tokens <= 16;
            for (int k = 0; k < n_tokens && !small; ++k) {
                const llama_seq_id sk = batch_in.tokens[k].seq_id;
                if (sk >= 0 && sk < (llama_seq_id) n_seq) {
                    gen[sk]       = false;
                    def_valid[sk] = false;
                }
            }
        }
        if (merge && batch_in.has_token() && !batch_in.has_embd() && n_tokens <= 16) {
            const llama_seq_id s0 = batch_in.tokens[0].seq_id;
            bool one_seq = s0 >= 0 && s0 < (llama_seq_id) n_seq;
            for (int k = 0; k < n_tokens && one_seq; ++k) {
                one_seq = batch_in.tokens[k].seq_id == s0 && batch_in.tokens[k].id != LLAMA_TOKEN_NULL;
            }
            if (one_seq && gen[s0] && batch_in.tokens[0].pos[0] != def_pos0[s0]) {
                gen[s0]       = false;   // not the verify batch of the last draft (e.g. a new prompt)
                def_valid[s0] = false;
            }
            if (one_seq && gen[s0]) {
                if (def_valid[s0]) {
                    mtp_flush(s0);
                }
                def_tok[s0].clear();
                def_pos[s0].clear();
                for (int k = 0; k < n_tokens; ++k) {
                    def_tok[s0].push_back(batch_in.tokens[k].id);
                    def_pos[s0].push_back(batch_in.tokens[k].pos[0]);
                }
                def_h0[s0]    = pending_h[s0];
                def_nacc[s0]  = n_tokens - 1;
                def_valid[s0] = true;
                deferred = true;
            }
        }

        // fork: LLAMA_MTP_LAZY_CATCHUP —— prefill batch 只攒 h_nextn，不 catch-up。
        // 判断用 batch 大小：上面 merge 那段把 <=16 token 的单序列 batch 当作 generation 阶段，
        // prefill 的 ubatch 远大于 16。注意不能提前 return —— process() 末尾还要更新 verify_h / pending_h。
        bool skip_catchup = false;
        if (lazy_catchup && batch_in.has_token() && n_tokens > 16) {
            const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);
            for (int k = 0; k < n_tokens; ++k) {
                const llama_seq_id sk = batch_in.tokens[k].seq_id;
                if (sk < 0 || sk >= (llama_seq_id) n_seq) {
                    continue;
                }
                const float * h_row = k == i_batch_beg[sk]
                    ? pending_h[sk].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;
                stash_tok.push_back(batch_in.tokens[k].id);
                stash_pos.push_back(batch_in.tokens[k].pos[0]);
                stash_seq.push_back(sk);
                stash_h.insert(stash_h.end(), h_row, h_row + n_embd);
            }
            skip_catchup = true;
        }

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared && !deferred && !skip_catchup) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                const int32_t idx = t.id != LLAMA_TOKEN_NULL
                    ? batch.add(t.id, t.pos[0], seq_id, false)
                    : batch.add_embd(t.embd, t.pos.data(), seq_id, false);

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }

            if (dump_f && n_tokens > 16) {
                const int64_t ne = (int64_t) n_embd;
                std::vector<ggml_fp16_t> buf(2*ne);
                for (int k = 0; k < n_tokens; ++k) {
                    const float * hm = llama_get_embeddings_nextn_ith(ctx_dft, k);
                    const float * ht = llama_get_embeddings_nextn_ith(ctx_tgt, k);
                    if (!hm || !ht || batch_in.tokens[k].id == LLAMA_TOKEN_NULL) {
                        continue;
                    }
                    ggml_fp32_to_fp16_row(hm, buf.data(), ne);
                    ggml_fp32_to_fp16_row(ht, buf.data() + ne, ne);
                    const int32_t tok = batch_in.tokens[k].id;
                    fwrite(&tok, sizeof(tok), 1, dump_f);
                    fwrite(buf.data(), sizeof(ggml_fp16_t), 2*ne, dump_f);
                }
                fflush(dump_f);
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            verify_h_rows[seq_id] = n_rows;

            // 生成阶段只用到 verify_h 的前 n_max+1 行：draft 时是 verify_h[k-1]（k < draft 长度
            // ≤ n_max），accept 时是 i_h = min(n_accepted, n_rows-1) ≤ n_max。prefill 阶段把
            // n_rows 行整块拷进来是 256 MB 的 resize+memcpy，实测 ~500 ms/请求且 GPU 全程空转。
            // ctx_tgt 在 MTP 里是 unmasked（llama_set_embeddings_nextn(ctx_tgt, true, false)），
            // 所以 _ith(i) 就是 data + i*n_embd，按偏移直接取与逐行拷贝等价。
            const int32_t n_keep = std::min<int32_t>(n_rows, n_max + 1);
            verify_h[seq_id].resize((size_t) n_keep * n_embd);

            const float * h_all = llama_get_embeddings_nextn(ctx_tgt);
            std::memcpy(verify_h[seq_id].data(),
                    h_all + (size_t) i_batch_beg[seq_id] * n_embd,
                    (size_t) n_keep * row_bytes);

            // pending_h 要本 batch 最后一行，它可能落在 n_keep 之外，直接从源 buffer 取
            std::memcpy(pending_h[seq_id].data(),
                    h_all + (size_t) (i_batch_beg[seq_id] + n_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        // fork: LLAMA_MTP_LAZY_CATCHUP —— 把攒下的 prefill h_nextn 一次性 catch-up。
        // 放 draft() 而不是 begin()：begin() 紧跟 prefill，那时主模型的 compute buffer 还没被
        // sched_shrink 释放（它在 n_tokens_all <= 8 的那次 decode 才触发），64k/128k 的 catch-up
        // 要 3728 MiB 会直接 OOM。draft() 之前主模型已经 decode 过，buffer 已释放。
        if (lazy_catchup && !stash_tok.empty()) {
            const uint32_t n_ubatch = llama_n_ubatch(ctx_dft);
            size_t k = 0;
            while (k < stash_tok.size()) {
                batch.clear();
                const size_t end = std::min(k + (size_t) n_ubatch, stash_tok.size());
                for (size_t j = k; j < end; ++j) {
                    const int32_t idx = batch.add(stash_tok[j], stash_pos[j], stash_seq[j], false);
                    batch.set_embd_state(idx, { &stash_h[j*(size_t) n_embd], 1, (size_t) n_embd });
                }
                bool ok = true;
                for (int head = 0; head < n_mtp_layers; ++head) {
                    if (chain_heads) {
                        llama_set_nextn_layer_offset(ctx_dft, head);
                    }
                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    if (rc != 0) {
                        SPC_ERR("lazy catch-up: llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                                head, (int) rc, (int) stash_pos[k]);
                        ok = false;
                        break;
                    }
                }
                if (chain_heads) {
                    llama_set_nextn_layer_offset(ctx_dft, 0);
                }
                if (!ok) {
                    break;
                }
                k = end;
            }
            stash_tok.clear();
            stash_pos.clear();
            stash_seq.clear();
            stash_h.clear();
        }

        if (pa.enabled) {
            pa.begin_round();
        }
        if (sr.enabled) {
            const int64_t now = ggml_time_us();
            if (sr.t_prev_us > 0 && sr.last_acc >= 0 && !sr.first_round) {
                const float ms = (now - sr.t_prev_us)/1000.0f;
                if (ms > 5.0f && ms < 150.0f) {
                    sr.lam = (1.0f - sr.lam_a)*sr.lam + sr.lam_a*(sr.last_acc + 1)/ms;
                    if (sr.online) {
                        sr.observe_round(sr.last_n, ms);
                    }
                }
            }
            sr.first_round = sr.t_prev_us == 0;
            sr.t_prev_us = now;
            sr.last_acc = -1;
            sr.explore_left = (sr.online && sr.explore_every > 0 && sr.rounds % sr.explore_every == (uint64_t) sr.explore_every - 1) ? 1 : 0;
        }
        if (dctl.enabled) {
            const int64_t now = ggml_time_us();
            if (dctl.t_prev_us > 0 && dctl.last_depth > 0) {
                const float ms = (now - dctl.t_prev_us)/1000.0f;
                float & td = dctl.t[dctl.last_depth];
                // a round is verify + drafts (< ~100 ms); longer gaps include prompt processing or idle time
                const float prior = dctl.T(dctl.last_depth);
                // the first measurement of a depth must be plausible: one bad round would otherwise set it alone
                const bool near_prior = ms > 0.6f*depth_ctl::prior(dctl.last_depth) && ms < 1.6f*depth_ctl::prior(dctl.last_depth);
                const bool plausible = !depth_ctl::fix() || (depth_ctl::bayes() ? near_prior : (td > 0.0f || near_prior));
                static const bool trace = getenv("LLAMA_SPEC_DEPTH_TRACE") != nullptr;
                if (trace) {
                    LOG_INF("dctl-trace d=%d ms=%.2f acc=%d prior=%.1f t=%.1f\n", dctl.last_depth, ms, dctl.last_acc, prior, td);
                }
                if (plausible && ms < 2.0f*prior && ms < 150.0f) {
                    td = (td > 0.0f && !dctl.stale[dctl.last_depth]) ? 0.8f*td + 0.2f*ms : ms;
                    dctl.stale[dctl.last_depth] = false;
                    if (dctl.mode == 2 && dctl.last_acc >= 0) {
                        const float r = (dctl.last_acc + 1)/ms;
                        float & rd = dctl.rate[dctl.last_depth];
                        rd = rd > 0.0f ? 0.85f*rd + 0.15f*r : r;
                    }
                }
            }
            dctl.t_prev_us = now;

            if (dctl.mode == 2) {
                // bandit: measured rate, model prior for unvisited depths
                auto R = [&](int dd) { return dctl.rate[dd] > 0.0f ? dctl.rate[dd] : dctl.E(dd)/dctl.T(dd); };
                int bd = std::max(dctl.depth, dctl.dmin);
                for (int dd = dctl.dmin; dd <= dctl.cap; ++dd) {
                    if (R(dd) > 1.03f*R(bd)) bd = dd;
                }
                dctl.depth = bd;
                int use = bd;
                // probe a neighbour only where the acceptance of the last drafted position says it may pay:
                // deeper when that position is usually accepted, shallower when it usually fails
                if (++dctl.rounds_at % 8 == 0) {
                    if (dctl.a[bd] >= 0.75f && bd < dctl.cap) {
                        use = bd + 1;
                    } else if (dctl.a[bd] <= 0.40f && bd > dctl.dmin) {
                        use = bd - 1;
                    }
                }
                mtp_depth = use;
                if (getenv("LLAMA_SPEC_DEPTH_LOG") && dctl.rounds_at % 25 == 0) {
                    LOG_INF("%s: bandit depth %d use %d rates(1..6) %.3f %.3f %.3f %.3f %.3f %.3f T(1..6) %.1f %.1f %.1f %.1f %.1f %.1f\n", __func__,
                            bd, use, R(1), R(2), R(3), R(4), R(5), R(6), dctl.T(1), dctl.T(2), dctl.T(3), dctl.T(4), dctl.T(5), dctl.T(6));
                }
            } else {
            int d = dctl.best();
            if (d != dctl.depth && dctl.E(d)/dctl.T(d) < 1.03f*dctl.E(dctl.depth)/dctl.T(dctl.depth)) {
                d = dctl.depth;   // hysteresis
            }
            // LLAMA_SPEC_DEPTH_STEP=1: climb one position at a time (opt-in; slower on the fixed metric)
            static const bool step1 = getenv("LLAMA_SPEC_DEPTH_STEP") && atoi(getenv("LLAMA_SPEC_DEPTH_STEP")) != 0;
            if (step1 && d > dctl.depth + 1) {
                d = dctl.depth + 1;
            }
            if (d != dctl.depth) { dctl.depth = d; dctl.rounds_at = 0; }
            dctl.exploring = false;
            // explore one deeper: often when the last drafted position is usually accepted, rarely otherwise
            // (LLAMA_SPEC_DEPTH_FASTX=0 keeps the fixed period of 16)
            static const bool fastx = !getenv("LLAMA_SPEC_DEPTH_FASTX") || atoi(getenv("LLAMA_SPEC_DEPTH_FASTX")) != 0;
            const float ad = dctl.a[dctl.depth];
            const int period = !fastx ? 16 : ad >= 0.80f ? 2 : ad >= 0.65f ? 8 : 32;
            if (++dctl.rounds_at % period == 0 && dctl.depth < dctl.cap) {
                dctl.exploring = true;
            }
            mtp_depth = dctl.exploring ? dctl.depth + 1 : dctl.depth;
            }
            dctl.last_depth = mtp_depth;
        }

        if (merge) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                const auto & dp = dparams[seq_id];
                if (!def_valid[seq_id]) {
                    continue;
                }
                const int n = std::min<int>((int) def_tok[seq_id].size(), def_nacc[seq_id] + 1);
                if (!dp.drafting || n <= 0 || def_pos[seq_id][n - 1] + 1 != dp.pos0) {
                    mtp_flush(seq_id);
                }
            }
        }

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            lk_last[seq_id] = 0;
            if (lk_mode == 2 && !dp.result_q) {
                int64_t c0 = -1;
                const int32_t m = lookup_longest(*dp.prompt, dp.id_last, c0);
                if (m >= 12) {
                    const int32_t cap = std::min<int32_t>(lk_len, params.n_max);
                    auto & res = *dp.result;
                    res.clear();
                    for (int64_t c = c0; c < (int64_t) dp.prompt->size() && (int32_t) res.size() < cap; ++c) {
                        res.push_back((*dp.prompt)[c]);
                    }
                    if (!res.empty()) {
                        lk_last[seq_id] = (int32_t) res.size();
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                }
            }

            if (merge) {
                gen[seq_id] = true;
                if (def_valid[seq_id]) {
                    // the accepted prefix of the last verify batch, then the new token: one decode
                    def_valid[seq_id] = false;
                    const int n = std::min<int>((int) def_tok[seq_id].size(), def_nacc[seq_id] + 1);
                    for (int k = 0; k < n; ++k) {
                        const int32_t ik = batch.add(def_tok[seq_id][k], def_pos[seq_id][k], seq_id, false);
                        const float * h_row = k == 0 ? def_h0[seq_id].data() : verify_h[seq_id].data() + (size_t) (k - 1)*n_embd;
                        batch.set_embd_state(ik, { h_row, 1, (size_t) n_embd });
                    }
                }
            }

            def_pos0[seq_id] = dp.pos0;
            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            ev_last_p[seq_id].clear();
            ev_P[seq_id] = 1.0f;
            ev_E[seq_id] = 1.0f;
            sr_P[seq_id] = 1.0f; sr_minlg[seq_id] = 0.0f; sr_n[seq_id] = 0;
            if (sr.enabled && sr.first_pos < 0) {
                sr.first_pos = dparams[seq_id].pos0;
            }

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens (LLAMA_SPEC_PMIN_AUTO: the online threshold)
                if (cur_p->data[0].p < (pa.enabled ? pa.threshold() : params.p_min)) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                if (lk_mode == 2 && i == 0 && !dparams.at(seq_id).result_q) {
                    int64_t c0 = -1;
                    const auto & hist = *dparams.at(seq_id).prompt;
                    const int32_t m = lookup_longest(hist, dparams.at(seq_id).id_last, c0);
                    if (m >= 3 && c0 >= 0 && c0 < (int64_t) hist.size() && hist[c0] == id) {
                        const int32_t cap = std::min<int32_t>(std::max<int32_t>(8, lk_len/2), params.n_max);
                        auto & res = *dparams.at(seq_id).result;
                        res.clear();
                        for (int64_t c = c0; c < (int64_t) hist.size() && (int32_t) res.size() < cap; ++c) {
                            res.push_back(hist[c]);
                        }
                        lk_last[seq_id] = (int32_t) res.size();
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                }

                // MTP-agreed context lookup: the first MTP token selects a continuation from the history
                if (lk_enabled && i == 0 && !dparams.at(seq_id).result_q) {
                    lk_rounds++;
                    llama_tokens cont;
                    if (lookup_find(*dparams.at(seq_id).prompt, dparams.at(seq_id).id_last, id, std::min(lk_max, (int32_t) params.n_max), cont)) {
                        lk_hits++;
                        auto & res = *dparams.at(seq_id).result;
                        res.assign(cont.begin(), cont.end());
                        drafting[seq_id] = false;
                        n_drafting--;
                        if (lk_rounds % 200 == 0) {
                            LOG_INF("%s: lookup hits %llu / %llu rounds\n", __func__, (unsigned long long) lk_hits, (unsigned long long) lk_rounds);
                        }
                        continue;
                    }
                }

                if (sr.enabled) {
                    const int   k   = (int) dparams.at(seq_id).result->size() + 1;
                    const float p1  = cur_p->data[0].p;
                    const float lm  = cur_p->size > 1 ? cur_p->data[0].logit - cur_p->data[1].logit : 99.0f;
                    const int   pr  = dparams.at(seq_id).pos0 - sr.first_pos;
                    const float qk  = sr.q(true, k, p1, lm, sr_minlg[seq_id], pr);
                    if (k > sr.dmin && sr.value(k, sr_P[seq_id], qk, true) <= 0.0f && !sr.explore_now()) {
                        sr.n_stop_post++;
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                    sr_P[seq_id] *= qk;
                    sr_minlg[seq_id] = k == 1 ? stop_rule::lg(p1) : std::min(sr_minlg[seq_id], stop_rule::lg(p1));
                    sr_lastp[seq_id] = p1; sr_lastlm[seq_id] = lm;
                }

                // EV planner: include this token only if it improves expected tokens per round time
                if (ev.enabled) {
                    const int   k     = (int) dparams.at(seq_id).result->size();   // tokens included so far
                    const int   steps = i + 1;                                     // draft steps spent
                    const float a     = ev.calib(cur_p->data[0].p);
                    const float P1    = ev_P[seq_id]*a;
                    const float E1    = ev_E[seq_id] + P1;
                    if (ev.rate(E1, k + 1, steps) <= ev.rate(ev_E[seq_id], k, steps)) {
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                    ev_P[seq_id] = P1;
                    ev_E[seq_id] = E1;
                    ev_last_p[seq_id].push_back(cur_p->data[0].p);
                    // stop early when even a certain next token could not pay for another step
                    if (ev.rate(E1 + P1, k + 2, steps + 1) <= ev.rate(E1, k + 1, steps)) {
                        common_sampler_accept(smpl, id, true);
                        dparams.at(seq_id).result->push_back(id);
                        if (dparams.at(seq_id).result_q) {
                            dparams.at(seq_id).result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                        }
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (sr.enabled) {
                    sr_n[seq_id] = (int) result.size();
                }
                if ((mtp_depth > 0 ? std::min(params.n_max, mtp_depth) : params.n_max) <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (sr.enabled && (int) result.size() >= sr.dmin) {
                    const int   k  = (int) result.size() + 1;   // the step being decided
                    const int   pr = dp.pos0 - sr.first_pos;
                    const float qp = sr.q(false, k, sr_lastp[seq_id], sr_lastlm[seq_id], sr_minlg[seq_id], pr);
                    if (sr.value(k, sr_P[seq_id], qp, false) <= 0.0f && !sr.explore_now()) {
                        sr.n_stop_pre++;
                        drafting[seq_id] = false;
                        n_drafting--;
                        continue;
                    }
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    const float * h_next = h_row;
                    if (use_adapter) {
                        adapter.apply(h_row, h_adapt[seq_id].data());
                        h_next = h_adapt[seq_id].data();
                    }
                    batch.set_embd_state(idx, { h_next, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        if (merge && def_valid[seq_id]) {
            def_nacc[seq_id] = n_accepted;
        }

        if (dctl.enabled) {
            dctl.last_acc = n_accepted;
        }
        if (pa.enabled) {
            pa.last_acc = n_accepted;
        }
        if (sr.enabled) {
            const int n = sr_n[seq_id];
            const int tried = std::min<int>(n, n_accepted + 1);
            for (int k = 1; k <= tried && k < 18; ++k) {
                sr.ema[k] = 0.9f*sr.ema[k] + 0.1f*(k <= (int) n_accepted ? 1.0f : 0.0f);
            }
            sr.last_acc = n_accepted;
            sr.last_n   = n;
            sr.rounds++; sr.n_drafted += n;
            if (sr.rounds % 200 == 0) {
                LOG_INF("%s: stop rule rounds %llu, drafts/round %.2f, stops post %llu pre %llu, lam %.4f, tv1-8 %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f\n", __func__,
                        (unsigned long long) sr.rounds, (double) sr.n_drafted/sr.rounds,
                        (unsigned long long) sr.n_stop_post, (unsigned long long) sr.n_stop_pre, sr.lam,
                        sr.tv[1], sr.tv[2], sr.tv[3], sr.tv[4], sr.tv[5], sr.tv[6], sr.tv[7], sr.tv[8]);
            }
        }
        if (dctl.enabled && dctl.last_depth > 0) {
            // positions 1..min(depth, n_accepted+1) were tried; the first n_accepted succeeded
            const int tried = std::min<int>(dctl.last_depth, n_accepted + 1);
            for (int k = 1; k <= tried; ++k) {
                const float hit = k <= (int) n_accepted ? 1.0f : 0.0f;
                dctl.a[k] = 0.9f*dctl.a[k] + 0.1f*hit;
                // bayes: decayed counts so the estimate follows the text (effective window ~30 trials)
                dctl.bn[k] = 0.97f*dctl.bn[k] + 1.0f;
                dctl.bs[k] = 0.97f*dctl.bs[k] + hit;
            }
            if (++dctl.rounds % 100 == 0) {
                LOG_INF("%s: depth ctl rounds %llu depth %d a1..4 %.2f %.2f %.2f %.2f T(d) %.1f ms\n", __func__,
                        (unsigned long long) dctl.rounds, dctl.depth, dctl.a[1], dctl.a[2], dctl.a[3], dctl.a[4], dctl.T(dctl.depth));
            }
        }

        if (lk_mode == 2 && lk_last[seq_id] > 0) {
            const int32_t L = lk_last[seq_id];
            lk2_rounds++;
            lk2_drafted  += L;
            lk2_accepted += n_accepted;
            if (n_accepted >= L) {
                lk_len = std::min<int32_t>(lk_len*2, params.n_max);
            } else if (4*n_accepted < L) {
                lk_len = std::max<int32_t>(8, lk_len/2);
            }
            if (lk2_rounds % 50 == 0) {
                LOG_INF("%s: lookup v2 rounds %llu, drafted %llu, accepted %llu, len %d\n", __func__,
                        (unsigned long long) lk2_rounds, (unsigned long long) lk2_drafted, (unsigned long long) lk2_accepted, lk_len);
            }
            lk_last[seq_id] = 0;
        }

        if (ev.enabled && !ev_last_p[seq_id].empty()) {
            // calibration: every drafted token up to and including the first rejection was "tried"
            const auto & lp = ev_last_p[seq_id];
            for (int j = 0; j < (int) lp.size() && j <= (int) n_accepted; ++j) {
                const int b = ev_planner::bucket(lp[j]);
                ev.acc_n[b] += 1.0f;
                if (j < (int) n_accepted) {
                    ev.acc_k[b] += 1.0f;
                }
            }
            ev.rounds++;
            ev.sum_accepted += n_accepted;
            ev.sum_drafted  += lp.size();
            if (ev.rounds % 200 == 0) {
                LOG_INF("%s: EV rounds %llu, mean drafted %.2f, mean accepted %.2f\n", __func__,
                        (unsigned long long) ev.rounds, ev.sum_drafted/ev.rounds, ev.sum_accepted/ev.rounds);
            }
            ev_last_p[seq_id].clear();
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    bool save_dynamic;
    bool save_static;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft,
            const std::string & path_static,
            const std::string & path_dynamic,
            bool save_dynamic,
            bool save_static)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
        , save_dynamic(save_dynamic)
        , save_static(save_static)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                path_static.empty() ? "none" : path_static.c_str(),
                path_dynamic.empty() ? "none" : path_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!path_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(path_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (...) {
                SPC_ERR("failed to open static lookup cache: %s", path_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!path_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(path_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (...) {
                SPC_ERR("failed to open dynamic lookup cache: %s", path_dynamic.c_str());
                GGML_ABORT("Couldn't read dynamic lookup cache");
            }
        }
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        if (sinfo.cache_size < prompt.size() + 1) {
            llama_tokens tokens_new;
            tokens_new.reserve(prompt.size() + 1 - sinfo.cache_size);
            for (size_t j = sinfo.cache_size; j < prompt.size(); ++j) {
                tokens_new.push_back(prompt[j]);
            }
            tokens_new.push_back(dparams.id_last); // add the last token

            // Update context ngram cache with new dparams.prompt:
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    tokens_new, tokens_new.size(), false);
            sinfo.cache_size = prompt.size() + 1;
        }

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static common_speculative_impl_ngram_cache create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq,
        const std::string & path_static,
        const std::string & path_dynamic) {
    uint16_t n_draft = 8; // TODO get from config?

    // TODO bool param in common/common.h to set save_static/save_dynamic?
    bool save_static = false;
    bool save_dynamic = false;

    common_speculative_impl_ngram_cache state(config.params, n_seq, n_draft, path_static, path_dynamic, save_static, save_dynamic);

    return state;
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:  return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:  return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:  return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:  return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram-cache";
        default:                                    return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // the Markov head distinguishes draft-dspark from draft-dflash
    const auto type = gguf_find_tensor(gguf_ctx.get(), "markov_w1.weight") >= 0
                    ? COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK
                    : COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }
    if (spec_mtp || has_draft) {
        cparams.moe_cache_size = 0;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    // fork: LLAMA_SPEC_DRAFT_UBATCH —— draft context 的 compute buffer 与它的 n_ubatch 成正比。
    // draft 参数是从主参数派生的（common_base_params_to_speculative 里 common_params result = params），
    // 所以它继承了主模型的 n_ubatch=16384，reserve pp buffer 要 16 GiB，16 GB 卡上直接 OOM。
    // DFlash 的 injection 和 MTP 的 catch-up 都是按 n_ubatch 分块跑的，小一点只是分更多批。
    if (const char * ub = getenv("LLAMA_SPEC_DRAFT_UBATCH")) {
        const uint32_t v = (uint32_t) atoi(ub);
        if (v > 0) {
            cparams.n_ubatch = v;
            if (cparams.n_batch < v) {
                cparams.n_batch = v;
            }
            LOG_INF("%s: draft context n_ubatch = %u (LLAMA_SPEC_DRAFT_UBATCH)\n", __func__, v);
        }
    }

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        const char * sh_env = getenv("LLAMA_MTP_SHARE_HEAD");
        const bool share_head = model_tgt != nullptr && (sh_env ? atoi(sh_env) != 0 : spec_mtp);
        std::vector<llama_model_tensor_buft_override> tbo;
        if (share_head && mparams.n_gpu_layers != 0) {
            if (mparams.tensor_buft_overrides) {
                for (const auto * p = mparams.tensor_buft_overrides; p->pattern != nullptr; ++p) {
                    tbo.push_back(*p);
                }
            }
            tbo.push_back({ "^output\\.weight$", ggml_backend_cpu_buffer_type() });
            tbo.push_back({ nullptr, nullptr });
            mparams.tensor_buft_overrides = tbo.data();
        }

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);
        // fork: the draft head shares the target's before the draft context builds any graph (LLAMA_MTP_SHARE_HEAD)
        if (share_head) {
            const bool ok = llama_model_share_output(model_dft, model_tgt);
            LOG_WRN("%s: MTP draft head %s\n", __func__, ok ? "shared with the target (LLAMA_MTP_SHARE_HEAD)" : "NOT shared (shapes, scales or placement differ)");
        }

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 11);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,    params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(
                        config.params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                auto state = create_state_ngram_cache(
                        config, n_seq,
                        params.ngram_cache.lookup_cache_static,
                        params.ngram_cache.lookup_cache_dynamic);
                impls.push_back(std::make_unique<common_speculative_impl_ngram_cache>(state));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

void common_speculative_draft(common_speculative * spec) {
    LLAMA_NVTX_RANGE("spec-draft");
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    LLAMA_NVTX_RANGE("spec-accept", (int) n_accepted);
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
