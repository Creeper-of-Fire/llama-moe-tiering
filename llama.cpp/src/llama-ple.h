#pragma once

#include "llama-batch.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

struct ggml_tensor;
struct llama_hparams;
class  llama_model;

// fork: the PLE n-gram table is a 20 GiB file that is read lazily from the SSD, and the rows of one
// ubatch are scattered over all of it, so gathering them costs 180-340 ms of host time (about 70 ms
// of it is the dequantization, the rest is the page-in). that work only depends on the token ids,
// but the scheduler runs it as the first split of the graph, between two ubatches, with the GPU
// idle. these helpers prepare it on a worker thread one ubatch ahead instead.

// the rows of the PLE table for one ubatch
struct llama_ple_plan {
    std::vector<int32_t> idx;   // [ple_n_heads * n_tokens]
    std::vector<float>   embd;  // [ple_head_dim * ple_n_heads * n_tokens]
};

// the n-gram hash of the reference:
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// prev holds the ple_ngram_size - 1 predecessors of every token, oldest first
void llama_ple_hash(const llama_hparams & hparams, const llama_ubatch * ubatch, const llama_token * prev, int32_t * idx);

// fork: 单个 token 的行号。批量版与 MTP 预读版共用这一份，保证两边算出来的行号一定一致。
// ctx 是 n_gram 长的工作区，idx 写 n_heads 项；prev 是 oldest-first 的前驱
void llama_ple_hash_one(const llama_hparams & hparams, llama_token tok, const llama_token * prev, int64_t * ctx, int32_t * idx);

// fork: MTP 预读——为候选 token 提前提交 PLE 行的 IO，提交后立即返回。
// 只在 decode 直读档有意义：prefill 一次提交整批，不需要预测
void llama_ple_prefetch(const llama_model & model, llama_token tok, const llama_token * prev);

// gather and dequantize the rows of a host table into f32, one row after the other.
// when model.ple_direct is set the rows are read straight from the file with concurrent unbuffered
// I/O instead of being gathered from the mmap'd pages
void llama_ple_gather(const llama_model & model, const ggml_tensor * table, const int32_t * idx, size_t n_rows, float * dst, int64_t n_tokens, const llama_token * tokens);

class llama_ple_lookahead {
public:
    explicit llama_ple_lookahead(const llama_model & model);
    ~llama_ple_lookahead();

    llama_ple_lookahead(const llama_ple_lookahead &) = delete;
    llama_ple_lookahead & operator=(const llama_ple_lookahead &) = delete;

    // start preparing the rows of this ubatch on the worker; prev holds the predecessors of its
    // tokens. waits for a job that is still running, so the worker never sees two jobs at once.
    void submit(const llama_ubatch * ubatch, std::vector<llama_token> prev);

    // the rows prepared for this ubatch, waits for the worker; nullptr when nothing was prepared
    // for it. the returned pointer stays valid until the next submit().
    const llama_ple_plan * take(const llama_ubatch * ubatch);

    // drop a pending or finished job; the worker must not keep a ubatch of a batch that is gone
    void clear();

private:
    void run();

    const llama_model & model;

    std::mutex              mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;

    std::thread thread;
    bool        stop = false;

    const llama_ubatch *     job_ubatch = nullptr;
    std::vector<llama_token> job_prev;
    bool                     job_pending = false;

    // one buffer, filled in place: the worker only ever has one job, submit() waits for it, and
    // take() hands the rows out and the caller uploads them before the next submit(), so no 128 MiB
    // buffer is allocated per ubatch and there is no second one to keep around
    llama_ple_plan       plan;
    const llama_ubatch * plan_ubatch = nullptr;
    bool                 plan_ready  = false;
};
