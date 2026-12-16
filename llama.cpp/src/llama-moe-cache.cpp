#include "llama-moe-cache.h"

// fork: GPU 侧 fetch op 耗时的累加器读取（定义在 moe-fetch.cu，用 extern "C" 避免改 ggml-cuda.h）。
//   只在 LLAMA_MOE_FWD_PROF 开启时调用，且调用点已经同步过、不在 CUDA graph capture 内。
extern "C" void ggml_cuda_moe_fetch_gpu_stats(int64_t * ns, int64_t * n, int64_t * layer_ns, int64_t * layer_n);

#include <chrono>
#include <cstdlib>

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

// fork: 锁页预算的自定义 buffer type 需要 ggml_backend_buffer_type 的完整定义，公共头 ggml-backend.h
// 里只有前向声明。llama 的 include 路径里没有 ggml/src，所以用相对路径直接包含 ggml 的内部头。
#include "../ggml/src/ggml-backend-impl.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <immintrin.h>
#include <cmath>
#include <string>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cstdarg>
#include <set>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {


// --- AVX2 down kernels for the CPU help (x86-64 only; checked at run time) ---
#define MOE_CPU_X86 1
#include <intrin.h>
static bool moe_cpu_has_avx2() {
    static const bool ok = [] {
        int r[4];
        __cpuid(r, 0);
        if (r[0] < 7) return false;
        __cpuidex(r, 7, 0);
        const bool avx2 = (r[1] >> 5) & 1;
        __cpuid(r, 1);
        const bool f16c = (r[2] >> 29) & 1, fma = (r[2] >> 12) & 1;
        return avx2 && f16c && fma;
    }();
    return ok;
}

struct moe_bq8 { uint16_t d; int8_t  qs[32]; };   // block_q8_0
struct moe_bq2 { uint16_t d; uint8_t qs[16]; };   // block_q2_0 (64 weights, 2 bits, value q - 1)
struct moe_bi4 { uint16_t d; uint8_t qs[16]; };   // block_iq4_nl (32 weights)
static_assert(sizeof(moe_bq8) == 34 && sizeof(moe_bq2) == 18 && sizeof(moe_bi4) == 18, "block layouts");

#define MOE_AVX2

static inline MOE_AVX2 float moe_hsum8(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a);
}

// rows [r0, r1) of a Q2_0 matrix (nb1 bytes per row, nblk blocks of 64) times T Q8_0 vectors y[t] (2*nblk blocks each);
// yd[t][b] = scale of y block b, ys[t][b] = sum of its quants (the "-1" of every weight); out[t][r]
static MOE_AVX2 void moe_down_q2_0(const uint8_t * w, size_t nb1, int64_t r0, int64_t r1, int nblk, int T,
        const moe_bq8 * const * y, const float * const * yd, const int * const * ys, float * const * out) {
    const __m256i idx0 = _mm256_setr_epi8(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3, 4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7);
    const __m256i idx1 = _mm256_add_epi8(idx0, _mm256_set1_epi8(8));
    const __m256i M0 = _mm256_set1_epi32(0x00000003), M1 = _mm256_set1_epi32(0x00000300);
    const __m256i M2 = _mm256_set1_epi32(0x00030000), M3 = _mm256_set1_epi32(0x03000000);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int64_t r = r0; r < r1; ++r) {
        const moe_bq2 * x = (const moe_bq2 *) (w + r*nb1);
        __m256 acc[8];
        float corr[8];
        for (int t = 0; t < T; ++t) { acc[t] = _mm256_setzero_ps(); corr[t] = 0.0f; }
        for (int b = 0; b < nblk; ++b) {
            const __m256i qq = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) x[b].qs));
            __m256i dk[2];
            for (int k = 0; k < 2; ++k) {
                const __m256i rep = _mm256_shuffle_epi8(qq, k ? idx1 : idx0);
                dk[k] = _mm256_or_si256(
                        _mm256_or_si256(_mm256_and_si256(rep, M0), _mm256_and_si256(_mm256_srli_epi32(rep, 2), M1)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(rep, 4), M2), _mm256_and_si256(_mm256_srli_epi32(rep, 6), M3)));
            }
            const float d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x[b].d)));
            for (int t = 0; t < T; ++t) {
                const moe_bq8 * yb = y[t] + 2*b;
                const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(dk[0], _mm256_loadu_si256((const __m256i *) yb[0].qs)), ones);
                const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(dk[1], _mm256_loadu_si256((const __m256i *) yb[1].qs)), ones);
                const float s0 = d0*yd[t][2*b], s1 = d0*yd[t][2*b + 1];
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(s0), _mm256_cvtepi32_ps(p0), acc[t]);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(s1), _mm256_cvtepi32_ps(p1), acc[t]);
                corr[t] -= s0*(float) ys[t][2*b] + s1*(float) ys[t][2*b + 1];
            }
        }
        for (int t = 0; t < T; ++t) {
            out[t][r] = moe_hsum8(acc[t]) + corr[t];
        }
    }
}

// rows [r0, r1) of an IQ4_NL matrix (nblk blocks of 32) times T Q8_0 vectors
static MOE_AVX2 void moe_down_iq4_nl(const uint8_t * w, size_t nb1, int64_t r0, int64_t r1, int nblk, int T,
        const moe_bq8 * const * y, const float * const * yd, float * const * out) {
    static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    const __m128i values128 = _mm_loadu_si128((const __m128i *) kv);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int64_t r = r0; r < r1; ++r) {
        const moe_bi4 * x = (const moe_bi4 *) (w + r*nb1);
        __m256 acc[8];
        for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();
        for (int b = 0; b < nblk; ++b) {
            const __m128i q4 = _mm_loadu_si128((const __m128i *) x[b].qs);
            const __m256i v = _mm256_set_m128i(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4, 4), m4b)),
                                               _mm_shuffle_epi8(values128, _mm_and_si128(q4, m4b)));
            const __m256i av = _mm256_sign_epi8(v, v);
            const float d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x[b].d)));
            for (int t = 0; t < T; ++t) {
                const __m256i yv = _mm256_loadu_si256((const __m256i *) y[t][b].qs);
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(av, _mm256_sign_epi8(yv, v)), ones);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0*yd[t][b]), _mm256_cvtepi32_ps(p), acc[t]);
            }
        }
        for (int t = 0; t < T; ++t) {
            out[t][r] = moe_hsum8(acc[t]);
        }
    }
}

// CPU help (LLAMA_MOE_CPU=1): computes the experts the GPU left to the CPU (see ggml_moe_fetch_set_cpu in ggml.h).
// One master thread watches the bell of the box; the master and its helpers split the rows of the gate/up and down matrices of the
// jobs' experts. Weights are read from the (page-locked) host experts with the CPU backend's dot products, the activations are
// quantized to each type's dot-product type like the CPU backend does. While forwards keep coming the threads spin; after a quiet
// period they sleep until the next forward begins.
struct moe_cpu_layer {
    bool ok = false;
    const uint8_t * w[3] = {};  // gate, up, down
    size_t nb1[3] = {}, nb2[3] = {};
    ggml_type type[3] = {};
    int64_t n_embd = 0, n_ff = 0;
};

struct moe_cpu_worker {
    ggml_moe_cpu_box * box = nullptr;
    std::vector<moe_cpu_layer> layers;
    int n_threads = 8;
    int64_t idle_us = 200000;
    std::vector<int> cpus; // logical CPUs to pin the threads to (LLAMA_MOE_CPU_AFFINITY), empty: no pinning

    // fork: per-expert host 指针表（与 impl 的 h_ptr 同一张，布局 [(il*n_expert + e)*stride + w]）。
    //   第 e 个专家的地址改查这张表，不再假设一层的专家在主机内存里连续。~impl 在成员析构之前就
    //   停掉了 worker 线程，所以线程读表期间表一定有效。
    const uint8_t * const * h_ptr     = nullptr;
    int32_t                h_ptr_stride    = 0;
    int32_t                h_n_expert  = 0;

    std::vector<std::thread> threads;
    std::atomic<bool> quit{false};
    std::atomic<int64_t> active_until{0};
    std::mutex mtx;
    std::condition_variable cv;

    // parallel section
    std::atomic<uint32_t> gen{0};
    std::atomic<int> next{0};
    std::atomic<int> busy{0};
    int n_items = 0;
    std::function<void(int)> item;

    // per request
    struct expert_jobs { int e; int n; int j[GGML_MOE_CPU_MAX_JOBS]; };
    std::vector<expert_jobs> ex;
    std::vector<uint8_t> xq[2];    // quantized x per token, gate/up dot types
    std::vector<float> gu;         // [n_jobs][2][n_ff]
    std::vector<uint8_t> hq;       // [n_jobs] quantized activations for down
    std::vector<float> hyd;        // [n_jobs][n_ff/32] scales of hq's blocks (own down kernels)
    std::vector<int>   hys;        // [n_jobs][n_ff/32] sums of hq's quants
    size_t xq_row[2] = {0, 0}, hq_row = 0;

    // stats
    std::atomic<uint64_t> st_req{0}, st_jobs{0}, st_us{0}, st_max_us{0};
    std::atomic<uint64_t> st_t[4] = {}; // us: quantize x, gate/up, swiglu, down

    // fork: (il, e, m) 的 host 指针，查不到退回 L.w[m] + e*L.nb2[m]（与改动前逐字节恒等）
    //   注意这条路径有和 moe_box_worker 一样的竞争：h_ptr 指向外层的 host_ptr 表，主线程的 begin_forward
    //   会改那张表，而写回 DMA 是异步的 —— 这里的读可能拿到已经释放 / 被别的专家的写回覆盖的 slot。
    //   box 路径已经改成一律从 GGUF 读（见 moe_box_worker::process）；这个 worker 只在 LLAMA_MOE_CPU=1 时
    //   启用（那条 lane 已被否决，默认关闭），所以当前不受影响，但要启用它得先给 slot 加 in-flight 引用。
    const uint8_t * expert_w(int il, int e, int m, const moe_cpu_layer & L) const {
        if (h_ptr && il >= 0 && e >= 0 && e < h_n_expert && m >= 0 && m < h_ptr_stride) {
            const uint8_t * p = h_ptr[((size_t) il*h_n_expert + (size_t) e)*h_ptr_stride + (size_t) m];
            if (p) {
                return p;
            }
        }
        return L.w[m] + (size_t) e*L.nb2[m];
    }

    static int64_t now_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static void relax() {
        _mm_pause();
    }

    void start() {
        for (int t = 0; t < n_threads; ++t) {
            threads.emplace_back([this, t] {
                if (!cpus.empty()) {
                    pin(cpus[t % cpus.size()]);
                }
                t == 0 ? master() : helper();
            });
        }
    }

    static void pin(int cpu) {
        SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu);
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }

    void stop() {
        quit = true;
        {
            std::lock_guard<std::mutex> lk(mtx);
        }
        cv.notify_all();
        for (auto & th : threads) {
            th.join();
        }
        threads.clear();
    }

    // a forward begins: wake up and stay awake for idle_us
    void wake() {
        const int64_t until = now_us() + idle_us;
        if (active_until.exchange(until) < now_us()) {
            std::lock_guard<std::mutex> lk(mtx);
            cv.notify_all();
        } else {
            cv.notify_all();
        }
    }

    bool awake() const {
        return now_us() < active_until.load(std::memory_order_relaxed);
    }

    void sleep_until_awake() {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait_for(lk, std::chrono::milliseconds(100), [this] { return quit.load() || awake(); });
    }

    void run_parallel(int n, std::function<void(int)> fn) {
        item    = std::move(fn);
        n_items = n;
        next.store(0, std::memory_order_relaxed);
        busy.store(n_threads - 1, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n_items; ) {
            item(i);
        }
        while (busy.load(std::memory_order_acquire) > 0) {
            relax();
        }
    }

    void helper() {
        uint32_t seen = gen.load();
        while (!quit) {
            const uint32_t g = gen.load(std::memory_order_acquire);
            if (g == seen) {
                if (awake()) {
                    relax();
                } else {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return quit.load() || awake() || gen.load() != seen; });
                }
                continue;
            }
            seen = g;
            for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n_items; ) {
                item(i);
            }
            busy.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    void master() {
        volatile ggml_moe_cpu_box * b = box;
        uint32_t last = b->req;
        while (!quit) {
            const uint32_t r = b->req;
            if (r == last) {
                if (awake()) {
                    relax();
                } else {
                    sleep_until_awake();
                }
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const int64_t t0 = now_us();
            static const bool noop = getenv("LLAMA_MOE_CPU_NOOP") != nullptr; // measurement only: wrong outputs
            if (!noop) {
                process();
            }
            std::atomic_thread_fence(std::memory_order_release);
            b->ack = r;
            last   = r;
            const uint64_t us = (uint64_t) (now_us() - t0);
            st_req++;
            st_us += us;
            if (us > st_max_us) {
                st_max_us = us;
            }
            active_until.store(std::max(active_until.load(), now_us() + idle_us));
        }
    }

    void process() {
        const int il     = box->il;
        const int n_jobs = std::min(box->n_jobs, GGML_MOE_CPU_MAX_JOBS);
        const int n_used = box->n_used;
        const int n_tok  = box->n_tok;
        if (il < 0 || il >= (int) layers.size() || !layers[il].ok || n_jobs <= 0 || n_used <= 0 || n_tok <= 0) {
            return;
        }
        const moe_cpu_layer & L = layers[il];
        const int64_t n_embd = L.n_embd, n_ff = L.n_ff;
        static const bool dbg = getenv("LLAMA_MOE_CPU_DEBUG") != nullptr;
        if (dbg) {
            fprintf(stderr, "moe_cpu: req %u il %d n_tok %d n_used %d n_jobs %d n_embd %d:", box->req, il, n_tok, n_used, n_jobs, box->n_embd);
            for (int j = 0; j < n_jobs; ++j) {
                fprintf(stderr, " %d:%d", box->job_i[j], box->job_e[j]);
            }
            fprintf(stderr, "\n");
            fflush(stderr);
        }
        for (int j = 0; j < n_jobs; ++j) {
            if (box->job_i[j] < 0 || box->job_i[j] >= n_used*n_tok || box->job_e[j] < 0 || box->job_e[j] >= 4096) {
                fprintf(stderr, "moe_cpu: bad job %d: %d %d\n", j, box->job_i[j], box->job_e[j]);
                fflush(stderr);
                return;
            }
        }
        GGML_ASSERT(box->n_embd == n_embd);
        st_jobs += n_jobs;

        const float * x = (const float *) ((const char *) box + GGML_MOE_CPU_HDR);
        float       * d = (float *) ((char *) box + GGML_MOE_CPU_HDR) + (size_t) GGML_MOE_CPU_MAX_TOK*n_embd;

        // jobs by expert
        ex.clear();
        for (int j = 0; j < n_jobs; ++j) {
            const int e = box->job_e[j];
            auto it = std::find_if(ex.begin(), ex.end(), [e](const expert_jobs & g) { return g.e == e; });
            if (it == ex.end()) {
                ex.emplace_back();
                it = ex.end() - 1;
                it->e = e;
                it->n = 0;
            }
            it->j[it->n++] = j;
        }

        int64_t tp = now_us();
        auto lap = [&](int k) { const int64_t t = now_us(); st_t[k] += (uint64_t) (t - tp); tp = t; };
        // x of the tokens, quantized for gate and up
        for (int m = 0; m < 2; ++m) {
            const ggml_type vt = ggml_get_type_traits_cpu(L.type[m])->vec_dot_type;
            xq_row[m] = ggml_row_size(vt, n_embd);
            xq[m].resize(xq_row[m]*n_tok);
            for (int t = 0; t < n_tok; ++t) {
                ggml_get_type_traits_cpu(vt)->from_float(x + (size_t) t*n_embd, xq[m].data() + xq_row[m]*t, n_embd);
            }
        }
        gu.resize((size_t) n_jobs*2*n_ff);
        lap(0);

        // gate and up: items are (expert, matrix, block of rows)
        const int RB = 32;
        const int nb_ff = (int) ((n_ff + RB - 1)/RB);
        run_parallel((int) ex.size()*2*nb_ff, [&](int it) {
            const int g  = it / (2*nb_ff);
            const int m  = (it / nb_ff) % 2;
            const int rb = it % nb_ff;
            const expert_jobs & E = ex[g];
            const auto vec_dot = ggml_get_type_traits_cpu(L.type[m])->vec_dot;
            const uint8_t * w = expert_w(il, E.e, m, L);
            for (int64_t r = (int64_t) rb*RB; r < std::min<int64_t>(n_ff, (int64_t) (rb + 1)*RB); ++r) {
                for (int q = 0; q < E.n; ++q) {
                    const int j = E.j[q];
                    const int t = box->job_i[j] / n_used;
                    float s;
                    vec_dot((int) n_embd, &s, 0, w + r*L.nb1[m], 0, xq[m].data() + xq_row[m]*t, 0, 1);
                    gu[((size_t) j*2 + m)*n_ff + r] = s;
                }
            }
        });

        lap(1);
        // swiglu, quantized for down
        const ggml_type vtd = ggml_get_type_traits_cpu(L.type[2])->vec_dot_type;
        hq_row = ggml_row_size(vtd, n_ff);
        hq.resize(hq_row*n_jobs);
        std::vector<float> h(n_ff);
        for (int j = 0; j < n_jobs; ++j) {
            const float * gg = &gu[((size_t) j*2 + 0)*n_ff];
            const float * uu = &gu[((size_t) j*2 + 1)*n_ff];
            for (int64_t r = 0; r < n_ff; ++r) {
                h[r] = gg[r]/(1.0f + expf(-gg[r]))*uu[r];
            }
            ggml_get_type_traits_cpu(vtd)->from_float(h.data(), hq.data() + hq_row*j, n_ff);
        }

        lap(2);
        // down: items are (expert, block of rows), written to the box
        const int RD = 64;
        const int nb_e = (int) ((n_embd + RD - 1)/RD);
#ifdef MOE_CPU_X86
        // our AVX2 kernels: every weight block decoded once per row for all the tokens of the expert
        static const bool own_down = moe_cpu_has_avx2() && !(getenv("LLAMA_MOE_CPU_GGML_DOWN") && atoi(getenv("LLAMA_MOE_CPU_GGML_DOWN")) != 0);
        const bool q2 = L.type[2] == GGML_TYPE_Q2_0, i4 = L.type[2] == GGML_TYPE_IQ4_NL;
        if (own_down && vtd == GGML_TYPE_Q8_0 && (q2 || i4) && n_ff % 64 == 0) {
            const int nq8 = (int) (n_ff/32);
            hyd.resize((size_t) n_jobs*nq8);
            hys.resize((size_t) n_jobs*nq8);
            for (int j = 0; j < n_jobs; ++j) {
                const moe_bq8 * yb = (const moe_bq8 *) (hq.data() + hq_row*j);
                for (int b = 0; b < nq8; ++b) {
                    hyd[(size_t) j*nq8 + b] = ggml_fp16_to_fp32(yb[b].d);
                    int s = 0;
                    for (int q = 0; q < 32; ++q) s += yb[b].qs[q];
                    hys[(size_t) j*nq8 + b] = s;
                }
            }
            run_parallel((int) ex.size()*nb_e, [&](int it) {
                const int g  = it / nb_e;
                const int rb = it % nb_e;
                const expert_jobs & E = ex[g];
                const uint8_t * w = expert_w(il, E.e, 2, L);
                const int64_t r0 = (int64_t) rb*RD, r1 = std::min<int64_t>(n_embd, (int64_t) (rb + 1)*RD);
                for (int q0 = 0; q0 < E.n; q0 += 8) {
                    const int T = std::min(8, E.n - q0);
                    const moe_bq8 * yy[8]; const float * yd[8]; const int * ys[8]; float * oo[8];
                    for (int t = 0; t < T; ++t) {
                        const int j = E.j[q0 + t];
                        yy[t] = (const moe_bq8 *) (hq.data() + hq_row*j);
                        yd[t] = &hyd[(size_t) j*nq8];
                        ys[t] = &hys[(size_t) j*nq8];
                        oo[t] = d + (size_t) j*n_embd;
                    }
                    if (q2) {
                        moe_down_q2_0(w, L.nb1[2], r0, r1, (int) (n_ff/64), T, yy, yd, ys, oo);
                    } else {
                        moe_down_iq4_nl(w, L.nb1[2], r0, r1, (int) (n_ff/32), T, yy, yd, oo);
                    }
                }
            });
            lap(3);
            return;
        }
#endif
        run_parallel((int) ex.size()*nb_e, [&](int it) {
            const int g  = it / nb_e;
            const int rb = it % nb_e;
            const expert_jobs & E = ex[g];
            const auto vec_dot = ggml_get_type_traits_cpu(L.type[2])->vec_dot;
            const uint8_t * w = expert_w(il, E.e, 2, L);
            for (int64_t r = (int64_t) rb*RD; r < std::min<int64_t>(n_embd, (int64_t) (rb + 1)*RD); ++r) {
                for (int q = 0; q < E.n; ++q) {
                    const int j = E.j[q];
                    float s;
                    vec_dot((int) n_ff, &s, 0, w + r*L.nb1[2], 0, hq.data() + hq_row*j, 0, 1);
                    d[(size_t) j*n_embd + r] = s;
                }
            }
        });
        lap(3);
    }
};

// fork: box 路径的 CPU worker：把 GPU 端地址表为 0 的专家（L3 pageable / L4 GGUF）搬进 staging。
//   握手协议与 moe_cpu_worker 完全一样（轮询 box->req，处理完写 box->ack），但做的事完全不同：这里不计算
//   专家，只做 memcpy —— GPU 侧 k_moe_box_wait 在 copy kernel 之前自旋等这个 ack。
//   一个 job = 一个 (层, 专家) -> 一个 staging slot：job_i[j] 是 staging slot，job_e[j] 是专家号。
//   staging 的一个 slot 归一个 job 独占，memcpy 与 GPU 的零拷贝读之间由 ack 排序，不需要额外同步。
struct moe_box_worker {
    ggml_moe_cpu_box * box = nullptr;
    uint8_t  * stage      = nullptr; // staging 的 host 基址（page-locked）
    size_t     slot_bytes = 0;       // 单个 staging slot 的字节数（单专家最大字节）
    int32_t    cap        = 0;       // staging 容量（专家个数）

    const uint8_t * const * h_ptr = nullptr; // per-expert host 指针表，nullptr 项 = 不在 host（L4）
    // fork: in-flight 引用 [n_layer*h_n_expert]。worker 读 host 内存期间置 1，主线程要改 host_ptr[key]
    //   （clear_home / set_home_slot）或把该 key 的 host slot 释放回空闲栈（slot_release，之后可能被
    //   写回 DMA 覆盖）时必须等它清零 —— 否则 worker 的 memcpy 会读到别的专家的数据。
    //   这个保护就是 c58e41b 用「一律读 GGUF」绕过去的那个竞争：读磁盘每专家 805~827 us，而数据就在
    //   锁页内存里（零拷贝读 92 us）。
    std::atomic<uint8_t> * inflight = nullptr;
    int32_t h_ptr_stride = 0;
    int32_t h_n_expert   = 0;

    int32_t n_layer = 0;
    int32_t stride  = 0;
    std::vector<int32_t> n_w;       // [n_layer] 该层的专家张量数
    std::vector<size_t>  w_size;    // [n_layer*stride] 第 w 个张量的单专家字节数
    // fork: staging 的布局是「每个专家张量一个区，区内 cap 个 slot」，与层无关 —— 各层张量大小不同，
    //   按 slot 连续排的话第 w 个张量在 slot 里的偏移是 per-layer 的，GPU 侧那张全局地址表装不下。
    std::vector<size_t>  area_off;  // [stride] 第 w 个张量的区在 staging 里的字节偏移
    std::vector<size_t>  max_size;  // [stride] 第 w 个张量单专家字节数的最大值（区里每个 slot 的步长）

    llama_moe_cache * owner = nullptr; // L4 读入（l4_read）

    std::thread th;
    std::atomic<bool> quit{false};
    std::mutex mtx;
    std::condition_variable cv;
    std::atomic<int64_t> active_until{0};
    int64_t idle_us = 200000;

    // stats
    std::atomic<uint64_t> st_req{0}, st_jobs{0}, st_us{0}, st_max_us{0}, st_l4{0};

    static int64_t now_us() {
        return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void wake() {
        const int64_t until = now_us() + idle_us;
        if (active_until.exchange(until) < now_us()) {
            std::lock_guard<std::mutex> lk(mtx);
            cv.notify_all();
        } else {
            cv.notify_all();
        }
    }

    bool awake() const {
        return now_us() < active_until.load(std::memory_order_relaxed);
    }

    void sleep_until_awake() {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait_for(lk, std::chrono::milliseconds(100), [this] { return quit.load() || awake(); });
    }

    ~moe_box_worker() {
        stop();
    }

    void start() {
        th = std::thread([this] { loop(); });
    }

    void stop() {
        quit = true;
        {
            std::lock_guard<std::mutex> lk(mtx);
        }
        cv.notify_all();
        if (th.joinable()) {
            th.join();
        }
    }

    void loop() {
        volatile ggml_moe_cpu_box * b = box;
        uint32_t last = b->req;
        while (!quit) {
            const uint32_t r = b->req;
            if (r == last) {
                if (awake()) {
                    _mm_pause();
                } else {
                    sleep_until_awake();
                }
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            const int64_t t0 = now_us();
            process();
            std::atomic_thread_fence(std::memory_order_release);
            b->ack = r;
            last   = r;
            const uint64_t us = (uint64_t) (now_us() - t0);
            st_req++;
            st_us += us;
            if (us > st_max_us) {
                st_max_us = us;
            }
            active_until.store(std::max(active_until.load(), now_us() + idle_us));
        }
    }

    void process() {
        const int il = box->il;
        const int nj = std::min(box->n_jobs, GGML_MOE_CPU_MAX_JOBS);
        if (il < 0 || il >= n_layer || nj <= 0) {
            return;
        }
        const int nw = n_w[(size_t) il];
        st_jobs += (uint64_t) nj;
        for (int j = 0; j < nj; ++j) {
            const int e = box->job_e[j];
            const int k = box->job_i[j];
            if (e < 0 || e >= h_n_expert || k < 0 || k >= cap) {
                continue;
            }
            // fork: take the in-flight reference for the whole expert (all its tensors), so that the main
            //   thread cannot change host_ptr or release the host slot while any of the memcpys is running.
            const size_t ikey = (size_t) il*(size_t) h_n_expert + (size_t) e;
            if (inflight != nullptr) {
                inflight[ikey].store(1, std::memory_order_release);
            }
            for (int w = 0; w < nw; ++w) {
                const size_t es  = w_size[(size_t) il*(size_t) stride + (size_t) w];
                uint8_t * dst    = stage + area_off[(size_t) w] + (size_t) k*max_size[(size_t) w];
                // fork: 优先读 host 内存（锁页 arena / pageable），只有真的不在 host（L4）才读 GGUF。
                //   c58e41b 为了绕开与主线程的竞争改成「一律读 GGUF」，每专家 805~827 us；而数据其实就在
                //   锁页内存里，memcpy 进来只要 ~92 us。竞争现在由 inflight 引用解决：读之前置位（见上面），
                //   主线程改 host_ptr[key] 或释放该 key 的 host slot 之前等它清零。
                const uint8_t * src = nullptr;
                if (h_ptr != nullptr && e < h_n_expert && w < h_ptr_stride) {
                    src = h_ptr[((size_t) il*(size_t) h_n_expert + (size_t) e)*(size_t) h_ptr_stride + (size_t) w];
                }
                if (src != nullptr) {
                    memcpy(dst, src, es);
                } else {
                    if (owner == nullptr) {
                        // fork: fail loud —— 不在 host 就只能读 GGUF，拿不到 owner 就一个字节都读不了。
                        //   继续跑只会让 copy kernel 读到 staging 里上一层留下的数据，静默产生垃圾。
                        GGML_ABORT("moe box worker: layer %d expert %d has no owner to read the expert from the GGUF file", il, e);
                    }
                    if (!owner->l4_read(il, w, e, 0, es, dst)) {
                        // fork: fail loud —— 读不到就是配置错了（!excl / 张量不在 l4_src 里 / 下标越界），
                        //   不是「这个专家恰好不在文件里」。放过去 copy kernel 就读 staging 里的旧数据。
                        GGML_ABORT("moe box worker: cannot read layer %d expert %d tensor %d from the GGUF file", il, e, w);
                    }
                    // fork: one per tensor here, summed by the caller -- the inner loop runs once per expert
                    //   tensor (gate/up/down), so counting per tensor reported three times the number of L4 reads.
                    st_l4++;
                }
            }
            // fork: st_l4 is now incremented only on the GGUF branch inside the tensor loop.
            if (inflight != nullptr) {
                inflight[ikey].store(0, std::memory_order_release);
            }
        }
    }
};

// LRU of the experts of a group of layers, the slot of each expert is kept in the slot map of its layer
struct moe_cache_lru {
    int32_t n_expert = 0;
    int32_t n_slots  = 0;

    std::vector<int32_t *> slot_map; // [n_layer] data of the slot maps, -1 if the expert is not cached
    std::vector<int32_t>   key_of;   // [n_slots] il*n_expert + expert, -1 if empty

    // fork: the slots of a group are partitioned by the type layout of the experts they can hold (the type
    // of a bank tensor is fixed, so a slot of one partition can never serve a layer of another one).
    // the LRU list itself stays global: the least recently used slot *of the partition of the layer* is
    // evicted, so the hot experts of every type compete for the same budget.
    std::vector<int32_t>   part_of;      // [n_slots] partition of the slot
    std::vector<int32_t>   n_part_slots; // [n_part] slots of each partition
    // fork: the slot maps, the free pools, the trace and the misses hold the index of the slot inside the auto_resident
    // of the partition (they are used as the row index of mul_mat_id on the bank view), the lists below are
    // indexed by the slot of the whole group: lru = local + part_base[part]
    std::vector<int32_t>   part_base;    // [n_part] first slot of each partition

    // fork: 空 slot 的唯一真相：每个 partition 一个空闲栈（与 wb_state 的 l2_free / l3_free 同构）。
    // 空 slot 不进任何 LRU 结构 —— 取空 slot 就是栈顶，O(1)，不可能找不到。
    std::vector<std::vector<int32_t>> free_slots; // [n_part] 空 slot 栈
    std::vector<int32_t> free_pos;                // [n_slots] 在 free_slots[part_of[s]] 里的下标，-1 = 不在
    // fork: 有专家的 slot 按「最后使用序号」排最冷 —— 数组 + 扫描，不是有序容器。touch 是高频操作
    //（每 forward 几十上百次），必须 O(1) 一次写、零分配；coldest 只在要淘汰时用，扫描一遍连续数组
    //（16 GB 档 6167 slots 约 10 us）远比让每次 touch 去 erase + insert 一棵 std::set 便宜
    //（实测 std::set 让 16 GB 档 decode 掉约 23%）。
    // 侵入式双向链表把「slot 在不在结构里」和「slot 是不是空」耦合在一起，unlink 之后忘 relink 就会让
    // slot 永久消失而 key_of 仍是 -1（实测「free L1 slots 64 却报 pool empty」）。两个真相分开就不会。
    std::vector<uint64_t> last_used;   // [n_slots] 最后使用序号
    std::vector<uint8_t>  in_lru;      // [n_slots] 1 = 参与 LRU 排序（有专家且不在写回 / admission 锁里）
    uint64_t clock = 0;
    std::vector<int32_t> n_trans_of;  // [n_part] transient slots of the partition (GPU 侧专用，两个结构都不进)

    std::vector<uint32_t> seen; // [n_expert]
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        part_of.assign(n_slots, -1);
        n_part_slots.clear();
        part_base.clear();
        n_trans_of.clear();
        free_slots.clear();
        free_pos.assign(n_slots, -1);
        last_used.assign(n_slots, 0);
        in_lru.assign(n_slots, 0);
        clock = 0;
        seen.assign(n_expert, 0);
    }

    // fork: the slots of each partition are contiguous, in partition order (see impl::group::part). the last
    // n_trans slots of each partition are the transient slots of the GPU-side lookup: they are taken out of the
    // list, so they are never evicted and never offered to the host side.
    void set_parts(const std::vector<int32_t> & counts, const std::vector<int32_t> & n_trans) {
        n_part_slots = counts;
        n_trans_of  = n_trans;
        part_base.assign(counts.size(), 0);
        for (size_t ip = 1; ip < counts.size(); ++ip) {
            part_base[ip] = part_base[ip - 1] + counts[ip - 1];
        }
        int32_t s = 0;
        for (size_t ip = 0; ip < counts.size(); ++ip) {
            for (int32_t i = 0; i < counts[ip]; ++i) {
                part_of[s++] = (int32_t) ip;
            }
        }
        GGML_ASSERT(s == n_slots);
        rebuild_list();
    }

    // fork: 空闲栈的 O(1) 压栈 / 出栈（swap-and-pop：栈顺序不重要，最冷由 cold 集合管）
    void free_push(int32_t s) {
        const int32_t ip = part_of[(size_t) s];
        if (ip < 0 || free_pos[(size_t) s] >= 0) {
            return;
        }
        free_pos[(size_t) s] = (int32_t) free_slots[(size_t) ip].size();
        free_slots[(size_t) ip].push_back(s);
    }

    void free_remove(int32_t s) {
        const int32_t ip = part_of[(size_t) s];
        const int32_t i  = free_pos[(size_t) s];
        if (ip < 0 || i < 0) {
            return;
        }
        auto & st = free_slots[(size_t) ip];
        const int32_t last = st.back();
        st[(size_t) i] = last;
        free_pos[(size_t) last] = i;
        st.pop_back();
        free_pos[(size_t) s] = -1;
    }

    // fork: 重建每个 partition 的空闲栈与 cold 集合。transient slot（GPU 侧 lookup 专用）两个结构都不进。
    void rebuild_list() {
        free_slots.assign(n_part_slots.size(), std::vector<int32_t>());
        free_pos.assign((size_t) n_slots, -1);
        last_used.assign((size_t) n_slots, 0);
        in_lru.assign((size_t) n_slots, 0);
        clock = 0;
        int32_t base = 0;
        for (size_t ip = 0; ip < n_part_slots.size(); ++ip) {
            const int32_t n    = n_part_slots[ip];
            const int32_t n_tr = n_trans_of.empty() ? 0 : n_trans_of[ip];
            for (int32_t i = 0; i < n; ++i) {
                const int32_t s = base + i;
                if (i >= n - n_tr) {
                    continue; // transient：GPU 侧专用，既不空闲也不参与 LRU
                }
                if (key_of[(size_t) s] < 0) {
                    free_push(s);
                } else {
                    last_used[(size_t) s] = ++clock;
                    in_lru[(size_t) s]   = 1;
                }
            }
            base += n;
        }
    }

    // fork: 有专家的 slot 被用到：更新最后使用序号 —— O(1) 一次写、零分配（高频路径）。
    // 空 slot / 写回中 / admission 锁住的 slot 不参与 LRU（in_lru = 0），touch 是 no-op。
    void touch(int32_t s) {
        if (s < 0 || s >= n_slots || !in_lru[(size_t) s]) {
            return;
        }
        last_used[(size_t) s] = ++clock;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // fork: 排他式写回要记账「plan() 淘汰了谁」：被淘汰的专家必须先在 L2 落一份副本，L1 的 slot 才能被覆盖。
    // slot 是 group 内的全局 slot 号（与 key_of 同一下标空间）。
    struct evict {
        int32_t il;
        int32_t e;
        int32_t slot;
    };

    // fork: 该 partition 里一个空 slot（key_of < 0），没有则 -1。空 slot 的唯一真相是 free_slots 栈，
    // 栈里的 slot 一定 key_of < 0 —— 不可能像侵入式链表那样「有 64 个空 slot 却一个都找不到」。
    // skip 用来跳过本轮已经被别的层 / 别的 pool 预定的 slot。
    int32_t find_free(int32_t part, const std::vector<uint8_t> * skip = nullptr) {
        auto & st = free_slots[(size_t) part];
        for (size_t i = st.size(); i > 0; --i) {
            const int32_t v = st[i - 1];
            if (skip == nullptr || !(*skip)[(size_t) v]) {
                return v;
            }
            // fork: 被跳过的 slot 换到栈底 —— 它下一轮可能不再被 skip，留在栈顶会让每次 find_free 都遍历
            // 整条栈（8 GB 档 pool 保留的 slot 多，实测 decode 从 48 t/s 掉到 5 t/s）。
            if (i - 1 != 0) {
                const int32_t bottom = st[0];
                st[0]     = v;
                st[i - 1] = bottom;
                free_pos[(size_t) v]      = 0;
                free_pos[(size_t) bottom] = (int32_t) (i - 1);
            }
        }
        return -1;
    }

    // fork: slot 归 key 所有：从空闲栈移除，开始参与 LRU 排序
    void occupy(int32_t s, int32_t key) {
        free_remove(s);
        key_of[(size_t) s]    = key;
        last_used[(size_t) s] = ++clock;
        in_lru[(size_t) s]    = 1;
    }

    // fork: slot 变空：进空闲栈（空 slot 的唯一真相）
    void release(int32_t s) {
        key_of[(size_t) s] = -1;
        in_lru[(size_t) s] = 0;
        free_push(s);
    }

    // fork: slot 的专家被淘汰、但 slot 本身被外部锁住（admission 的 DMA 拷贝中）：从 cold 移除、
    // key_of 置 -1，但**不进空闲栈** —— 锁住期间谁也不能分配它。解锁时由调用方 release()（放回栈）
    // 或 occupy()（给新专家）。
    void evict_locked(int32_t s) {
        key_of[(size_t) s] = -1;
        in_lru[(size_t) s] = 0;
        free_remove(s);
    }

    // fork: 该 partition 里最久没被用到的有专家 slot，没有则 -1。扫描该 partition 的连续 slot 段
    //（part_base..part_base+n_part_slots），只在要淘汰时用 —— 换来 touch 的 O(1) 零分配。
    int32_t coldest(int32_t part) const {
        if (part < 0 || part >= (int32_t) n_part_slots.size()) {
            return -1;
        }
        const int32_t base = part_base[(size_t) part];
        const int32_t n    = n_part_slots[(size_t) part];
        int32_t  best   = -1;
        uint64_t best_t = 0;
        for (int32_t i = 0; i < n; ++i) {
            const int32_t s = base + i;
            if (!in_lru[(size_t) s]) {
                continue;
            }
            const uint64_t t = last_used[(size_t) s];
            if (best < 0 || t < best_t) {
                best   = s;
                best_t = t;
            }
        }
        return best;
    }

    // fork: 写回中的 slot 从 cold 摘掉（key_of 不变：slot 仍然有效，本轮命中照常用），但不再参与 LRU ——
    // 否则 submit_round 会把正在被 DMA 读的源当成最冷的淘汰掉。
    void detach(int32_t s) {
        if (s < 0 || s >= n_slots) {
            return;
        }
        in_lru[(size_t) s] = 0;
    }

    // fork: 写回结束（转正 / 中止）：slot 放回 cold，key_of 不变
    void reattach(int32_t s) {
        if (s < 0 || s >= n_slots || key_of[(size_t) s] < 0) {
            return;
        }
        last_used[(size_t) s] = ++clock;
        in_lru[(size_t) s]    = 1;
    }

    // fork: 不变量校验（LLAMA_MOE_LRU_CHECK=1 时在 plan() 末尾调用）：空 slot 的唯一真相是 free_slots，
    // 有专家的 slot 的唯一真相是 cold，两者互斥、不重复，且与 key_of / free_pos / last_used 一致。
    // 不校验「每个 slot 都在某个结构里」：写回 pending / GPU pool 保留 / adm_lock 的 slot 被外部持有，
    // 本来就不在两个结构里。真正要防的是「free_slots 里的 slot 其实有专家」和「cold 里的 slot 其实是空的」
    // —— 旧链表出的就是这类事（unlink 之后忘 relink，key_of 仍是 -1 而 slot 已从结构里消失）。
    bool check_invariant() const {
        std::vector<int32_t> cnt((size_t) n_slots, 0);
        for (size_t ip = 0; ip < free_slots.size(); ++ip) {
            for (size_t i = 0; i < free_slots[ip].size(); ++i) {
                const int32_t s = free_slots[ip][i];
                if (s < 0 || s >= n_slots || cnt[(size_t) s]++ != 0 || key_of[(size_t) s] >= 0 ||
                        in_lru[(size_t) s] != 0 || free_pos[(size_t) s] != (int32_t) i) {
                    return false;
                }
            }
        }
        // 参与 LRU 排序的 slot 必须有专家；反之 key_of >= 0 的 slot 要么 in_lru、要么被外部持有
        //（写回中 detach / admission 锁 evict_locked），这两种都不在 free_slots 里。
        for (int32_t s = 0; s < n_slots; ++s) {
            if (in_lru[(size_t) s] && key_of[(size_t) s] < 0) {
                return false;
            }
        }
        return true;
    }

    // fork: 诊断用：这个 LRU 里有多少空 slot（= free_slots 的大小之和）。它与 find_free 能不能取到 slot
    // 必然一致，因为两者读的是同一个栈。
    int32_t n_free() const {
        int32_t n = 0;
        for (const auto & st : free_slots) {
            n += (int32_t) st.size();
        }
        return n;
    }

    // fork: 诊断用：某个 partition 的空闲栈大小。plan() / fetch 只查自己那一层的 partition，所以「全部
    // partition 的空闲数」和「这一层能不能拿到 slot」不是一回事 —— 两个数都报出来才不会互相矛盾。
    int32_t n_free_part(int32_t part) const {
        return part >= 0 && part < (int32_t) free_slots.size() ? (int32_t) free_slots[(size_t) part].size() : -1;
    }

    // fork: skip = 本轮被 GPU 侧 pool 保留的 slot（f_reserved[row]）。它们仍然空着、仍在空闲栈里，但这一轮
    // 归 pool 所有，host-side 的 plan() 不能抢 —— 不传的话 plan() 会把 pool 正在用的 slot 分配出去。
    bool plan(int32_t il, int32_t part, const int32_t * ids, size_t n_ids, std::vector<fill> & fills, size_t & n_hit,
              const std::vector<uint8_t> * skip = nullptr) {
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
        if (part < 0 || part >= (int32_t) n_part_slots.size() || uniq.size() > (size_t) n_part_slots[part]) {
            return false;
        }

        int32_t * slots = slot_map[il];
        // fork: the slot map holds the index of the slot inside the partition, the lists are indexed by the slot
        // of the whole group
        const int32_t pb = part_base[part];

        // hits go to the tail first, so the head can be evicted below
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                touch(slots[e] + pb);
                n_hit++;
            }
        }
        // sorted misses usually get consecutive slots, so the uploads can be merged
        std::sort(uniq.begin(), uniq.end());
        for (int32_t e : uniq) {
            if (slots[e] >= 0) {
                continue;
            }
            // fork: 只取 free pool 里已经写回完成的空 slot，不再淘汰有专家的 slot —— 正常淘汰的 host 副本
            // 必须等它的写回 event 完成才能被 H2D 覆盖（否则 host 副本里混进新专家的数据 = 数据损坏），那是
            // 后台的事：submit_round 把最冷的 slot 写回下去，reap 在 event 完成后转正并把 slot 放回链表。
            // 所以 free pool 只包含「写回已完成」的 slot，取它零等待、不碰 LRU。
            // 取不到（free pool 空了）就返回 false：调用方负责阻塞等后台写回（异常路径）+ 打诊断。
            const int32_t s = find_free(part, skip);
            if (s < 0) {
                return false;
            }
            occupy(s, il*n_expert + e);
            slots[e] = s - pb;
            fills.push_back({ e, s - pb });
        }
        // fork: 不变量校验（LLAMA_MOE_LRU_CHECK=1，默认关闭）：空 slot 只在 free_slots、有专家的 slot 只在
        // cold，两者不重复且与 key_of 一致。它保证「free L1 slots 的诊断数字」与「find_free 能不能取到 slot」
        // 必然一致 —— 旧的侵入式链表就是在这里出的事（unlink 之后忘 relink，slot 永久消失而 key_of 仍是 -1）。
        static const bool lru_check = getenv("LLAMA_MOE_LRU_CHECK") != nullptr;
        if (lru_check && !check_invariant()) {
            GGML_ABORT("moe_cache_lru: the free_slots / cold invariant is broken after plan() on layer %d", il);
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

// fork: the group of a set of layers is formed by the shape of their expert tensors only. the layers of
// this model are quantized per layer with different types (mixed quantization), so the type is no longer
// part of the grouping: every type layout gets its own auto_resident storage and its own slots (a partition) inside
// the group, and the whole cache budget of the device is shared by one group instead of being cut into one
// small group per type layout.
static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!ggml_are_same_shape(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

// fork: the partition of a group: the type of a bank tensor is fixed, so a slot can only hold the experts
// of the layers whose expert tensors have exactly these types
static bool llama_moe_cache_same_types(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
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

// fork: 专家热度统计（LLAMA_MOE_HEAT_STATS=1，默认关闭）。纯观测功能：计数器只在开启时分配，关闭时
// 各计数点只有一个空指针判断，不分配、不递增、不加锁、不加任何同步点，推理路径不受影响。
// 两条 lookup 路径拿到的选择结果粒度不同，分开计数，不混在一起：
//   host: host-side lookup（copy 回调）读回的 ids 是完整的 (token, expert) 列表，每个 (token, expert) 选中 +1
//   gpu : GPU-side lookup（fetch）的 trace 只有每层每个 forward 的 distinct 专家，每个 (forward, layer, expert) +1
//        （trace 在 begin_forward 里已经读回 host，统计它不引入任何新的同步）
// 两条 lookup 路径都不覆盖 prefill 的大 batch（> LLAMA_MOE_CACHE_SLOTMAP_MAX_TOK 个 token，走
// staging ring，不经过 cache lookup）。所以 prefill 单独统计，不混进上面两个数组——用途也不同：
// decode 的目的是「缓存热度」，prefill 的目的是「要加载哪些专家」。prefill 走 staging ring 时整层
// 上传、不读回 ids（upload_min_tokens 以上的快速路径），所以选择结果要另外读回：读回点在
// sched_copy_experts（staging ring 真正搬运专家的地方，见 heat_prefill_*）。不要在图构建时登记
// 张量指针、等 forward 结束再读回——ggml 会复用 context 建两张图，登记下来的指针到那时已经失效
// （data 是 NULL）。
// 所有层的专家都在 host，所以覆盖全部层。

struct llama_moe_cache::heat_stats {
    int32_t n_layer       = 0;
    int32_t n_expert      = 0;
    int32_t n_expert_used = 0;
    int32_t n_tensors     = 0; // 指纹：专家张量总数（每层 gate/up/down 各算一个）
    std::vector<char> layer_experts; // [n_layer] 该层是否有专家张量
    std::vector<char> layer_host;    // [n_layer] 该层的专家张量是否在 host（走 staging ring / 占用锁页内存）
    std::vector<uint64_t> layer_expert_bytes; // [n_layer] 该层单个专家的字节数（gate+up+down）
    std::vector<uint64_t> host; // [n_layer*n_expert] host-side 路径的选中次数
    std::vector<uint64_t> gpu;  // [n_layer*n_expert] GPU-side 路径的选中次数
    uint64_t forwards   = 0;    // begin_forward 的调用次数
    uint64_t gpu_fwd    = 0;    // 产生 trace 的 forward 数
    uint64_t gpu_sel    = 0;    // GPU-side 路径记下的 distinct (layer, expert) 条目数
    uint64_t host_calls = 0;    // host-side lookup 的层调用次数
    uint64_t host_sel   = 0;    // host-side 路径记下的 (token, expert) 选中数
    // fork: prefill 的计数器（与上面两个数组分开，见结构体说明）
    std::vector<uint64_t> prefill; // [n_layer*n_expert] prefill 的 (token, expert) 选中次数；> 0 即 distinct
    uint64_t prefill_fwd   = 0;   // 登记了 prefill ids 的 forward 数
    uint64_t prefill_calls = 0;   // 读回的层次数
    uint64_t prefill_sel   = 0;   // 读回的 (token, expert) 选中数
    uint64_t prefill_skip  = 0;   // 没能读回的层次数（非 I32 或非连续）
    uint64_t prefill_tok   = 0;   // 读回的最大 token 数（一次 ubatch 的规模）
    std::vector<char> prefill_seen; // [n_layer] 本 forward 该层是否已统计（一层的 gate/up/down 共享 ids）
    bool     prefill_any = false;    // 本 forward 是否有 prefill 统计
    std::vector<int32_t> prefill_ids; // 读回 ids 用的缓冲
    int64_t dump_every = 0;       // LLAMA_MOE_HEAT_STATS_DUMP=N：每 N 个 prefill forward 打印一次完整统计
    std::string file;           // LLAMA_MOE_HEAT_STATS_FILE，为空则不落盘
};

// fork: 排他式级联写回（exclusive cascading write-back）。
// L1 = auto_resident 的 slot（VRAM），L2 = host 侧专家 slot + 预留空位，L3 = host 侧第二块（pageable），L4 = GGUF 文件。
// 排他式的含义：L1 的专家只存在于 auto_resident，淘汰它必须先在 L2 落一份副本（DMA），L1 的 slot 才能被覆盖。
//
// 写回用 DMA 引擎（cudaMemcpyAsync D2H = ggml_backend_tensor_get_async），不用 SM 驱动的 kernel。
// 这是实测决定的：写回发生时计算在跑、SM 占满，DMA 引擎 25.79 -> 25.76 GB/s（-0.1%），
// 而 k_copy_list（SM 驱动）25.44 -> 5.10 GB/s（-80%）；burn + D2H 的 wall 300.137 ms 对比 burn 单独
// 300.163 ms，写回对计算零拖慢。换入（H2D）仍然走 SM 零拷贝，不改：按需换入时 GPU 本来就停下来在等
// 这个专家，SM 是空闲的，零拷贝占 SM 不会和任何东西抢。
//
// 一轮的边界在 llama_moe_cache::begin_forward()：
//   1. 等上一轮的写回 event -> 转正成功的 slot 释放 L1，暂存作废的丢弃
//   2. 读回 trace -> 更新 LRU（fetch 关闭时这一步由 copy() 回调里的 plan() 完成）
//   3. 按 L1 free slot 的富余程度选出要写回的专家，提交 DMA 到 L2 预留空位 -> record event
//   期间 L1 的 slot 全部仍然有效（它们只是从 LRU 链表里摘掉了，不在 free pool 里），所以本轮的任何
//   miss 换入都不会撞上写回中的 slot。
//
// 事务语义：写回 = 「在 L2 创建副本」+「L1 标记可覆盖」两步。第一步没做完就等于这件事没发生 —— L1 的
// slot 还有效数据（DMA 只读源）。所以：
//   * 本轮内这个专家被需要 -> L1 命中继续用，L2 的暂存作废（slot 回到空闲池），L1 slot 留在链表尾部
//   * 没被需要 -> DMA 完成，L2 副本转正，L1 slot 才释放（回到链表头部，下次 miss 优先取用）
//
// 预留量（单位：专家个数，全局跨层）：
//   R1 = 一轮写回量的上限（DMA 预算）
//   R2 = L2 预留空位数，按「写回积压能撑多久」定，不是「每 forward 换出多少」：异步写回下积压是常态，
//        R 要吸收抖动不是峰值
//   R3 = L3 预留空位数，L2 满了推下来的落点
struct llama_moe_cache::wb_state {
    bool    enabled = false;
    int32_t n_layer = 0;
    int32_t n_expert = 0;
    int32_t stride = 0;

    int32_t r1 = 64;    // L1 free slot 的目标水位：低于它就把最冷的降级下去
    size_t  slot_bytes = 0; // 单个专家的字节数（各层量化类型不同，取最大）

    // fork: 排他式：host_ptr / host_arena 是外层的权威表。L2 / L3 预留空位里的副本是这些专家在 host 的
    // 唯一副本，所以「专家在 host 的落脚点」每次变化都要改这两张表（转正 / L2->L3 / L3->L4 / 上传到 L1）。
    bool exclusive = false;
    std::vector<const uint8_t *> * host_ptr   = nullptr;
    std::vector<uint8_t> *          host_arena = nullptr;
    uint64_t *                      host_ptr_epoch = nullptr; // 外层的 host_ptr 改动计数（见头文件）
    // fork: 改过落脚点的 key（clear_home / set_home_slot）。impl 的 rebuild_addr_table() 消费它，只更新
    //   这几项的 per-expert device 地址，而不是每轮重填整张 41 x 256 x 3 的表（实测 182 us/token）。
    std::vector<int32_t> addr_dirty;
    // fork: host arena slot 复用（见头文件里 slot_ptr 的说明）。指针指向外层的表，wb_state 自己不持有。
    //   排他式下专家上传到 L1 之后，它在 per-layer 段里的 slot 变成空闲；L1 淘汰写回时优先复用这些 slot，
    //   写回落点从「L2 + L3 的 512 个预留空位」扩到「全部 host slot」。
    const std::vector<const uint8_t *> * slot_ptr       = nullptr;
    int32_t slot_stride = 0; // = host_ptr_stride
    const std::vector<uint8_t> *          slot_pin       = nullptr;
    std::vector<int32_t> *                slot_owner     = nullptr;
    std::vector<int32_t> *                key_slot       = nullptr;
    std::vector<std::vector<int32_t>> *   slot_free_pin  = nullptr;
    std::vector<std::vector<int32_t>> *   slot_free_page = nullptr;
    int32_t slot_cap = 0;
    std::vector<size_t>  w_off; // [n_layer*stride] 第 w 个专家张量在专家内的字节偏移（与 submit 的拼装顺序一致）
    std::vector<int32_t> n_w;   // [n_layer] 该层的专家张量数
    uint64_t n_flush    = 0;    // release_auto_resident 前的整体写回次数
    uint64_t n_flush_wb = 0;    // 其中真正写回 L2 / L3 的专家数
    uint64_t n_flush_l4 = 0;    // 其中直接丢到 L4 的专家数（L2 / L3 都满了）
    std::vector<int32_t> deferred; // 预取换入 L1 的专家：落脚点已作废，预留空位等下一轮开头再还

    // ---- host 侧只有 host arena 的 slot：锁页的与 pageable 的，没有中间池 ----
    // 写回是 DMA，目标必须锁页（cudaMemcpyAsync D2H 到 pageable 会退化成同步拷贝），所以写回只能落锁页 slot。
    // 锁页空位不够时把最冷的锁页专家 memcpy 到 pageable slot（182 us），而不是丢 L4（下次换入要读文件
    // 1-3 ms）；pageable 也满了才丢 L4。
    // L1 的最冷专家直接 DMA 到 host arena 的锁页 slot，L2 的最冷专家直接 memcpy 到 pageable slot ——
    // 一次降级只搬一次，没有「先落中转块再挪进去」。「在途」只有一个含义：那个 L1 slot 的 DMA 还没读完，
    // 暂不可复用。
    std::vector<uint64_t> * slot_seq   = nullptr; // 外层的表，[il*slot_cap + s] 进入 host 的序号
    uint64_t *             slot_clock = nullptr; // 外层的序号计数器
    std::vector<uint8_t> *  slot_busy  = nullptr; // 外层的表，[il*slot_cap + s] 1 = in-flight

    // ---- host 锁页 -> pageable 的后台 memcpy ----
    // CPU memcpy（182 us/专家）没有 DMA 的异步性，放在前向路径上每 forward 就是几毫秒（实测 decode 从 112 掉到
    // 33 t/s）。主线程只做「选源 + 取目标 + 标 in-flight + 投递」，memcpy 在这个线程里跑，转正由主线程收。
    struct demote_job {
        int32_t key;
        int32_t il;
        int32_t s_old; // 锁页 slot（源）
        int32_t s_new; // pageable slot（目标）
    };
    std::mutex              demote_mtx;
    std::condition_variable demote_cv;
    std::vector<demote_job> demote_jobs;
    std::vector<demote_job> demote_done;
    std::thread             demote_th;
    bool                    demote_stop = false;
    // fork: 在途降级被打断的 key（它被换入 L1 了）：源和目标都作废，等 memcpy 结束再释放。
    // 只在主线程访问，不需要锁。
    std::vector<int32_t>    demote_abort;

    // ---- 写回 stream（同一 device 的第二个 backend 实例，独立 stream，不和计算抢）----
    ggml_backend_t       wb_backend = nullptr;
    ggml_backend_event_t wb_event   = nullptr;

    // ---- pending：上一轮提交的写回（暂存状态）----
    struct pend {
        int32_t ig;      // group
        int32_t il;
        int32_t e;
        int32_t s;       // L1 slot（group 内）
        int32_t hslot;   // 写回的目标：host arena 的锁页 slot
        bool    aborted; // 本轮被 L1 命中 -> host 那份作废，L1 slot 继续归它
    };
    std::vector<pend> pending;
    bool pend_active = false;

    // fork: 作废的 host 暂存（key）。它还在被 DMA 写，提前释放给别人会污染，等 event 完成再还回空闲栈。
    // L1 slot 那边不需要等：abort 之后源继续归那个专家（它本轮被需要），DMA 读到的写进这份作废的暂存，无害。
    std::vector<int32_t> quarantine;

    // fork: 非阻塞查 event：true = 记录在它之前的工作已完成。拿不到 ggml 层的 query 接口时保守地返回 false
    // （当作未完成），调用方走阻塞路径 —— 宁可多等一次，也不要在 DMA 还在飞的时候复用它的目标。
    bool event_done() const {
        if (wb_event == nullptr || wb_backend == nullptr) {
            return true;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(wb_backend);
        ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg == nullptr) {
            return false;
        }
        typedef bool (*query_t)(ggml_backend_dev_t, ggml_backend_event_t);
        auto fn = (query_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_event_query");
        return fn != nullptr && fn(dev, wb_event);
    }

    // ---- 后台降级线程：维持 L1 的 free slot 水位，前向路径不碰降级决策 ----
    std::mutex              mtx;
    std::condition_variable cv_work;
    std::thread             th;
    bool                    stop = false;
    bool                    wake = false;

    // fork: submit_round 的候选缓冲：一次扫描收集所有参与 LRU 的 slot，按 last_used 排序后依次提交最冷的。
    // 放在成员里复用内存 —— submit_round 每 forward 都调，不能每次分配 6167 x 16 字节。
    std::vector<std::pair<uint64_t, int32_t>> cand_buf;

    // ---- 统计 ----
    uint64_t n_round    = 0;
    uint64_t n_submit   = 0; // 提交写回的专家数
    uint64_t n_commit   = 0; // 转正（DMA 完成，L1 slot 释放）
    uint64_t n_abort    = 0; // 本轮被 L1 命中，暂存作废
    // fork: 排他式下写回只有一种形态 —— 异步。所谓「同步」不是一种设计，而是异步队列堆满了、被迫阻塞。
    // 正常路径上任何时候都不等 DMA；阻塞是异常路径，发生的那一刻就打诊断（见 wb_state::block_and_reap），
    // 这里只留计数与累计时长，让「稳态下应该是 0」一眼可查。
    uint64_t n_block    = 0; // 阻塞次数：host 暂存池空了，被迫等 DMA
    int64_t  block_us   = 0; // 累计阻塞时长（微秒）
    uint64_t n_pool_fail = 0; // 收尾之后仍然拿不到 host 暂存（fail loud：本轮放弃写回，积压留给下一轮）
    uint64_t n_l3       = 0; // L2 -> L3 的推送
    uint64_t n_l4       = 0; // L3 -> L4 的丢弃
    uint64_t n_lost     = 0; // 没能写回就被淘汰（排他式下是丢数据）
    // fork: 排他式的热度驱动单向降级。升级只有一条路（直通 L1：miss 的专家不管在 L2 / L3 / L4 哪一级都直接
    // 换进 L1，不经过中间级），降级是单向逐级的 L1 -> L2 -> L3 -> L4，每一级按热度把最冷的往下扔。
    // 不存在 L2 <-> L3 的互相交换：排他式下每个专家只有一份、各级容量可变，降级不需要配对 ——
    // 往下挪一个，上面那级空出一个位置，本来就该空着（包含式时代的成对交换在排他式下没有对应物）。
    uint64_t n_cold_fail = 0; // 降级路径拿不到空位（L3 满了又找不到可丢的专家：全部在途）
    uint64_t swap_bytes  = 0; // 降级路径的 memcpy 字节（与写回的 bytes 分开记账）
    uint64_t bytes      = 0;
    uint64_t rounds_with_wb = 0;
    int64_t  log_every  = 0; // LLAMA_MOE_WB_LOG=N：每 N 轮打印一次统计（诊断用，默认关闭）


    ~wb_state() {
        {
            std::lock_guard<std::mutex> lk(demote_mtx);
            demote_stop = true;
        }
        demote_cv.notify_all();
        if (demote_th.joinable()) {
            demote_th.join();
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
            wake = true;
        }
        cv_work.notify_all();
        if (th.joinable()) {
            th.join();
        }
        if (wb_event) {
            ggml_backend_event_free(wb_event);
        }
        if (wb_backend) {
            ggml_backend_synchronize(wb_backend);
            ggml_backend_free(wb_backend);
        }
    }

    // fork: 该层第 w 个专家张量的字节数（w_off 与 submit 的拼装顺序一致，等于 experts[w]->nb[2]）。
    size_t tensor_size(int32_t il, int32_t w) const {
        const size_t  base = (size_t) il*(size_t) stride + (size_t) w;
        const int32_t nw   = n_w.empty() ? 0 : n_w[(size_t) il];
        if (w + 1 < nw) {
            return w_off[base + 1] - w_off[base];
        }
        return slot_bytes - w_off[base];
    }

    // fork: 直接取该层一个 pageable slot。给「把锁页专家降级到 pageable」用 —— 那个 key 已经占着一个锁页 slot，
    // 走 slot_alloc 会被 key_slot 的占用检查挡回来。
    int32_t page_slot_take(int32_t il) {
        if (slot_free_page == nullptr || il < 0 || il >= (int32_t) slot_free_page->size()) {
            return -1;
        }
        auto & fr = (*slot_free_page)[(size_t) il];
        if (fr.empty()) {
            return -1;
        }
        const int32_t s = fr.back();
        fr.pop_back();
        return s;
    }

    // fork: 后台线程：做 host 锁页 -> pageable 的 memcpy。源和目标都已经标了 in-flight，这里只碰数据。
    void demote_loop() {
        for (;;) {
            demote_job job;
            {
                std::unique_lock<std::mutex> lk(demote_mtx);
                demote_cv.wait(lk, [&] { return demote_stop || !demote_jobs.empty(); });
                if (demote_stop) {
                    return;
                }
                job = demote_jobs.back();
                demote_jobs.pop_back();
            }
            const int32_t nw = n_w.empty() ? 0 : n_w[(size_t) job.il];
            for (int32_t w = 0; w < nw && w < stride; ++w) {
                memcpy((uint8_t *) (uintptr_t) slot_ptr_of(job.key, job.s_new, w),
                       slot_ptr_of(job.key, job.s_old, w), tensor_size(job.il, w));
            }
            {
                std::lock_guard<std::mutex> lk(demote_mtx);
                demote_done.push_back(job);
            }
        }
    }

    // fork: 收已完成的降级：源 slot 释放回锁页空闲栈（写回可以用它了），目标的落脚点转正。
    void poll_demote() {
        std::vector<demote_job> d;
        {
            std::lock_guard<std::mutex> lk(demote_mtx);
            if (demote_done.empty()) {
                return;
            }
            d.swap(demote_done);
        }
        for (const demote_job & j : d) {
            const size_t j_old = (size_t) j.il*(size_t) slot_cap + (size_t) j.s_old;
            const size_t j_new = (size_t) j.il*(size_t) slot_cap + (size_t) j.s_new;
            if (slot_busy != nullptr) {
                (*slot_busy)[j_old] = 0;
                (*slot_busy)[j_new] = 0;
            }
            if (std::find(demote_abort.begin(), demote_abort.end(), j.key) != demote_abort.end()) {
                // fork: 打断：这个 key 在降级途中被换入 L1 了。源和目标都作废（slot_release 已经清了源的 owner），
                // memcpy 已结束，现在可以还回空闲栈。
                (*slot_owner)[j_old] = -1;
                (*slot_seq)[j_old]   = 0;
                (*slot_owner)[j_new] = -1;
                (*slot_seq)[j_new]   = 0;
                (*slot_free_pin)[(size_t) j.il].push_back(j.s_old);
                (*slot_free_page)[(size_t) j.il].push_back(j.s_new);
                n_abort++;
                continue;
            }
            (*slot_owner)[j_old]      = -1;
            (*slot_seq)[j_old]        = 0;
            (*slot_owner)[j_new]      = j.key;
            if (slot_seq != nullptr && slot_clock != nullptr) {
                (*slot_seq)[j_new] = ++(*slot_clock);
            }
            (*key_slot)[(size_t) j.key] = j.s_new;
            set_home_slot(j.key, j.s_new);
            (*slot_free_pin)[(size_t) j.il].push_back(j.s_old);
            swap_bytes += slot_bytes;
            n_l3++;
        }
    }

    // fork: host 侧的降级：把该层最冷的锁页专家 memcpy 到 pageable slot（182 us），腾出一个锁页空位给写回用。
    // pageable 没有空位时丢 L4（GGUF 有全集，下次换入读文件 1-3 ms）。
    // 返回 -1 = 腾不出来；0 = 丢 L4，源 slot 立刻回锁页空闲栈（调用方可以马上用）；1 = 投给后台线程 memcpy，
    // 源 slot 要等 poll_demote() 转正才回空闲栈。调用方靠这个区分「现在能不能拿到空位」。
    int32_t demote_pinned(int32_t il) {
        if (slot_seq == nullptr || slot_owner == nullptr || slot_pin == nullptr || key_slot == nullptr ||
                slot_free_pin == nullptr || slot_clock == nullptr || il < 0) {
            return -1;
        }
        int32_t  s_old  = -1;
        uint64_t best_t = 0;
        for (int32_t s = 0; s < slot_cap; ++s) {
            const size_t j = (size_t) il*(size_t) slot_cap + (size_t) s;
            if (j >= slot_owner->size() || (*slot_owner)[j] < 0 || (*slot_pin)[j] == 0 ||
                    (slot_busy != nullptr && (*slot_busy)[j])) {
                continue;
            }
            const uint64_t t = (*slot_seq)[j];
            if (s_old < 0 || t < best_t) {
                s_old  = s;
                best_t = t;
            }
        }
        if (s_old < 0) {
            return -1;
        }
        const size_t  j_old = (size_t) il*(size_t) slot_cap + (size_t) s_old;
        const int32_t key   = (*slot_owner)[j_old];
        const int32_t s_new = page_slot_take(il);
        if (s_new < 0) {
            // pageable 也满了：丢 L4（GGUF 有全集，下次换入读文件）
            clear_home(key);
            (*slot_owner)[j_old]      = -1;
            (*slot_seq)[j_old]        = 0;
            (*key_slot)[(size_t) key] = -1;
            (*slot_free_pin)[(size_t) il].push_back(s_old);
            n_l4++;
            return 0;
        }
        // fork: 源和目标都标 in-flight，memcpy 投递给后台线程。源 slot 现在还不能用 —— 它要等 memcpy 完成、
        // poll_demote() 转正之后才回到锁页空闲栈。
        const size_t j_new = (size_t) il*(size_t) slot_cap + (size_t) s_new;
        (*slot_busy)[j_old] = 1;
        (*slot_busy)[j_new] = 1;
        {
            std::lock_guard<std::mutex> lk(demote_mtx);
            demote_jobs.push_back({ key, il, s_old, s_new });
        }
        demote_cv.notify_one();
        return 1; // 异步：源 slot 要等 poll_demote() 转正才回空闲栈（0 = 丢 L4，源立刻可用）
    }

    // fork: in-flight 引用（impl 的 inflight），box worker 读 host 内存期间置 1。
    std::atomic<uint8_t> * inflight = nullptr;
    int32_t inflight_n_expert = 0;
    // fork: 等 box worker 读完这个专家的 host 内存。worker 的 memcpy 是 1.95 MiB（~92 us），
    //   比它去读 GGUF（805~827 us）快得多，所以主线程等它是划算的。
    void wait_inflight(int32_t key) {
        if (inflight == nullptr || key < 0 || key >= (int32_t) inflight_n_expert) {
            return;
        }
        while (inflight[key].load(std::memory_order_acquire) != 0) {
            std::this_thread::yield();
        }
    }

    // fork: 排他式：专家进了 L1（auto_resident），host 的副本作废 —— 一个专家只有一份。
    void clear_home(int32_t key) {
        wait_inflight(key);
        if (!exclusive || host_ptr == nullptr || host_arena == nullptr || key < 0) {
            return;
        }
        const int32_t il = key / n_expert;
        const int32_t nw = n_w.empty() ? 0 : n_w[(size_t) il];
        for (int32_t w = 0; w < nw && w < stride; ++w) {
            const size_t k = (size_t) key*(size_t) stride + (size_t) w;
            (*host_ptr)[k]   = nullptr;
            (*host_arena)[k] = 0;
        }
        addr_dirty.push_back(key);
    }

    // fork: 排他式：专家从 host 上传到 L1 —— 清掉落脚点，并把它占的预留空位还回空闲池
    // （不还的话 R2 / R3 会被「已经不在 host 的专家」占满，级联写回就停了）。
    //
    // fork: slot 复用。release_slot() 是唯一的安全点（调用方保证此刻没有在飞的 DMA 碰这个专家的 host 内存）：
    //   * fetch 路径：begin_forward_impl(read=true) 的 step 1，开头已经 ggml_backend_synchronize(be)，
    //     copy kernel 读完了落脚点；
    //   * host-side / 预取路径：defer_release() 推迟到 begin_round() 开头（上一个 forward 的 H2D 早已结束）；
    //   * flush_all()：开头把所有 device / pf stream 同步一遍。
    // 所以这里把专家占的 host slot 还回空闲栈是安全的 —— 与归还 L2 / L3 预留空位是同一个保证。
    // 反过来，一个 slot 被写回 DMA 当目标期间归 key 所有（slot_alloc 立刻写 slot_owner / key_slot），
    // 转正 / 作废都在 ggml_backend_event_synchronize(wb_event) 之后，DMA 不会踩到别人的数据。
    void release_slot(int32_t key) {
        slot_release(key);
    }

    // fork: 专家 key 占的 host slot 变成可复用。key 不占任何 slot（late 区的专家 / 已经在 L2 / L3 预留空位里）
    // 时是 no-op。
    void slot_release(int32_t key) {
        wait_inflight(key);
        if (key_slot == nullptr || slot_owner == nullptr || key < 0 || key >= (int32_t) key_slot->size()) {
            return;
        }
        const int32_t s = (*key_slot)[(size_t) key];
        if (s < 0) {
            return;
        }
        const int32_t il = key / n_expert;
        const size_t j = (size_t) il*(size_t) slot_cap + (size_t) s;
        (*key_slot)[(size_t) key]   = -1;
        (*slot_owner)[j]            = -1;
        if (slot_busy != nullptr && (*slot_busy)[j]) {
            // fork: 这个 slot 正在被后台 memcpy 读（它是某次 host 锁页 -> pageable 降级的源）。key 已经离开
            // host（被换入 L1），这次降级打断：目标那份可能只写了一半、源也用不上了 —— 两个都等 memcpy 结束
            // 再释放（poll_demote 负责）。现在就放进空闲栈会被下一次写回 DMA 覆盖。
            demote_abort.push_back(key);
            return;
        }
        if (slot_pin != nullptr && (*slot_pin)[j] && slot_free_pin != nullptr) {
            (*slot_free_pin)[(size_t) il].push_back(s);
        } else if (slot_free_page != nullptr) {
            (*slot_free_page)[(size_t) il].push_back(s);
        }
    }

    // fork: 给 key 分配一个同层的空闲 host slot（want_pin = 只要锁页的：写回是 cudaMemcpyAsync D2H，
    // 目标是 pageable 会退化成同步拷贝、挡住 decode）。返回 slot 索引，-1 = 没有。
    // 分配的那一刻 slot 就归 key 所有，pending 期间不会被第二次分配。
    int32_t slot_alloc(int32_t key, bool want_pin) {
        if (key_slot == nullptr || slot_owner == nullptr || slot_free_pin == nullptr || slot_free_page == nullptr ||
                key < 0 || key >= (int32_t) key_slot->size()) {
            return -1;
        }
        const int32_t il = key / n_expert;
        if (il < 0 || il >= (int32_t) slot_free_pin->size() || (*key_slot)[(size_t) key] >= 0) {
            return -1;
        }
        std::vector<int32_t> & fr = want_pin ? (*slot_free_pin)[(size_t) il] : (*slot_free_page)[(size_t) il];
        if (fr.empty()) {
            return -1;
        }
        const int32_t s = fr.back();
        fr.pop_back();
        const size_t j = (size_t) il*(size_t) slot_cap + (size_t) s;
        (*slot_owner)[j]         = key;
        (*key_slot)[(size_t) key] = s;
        return s;
    }

    // fork: slot 的第 w 个专家张量的地址与锁页标记。arena 段的布局是「按 (张量, 专家) 顺序」，
    // 一个 slot 的三个张量并不首尾相接，所以必须查表，不能用 base + 偏移。
    const uint8_t * slot_ptr_of(int32_t key, int32_t s, int32_t w) const {
        if (slot_ptr == nullptr || s < 0 || w < 0 || w >= slot_stride) {
            return nullptr;
        }
        return (*slot_ptr)[((size_t) (key / n_expert)*(size_t) slot_cap + (size_t) s)*(size_t) slot_stride + (size_t) w];
    }

    // fork: 专家 key 的落脚点设成 slot s（按张量逐个写表）
    void set_home_slot(int32_t key, int32_t s) {
        wait_inflight(key);
        if (!exclusive || host_ptr == nullptr || host_arena == nullptr || key < 0 || s < 0) {
            return;
        }
        const int32_t il = key / n_expert;
        const int32_t nw = n_w.empty() ? 0 : n_w[(size_t) il];
        const uint8_t pin = slot_is_pin(key, s) ? 1 : 0;
        for (int32_t w = 0; w < nw && w < stride; ++w) {
            const size_t k = (size_t) key*(size_t) stride + (size_t) w;
            (*host_ptr)[k]   = slot_ptr_of(key, s, w);
            (*host_arena)[k] = pin;
        }
        addr_dirty.push_back(key);
    }
    bool slot_is_pin(int32_t key, int32_t s) const {
        if (slot_pin == nullptr || s < 0) {
            return false;
        }
        return (*slot_pin)[(size_t) (key / n_expert)*(size_t) slot_cap + (size_t) s] != 0;
    }

    void release_home(int32_t key) {
        if (!exclusive) {
            return;
        }
        clear_home(key);
        release_slot(key);
    }

    // fork: 预取（第二条 stream 上的异步 H2D）换入 L1 的专家：落脚点立刻作废，但预留空位要等这条 stream
    // 读完它才能还 —— 现在就还的话，下一次写回 DMA 会把预取正在读的内存覆盖掉。
    // 归还推迟到下一轮开头（begin_round，那时上一个 forward 的上传早已结束）。
    void defer_release(int32_t key) {
        if (!exclusive) {
            return;
        }
        clear_home(key);
        deferred.push_back(key);
    }

    // 一轮的入口（定义在 impl 之后：要用 impl 的 bank / LRU）
    void submit(impl * im, int32_t ig, int32_t il, int32_t e, int32_t s, int32_t hslot);
    void begin_round(impl * im);
    // fork: impl 的 in-flight 表在 impl 构造之后才存在，而 wb_state 在它之前构造（init_wb），
    //   所以在这里接上。begin_round 是每轮的第一个 wb 调用，早于任何 clear_home / set_home_slot。
    void bind_inflight(impl * im);
    // fork: 收尾 pending 的写回。blocking = false 时只处理不需要等 event 的部分（abort 的 L1 slot 立即回链表），
    // commit 的转正与 quarantine 的释放等 event：非阻塞查一次，没完成就原样留着。blocking = true 是异常路径
    // （host 暂存池空了，必须等），调用方负责计数与打印诊断。
    void reap(impl * im, bool blocking);
    // fork: 异常路径：L1 free pool 空了（异步队列堆满），阻塞等后台写回完成。发生的那一刻就打诊断，不只是
    // 计数器 +1 —— 正常情况下 free pool 的水位由 submit_round 维持在 R1，不可能空。
    void block_and_reap(impl * im, int32_t need, int32_t part = -1);
    void note_used(impl * im, int32_t il, const int32_t * ids, size_t n_ids);
    void submit_round(impl * im, int32_t force_n = -1, int32_t force_part = -1);
    // fork: 排他式：auto_resident 即将消失（resize 重建 / 显式 release_auto_resident）之前，把 L1 的全部专家写回 L2 / L3
    void flush_all(impl * im);
    void log_stats() const;

    // auto_resident 没了：L1 的 slot 连同内容一起消失，所有 pending 作废，L2 的写回副本也作废。
    // 排他式（exclusive）：pending 的写回等 event 完成后转正（host 落脚点指向 L2 的副本），L2 / L3 的副本绝不丢弃；
    // im 非空时同时把转正专家的 L1 映射清掉（一个专家只有一份）。定义在 impl 之后（要用 impl 的完整类型）。
    void abort_all(impl * im = nullptr);
    // 排他式：把在途的写回收尾（等 event + 转正），不丢任何副本
    void settle(impl * im) {
        if (exclusive && !pending.empty()) {
            ggml_backend_event_record(wb_event, wb_backend);
            pend_active = true;
            abort_all(im);
        }
    }
};

// fork: 两个 backend 是否共享同一个 cuda context。streamed（prefill）模式传的是 ctx->upload_backend：
// 它优先由 ggml_backend_init_upload 创建（共享主 backend 的 cuda context 与显存，只用它的第二条 stream），
// 拿不到才退回 ggml_backend_dev_init（独立实例 = 独立 context、独立地址空间）。跨 context 的 D2D 不报错、
// 静默产生垃圾，所以只有共享 context 的那个能放行 D2D 拷贝。backend 自己没有这个查询，proc address 拿。
static bool moe_backends_share_context(ggml_backend_t a, ggml_backend_t b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    if (a == b) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(a);
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return false;
    }
    typedef bool (*shares_ctx_t)(ggml_backend_t, ggml_backend_t);
    auto fn = (shares_ctx_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_shares_context");
    return fn != nullptr && fn(a, b);
}

struct llama_moe_cache::impl {
    // a GPU with its own budget and auto_resident storage, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // the auto_resident storage and its views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor shapes share the LRU of a group
    struct group {
        // fork: one partition per type layout of the expert tensors. the slots of a partition live in its own
        // the auto_resident storage (the type of a ggml tensor cannot change), the slots are numbered globally inside the group so
        // that the LRU, the slot maps and the free pools of the GPU-side lookup need no rewriting.
        struct part {
            std::vector<ggml_tensor *> ref;   // expert tensors of the first layer of this type layout
            std::vector<ggml_tensor *> auto_resident; // device storage of the slots of this layout, one per expert tensor
            std::vector<int32_t> layers;
            size_t  host_bytes = 0;
            int32_t base    = 0;            // first slot of the partition (global index inside the group)
            int32_t n_slots = 0;            // slots of the partition (the last f_trans are transient with the GPU-side lookup)
            int32_t pool_row = -1;          // row of the free pool of the GPU-side lookup
            bool    fetch   = false;        // the GPU-side lookup serves this partition
        };

        int32_t id;                       // device
        std::vector<part> parts;
        std::vector<int32_t> layers;
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t ip = -1;                    // partition of the group, -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the auto_resident storage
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

    const llama_model & model_ref;
    impl(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, std::vector<llama_moe_cache::pinned_range> & pinned, llama_moe_cache::heat_stats * heat_in = nullptr, const std::vector<const uint8_t *> * host_ptr_in = nullptr, int32_t host_ptr_stride_in = 0, int32_t host_n_expert_in = 0, const std::vector<uint8_t> * host_arena_in = nullptr, llama_moe_cache::wb_state * wb_in = nullptr) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), model_ref(model), pinned(pinned), heat(heat_in),
            host_ptr(host_ptr_in), host_ptr_stride(host_ptr_stride_in), host_n_expert(host_n_expert_in), host_arena(host_arena_in), wb(wb_in) {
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
        // the GPU-side lookup is the fast path of the decode: without it the host reads the selected
        // experts back and synchronizes the stream once per layer, which is 48 round trips per token.
        // it is on by default, LLAMA_MOE_CACHE_FETCH=0 turns it off.
        {
            // fork: GPU-side lookup 恢复。排他式下 L2（锁页 arena / L2 预留空位）的专家有 device address，
            //   可以 zero-copy；L3（pageable）和 L4（GGUF）的没有，地址表项填 0 —— plan kernel 遇到表项为 0
            //   的 miss 会把它交给 box 路径（CPU worker 搬进 staging，GPU 自旋等 ack），不是读垃圾。
            //   详见 moe-fetch.cu 的 k_moe_fetch_plan 的 box 分叉。
            const char * fetch_env = getenv("LLAMA_MOE_CACHE_FETCH");
            fetch = fetch_env == nullptr || atoi(fetch_env) != 0;
            // fork: box 路径的开关，独立于 cpu（cpu.on 的前置条件是 x != nullptr，那是「CPU 算专家」）。
            //   box 只搬字节，是排他式下 L3 / L4 专家能被 fetch 读到的前提，默认跟着 fetch 开。
            //   LLAMA_MOE_BOX=0 关掉它（只用于对照：那时 L3 / L4 的专家会读地址 0 的垃圾）。
            box = fetch && (!getenv("LLAMA_MOE_BOX") || atoi(getenv("LLAMA_MOE_BOX")) != 0);
            if (getenv("LLAMA_MOE_BOX_JOBS")) {
                box_jobs = std::max(0, atoi(getenv("LLAMA_MOE_BOX_JOBS")));
            }
        }
        if (getenv("LLAMA_MOE_FETCH_POOL")) {
            f_pool = std::max(8, atoi(getenv("LLAMA_MOE_FETCH_POOL")));
        }
        if (fetch && devices.size() != 1) {
            LLAMA_LOG_WARN("%s: the GPU-side lookup needs a single GPU, disabled\n", __func__);
            fetch = false;
        }
        cpu = fetch && getenv("LLAMA_MOE_CPU") && atoi(getenv("LLAMA_MOE_CPU")) != 0;
        // fork: box 与 CPU help 共用 state row 末尾的 dev_jobs（job 数 + bell 序号）和 box 的 req / ack，
        //   两条路径必须互斥。目标配置下 cpu 是 false（用户否决了 CPU lane），这里只是防御。
        if (cpu && box) {
            LLAMA_LOG_WARN("%s: the CPU help and the box path share the bell of the box, the CPU help is disabled\n", __func__);
            cpu = false;
        }
        if (getenv("LLAMA_MOE_CPU_THREADS")) {
            cpu_threads = std::max(1, atoi(getenv("LLAMA_MOE_CPU_THREADS")));
        }
        if (getenv("LLAMA_MOE_CPU_PCIE")) {
            cpu_pcie = std::max(0, atoi(getenv("LLAMA_MOE_CPU_PCIE")));
        }
        if (getenv("LLAMA_MOE_CPU_JOBS")) {
            cpu_jobs = std::max(0, atoi(getenv("LLAMA_MOE_CPU_JOBS"))); // 0: no CPU jobs (the path's own cost, for measurement)
        }
        if (getenv("LLAMA_MOE_CPU_MAXTOK")) {
            cpu_maxtok = std::max(1, atoi(getenv("LLAMA_MOE_CPU_MAXTOK")));
        }
        if (getenv("LLAMA_MOE_CPU_VERIFY") && atoi(getenv("LLAMA_MOE_CPU_VERIFY")) != 0) {
            cpu_flags |= GGML_MOE_CPU_VERIFY;
        }
        if (getenv("LLAMA_MOE_CACHE_LOG") && atoi(getenv("LLAMA_MOE_CACHE_LOG")) > 0) {
            cpu_flags |= GGML_MOE_CPU_STATS;
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        struct moe_cand {
            int32_t il;
            int32_t id;
            std::vector<ggml_tensor *> experts;
            size_t bytes;
        };
        std::vector<moe_cand> cands;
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
            moe_cand c;
            c.il      = (int32_t) il;
            c.id      = id;
            c.experts = experts;
            c.bytes   = 0;
            for (const ggml_tensor * t : experts) {
                c.bytes += ggml_nbytes(t);
            }
            cands.push_back(std::move(c));
            devices[id].host_bytes += cands.back().bytes;
        }
        if (cands.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // one extra slot at the end, CUDA MMQ can read past the last expert; with CPU help one more before it: the all-zero slot
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const group::part & p : g.parts) {
                for (const ggml_tensor * t : p.ref) {
                    res += GGML_PAD(t->nb[2]*(n_slots + 1 + (cpu ? 1 : 0)), alignment);
                }
            }
            return res;
        };
        // fork: the size of the auto_resident storage of one partition (the slots of the partitions have different sizes
        // with mixed quantization)
        auto part_size = [&](const group & g, const group::part & p, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : p.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + 1 + (cpu ? 1 : 0)), alignment);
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

        // fork: 「整层常驻 VRAM」已删除：所有层都走热度分层（按专家分到 L1/L2/L3/L4），没有独立预算、
        // 没有 pinned slot、也没有整层上传。旧 env 的 WARN 在 llama_moe_cache 的构造函数里打。

        // form the groups: the layers of a device share one group, the layers of a group with
        // different types go to different partitions of it
        for (size_t i = 0; i < cands.size(); ++i) {
            const moe_cand & c = cands[i];
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
                return g.id == c.id && llama_moe_cache_same_layout(g.parts[0].ref, c.experts);
            });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id = c.id;
                group::part & p = it->parts.emplace_back();
                p.ref = c.experts;
            }
            auto ip = std::find_if(it->parts.begin(), it->parts.end(), [&](const group::part & p) {
                return llama_moe_cache_same_types(p.ref, c.experts);
            });
            if (ip == it->parts.end()) {
                group::part & p = it->parts.emplace_back();
                p.ref = c.experts;
                ip = it->parts.end() - 1; // emplace_back invalidates the old end()
            }
            ip->layers.push_back(c.il);
            ip->host_bytes += c.bytes;
            it->layers.push_back(c.il);
            it->host_bytes += c.bytes;
        }

        // fork: 所有层都走动态 cache，预算按设备上 host 专家的字节数分给各个 group
        std::vector<size_t> dyn_bytes(devices.size(), 0);
        for (size_t i = 0; i < cands.size(); ++i) {
            dyn_bytes[cands[i].id] += cands[i].bytes;
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        bool has_dynamic = false;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert = g.parts[0].ref[0]->ne[2];
            const size_t  budget_total = (size_t) ((double) size*d.split/split_sum);
            const size_t  budget        = dyn_bytes[g.id] > 0 ? (size_t) ((double) budget_total*g.host_bytes/dyn_bytes[g.id]) : 0;
            if (budget == 0) {
                g.n_slots = 0;
                continue;
            }
            // fork: the budget of the group is split among its partitions by the size of their experts, so
            // every type layout caches the same fraction of its experts (the slots of the partitions have
            // different sizes with mixed quantization)
            std::vector<int32_t> counts;
            std::vector<int32_t> n_trans;
            int32_t total = 0;
            int32_t base  = 0;
            bool any_fetch = false;
            for (group::part & p : g.parts) {
                const int32_t max_slots = p.layers.size()*n_expert;
                const size_t  pb = g.host_bytes > 0 ? (size_t) ((double) budget*p.host_bytes/g.host_bytes) : 0;
                int32_t n = 0;
                while (n < max_slots && part_size(g, p, n + 1) <= pb) {
                    n++;
                }
                if (n < n_expert_used) {
                    // fork: 整个 partition 置零 = 那批层的每个专家每个 token 都要走 PCIe，比 auto_resident 没建更隐蔽，
                    // 所以 fail loud 而不是 WARN
                    LLAMA_LOG_ERROR("%s: MoE cache budget is too small for %zu layers, they are not cached: "
                                    "every expert of those layers is fetched over PCIe on every token\n",
                            __func__, p.layers.size());
                    n = 0;
                }
                p.n_slots = n;
                p.base    = base;
                // with the GPU-side lookup, the last f_trans slots of the partition are transient: misses
                // beyond the free slots of a layer go there
                p.fetch = fetch && n > f_trans + 2*n_expert_used;
                if (fetch && n > 0 && !p.fetch) {
                    LLAMA_LOG_WARN("%s: MoE cache too small for the transient slots of the GPU-side lookup of %zu layers, they use the host side\n", __func__, p.layers.size());
                }
                any_fetch = any_fetch || p.fetch;
                base  += n;
                total += n;
                counts.push_back(n);
                n_trans.push_back(p.fetch ? f_trans : 0);
                if (n > 0) {
                    n_tensors[g.id] += p.ref.size()*(1 + p.layers.size());
                    n_tensors_host  += p.layers.size();
                }
            }
            g.n_slots = total;
            if (total == 0) {
                continue;
            }
            has_dynamic = true;
            g.lru.init(model.layers.size(), n_expert, total);
            g.lru.set_parts(counts, n_trans);
        }
        if (fetch && !has_dynamic) {
            fetch = false;
        }
        if (n_tensors_host == 0) {
            if (size == 0) {
                fetch = false;
                cpu   = false;
                return;
            }
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }
        if (!has_dynamic) {
            fetch = false;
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

        // fork: one free pool per partition (the slots of a partition can only serve the layers of its type layout)
        int32_t n_pool_rows = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t k = 0; k < g.parts.size(); ++k) {
                group::part & p = g.parts[k];
                if (p.n_slots == 0) {
                    continue;
                }
                p.pool_row = n_pool_rows++;
                for (const ggml_tensor * t : p.ref) {
                    ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], p.n_slots + 1 + (cpu ? 1 : 0));
                    GGML_ASSERT(bank->nb[2] == t->nb[2]);
                    ggml_format_name(bank, "moe_cache.%zu.%zu.%s", ig, k, t->name);
                    p.auto_resident.push_back(bank);
                }
            }
            for (size_t k = 0; k < g.parts.size(); ++k) {
                group::part & p = g.parts[k];
                if (p.n_slots == 0) {
                    continue;
                }
                for (int32_t il : p.layers) {
                    layer & l = layers[il];
                    l.ig       = (int32_t) ig;
                    l.ip       = (int32_t) k;
                    l.experts  = llama_moe_cache_layer_experts(model.layers[il]);
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        ggml_tensor * bank   = p.auto_resident[ip];
                        // fork: the type of the bank is the type of the experts it holds, this is the whole
                        // point of the partitions
                        GGML_ASSERT(bank->type == l.experts[ip]->type && bank->nb[2] == l.experts[ip]->nb[2]);
                        ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], p.n_slots + (cpu ? 1 : 0), bank->nb[1], bank->nb[2], 0);
                        ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                        bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                    }
                    l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, p.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                    layer_of[l.slot_map] = il;
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                }
            }
            for (const group::part & p : g.parts) {
                if (p.n_slots > 0) {
                    devices[g.id].buf_size += part_size(g, p, p.n_slots);
                }
            }
        }

        if (fetch && devices[0].ctx) {
            f_n_expert = groups[0].parts[0].ref[0]->ne[2];
            for (const group & g : groups) {
                for (const group::part & p : g.parts) {
                    GGML_ASSERT(p.ref[0]->ne[2] == f_n_expert);
                }
            }
            f_row   = ggml_moe_fetch_state_size(f_n_expert, f_trace);
            f_state = ggml_new_tensor_2d(devices[0].ctx.get(), GGML_TYPE_I32, f_row, (int64_t) layers.size());
            f_desc  = ggml_new_tensor_2d(devices[0].ctx.get(), GGML_TYPE_I64, 16, (int64_t) layers.size());
            ggml_set_name(f_state, "moe_cache.fetch_state");
            f_pool_rows = n_pool_rows;
            f_pools = ggml_new_tensor_2d(devices[0].ctx.get(), GGML_TYPE_I32, 1 + f_pool, (int64_t) std::max(1, n_pool_rows));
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
            const int64_t t_buf_us = ggml_time_us();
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
            LLAMA_LOG_INFO("%s: the device buffers are allocated and cleared in %.2f ms\n", __func__,
                    (ggml_time_us() - t_buf_us)/1000.0);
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

        // as weights, the ops that read the auto_resident storage run on the device and the slot maps are copied with the copy callback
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
            const int64_t t_pin_us = ggml_time_us();
            pin_host_experts();
            LLAMA_LOG_INFO("%s: the host experts are page-locked in %.2f ms\n", __func__,
                    (ggml_time_us() - t_pin_us)/1000.0);
        }

        const int64_t t_init_us = ggml_time_us();
        if (fetch && !model.hparams.no_alloc) {
            init_fetch();
        }
        if (!fetch) {
            cpu = false;
        }
        if (cpu && !model.hparams.no_alloc) {
            init_cpu(model);
        }
        LLAMA_LOG_INFO("%s: the fetch state and the CPU help are built in %.2f ms\n", __func__,
                (ggml_time_us() - t_init_us)/1000.0);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0);
            for (const group & g : groups) {
                if (g.id != (int32_t) id) {
                    continue;
                }
                // fork: one line per partition (type layout) of the group
                for (const group::part & p : g.parts) {
                    if (p.n_slots == 0) {
                        continue;
                    }
                    std::string types;
                    for (const ggml_tensor * t : p.ref) {
                        types += types.empty() ? "" : "+";
                        types += ggml_type_name(t->type);
                    }
                    LLAMA_LOG_INFO("%s: %2zu layers, %-20s: %5d slots (%.1f%%), %zu auto_resident tensors, %.2f MiB%s\n", __func__,
                        p.layers.size(), types.c_str(), p.n_slots, 100.0*p.n_slots/(p.layers.size()*p.ref[0]->ne[2]),
                        p.auto_resident.size(), part_size(g, p, p.n_slots)/1024.0/1024.0,
                        p.fetch ? ", gpu-side lookup" : ", host-side lookup");
                }
            }
        }
    }

    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    ~impl() {
        if (worker) {
            worker->stop();
            worker.reset();
        }
        if (adm_backend) {
            ggml_backend_synchronize(adm_backend);
        }
        if (adm_event) {
            ggml_backend_event_free(adm_event);
        }
        if (adm_backend) {
            ggml_backend_free(adm_backend);
        }
        log_stats();
        if (prof_event) {
            ggml_backend_event_free(prof_event);
        }
        if (pf_event) {
            ggml_backend_event_free(pf_event);
        }
        if (pf_backend) {
            ggml_backend_free(pf_backend);
        }
    }

    typedef bool (*register_host_buffer_t)(void * buffer, size_t size);
    typedef void (*unregister_host_buffer_t)(void * buffer);
    std::vector<llama_moe_cache::pinned_range> & pinned;

    // fork: 热度统计的状态（由外层 llama_moe_cache 持有，auto_resident 重建时不变），nullptr 表示统计关闭
    llama_moe_cache::heat_stats * heat = nullptr;
    // fork: 外层的排他式写回状态（不随 impl 重建而销毁）。impl 只借用它：copy() 回调把本轮的 L1 命中
    //   （作废 L2 暂存）和 plan() 的淘汰（同步写回）交给它，写回的 DMA 在它自己的第二个 stream 上跑。
    llama_moe_cache::wb_state * wb = nullptr;

    // GPU-side lookup (LLAMA_MOE_CACHE_FETCH=1): see ggml_moe_fetch
    bool    fetch   = false;
    int32_t f_pool  = 256; // free slots per group, shared by its layers, refilled between forwards
    int32_t f_trace = 96; // distinct experts per layer and forward (8 tokens x 10 experts fit)
    int32_t f_trans = 24; // transient slots at the end of each group
    int32_t f_row   = 0;
    int32_t f_n_expert = 0;
    ggml_tensor * f_state = nullptr; // I32 [f_row, n_layer]
    ggml_tensor * f_desc  = nullptr; // I64 [16, n_layer]
    ggml_tensor * f_pools = nullptr; // I32 [1 + f_pool, n_pool_row], one row per partition
    std::vector<int32_t> f_pool_host;
    std::vector<float>   f_peak; // [pool row] decaying peak of the misses per forward
    int32_t f_pool_rows = 0;
    double f_miss_rate = 0.0;   // the share of the distinct experts of the last forward that missed the cache
    bool   f_miss_rate_valid = false;
    FILE * f_trace_file = nullptr;
    size_t f_trace_fwd  = 0;
    std::vector<int32_t> f_host;
    // fork: in-flight 引用 [n_layer * host_n_expert]，box worker 读 host 内存期间置 1。
    //   主线程要改 host_ptr[key]（clear_home / set_home_slot）或释放该 key 的 host slot（slot_release，
    //   之后可能被写回 DMA 覆盖）时必须等它清零 —— 否则 worker 的 memcpy 读到别的专家的数据。
    //   c58e41b 用「box 一律读 GGUF」绕开这个竞争（每专家 805~827 us，而数据就在锁页内存里、
    //   memcpy 只要 ~92 us）；这里把它真正修掉。
    std::unique_ptr<std::atomic<uint8_t>[]> inflight;
    std::vector<std::vector<uint8_t>> f_reserved; // [group][slot]: in the free pool
    size_t f_hit = 0, f_new = 0, f_tr = 0, f_evict = 0, f_forwards = 0, f_mismatch = 0, f_calls = 0, f_cpu = 0;

    // CPU help (LLAMA_MOE_CPU=1, needs the GPU-side lookup)
    bool    cpu         = false;
    int32_t cpu_threads = 8;
    int32_t cpu_pcie    = 0; // misses (most tokens first) that always go over PCIe
    int32_t cpu_jobs    = 3; // max (token, expert) jobs per layer for the CPU
    int32_t cpu_maxtok  = 1; // max tokens of the batch per CPU expert
    int32_t cpu_flags   = 0;
    ggml_backend_buffer_ptr cpu_box_buf;
    // fork: prefill 跨 cuda context 读 L1 的中转（page-locked，懒分配）。prefill 的 upload backend 常常是
    //   ggml_backend_dev_init 建的独立实例，有自己的 context 与地址空间，bank 在那边不可寻址、D2D 会静默
    //   产生垃圾 —— 原来的做法是直接 return 0 跳过 L1 命中。懒分配，32 个专家一批。
    ggml_backend_buffer_ptr cross_stage_buf;
    void   * cross_stage     = nullptr;
    size_t   cross_stage_cap = 0;
    ggml_moe_cpu_box * cpu_box     = nullptr; // host address
    void             * cpu_box_dev = nullptr; // device address
    std::unique_ptr<moe_cpu_worker> worker;
    std::vector<uint8_t> cpu_layer_ok;
    uint64_t cpu_log_req = 0;

    // fork: box 路径（L3 pageable / L4 GGUF -> staging -> L1）。独立开关，不挂在 cpu.on 下：
    //   cpu.on 的前置条件是 x != nullptr（CPU 要拿 MoE 输入激活去算专家），box 只搬字节，不需要 x。
    //   目标配置下 cpu.on 是 false，而排他式下 L3 / L4 的专家没有 device address，不搬就读垃圾，box 是必需的。
    //   staging 是 decode 换入的中转：一块独立的 page-locked host memory，box_jobs 个专家（24 x 1.82 MiB = 43.7 MiB）。
    //   与 prefill 的 staging ring（sched_copy_experts，一层 465.8 MiB）完全是两个机制，不要合并。
    bool    box      = false;
    int32_t box_jobs = 24;   // staging 容量（专家个数），默认 = f_trans
    bool    force_box = false; // LLAMA_MOE_FORCE_BOX=1：所有 miss 都走 box，不管地址表有没有值（测试开关）
    ggml_backend_buffer_ptr box_buf;
    ggml_moe_cpu_box * box_h   = nullptr; // host address
    void             * box_dev = nullptr; // device address
    ggml_backend_buffer_ptr stage_buf;
    uint8_t * stage_base = nullptr; // host
    void    * stage_dev  = nullptr; // device
    size_t    stage_slot_bytes = 0;
    ggml_backend_buffer_ptr stage_tab_buf;
    int64_t * stage_tab_host = nullptr;
    void    * stage_tab_dev  = nullptr;
    std::unique_ptr<moe_box_worker> box_worker;

    // admission of the CPU-computed misses by DMA (second stream)
    int32_t adm_max = 64;
    // adaptive admission (LLAMA_MOE_CPU_ADMIT_PCIE = experts' worth of PCIe per forward, default 0 = off): the admissions of a forward
    // are capped at that budget minus the misses the GPU copied in the last forward, so they use the link when the copies leave it idle
    int32_t adm_pcie = 0;
    int32_t adm_cap  = 64;
    ggml_backend_t       adm_backend = nullptr;
    ggml_backend_event_t adm_event   = nullptr;
    struct adm_entry { int32_t ig, il, e, s, row; };
    std::vector<adm_entry> adm_pending;
    std::vector<std::vector<uint8_t>> adm_lock; // [group][slot]: being written
    std::vector<std::pair<int32_t, int32_t>> adm_want; // (il, e) of the CPU misses of the last forward
    size_t f_admit = 0, f_admit_dup = 0;
    // batched admission copies: the list lives in page-locked host memory the GPU reads (LLAMA_MOE_CPU_ADMIT_BATCH=0: memcpy each)
    struct copy_entry { const void * src; void * dst; long long n16; };
    typedef void (*copy_list_t)(ggml_backend_t, const void *, int);
    copy_list_t adm_copy_list = nullptr;
    ggml_backend_buffer_ptr adm_list_buf;
    copy_entry * adm_list_host = nullptr;
    void       * adm_list_dev  = nullptr;
    int32_t      adm_list_cap  = 0;
    std::vector<int64_t> f_desc_host; // [16*n_layer]: the device addresses of the page-locked host experts (see init_fetch)
    // fork: per-expert address table, layout [(il*n_expert + e)*f_addr_stride + w] (see init_fetch)
    //   表在 page-locked host memory 里，GPU kernel 通过 desc[14] 零拷贝查它 (zero-copy read)
    //   host 侧（admission 的 copy list）通过 f_addr_host 直接读同一份内存 (same buffer)
    ggml_backend_buffer_ptr f_addr_buf;
    int64_t * f_addr_host   = nullptr;
    void    * f_addr_dev    = nullptr; // 整张表的 device 基址（fetch_slots 按层加偏移）
    int32_t   f_addr_stride = 0; // 每层的专家张量数，各层相同，取最大值 (max over layers)
    // fork: 上一次 rebuild_addr_table() 看到的 host_ptr_epoch。初值 UINT64_MAX 强制第一次重填。
    uint64_t  f_addr_epoch  = UINT64_MAX;

    // fork: 每个 pinned range 的 device 基址（init_fetch 填），dev_of 用它把 host 指针换成 device address
    std::vector<uintptr_t> dev_base;
    uintptr_t dev_of(const void * p) const {
        if (p == nullptr) {
            return 0;
        }
        for (size_t i = 0; i < pinned.size() && i < dev_base.size(); ++i) {
            const uintptr_t a = (uintptr_t) pinned[i].addr;
            if ((uintptr_t) p >= a && (uintptr_t) p < a + pinned[i].size && dev_base[i] != 0) {
                return dev_base[i] + ((uintptr_t) p - a);
            }
        }
        return 0;
    }
    // fork: 段内 LRU 换区之后，把 (il, e) 的 device 地址表项改成它新 slot 的地址。arena 段的 slot 由
    //   cudaMallocHost 分配，拿得到 device address；pageable 段的 slot 拿不到，填 0。fetch 关闭时
    //   f_addr_host 是空指针（init_fetch 没有跑），这一步是 no-op；impl 重建时 init_fetch 会从外层的
    //   host 指针表把整张表重填一遍，所以跨 rebuild 不会丢。
    void sync_expert_addr(int32_t il, int32_t e) {
        if (!f_addr_host || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 ||
                e < 0 || e >= f_n_expert) {
            return;
        }
        for (size_t ip = 0; ip < layers[il].experts.size(); ++ip) {
            const uint8_t * h = host_expert(il, e, (int32_t) ip);
            f_addr_host[((size_t) il*(size_t) f_n_expert + (size_t) e)*(size_t) f_addr_stride + ip] = (int64_t) dev_of(h);
        }
    }

    // fork: 把 late 区（excl_reconcile 补读进来的锁页专家）登记进 pinned ranges 与 dev_base，让 dev_of 认得
    // 这块内存；之后调用方用 sync_expert_addr 把这些专家的地址表项补上，GPU 侧才能零拷贝读它们。
    // 这块内存由 cudaMallocHost 分配，锁页是分配方式保证的，不需要 register，所以 unregister_fn 留空。
    // dev_base 与 pinned 必须同步增长（dev_of 按两者的最小长度遍历），init_fetch 没跑过（fetch 关闭）时
    // 两边长度不一致，返回 false：late 区退回 pageable 语义（走 box），不做半吊子的登记。
    bool add_late_pinned(void * addr, size_t size) {
        if (addr == nullptr || size == 0 || devices.empty() || dev_base.size() != pinned.size()) {
            return false;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[0].backend));
        typedef void * (*dev_ptr_t)(void *);
        auto dev_ptr = (dev_ptr_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_buffer_device_ptr");
        if (dev_ptr == nullptr) {
            return false;
        }
        void * d = dev_ptr(addr);
        if (d == nullptr) {
            return false;
        }
        pinned.push_back({ addr, size, nullptr });
        dev_base.push_back((uintptr_t) d);
        return true;
    }

    // fork: 外层的 per-expert host 指针表（不随 impl 重建而销毁，见 llama_moe_cache 的成员注释）。
    //   impl 只借用它：auto_resident 重建（resize，以及 llama_context 主动 release_auto_resident）会销毁 impl，
    //   而 prefill 走 staging ring 恰恰是最需要这张表的路径。
    const std::vector<const uint8_t *> * host_ptr = nullptr;
    int32_t host_ptr_stride = 0; // 每层的专家张量数，各层相同，取最大值 (max over layers)
    int32_t host_n_expert   = 0;
    // fork: 与 host_ptr 同布局的 arena 标记（1 = 锁页 arena 段，0 = pageable 段），见 llama_moe_cache::host_arena
    const std::vector<uint8_t> * host_arena = nullptr;
    // fork: 排他式：外层（持有 L4 的 reader 与 host 落脚点表）。impl 只借用，auto_resident 重建时会换一个新的 impl。
    llama_moe_cache * owner = nullptr;

    // fork: (il, e, w) 的 host 指针，查不到返回 nullptr（调用方退回 data + e*nb[2]）
    const uint8_t * host_expert(int32_t il, int64_t e, int32_t w) const {
        if (!host_ptr || host_ptr->empty() || il < 0 || il >= (int32_t) layers.size() ||
                e < 0 || e >= host_n_expert || w < 0 || w >= host_ptr_stride) {
            return nullptr;
        }
        return (*host_ptr)[((size_t) il*host_n_expert + (size_t) e)*host_ptr_stride + (size_t) w];
    }

    // fork: 把 [e0, e1) 切成连续 host 内存的段，0 = 表里没有这一项（调用方退回单段算术）。
    // 段内保证：专家编号连续（first, first+1, ...）且 host 地址连续（每段一次传输）。段内 LRU 换区之后
    // 「专家编号顺序」与「段内 slot 顺序」不再一致，所以这里按地址连续性切段，而不是按 arena / pageable
    // 标记切段：标记切段在 2a 的初始布局下与地址切段等价，换区之后会把物理上不相邻的 slot 当成一段传出去。
    int32_t host_segments(int32_t il, int32_t w, int64_t e0, int64_t e1, llama_moe_cache::host_segment * out, int32_t max) const {
        if (!host_ptr || host_ptr->empty() ||
                il < 0 || il >= (int32_t) layers.size() || w < 0 || w >= host_ptr_stride ||
                e0 < 0 || e1 <= e0 || e1 > host_n_expert || max <= 0) {
            return 0;
        }
        if (w >= (int32_t) layers[il].experts.size() || layers[il].experts[w] == nullptr) {
            return 0;
        }
        const size_t es = (size_t) layers[il].experts[w]->nb[2];
        const size_t st = (size_t) host_ptr_stride;
        int32_t n = 0;
        for (int64_t e = e0; e < e1; ) {
            const uint8_t * p0 = (*host_ptr)[((size_t) il*(size_t) host_n_expert + (size_t) e)*st + (size_t) w];
            if (p0 == nullptr) {
                return 0;
            }
            int64_t end = e + 1;
            while (end < e1 &&
                   (*host_ptr)[((size_t) il*(size_t) host_n_expert + (size_t) end)*st + (size_t) w] == p0 + (size_t) (end - e)*es) {
                end++;
            }
            if (n >= max) {
                return 0;
            }
            out[n].ptr   = p0;
            out[n].first = e;
            out[n].n     = end - e;
            n++;
            e = end;
        }
        return n;
    }

    void init_cpu(const llama_model & model) {
        ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
        ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(dev);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        typedef void * (*dev_ptr_t)(void *);
        auto dev_ptr = (dev_ptr_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_buffer_device_ptr");
        const int64_t n_embd = model.hparams.n_embd;
        if (!hbt || !dev_ptr) {
            LLAMA_LOG_WARN("%s: no page-locked host buffer for the CPU help, disabled\n", __func__);
            cpu = false;
            return;
        }
        cpu_box_buf.reset(ggml_backend_buft_alloc_buffer(hbt, ggml_moe_cpu_box_size((int) n_embd)));
        if (!cpu_box_buf) {
            cpu = false;
            return;
        }
        cpu_box = (ggml_moe_cpu_box *) ggml_backend_buffer_get_base(cpu_box_buf.get());
        memset((void *) cpu_box, 0, ggml_moe_cpu_box_size((int) n_embd));
        cpu_box_dev = dev_ptr(cpu_box);
        if (!cpu_box_dev) {
            LLAMA_LOG_WARN("%s: no device address for the box, CPU help disabled\n", __func__);
            cpu = false;
            return;
        }

        auto w = std::make_unique<moe_cpu_worker>();
        w->box       = cpu_box;
        w->n_threads = cpu_threads;
        // fork: 同一张 per-expert host 指针表给 worker 线程用（表在外层，impl 重建也不会失效）
        w->h_ptr        = host_ptr && !host_ptr->empty() ? host_ptr->data() : nullptr;
        w->h_ptr_stride = host_ptr_stride;
        w->h_n_expert   = host_n_expert;
        if (const char * a = getenv("LLAMA_MOE_CPU_AFFINITY")) {
            // a list like 0,2,4 or a range like 0-15 (step: 0-15:2)
            std::string str = a, tok;
            for (size_t i = 0; i <= str.size(); ++i) {
                if (i == str.size() || str[i] == ',') {
                    if (!tok.empty()) {
                        int lo = 0, hi = 0, st = 1;
                        if (sscanf(tok.c_str(), "%d-%d:%d", &lo, &hi, &st) >= 2) {
                            for (int c = lo; c <= hi; c += std::max(1, st)) {
                                w->cpus.push_back(c);
                            }
                        } else {
                            w->cpus.push_back(atoi(tok.c_str()));
                        }
                    }
                    tok.clear();
                } else {
                    tok += str[i];
                }
            }
        }
        if (getenv("LLAMA_MOE_CPU_IDLE_MS")) {
            w->idle_us = 1000*(int64_t) std::max(1, atoi(getenv("LLAMA_MOE_CPU_IDLE_MS")));
        }
        w->layers.resize(layers.size());
        cpu_layer_ok.assign(layers.size(), 0);
        int n_ok = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].ig < 0) {
                continue;
            }
            const llama_layer & ml = model.layers[il];
            const ggml_tensor * t[3] = { ml.ffn_gate_exps, ml.ffn_up_exps, ml.ffn_down_exps };
            if (!t[0] || !t[1] || !t[2] || ml.ffn_gate_up_exps) {
                continue;
            }
            moe_cpu_layer & L = w->layers[il];
            L.n_embd = t[0]->ne[0];
            L.n_ff   = t[0]->ne[1];
            bool ok = L.n_embd == n_embd && t[1]->ne[0] == n_embd && t[1]->ne[1] == L.n_ff && t[2]->ne[0] == L.n_ff && t[2]->ne[1] == n_embd;
            for (int m = 0; m < 3 && ok; ++m) {
                const auto * tr = ggml_get_type_traits_cpu(t[m]->type);
                ok = tr && tr->vec_dot && ggml_get_type_traits_cpu(tr->vec_dot_type)->from_float &&
                     t[m]->ne[0] % ggml_blck_size(t[m]->type) == 0 && t[m]->ne[0] % ggml_blck_size(tr->vec_dot_type) == 0 && t[m]->data;
                L.w[m]    = (const uint8_t *) t[m]->data;
                L.nb1[m]  = t[m]->nb[1];
                L.nb2[m]  = t[m]->nb[2];
                L.type[m] = t[m]->type;
            }
            L.ok = ok;
            cpu_layer_ok[il] = ok;
            n_ok += ok;
        }
        if (n_ok == 0) {
            LLAMA_LOG_WARN("%s: no layer can use the CPU help, disabled\n", __func__);
            cpu = false;
            return;
        }
        worker = std::move(w);
        worker->start();

        if (getenv("LLAMA_MOE_CPU_ADMIT")) {
            adm_max = std::max(0, atoi(getenv("LLAMA_MOE_CPU_ADMIT")));
        }
        if (getenv("LLAMA_MOE_CPU_ADMIT_PCIE")) {
            adm_pcie = std::max(0, atoi(getenv("LLAMA_MOE_CPU_ADMIT_PCIE")));
        }
        adm_cap = adm_max;
        adm_lock.resize(std::max(1, f_pool_rows));
        for (const group & g : groups) {
            for (const group::part & p : g.parts) {
                if (p.pool_row >= 0) {
                    adm_lock[p.pool_row].assign(g.lru.n_slots, 0);
                }
            }
        }
        if (adm_max > 0) {
            adm_backend = ggml_backend_dev_init(dev, nullptr);
            adm_event   = adm_backend ? ggml_backend_event_new(dev) : nullptr;
            if (!adm_backend || !adm_event) {
                LLAMA_LOG_WARN("%s: no second stream for the admission of the CPU misses, they are not cached\n", __func__);
                adm_max = 0;
            }
        }
        const bool batch = !getenv("LLAMA_MOE_CPU_ADMIT_BATCH") || atoi(getenv("LLAMA_MOE_CPU_ADMIT_BATCH")) != 0;
        if (adm_max > 0 && batch) {
            adm_copy_list = (copy_list_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_copy_list");
            adm_list_cap  = adm_max*3;
            adm_list_buf.reset(ggml_backend_buft_alloc_buffer(hbt, sizeof(copy_entry)*adm_list_cap));
            if (adm_copy_list && adm_list_buf) {
                adm_list_host = (copy_entry *) ggml_backend_buffer_get_base(adm_list_buf.get());
                adm_list_dev  = dev_ptr(adm_list_host);
            }
            if (!adm_copy_list || !adm_list_dev || f_desc_host.empty()) {
                adm_copy_list = nullptr;
            }
        }
        LLAMA_LOG_WARN("%s: CPU help for the MoE cache misses: %d layers, %d threads, the first %d misses of a layer over PCIe, then up to %d jobs of experts with at most %d tokens%s\n", __func__,
                n_ok, cpu_threads, cpu_pcie, cpu_jobs, cpu_maxtok, (cpu_flags & GGML_MOE_CPU_VERIFY) ? ", VERIFY (all misses copied, the CPU results are compared)" : "");
    }

    bool cpu_enabled(int32_t il) const {
        return cpu && il >= 0 && il < (int32_t) cpu_layer_ok.size() && cpu_layer_ok[il];
    }

    ggml_tensor * cpu_recv(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * slots) const {
        return ggml_moe_cpu_recv(ctx, experts, slots, cpu_box_dev, cpu_flags);
    }

    // fork: 初始化 box 路径：分配 staging（独立小块 page-locked host memory）+ box 的 header + staging 的
    //   device 地址表，启动 CPU worker。staging 的布局见 moe_box_worker 的 area_off 说明。
    //   box 的 buffer 只有 header 那 4 KiB：box 只搬字节、不算专家，用不到 CPU help 那 852 KiB 的数据区
    //   （x 的副本 + job 结果，GGML_MOE_CPU_HDR 之后的 [MAX_TOK*n_embd] + [MAX_JOBS*n_embd]）。
    void init_box() {
        if (!box) {
            return;
        }
        ggml_backend_dev_t         dev = ggml_backend_get_device(devices[0].backend);
        ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(dev);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        typedef void * (*dev_ptr_t)(void *);
        auto dev_ptr = (dev_ptr_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_buffer_device_ptr");
        if (!hbt || !dev_ptr) {
            LLAMA_LOG_WARN("%s: no page-locked host buffer for the box path, disabled\n", __func__);
            box = false;
            return;
        }
        const int32_t n_layer = (int32_t) layers.size();
        const int32_t stride  = f_addr_stride;
        if (stride <= 0 || n_layer <= 0) {
            box = false;
            return;
        }
        // fork: staging 容量不超过 f_trans：fetch_enabled 保证一层的 distinct 专家数 <= n_tokens*n_expert_used
        //   <= f_trans，所以「一层内 box job 超过 staging 容量」在正常配置下不会发生（plan kernel 里有兜底标志）。
        box_jobs = std::min(box_jobs, f_trans);
        if (box_jobs <= 0) {
            box = false;
            return;
        }
        std::vector<int32_t> n_w((size_t) n_layer, 0);
        std::vector<size_t>  w_size((size_t) n_layer*(size_t) stride, 0);
        std::vector<size_t>  max_size((size_t) stride, 0);
        for (int32_t il = 0; il < n_layer; ++il) {
            if (layers[il].ig < 0) {
                continue;
            }
            const int32_t nw = (int32_t) std::min<size_t>(layers[il].experts.size(), (size_t) stride);
            n_w[(size_t) il] = nw;
            for (int32_t w = 0; w < nw; ++w) {
                const size_t es = (size_t) layers[il].experts[w]->nb[2];
                w_size[(size_t) il*(size_t) stride + (size_t) w] = es;
                max_size[(size_t) w] = std::max(max_size[(size_t) w], es);
            }
        }
        size_t total = 0;
        std::vector<size_t> area_off((size_t) stride, 0);
        for (int32_t w = 0; w < stride; ++w) {
            area_off[(size_t) w] = total;
            total += (size_t) box_jobs*max_size[(size_t) w];
        }
        if (total == 0) {
            box = false;
            return;
        }
        stage_buf.reset(ggml_backend_buft_alloc_buffer(hbt, total));
        box_buf.reset(ggml_backend_buft_alloc_buffer(hbt, GGML_MOE_CPU_HDR));
        const size_t n_tab = (size_t) box_jobs*(size_t) stride;
        stage_tab_buf.reset(ggml_backend_buft_alloc_buffer(hbt, n_tab*sizeof(int64_t)));
        if (!stage_buf || !box_buf || !stage_tab_buf) {
            LLAMA_LOG_WARN("%s: no page-locked memory for the staging of the box path, disabled\n", __func__);
            box = false;
            return;
        }
        stage_base     = (uint8_t *) ggml_backend_buffer_get_base(stage_buf.get());
        stage_dev      = dev_ptr(stage_base);
        box_h          = (ggml_moe_cpu_box *) ggml_backend_buffer_get_base(box_buf.get());
        box_dev        = dev_ptr(box_h);
        stage_tab_host = (int64_t *) ggml_backend_buffer_get_base(stage_tab_buf.get());
        stage_tab_dev  = dev_ptr(stage_tab_host);
        if (!stage_dev || !box_dev || !stage_tab_dev) {
            LLAMA_LOG_WARN("%s: no device address for the staging of the box path, disabled\n", __func__);
            box = false;
            return;
        }
        memset(stage_base, 0, total);
        memset((void *) box_h, 0, GGML_MOE_CPU_HDR);
        for (int32_t k = 0; k < box_jobs; ++k) {
            for (int32_t w = 0; w < stride; ++w) {
                stage_tab_host[(size_t) k*(size_t) stride + (size_t) w] =
                    (int64_t) ((uintptr_t) stage_dev + area_off[(size_t) w] + (size_t) k*max_size[(size_t) w]);
            }
        }
        // fork: in-flight 引用表，box worker 与主线程共用（见 impl 的 inflight 成员说明）。
        if (host_n_expert > 0 && n_layer > 0) {
            const size_t n_inf = (size_t) n_layer*(size_t) host_n_expert;
            inflight.reset(new std::atomic<uint8_t>[n_inf]);
            for (size_t i = 0; i < n_inf; ++i) {
                inflight[i].store(0, std::memory_order_relaxed);
            }
        }
        auto wk = std::make_unique<moe_box_worker>();
        wk->box          = box_h;
        wk->stage        = stage_base;
        wk->cap          = box_jobs;
        wk->h_ptr        = host_ptr && !host_ptr->empty() ? host_ptr->data() : nullptr;
        wk->h_ptr_stride = host_ptr_stride;
        wk->h_n_expert   = host_n_expert;
        wk->n_layer      = n_layer;
        wk->stride       = stride;
        wk->n_w          = std::move(n_w);
        wk->w_size       = std::move(w_size);
        wk->area_off     = std::move(area_off);
        wk->max_size     = std::move(max_size);
        wk->owner        = owner;
        wk->inflight     = inflight.get();
        box_worker = std::move(wk);
        box_worker->start();
        force_box = getenv("LLAMA_MOE_FORCE_BOX") != nullptr;
        LLAMA_LOG_WARN("%s: box path for the experts without a device address: %d staging slots, %.2f MiB of page-locked memory%s\n",
                __func__, box_jobs, total/1048576.0,
                force_box ? ", LLAMA_MOE_FORCE_BOX (every miss goes through the box)" : "");
    }

    // fork: 外层 llama_moe_cache 在 impl 构造之后才设 owner（见 llama_moe_cache::resize），box worker 的 L4 读入要用它。
    void set_owner(llama_moe_cache * o) {
        owner = o;
        if (box_worker) {
            box_worker->owner = o;
        }
    }

    void init_fetch() {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[0].backend));
        typedef void * (*dev_ptr_t)(void *);
        auto dev_ptr = (dev_ptr_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_buffer_device_ptr");
        if (!dev_ptr || pinned.empty()) {
            LLAMA_LOG_WARN("%s: no device address for the page-locked experts, GPU-side lookup disabled\n", __func__);
            fetch = false;
            return;
        }
        dev_base.assign(pinned.size(), 0);
        for (size_t i = 0; i < pinned.size(); ++i) {
            dev_base[i] = (uintptr_t) dev_ptr(pinned[i].addr);
        }
        // fork: per-expert address table, layout [(il*n_expert + e)*n_w + w] (kernel reads it through desc[14])
        //   kernel 不再假设「一层的专家在主机内存里连续」，而是查这张表 (no contiguity assumption)
        //   放在 page-locked host memory 而不是 device memory：后面第 2 步的 LRU 会频繁更新表项 (LRU updates)
        //   CPU 写 page-locked host 是零成本，device memory 每次更新都要 H2D 传输 (no H2D per update)
        int32_t n_w_stride = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].ig >= 0) {
                n_w_stride = std::max(n_w_stride, (int32_t) layers[il].experts.size());
            }
        }
        ggml_backend_dev_t         dev = ggml_backend_get_device(devices[0].backend);
        ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(dev);
        const size_t n_addr = (size_t) layers.size()*f_n_expert*n_w_stride;
        f_addr_buf.reset(hbt ? ggml_backend_buft_alloc_buffer(hbt, n_addr*sizeof(int64_t)) : nullptr);
        int64_t * addr     = f_addr_buf ? (int64_t *) ggml_backend_buffer_get_base(f_addr_buf.get()) : nullptr;
        void    * addr_dev = addr ? dev_ptr(addr) : nullptr;
        if (!addr || !addr_dev) {
            LLAMA_LOG_ERROR("%s: no page-locked buffer for the per-expert address table, GPU-side lookup disabled\n", __func__);
            fetch = false;
            return;
        }
        memset(addr, 0, n_addr*sizeof(int64_t));
        f_addr_host   = addr;
        f_addr_dev    = addr_dev;
        f_addr_stride = n_w_stride;

        std::vector<int64_t> desc(16*layers.size(), 0);
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.ig < 0) {
                continue;
            }
            const group & g = groups[l.ig];
            const group::part & p = g.parts[l.ip];
            GGML_ASSERT(l.experts.size() <= 3);
            desc[16*il + 0] = (int64_t) l.experts.size();
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                // fork: slot 化之后 tensor->data 只指向该张量的第一个 slot，一层的专家在 host 内存里最多两段。
                // desc[1 + 3*ip] 保持原样填写，别的代码路径可能还在用 (kept for other paths)。
                desc[16*il + 1 + 3*ip] = (int64_t) dev_of(l.experts[ip]->data);
                GGML_ASSERT(l.experts[ip]->ne[2] == f_n_expert);
                for (int32_t e = 0; e < f_n_expert; ++e) {
                    // fork: 逐专家查 slot 的 device 地址。锁页 arena 段的 slot 由 cudaMallocHost 分配，
                    // 拿得到 device address；pageable 段的 slot 拿不到，填 0 —— k_moe_fetch_copy 读到 0
                    // 就是垃圾，所以这一版的 fetch 全局关闭（见 impl 构造里的说明），下一步恢复。
                    // fork: h == nullptr 表示这个专家不在 host（L1 计划内 / 只在 L4 的 GGUF 里）。表项必须是 0：
                    //   k_moe_fetch_plan 用「表项为 0」判定该专家没有 device address、必须走 box 路径由 CPU worker
                    //   从 GGUF 搬进 staging。排他式下 data + e*nb[2] 指向物理 slot e = 专家 n1+e（另一个专家），
                    //   非 0 会被判成「在 host」而走 copy 路径，把错的专家拷进 L1。
                    //   （init_fetch 之后每轮 begin_forward_impl 会 rebuild_addr_table() 整张重填，所以这里的
                    //    表项只活到第一次 forward；填 0 是让这段时间也正确，不是依赖那次重填。）
                    const uint8_t * h = host_expert(il, e, (int32_t) ip);
                    const uintptr_t a = h ? dev_of(h) : 0;
                    addr[((size_t) il*f_n_expert + e)*n_w_stride + ip] = (int64_t) a;
                }
                desc[16*il + 2 + 3*ip] = (int64_t) l.experts[ip]->nb[2];
                // fork: the auto_resident storage of the partition of this layer (its type layout), the slots of the layer are
                // the slots of this partition
                desc[16*il + 3 + 3*ip] = (int64_t) (uintptr_t) p.auto_resident[ip]->data;
                desc[16*il + 10 + ip]   = (int64_t) l.experts[ip]->type;
                GGML_ASSERT(p.auto_resident[ip]->type == l.experts[ip]->type && p.auto_resident[ip]->nb[2] == l.experts[ip]->nb[2]);
            }
            desc[16*il + 13] = (int64_t) p.base; // first slot of the partition in the LRU of the group (host side only)
            // fork: device address of this layer's address table, the kernel indexes it with desc[0] (n_w)
            //   该层 per-expert 地址表的 device address，按字节的算术 (byte arithmetic)
            desc[16*il + 14] = (int64_t) ((uintptr_t) addr_dev + (size_t) il*f_n_expert*n_w_stride*sizeof(int64_t));
        }
        const int64_t t_desc_us = ggml_time_us();
        ggml_backend_tensor_set(f_desc, desc.data(), 0, ggml_nbytes(f_desc));
        f_desc_host = desc;
        LLAMA_LOG_INFO("%s: the description of the layers is uploaded in %.2f ms\n", __func__,
                (ggml_time_us() - t_desc_us)/1000.0);

        f_host.assign((size_t) f_row*layers.size(), 0);
        f_pool_host.assign((size_t) (1 + f_pool)*std::max(1, f_pool_rows), 0);
        f_peak.assign(std::max(1, f_pool_rows), 64.0f);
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
        f_reserved.resize(std::max(1, f_pool_rows));
        for (const group & g : groups) {
            for (const group::part & p : g.parts) {
                if (p.pool_row >= 0) {
                    f_reserved[p.pool_row].assign(g.lru.n_slots, 0);
                }
            }
        }
        init_box();
        const int64_t t_bf_us = ggml_time_us();
        begin_forward_impl(/*read =*/ false);
        LLAMA_LOG_INFO("%s: the first forward is prepared in %.2f ms\n", __func__,
                (ggml_time_us() - t_bf_us)/1000.0);
        LLAMA_LOG_WARN("%s: GPU-side MoE cache lookup: %d free slots per type partition, %d transient slots, state %.1f KiB, %zu groups, %d slots in group 0\n", __func__,
                f_pool, f_trans, ggml_nbytes(f_state)/1024.0, groups.size(), groups[0].lru.n_slots);
    }

    bool fetch_enabled(int32_t il, int64_t n_tokens) const {
        return fetch && il >= 0 && il < (int32_t) layers.size() && layers[il].ig >= 0 && layers[il].ip >= 0 &&
            groups[layers[il].ig].parts[layers[il].ip].fetch &&
            n_tokens <= 8 && n_tokens*n_expert_used <= f_trans && n_tokens*n_expert_used <= f_trace;
    }

    double miss_rate() const {
        return f_miss_rate;
    }

    bool miss_rate_valid() const {
        return f_miss_rate_valid;
    }

    ggml_tensor * fetch_slots(ggml_context * ctx, int32_t il, ggml_tensor * ids, ggml_tensor * x) const {
        const group & g = groups[layers[il].ig];
        // fork: the pool, the transient slots and the all-zero slot of the partition of this layer (the slot
        // indices are the indices of the auto_resident storage of the partition)
        const group::part & p = g.parts[layers[il].ip];
        ggml_tensor * st = ggml_view_1d(ctx, f_state, f_row, il*f_state->nb[1]);
        ggml_tensor * de = ggml_view_1d(ctx, f_desc, 16, il*f_desc->nb[1]);
        ggml_tensor * po = ggml_view_1d(ctx, f_pools, 1 + f_pool, p.pool_row*f_pools->nb[1]);
        ggml_tensor * res = ggml_moe_fetch(ctx, ids, st, de, po, f_n_expert, f_trace, p.n_slots - f_trans, f_trans);
        if (x != nullptr && cpu_enabled(il)) {
            // the plan kernel writes il into the box for the worker
            ggml_moe_fetch_set_cpu(res, x, cpu_box_dev, p.n_slots, cpu_pcie, cpu_flags);
            int32_t * p = (int32_t *) res->op_params;
            p[10] = il;
            p[11] = cpu_jobs;
            p[12] = cpu_maxtok;
        }
        return res;
    }

    void begin_forward() {
        if (heat) {
            heat->forwards++;
        }
        if (worker) {
            worker->wake();
        }
        if (box_worker) {
            box_worker->wake();
        }
        if (fetch) {
            begin_forward_impl(/*read =*/ true);
        }
    }

    // fork: 重建 per-expert device 地址表。排他式下 host 的落脚点每轮都在变（换入 L1 -> 作废，写回 -> 指向
    //   L2 预留空位，L2 -> L3 -> L4 丢弃），GPU 侧零拷贝读的地址必须跟着变。
    //   表在 page-locked host memory 里，CPU 写零成本、GPU 零拷贝读；整张重填每轮一次
    //   （41 层 x 256 专家 x 3 张量 = 31536 项），远小于一次 PCIe 往返。
    void rebuild_addr_table() {
        if (!f_addr_host) {
            return;
        }
        // fork: 这张表只在 host 落脚点变化时需要动。两条触发：
        //   1. 外层的 host_ptr_epoch 变了（excl_reconcile 补读 late 区 / 第一次 / impl 重建后）-> 全量重填；
        //   2. 否则只更新 wb_state 记下的脏 key（clear_home / set_home_slot 改过落脚点的那些专家）。
        //   稳态下每轮只有个位数个专家换入 / 写回，全量重填 41 x 256 x 3 = 31488 项（每项一次 host_expert
        //   查表 + 一次 dev_of 线性扫 40 个 pinned ranges）实测要 182 us/token，是纯浪费。
        const uint64_t epoch = owner != nullptr ? owner->host_ptr_epoch : 0;
        if (epoch != f_addr_epoch) {
            f_addr_epoch = epoch;
            for (size_t il = 0; il < layers.size(); ++il) {
                if (layers[il].ig < 0) {
                    continue;
                }
                for (int32_t e = 0; e < f_n_expert; ++e) {
                    for (size_t ip = 0; ip < layers[il].experts.size(); ++ip) {
                        const uint8_t * h = host_expert((int32_t) il, e, (int32_t) ip);
                        f_addr_host[((size_t) il*(size_t) f_n_expert + (size_t) e)*(size_t) f_addr_stride + ip] = (int64_t) dev_of(h);
                    }
                }
            }
            if (wb != nullptr) {
                wb->addr_dirty.clear();
            }
            return;
        }
        if (wb == nullptr || wb->addr_dirty.empty()) {
            return;
        }
        for (const int32_t key : wb->addr_dirty) {
            const int32_t il = key / f_n_expert;
            const int32_t e  = key % f_n_expert;
            if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || e < 0 || e >= f_n_expert) {
                continue;
            }
            for (size_t ip = 0; ip < layers[il].experts.size(); ++ip) {
                const uint8_t * h = host_expert(il, e, (int32_t) ip);
                f_addr_host[((size_t) il*(size_t) f_n_expert + (size_t) e)*(size_t) f_addr_stride + ip] = (int64_t) dev_of(h);
            }
        }
        wb->addr_dirty.clear();
    }

    void begin_forward_impl(bool read) {
        // fork: 打印 slot_map 不一致的细节（默认关闭）。
        static const bool mismatch_log = getenv("LLAMA_MOE_MISMATCH_LOG") != nullptr;
        // fork: begin_forward_impl 的分段耗时（LLAMA_MOE_FWD_PROF=N：每 N 轮打印一次平均，默认关闭）。
        //   每一轮（= 每个 decode token）跑一次，这里的每一微秒都是固定开销，与 L1 容量、命中率无关 ——
        //   定位「decode 比基线慢」时先看这一行。关闭时只有一次 prof_every > 0 的判断，不取时间戳。
        static const int64_t prof_every = getenv("LLAMA_MOE_FWD_PROF") ? atoll(getenv("LLAMA_MOE_FWD_PROF")) : 0;
        static int64_t p_n = 0, p_sync = 0, p_body = 0, p_addr = 0, p_total = 0;
        static int64_t p_gpu_ns = 0, p_gpu_n = 0, p_lay_ns = 0, p_lay_n = 0;
        const int64_t p_t0 = prof_every > 0 ? ggml_time_us() : 0;
        ggml_backend_t be = devices[0].backend;
        const int32_t NE = f_n_expert;
        const int32_t o_nt = NE, o_tr = NE + 1, o_nm = o_tr + 2*f_trace;
        if (read) {
            ggml_backend_synchronize(be);
            ggml_backend_tensor_get(f_state, f_host.data(), 0, ggml_nbytes(f_state));
            ggml_backend_tensor_get(f_pools, f_pool_host.data(), 0, ggml_nbytes(f_pools));
            f_forwards++;
            f_trace_fwd++;
            if (heat) {
                heat->gpu_fwd++;
                // fork: fetch 路径的专家热度。原来的计数点在 impl::copy（host-side slot map）与 CPU help 里，
                //   decode 走 fetch GPU-side lookup 时一个都不累加 —— 实测 LLAMA_MOE_HEAT_STATS 落盘的文件
                //   全是 0。f_state 刚刚读回 host，trace 里就是本轮每层的 (专家, slot) 选择。
                for (size_t il = 0; il < layers.size(); ++il) {
                    if (layers[il].ig < 0) {
                        continue;
                    }
                    const int32_t * row   = &f_host[(size_t) il*(size_t) f_row];
                    const int32_t   n_t   = std::min(row[NE], (int32_t) f_trace);
                    const int32_t * trace = row + NE + 1;
                    for (int32_t t = 0; t < n_t; ++t) {
                        const int32_t ex = trace[2*(size_t) t];
                        if (ex >= 0 && ex < NE) {
                            heat->gpu[(size_t) il*(size_t) NE + (size_t) ex]++;
                        }
                    }
                }
            }
        }
        const int64_t p_t1 = prof_every > 0 ? ggml_time_us() : 0;
        f_calls++;

        // 0. the experts admitted by DMA during the last forward are mapped to their slots
        if (!adm_pending.empty()) {
            ggml_backend_event_synchronize(adm_event);
            for (const adm_entry & a : adm_pending) {
                group & g = groups[a.ig];
                adm_lock[a.row][a.s] = 0;
                if (g.lru.slot_map[a.il][a.e] >= 0 || g.lru.key_of[a.s] >= 0) {
                    // 期间被别的路径用了。key_of < 0 说明它还空着（admission 没成功占住它），放回空闲栈；
                    // 旧代码这里只写了一句注释「the slot stays free」却什么都没做，slot 就永久消失了。
                    f_admit_dup++;
                    if (g.lru.key_of[a.s] < 0) {
                        g.lru.free_push(a.s);
                    }
                    continue;
                }
                g.lru.slot_map[a.il][a.e] = a.s;
                g.lru.occupy(a.s, a.il*NE + a.e);
                f_admit++;
            }
            adm_pending.clear();
        }
        adm_want.clear();

        // 1. the trace of the last forward: the hits are touched, the new experts are bound to the slot the GPU gave them
        std::vector<int32_t> miss_g(std::max(1, f_pool_rows), 0);
        // fork: the trace holds one entry per distinct expert of the layer, so the counters below are the
        // share of the distinct experts that were not in the cache
        size_t sel_total = 0;
        size_t miss_total = 0;
        for (size_t il = 0; read && il < layers.size(); ++il) {
            if (layers[il].ig < 0) {
                continue;
            }
            group & g = groups[layers[il].ig];
            const int32_t * row = &f_host[(size_t) f_row*il];
            const int32_t nt = std::min(row[o_nt], f_trace);
            sel_total += nt;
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
                // fork: 热度统计。trace 是这条路径已经读回 host 的数据，这里只是计数，不引入同步；
                // 一个条目是该层该 forward 的一个 distinct 专家（被 CPU 接手的 miss 也算被选中）
                if (heat && e >= 0 && e < heat->n_expert) {
                    heat->gpu[(size_t) il*heat->n_expert + e]++;
                    heat->gpu_sel++;
                }
                if (v & (1 << 28)) {
                    f_cpu++;
                    if (adm_max > 0 && (int32_t) adm_want.size() < adm_cap && e >= 0 && e < NE) {
                        adm_want.emplace_back((int32_t) il, e);
                    }
                    continue;
                }
                const int32_t s = v & ((1 << 29) - 1);
                if (v & ((1 << 29) | (1 << 30))) {
                    miss_g[g.parts[layers[il].ip].pool_row]++;
                    miss_total++;
                }
                if (v & (1 << 29)) {
                    f_tr++;
                    continue;
                }
                // fork: the slot is the index of the slot inside the partition of the layer, the lists of the LRU
                // are indexed by the slot of the whole group
                const group::part & pt = g.parts[layers[il].ip];
                const int32_t pb = pt.base;
                if (s < 0 || s >= pt.n_slots || e < 0 || e >= NE) {
                    continue;
                }
                const int32_t sg = s + pb;
                // fork: a slot of another partition cannot hold the experts of this layer (wrong type)
                if (sg >= g.lru.n_slots || g.lru.part_of[sg] != layers[il].ip) {
                    f_mismatch++;
                    continue;
                }
                if (v & (1 << 30)) {
                    const int32_t key = (int32_t) il*NE + e;
                    if (g.lru.key_of[sg] >= 0 && g.lru.key_of[sg] != key) {
                        g.lru.slot_map[g.lru.key_of[sg] / NE][g.lru.key_of[sg] % NE] = -1;
                    }
                    const int32_t old = g.lru.slot_map[il][e];
                    if (old >= 0 && old < pt.n_slots && old != s) {
                        // fork: 这个专家之前占的另一个 slot 变空，必须进空闲栈 —— 只清 key_of 会让它从空闲栈
                        //   和 in_lru 两边都消失（实测 partition 1 的 3014 个 slot 全部泄漏，free 0 / live 0）。
                        g.lru.release(old + pb);
                    }
                    // fork: 必须走 occupy()：它同时做 free_remove + key_of + last_used + in_lru = 1。旧代码手写
                    //   key_of + touch()，而 touch 在 in_lru == 0 时是 no-op（pool 独占的 slot 已经被 free_remove
                    //   出空闲栈），于是 slot 变成 key_of >= 0 / in_lru = 0 / free_pos = -1 的三不管状态：
                    //   submit_round 扫 in_lru 找不到它（写回无米下锅），find_free 也取不到它（pool 换不进新专家）。
                    //   实测 new 恒为 0、transient 暴涨、evicted 恒为 0，BLOCKED 6873 次。
                    g.lru.occupy(sg, key);
                    g.lru.slot_map[il][e] = s;
                    f_new++;
                    // fork: 排他式：专家被 GPU 换进 L1，host 的落脚点作废、L2 / L3 预留空位归还（一个专家只有一份）。
                    //   begin_forward_impl(read=true) 开头已经 ggml_backend_synchronize(be)，copy kernel 读完了落脚点，
                    //   现在归还空位不会覆盖在飞 DMA 的源；submit_round 在本函数之前已经跑完，下一轮才会用到这些空位。
                    if (wb != nullptr && wb->exclusive) {
                        wb->release_home(key);
                    }
                } else if (g.lru.slot_map[il][e] == s) {
                    g.lru.touch(sg);
                    f_hit++;
                } else {
                    f_mismatch++;
                    // fork: GPU 说专家 e 命中在 slot s（没有 NEW / TRANS 标志），host 的 slot_map[il][e] 却是别的值。
                    //   只在 LLAMA_MOE_MISMATCH_LOG 打开时打印，看清是哪一种不一致。
                    if (mismatch_log) {
                        LLAMA_LOG_WARN("moe mismatch: il=%d e=%d gpu_slot=%d host_slot=%d key_of[gpu_slot]=%d "
                                       "slot_of[key]=%d flags=0x%x\n",
                                il, e, s, g.lru.slot_map[il][e], g.lru.key_of[sg],
                                g.lru.key_of[sg] >= 0 ? g.lru.slot_map[g.lru.key_of[sg] / NE][g.lru.key_of[sg] % NE] : -1,
                                (unsigned) (v >> 29));
                    }
                }
            }
        }

        // fork: the share of the distinct experts of the last forward that were not in the cache. it is the
        // predictor for the next forward: the forwards that do not use the GPU side lookup have no trace, so
        // the value is only refreshed by a decode.
        if (sel_total > 0) {
            f_miss_rate       = (double) miss_total / (double) sel_total;
            f_miss_rate_valid = true;
        }

        // 2. the free pool of each group: the slots the GPU did not take stay if nothing took them since, the rest are the least
        //    recently used slots (evicted now)
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            for (size_t k = 0; k < g.parts.size(); ++k) {
                const group::part & p = g.parts[k];
                if (p.pool_row < 0) {
                    continue;
                }
                auto & reserved = f_reserved[p.pool_row];
                int32_t * pl = &f_pool_host[(size_t) (1 + f_pool)*p.pool_row];
                int32_t n = 0;
                const int32_t left = read ? std::min(std::max(pl[0], 0), f_pool) : 0;
                // fork: the pool holds the index of the slot inside the partition (the kernel uses it as the row
                // of the bank), the LRU lists are indexed by the slot of the whole group
                const int32_t pb = p.base;
                // fork: 上一轮 pool 独占的 slot（free_remove 出了空闲栈）里，GPU 没用上的那些必须放回去 ——
                // 不放就是每轮泄漏一批：实测 partition 1 的 3014 个 slot 全部消失（free 0 / live 0），于是
                // 「降级最冷的」无米下锅，每轮都 BLOCKED。admission 锁住的不还（它的 DMA 还在飞）。
                for (int32_t i = 0; i < left; ++i) {
                    const int32_t s  = pl[1 + i];
                    const int32_t sg = s + pb;
                    if (s >= 0 && s < p.n_slots && g.lru.key_of[sg] < 0 && g.lru.free_pos[sg] < 0 &&
                            !(!adm_lock.empty() && adm_lock[p.pool_row][sg])) {
                        g.lru.free_push(sg);
                    }
                }
                std::fill(reserved.begin(), reserved.end(), 0);
                for (int32_t i = 0; i < left; ++i) {
                    const int32_t s  = pl[1 + i];
                    const int32_t sg = s + pb;
                    if (s >= 0 && s < p.n_slots && g.lru.key_of[sg] < 0 &&
                            !(!adm_lock.empty() && adm_lock[p.pool_row][sg])) {
                        // fork: pool 独占：从空闲栈取出。留在栈里靠 reserved 挡 plan() 会让 find_free 每次遍历整条栈
                        //（8 GB 档 pool 保留的 slot 多，实测 decode 从 48 t/s 掉到 5 t/s）。独占的代价是 plan() 在这一层
                        // 拿不到 slot 时要走 block_and_reap —— 那是真实的资源不足，诊断里报的是本 partition 的空闲数。
                        g.lru.free_remove(sg);
                        reserved[sg] = 1;
                        pl[1 + n++] = s;
                    }
                }
                if (read) {
                    f_peak[p.pool_row] = std::max((float) miss_g[p.pool_row], 0.9f*f_peak[p.pool_row]);
                }
                const int32_t want = std::min(f_pool, std::max(8, (int32_t) (1.5f*f_peak[p.pool_row]) + 4));
                // fork: the least recently used slot of this partition
                // fork: 只取 free pool 里已经写回完成的空 slot，不再淘汰有专家的 slot（理由同 plan()）：正常淘汰的
                // host 副本必须等它的写回 event 完成才能被 H2D 覆盖，否则 host 副本里混进新专家的数据。free pool
                // 空了就停 —— 这一层本轮少几个 slot 是安全的（GPU 侧 lookup 会把 miss 交给 box / L4 路径）。
                for (int32_t taken = 0; n < want && taken < g.lru.n_slots; ++taken) {
                    int32_t v = g.lru.find_free(k, &reserved);
                    if (v < 0) {
                        // fork: free pool 空了 —— 必须阻塞等后台写回（异常路径：异步队列堆满），不能直接少给 slot：
                        // 少给的 slot 会让这一层的 miss 全部落到 transient（每次都要走 box / staging），实测 8 GB 档
                        // transient 从 0..23 涨到 694..877、命中率从 85..91% 掉到 64..71%。
                        if (wb != nullptr) {
                            wb->block_and_reap(this, want - n, (int32_t) k);
                            v = g.lru.find_free(k, &reserved);
                        }
                        if (v < 0) {
                            break;
                        }
                    }
                    if (!adm_lock.empty() && adm_lock[p.pool_row][v]) {
                        reserved[v] = 1; // 本轮不可用，标记后继续找下一个
                        continue;
                    }
                    // fork: pool 独占：从空闲栈取出（空 slot 不在 cold 里，touch 对它是 no-op）
                    g.lru.free_remove(v);
                    reserved[v] = 1;
                    pl[1 + n++] = v - pb;
                }
                pl[0] = n;
            }
        }

        // the admission budget of the next forward from this forward's GPU copies
        if (read && adm_pcie > 0) {
            int32_t copies = 0;
            for (int32_t m : miss_g) {
                copies += m;
            }
            adm_cap = std::min(adm_max, std::max(0, adm_pcie - copies));
        }

        // 2b. admission of the CPU misses of the last forward: each gets the least recently used slot that is not in a pool, the copy
        //     runs by DMA on the second stream while the next forward computes; the slot is mapped at the next begin_forward
        if (read && !adm_want.empty()) {
            int32_t n_list = 0;
            for (const auto & w : adm_want) {
                const int32_t il = w.first, e = w.second;
                const int32_t ig = layers[il].ig;
                group & g = groups[ig];
                if (g.lru.slot_map[il][e] >= 0) {
                    continue;
                }
                bool dup = false;
                for (const adm_entry & a : adm_pending) {
                    dup = dup || (a.il == il && a.e == e);
                }
                if (dup) {
                    continue;
                }
                const layer & l = layers[il];
                const group::part & p = g.parts[l.ip];
                const int32_t row = p.pool_row;
                // fork: 扫描该 partition 的 slot 段，找最冷且未被 reserved / adm_lock 的有专家 slot。旧链表用
                // touch 轮转（把跳过的移到尾部，改变 LRU 顺序），新结构按 last_used 找最小，不改顺序。
                int32_t  v      = -1;
                uint64_t best_t = 0;
                {
                    const int32_t pbase = g.lru.part_base[(size_t) l.ip];
                    const int32_t pn    = g.lru.n_part_slots[(size_t) l.ip];
                    for (int32_t i = 0; i < pn; ++i) {
                        const int32_t c = pbase + i;
                        if (!g.lru.in_lru[(size_t) c] || f_reserved[row][c] || adm_lock[row][c]) {
                            continue;
                        }
                        const uint64_t t = g.lru.last_used[(size_t) c];
                        if (v < 0 || t < best_t) {
                            v      = c;
                            best_t = t;
                        }
                    }
                }
                if (v < 0) {
                    // cold 里没有可用的：退而取空闲栈里的空 slot（它没有专家要淘汰，admission 直接用它）
                    v = g.lru.find_free(l.ip, &f_reserved[row]);
                    if (v >= 0 && !adm_lock.empty() && adm_lock[row][v]) {
                        v = -1;
                    }
                }
                if (v < 0) {
                    continue;
                }
                const int32_t key = g.lru.key_of[v];
                if (key >= 0) {
                    g.lru.slot_map[key / NE][key % NE] = -1;
                    f_evict++;
                }
                // fork: 锁住期间谁也不能分配它 —— 从 cold 移除、key_of 置 -1，但**不进空闲栈**
                g.lru.evict_locked(v);
                adm_lock[row][v] = 1;
                // fork: the auto_resident storage of the partition, the slots are indexed from p.base
                for (size_t ipx = 0; ipx < l.experts.size(); ++ipx) {
                    const size_t es = l.experts[ipx]->nb[2];
                    if (adm_copy_list && n_list < adm_list_cap && es % 16 == 0) {
                        copy_entry & c = adm_list_host[n_list++];
                        c.src = (const void *) (uintptr_t) f_addr_host[((size_t) il*f_n_expert + e)*f_addr_stride + ipx]; // fork: 查 per-expert 地址表 (table lookup)
                        c.dst = (uint8_t *) p.auto_resident[ipx]->data + (size_t) (v - p.base)*es;
                        c.n16 = (long long) (es/16);
                    } else {
                        // fork: 查 per-expert host 指针表 (table lookup)，查不到退回原来的算术
                        const uint8_t * h = host_expert(il, e, (int32_t) ipx);
                        ggml_backend_tensor_set_async(adm_backend, p.auto_resident[ipx], h ? h : (const uint8_t *) l.experts[ipx]->data + (size_t) e*es, (size_t) (v - p.base)*es, es);
                    }
                }
                adm_pending.push_back({ ig, il, e, v, row });
            }
            if (n_list > 0) {
                adm_copy_list(adm_backend, adm_list_dev, n_list);
            }
            if (!adm_pending.empty()) {
                ggml_backend_event_record(adm_event, adm_backend);
            }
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
            // fork: box 参数写进 state row 的尾部（见 ggml_moe_fetch_state_size），GPU 侧的 plan / box_wait /
            //   copy 直接从 state 读。op_params 只有 GGML_MAX_OP_PARAMS 字节（16 个 I32），CPU help 已经用到
            //   p[12]，box 的 64 位地址装不下 —— 放在这里，dev_jobs 紧跟其后，CPU help 的 i_jobs 不受影响。
            int32_t * boxp = row + o_nm + 1 + 2*f_trace;
            if (box && box_h != nullptr && stage_tab_dev != nullptr) {
                const uint64_t b = (uint64_t) (uintptr_t) box_dev;
                const uint64_t t = (uint64_t) (uintptr_t) stage_tab_dev;
                boxp[0] = (int32_t) (b & 0xffffffffu);
                boxp[1] = (int32_t) (b >> 32);
                boxp[2] = (int32_t) (t & 0xffffffffu);
                boxp[3] = (int32_t) (t >> 32);
                boxp[4] = box_jobs | (force_box ? (1 << 30) : 0);
                boxp[5] = (int32_t) il;
            } else {
                memset(boxp, 0, 6*sizeof(int32_t));
            }
        }
        const int64_t p_t2 = prof_every > 0 ? ggml_time_us() : 0;
        rebuild_addr_table();
        if (prof_every > 0) {
            const int64_t p_t3 = ggml_time_us();
            p_n++;
            p_sync  += p_t1 - p_t0;
            p_body  += p_t2 - p_t1;
            p_addr  += p_t3 - p_t2;
            p_total += p_t3 - p_t0;
            // GPU 侧的 fetch op 耗时：kernel 内部用 %globaltimer 累加（CUDA event 在 graph capture 里
            //   不可用）。这里已经 ggml_backend_synchronize 过、且不在 capture 内，可以同步读。
            //   两个细节：读回来的是**全局累计值**，要减去上一次的读数才是本窗口的增量；而且
            //   cudaMemcpyFromSymbol 不便宜（实测每轮两次把 sync+readback 从 145 us 抬到 620 us），
            //   所以每 100 轮才采一次。
            if (p_n % 100 == 0) {
                static int64_t p_gpu_last_ns = 0, p_gpu_last_n = 0, p_lay_last_ns = 0, p_lay_last_n = 0;
                int64_t gns = 0, gn = 0, lns = 0, ln = 0;
                ggml_cuda_moe_fetch_gpu_stats(&gns, &gn, &lns, &ln);
                p_gpu_ns += gns - p_gpu_last_ns;
                p_gpu_n  += gn  - p_gpu_last_n;
                p_lay_ns += lns - p_lay_last_ns;
                p_lay_n  += ln  - p_lay_last_n;
                p_gpu_last_ns = gns;
                p_gpu_last_n  = gn;
                p_lay_last_ns = lns;
                p_lay_last_n  = ln;
            }
            if (p_n % prof_every == 0) {
                LLAMA_LOG_WARN("fwd-prof: %lld rounds | sync+readback %.1f us | body %.1f us | addr table %.1f us | total %.1f us per round\n",
                        (long long) p_n, (double) p_sync/p_n, (double) p_body/p_n, (double) p_addr/p_n, (double) p_total/p_n);
                LLAMA_LOG_WARN("fwd-prof: fetch op on the GPU: %.2f us per op over %lld ops (%.2f per round)\n",
                        p_gpu_n ? (double) p_gpu_ns/1000.0/p_gpu_n : 0.0, (long long) p_gpu_n,
                        p_n ? (double) p_gpu_ns/1000.0/p_n : 0.0);
                LLAMA_LOG_WARN("fwd-prof: one MoE layer on the GPU: %.2f us per layer over %lld layers (%.2f per round)\n",
                        p_lay_n ? (double) p_lay_ns/1000.0/p_lay_n : 0.0, (long long) p_lay_n,
                        p_n ? (double) p_lay_ns/1000.0/p_n : 0.0);
                p_n = p_sync = p_body = p_addr = p_total = 0;
                p_gpu_ns = p_gpu_n = 0;
                p_lay_ns = p_lay_n = 0;
            }
        }
        ggml_backend_tensor_set_async(be, f_state, f_host.data(), 0, ggml_nbytes(f_state));
        ggml_backend_tensor_set_async(be, f_pools, f_pool_host.data(), 0, ggml_nbytes(f_pools));

        static const int log_every = getenv("LLAMA_MOE_CACHE_LOG") ? atoi(getenv("LLAMA_MOE_CACHE_LOG")) : 0;
        if (read && log_every > 0 && f_forwards % (size_t) std::max(1, log_every/48) == 0) {
            LLAMA_LOG_WARN("moe_cache_fetch: %zu forwards: hit %zu, new %zu, transient %zu, cpu %zu, evicted %zu, mismatched hits %zu, calls %zu (hit %.1f%%, %.2f misses per layer-forward)\n",
                    f_forwards, f_hit, f_new, f_tr, f_cpu, f_evict, f_mismatch, f_calls, 100.0*f_hit/std::max<size_t>(1, f_hit + f_new + f_tr + f_cpu),
                    (double) (f_new + f_tr + f_cpu)/std::max<size_t>(1, f_forwards*layers.size()));
            if (worker) {
                const uint64_t nr = worker->st_req.exchange(0), nj = worker->st_jobs.exchange(0), us = worker->st_us.exchange(0), mx = worker->st_max_us.exchange(0);
                LLAMA_LOG_WARN("moe_cache_cpu: %llu requests, %.2f jobs per request, %.1f us per request (max %llu us), admitted %zu (+%zu dup)%s err %.3g max %.3g\n",
                        (unsigned long long) nr, nr ? (double) nj/nr : 0.0, nr ? (double) us/nr : 0.0, (unsigned long long) mx, f_admit, f_admit_dup,
                        (cpu_box->flags & GGML_MOE_CPU_TIMEOUT) ? ", GPU TIMED OUT" : "", cpu_box->err, cpu_box->err_max);
                cpu_box->err_max = 0.0f;
                {
                    const uint32_t nw = cpu_box->n_wait;
                    LLAMA_LOG_WARN("moe_cache_cpu: GPU side: %u receives, window %.1f us, wait %.1f us per receive\n", nw,
                            nw ? cpu_box->sum_window/1000.0/nw : 0.0, nw ? cpu_box->sum_wait/1000.0/nw : 0.0);
                    cpu_box->sum_window = 0; cpu_box->sum_wait = 0; cpu_box->n_wait = 0;
                    const uint32_t ns = cpu_box->n_span;
                    LLAMA_LOG_WARN("moe_cache_cpu: GPU span of a forward (layer 0 to the last layer's lookup) %.2f ms over %u forwards\n",
                            ns ? cpu_box->sum_span/1e6/ns : 0.0, ns);
                    cpu_box->sum_span = 0; cpu_box->n_span = 0;
                    LLAMA_LOG_WARN("moe_cache_cpu: miss copies on the GPU: %llu experts, %.1f us per expert\n", (unsigned long long) cpu_box->n_copy,
                            cpu_box->n_copy ? cpu_box->sum_copy_ns/1000.0/cpu_box->n_copy : 0.0);
                    cpu_box->sum_copy_ns = 0; cpu_box->n_copy = 0;
                    LLAMA_LOG_WARN("moe_cache_cpu: plan %.1f us, receive %.1f us per layer with jobs (%llu)\n",
                            cpu_box->n_plan ? cpu_box->sum_plan_ns/1000.0/cpu_box->n_plan : 0.0, cpu_box->n_plan ? cpu_box->sum_recv_ns/1000.0/cpu_box->n_plan : 0.0,
                            (unsigned long long) cpu_box->n_plan);
                    cpu_box->sum_plan_ns = 0; cpu_box->sum_recv_ns = 0; cpu_box->n_plan = 0;
                }
                uint64_t tt[4];
                for (int k = 0; k < 4; ++k) {
                    tt[k] = worker->st_t[k].exchange(0);
                }
                LLAMA_LOG_WARN("moe_cache_cpu: per job: quantize x %.1f us, gate/up %.1f us, swiglu %.1f us, down %.1f us\n",
                        nj ? (double) tt[0]/nj : 0.0, nj ? (double) tt[1]/nj : 0.0, nj ? (double) tt[2]/nj : 0.0, nj ? (double) tt[3]/nj : 0.0);
            }
            // fork: box worker 的统计（原来的打印只覆盖 CPU help 的 worker）。st_l4 是它从 GGUF 读盘的
            //   专家数 —— 排他式下 host 不装全集，L4 miss 走 box 读盘（1-3 ms 一次），这个数直接决定 decode
            //   被拖慢多少，之前从来没被打印过。
            if (box_worker) {
                const uint64_t bnr = box_worker->st_req.exchange(0), bnj = box_worker->st_jobs.exchange(0),
                               bus = box_worker->st_us.exchange(0),  bmx = box_worker->st_max_us.exchange(0),
                               bl4 = box_worker->st_l4.exchange(0);
                LLAMA_LOG_WARN("moe_cache_box: %llu requests, %.2f jobs per request, %.1f us per request (max %llu us), "
                               "%llu of the jobs read from L4 (%.1f%%), %.1f us per L4 read\n",
                        (unsigned long long) bnr, bnr ? (double) bnj/bnr : 0.0, bnr ? (double) bus/bnr : 0.0,
                        (unsigned long long) bmx, (unsigned long long) bl4, bnj ? 100.0*bl4/bnj : 0.0,
                        bl4 ? (double) bus/bl4 : 0.0);
            }
            f_hit = f_new = f_tr = f_evict = f_mismatch = f_calls = f_cpu = 0; f_forwards = 0; f_admit = f_admit_dup = 0;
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

    // fork: LLAMA_MOE_CACHE_SYNC_PROF=1 splits the wait of a lookup into the wait for the compute that is still
    // in flight on the backend and the readback of the ids itself. an event recorded on the compute stream and
    // waited for by the host covers exactly the work that was queued before the readback, so what is left is
    // the transfer. diagnostic only: without the variable nothing changes.
    ggml_backend_event_t prof_event = nullptr;
    std::vector<double>  prof_wait, prof_idle, prof_xfer; // [n_layer] accumulated per layer, small batches only
    std::vector<size_t>  prof_cnt;                          // [n_layer] lookups per layer
    size_t               prof_n = 0;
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
        if (!pinned.empty()) {
            return;
        }
        std::vector<ggml_backend_t> devs;
        devs.reserve(devices.size());
        for (const device & d : devices) {
            devs.push_back(d.backend);
        }
        llama_moe_cache::pin_host_experts_for_model(model_ref, devs, pinned);
    }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch ||
                std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].parts[l.ip].n_slots) {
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
        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] < 0) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] == slots[e] + n) {
            n++;
        }

        // fork: the auto_resident storage of the partition of the layer, the slot map holds the index inside the partition
        const group::part & p = g.parts[layers[b.il].ip];
        ggml_tensor * bank = p.auto_resident[b.ip];

        if (backend != devices[g.id].backend && !moe_backends_share_context(backend, devices[g.id].backend)) {
            // fork: 跨 cuda context 不能 D2D —— bank 在主 context 里，这边不可寻址，D2D 会静默产生垃圾。
            //   但 L1 里有专家就必须读：原来这里直接 return 0 跳过 L1 命中，于是 prefill 读不到 L1 里的
            //   任何专家，L2 装不下的部分全去读 L4。实测 n1 装满时 L1 有 5920 个专家、prefill 一个都没读
            //   （stats_copy.hits == 0），prefill 慢 45%。这里走 L2 staging 中转：bank → staging（D2H）
            //   → dst（H2D）。1.95 MiB 两次 PCIe 25 GB/s 约 156 us，比 L4 读盘 ~975 us 快 6 倍。
            const size_t es = (size_t) bank->nb[2];
            if (cross_stage == nullptr) {
                ggml_backend_dev_t dev = ggml_backend_get_device(devices[g.id].backend);
                ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(dev);
                if (hbt == nullptr) {
                    return 0;
                }
                cross_stage_cap = 32*es;
                cross_stage_buf.reset(ggml_backend_buft_alloc_buffer(hbt, cross_stage_cap));
                if (!cross_stage_buf) {
                    cross_stage_cap = 0;
                    return 0;
                }
                cross_stage = ggml_backend_buffer_get_base(cross_stage_buf.get());
            }
            if (cross_stage_cap < es) {
                return 0;
            }
            const int64_t per = (int64_t) (cross_stage_cap/es);
            for (int64_t i = 0; i < n; i += per) {
                const int64_t m = std::min(per, n - i);
                ggml_backend_tensor_get(bank, cross_stage, ((size_t) slots[e] + (size_t) i)*es, (size_t) m*es);
                ggml_backend_tensor_set(dst, cross_stage, ((size_t) e + (size_t) i)*(size_t) dst->nb[2], (size_t) m*es);
            }
            stats_copy.hits  += n;
            stats_copy.bytes += (size_t) n*es;
            return n;
        }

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
        static const bool sync_prof = getenv("LLAMA_MOE_CACHE_SYNC_PROF") != nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        ids.resize(ggml_nelements(sel));
        if (sync_prof) {
            if (prof_event == nullptr) {
                prof_event = ggml_backend_event_new(ggml_backend_get_device(backend));
            }
            if (prof_event != nullptr) {
                ggml_backend_event_record(prof_event, backend);
                ggml_backend_event_synchronize(prof_event);
            }
        }
        const auto t0b = std::chrono::steady_clock::now();
        // fork: the second wait has nothing left to wait for, it measures the cost of the synchronization
        // primitive itself (record + wake up of a host wait on an already completed event)
        if (sync_prof && prof_event != nullptr) {
            ggml_backend_event_record(prof_event, backend);
            ggml_backend_event_synchronize(prof_event);
        }
        const auto t0c = std::chrono::steady_clock::now();
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);
        const auto t1 = std::chrono::steady_clock::now();
        if (sync_prof && ids.size() <= (size_t) 8*n_expert_used) {
            if (prof_wait.size() != layers.size()) {
                prof_wait.assign(layers.size(), 0.0);
                prof_idle.assign(layers.size(), 0.0);
                prof_xfer.assign(layers.size(), 0.0);
                prof_cnt.assign(layers.size(), 0);
            }
            prof_wait[il] += std::chrono::duration<double, std::milli>(t0b - t0).count();
            prof_idle[il] += std::chrono::duration<double, std::milli>(t0c - t0b).count();
            prof_xfer[il] += std::chrono::duration<double, std::milli>(t1 - t0c).count();
            prof_cnt[il]++;
            prof_n++;
        }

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
        // fork: 排他式写回。本轮被需要的专家如果正在写回 -> L1 命中继续用，host 的暂存作废（先于 plan()）。
        // plan() 只从 free pool 取空 slot，不再淘汰有专家的 slot：正常淘汰的 host 副本必须等它的写回 event 完成
        // 才能被 H2D 覆盖（否则 host 副本里混进新专家的数据），那是后台的事（submit_round / reap）。

        // fork: 本轮被 GPU 侧 pool 保留的 slot：它们仍然空着、仍在空闲栈里，但这一轮归 pool 所有，plan() 不能抢。
        const std::vector<uint8_t> * plan_skip = nullptr;
        if (!f_reserved.empty()) {
            const int32_t prow = g.parts[(size_t) l.ip].pool_row;
            if (prow >= 0 && prow < (int32_t) f_reserved.size()) {
                plan_skip = &f_reserved[(size_t) prow];
            }
        }
        if (!g.lru.plan(il, l.ip, ids.data(), ids.size(), fills, n_hit, plan_skip)) {
            // fork: free pool 空了 —— 阻塞等后台写回（异常路径：异步队列堆满）。正常情况下 free pool 的水位由
            // submit_round 维持在 R1，取不到只可能是写回的 event 还没完成。
            if (wb != nullptr) {
                wb->block_and_reap(this, 8, l.ip);
            }
            if (!g.lru.plan(il, l.ip, ids.data(), ids.size(), fills, n_hit, plan_skip)) {
                GGML_ABORT("the MoE cache has no free slot for the experts selected in layer %d even after waiting "
                           "for the write-back", il);
            }
        }
        // fork: 热度统计。ids 是这条路径已经读回 host 的完整 (token, expert) 选择列表，每个
        // (token, expert) 选中 +1（不管命中还是 miss）；这里只是计数，不引入同步
        if (heat) {
            for (size_t i = 0; i < ids.size(); ++i) {
                const int32_t e = ids[i];
                if (e >= 0 && e < heat->n_expert) {
                    heat->host[(size_t) il*heat->n_expert + e]++;
                }
            }
            heat->host_calls++;
            heat->host_sel += ids.size();
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        // fork: into the auto_resident storage of the partition of this layer
        const group::part & part = g.parts[l.ip];
        size_t bytes = 0;
        // fork: 排他式：换入 L1 的专家里，不在 host 的那些（L4）从 GGUF 读进 staging 再上传；在 host 的那些
        // 上传完就把 host 的落脚点作废（一个专家只有一份）。写回是异步的（submit_round），本轮不会再有写回
        // 拿这些落脚点当目标。
        const bool excl = wb != nullptr && wb->exclusive && owner != nullptr && owner->exclusive();
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = part.auto_resident[ip];
            const size_t expert_size = w->nb[2];
            std::vector<int64_t> miss_e;
            std::vector<size_t>  miss_off;
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                // fork: 查 per-expert host 指针表 (table lookup)，并按 slot 段切分：连续的专家在 host 内存里
                // 可能跨段（锁页 arena 段 / pageable 段）。查不到表时退回原来的算术。
                llama_moe_cache::host_segment segs[LLAMA_MOE_MAX_SEGS];
                const int64_t e_first = fills[i].expert;
                const int32_t n_seg = host_segments(il, (int32_t) ip, e_first, e_first + (int64_t) n, segs, LLAMA_MOE_MAX_SEGS);
                if (n_seg > 0) {
                    for (int32_t s = 0; s < n_seg; ++s) {
                        const int64_t slot = fills[i].slot + (segs[s].first - e_first);
                        ggml_backend_tensor_set_async(backend, bank, segs[s].ptr, (size_t) slot*expert_size, (size_t) segs[s].n*expert_size);
                    }
                    if (excl) {
                        for (size_t k = 0; k < n; ++k) {
                            wb->defer_release(il*host_n_expert + fills[i].expert + (int32_t) k);
                        }
                    }
                } else {
                    for (size_t k = 0; k < n; ++k) {
                        const int32_t e = fills[i].expert + (int32_t) k;
                        const int32_t s = fills[i].slot  + (int32_t) k;
                        const uint8_t * h = host_expert(il, e, (int32_t) ip);
                        if (h != nullptr) {
                            ggml_backend_tensor_set_async(backend, bank, h, (size_t) s*expert_size, expert_size);
                            if (excl) {
                                wb->defer_release(il*host_n_expert + e);
                            }
                        } else if (excl) {
                            miss_e.push_back(e);
                            miss_off.push_back((size_t) s*expert_size);
                        } else {
                            ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + (size_t) e*expert_size,
                                    (size_t) s*expert_size, expert_size);
                        }
                    }
                }
                bytes += n*expert_size;
                i += n;
            }
            if (!miss_e.empty()) {
                owner->l4_upload_at(backend, w, bank, il, (int32_t) ip, miss_e, miss_off);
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
            const group::part & pn = gn.parts[ln.ip];
            size_t n_hit_pf = 0;
            const std::vector<uint8_t> * pf_skip = nullptr;
            if (!f_reserved.empty()) {
                const int32_t prow = pn.pool_row;
                if (prow >= 0 && prow < (int32_t) f_reserved.size()) {
                    pf_skip = &f_reserved[(size_t) prow];
                }
            }
            if (!gn.lru.plan(il + 1, ln.ip, pf_ids.data(), pf_ids.size(), pf_fills, n_hit_pf, pf_skip) && wb != nullptr) {
                wb->block_and_reap(this, 8, ln.ip); // fork: free pool 空了，阻塞等后台写回（异常路径）
                gn.lru.plan(il + 1, ln.ip, pf_ids.data(), pf_ids.size(), pf_fills, n_hit_pf, pf_skip);
            }
            if (!pf_fills.empty()) {
                // fork: prefetch 的淘汰同样不写回（与 host-side 路径一致）：写回只有异步一条路，淘汰即回 L4。
                for (size_t ip = 0; ip < ln.experts.size(); ++ip) {
                    const ggml_tensor * w    = ln.experts[ip];
                    ggml_tensor       * bank = pn.auto_resident[ip];
                    const size_t expert_size = w->nb[2];
                    const bool excl_pf = wb != nullptr && wb->exclusive && owner != nullptr && owner->exclusive();
                    std::vector<int64_t> miss_e;
                    std::vector<size_t>  miss_off;
                    for (size_t i = 0; i < pf_fills.size();) {
                        size_t n = 1;
                        while (i + n < pf_fills.size() && pf_fills[i + n].expert == pf_fills[i].expert + (int32_t) n && pf_fills[i + n].slot == pf_fills[i].slot + (int32_t) n) {
                            n++;
                        }
                        // fork: 查 per-expert host 指针表 (table lookup)，并按 slot 段切分（见上面 host-side fills）
                        llama_moe_cache::host_segment segs[LLAMA_MOE_MAX_SEGS];
                        const int64_t e_first = pf_fills[i].expert;
                        const int32_t n_seg = host_segments(il + 1, (int32_t) ip, e_first, e_first + (int64_t) n, segs, LLAMA_MOE_MAX_SEGS);
                        if (n_seg > 0) {
                            for (int32_t s = 0; s < n_seg; ++s) {
                                const int64_t slot = pf_fills[i].slot + (segs[s].first - e_first);
                                ggml_backend_tensor_set_async(pf_backend, bank, segs[s].ptr, (size_t) slot*expert_size, (size_t) segs[s].n*expert_size);
                            }
                            if (excl_pf) {
                                for (size_t k = 0; k < n; ++k) {
                                    wb->defer_release((il + 1)*host_n_expert + pf_fills[i].expert + (int32_t) k);
                                }
                            }
                        } else {
                            for (size_t k = 0; k < n; ++k) {
                                const int32_t e = pf_fills[i].expert + (int32_t) k;
                                const int32_t s = pf_fills[i].slot  + (int32_t) k;
                                const uint8_t * h = host_expert(il + 1, e, (int32_t) ip);
                                if (h != nullptr) {
                                    ggml_backend_tensor_set_async(pf_backend, bank, h, (size_t) s*expert_size, expert_size);
                                    if (excl_pf) {
                                        wb->defer_release((il + 1)*host_n_expert + e);
                                    }
                                } else if (excl_pf) {
                                    miss_e.push_back(e);
                                    miss_off.push_back((size_t) s*expert_size);
                                } else {
                                    ggml_backend_tensor_set_async(pf_backend, bank, (const uint8_t *) w->data + (size_t) e*expert_size,
                                            (size_t) s*expert_size, expert_size);
                                }
                            }
                        }
                        pf_bytes += n*expert_size;
                        i += n;
                    }
                    if (!miss_e.empty()) {
                        owner->l4_upload_at(pf_backend, w, bank, il + 1, (int32_t) ip, miss_e, miss_off);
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
                if (sync_prof && prof_n > 0) {
                    std::string per_layer;
                    char buf[64];
                    double wsum = 0, isum = 0, xsum = 0;
                    for (size_t i = 0; i < prof_wait.size(); ++i) {
                        if (prof_cnt[i] == 0) {
                            continue;
                        }
                        snprintf(buf, sizeof(buf), "%zu:%.3f/%.3f/%.3f ", i, prof_wait[i]/prof_cnt[i], prof_idle[i]/prof_cnt[i], prof_xfer[i]/prof_cnt[i]);
                        per_layer += buf;
                        wsum += prof_wait[i];
                        isum += prof_idle[i];
                        xsum += prof_xfer[i];
                    }
                    LLAMA_LOG_WARN("moe_cache_sync_prof: %zu lookups: wait-compute %.3f ms/lookup, sync-primitive %.3f ms/lookup, readback %.3f ms/lookup\n", prof_n, wsum/prof_n, isum/prof_n, xsum/prof_n);
                    LLAMA_LOG_WARN("moe_cache_sync_prof: per layer (il: wait/primitive/readback ms per lookup): %s\n", per_layer.c_str());
                    std::fill(prof_wait.begin(), prof_wait.end(), 0.0);
                    std::fill(prof_idle.begin(), prof_idle.end(), 0.0);
                    std::fill(prof_xfer.begin(), prof_xfer.end(), 0.0);
                    std::fill(prof_cnt.begin(), prof_cnt.end(), 0);
                    prof_n = 0;
                }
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

// fork: 排他式写回的一个专家：L1 slot -> L2 预留空位，DMA 引擎（cudaMemcpyAsync D2H）。
// L1 的 slot 立刻从 cold 集合里摘掉（detach）：submit_round 从 coldest() 取最冷的有专家 slot 去写回，
// 不摘掉就会把正在被 DMA 读的源当成最冷的再淘汰一次。摘掉之后 slot 仍然有效（key_of 不变），本轮命中
// 照常用；写回结束由 reap / abort_all 的 reattach（中止）或 release（转正）放回去。
void llama_moe_cache::wb_state::submit(impl * im, int32_t ig, int32_t il, int32_t e, int32_t s, int32_t hslot) {
    impl::group & g = im->groups[(size_t) ig];
    const impl::layer & l = im->layers[(size_t) il];
    const impl::group::part & p = g.parts[(size_t) l.ip];
    // fork: 写回目标就是一个 host arena 的锁页 slot —— 没有中转池，一次降级只搬一次。
    const int32_t key = il*n_expert + e;
    size_t off = 0;
    GGML_ASSERT(s >= p.base && s < p.base + p.n_slots);
    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
        const size_t es = (size_t) l.experts[ip]->nb[2];
        GGML_ASSERT(ip < p.auto_resident.size());
        uint8_t * dst = (uint8_t *) (uintptr_t) slot_ptr_of(key, hslot, (int32_t) ip);
        ggml_backend_tensor_get_async(wb_backend, p.auto_resident[ip], dst, (size_t) (s - p.base)*es, es);
        off += es;
    }
    GGML_ASSERT(off <= slot_bytes);
    bytes += off;
    n_submit++;
    g.lru.detach(s); // 写回中：DMA 还在读这个 slot 的源，暂不可复用；key_of 不变（本轮命中照常用）
    pending.push_back({ ig, il, e, s, hslot, false });
}

// fork: 一轮的开头（begin_forward）。等上一轮的写回 event，按事务语义收尾：
//   * 本轮被 L1 命中（aborted）-> L2 的暂存作废，slot 回空闲池，L1 slot 留在链表尾部（note_used 已处理）
//   * 没被需要 -> DMA 完成，L2 副本转正，L1 slot 才释放，回链表头部（下次 miss 优先取到它）
void llama_moe_cache::wb_state::bind_inflight(impl * im) {
    if (im == nullptr || im->inflight == nullptr) {
        return;
    }
    inflight          = im->inflight.get();
    inflight_n_expert = (int32_t) (im->layers.size()*(size_t) im->host_n_expert);
}

void llama_moe_cache::wb_state::begin_round(impl * im) {
    bind_inflight(im);
    n_round++;
    // fork: 排他式：上一个 forward 的预取上传早已结束，把它换入 L1 的专家占的预留空位还回空闲池
    if (!deferred.empty()) {
        for (int32_t key : deferred) {
            release_slot(key);
        }
        deferred.clear();
    }
    if (log_every > 0 && n_round % (uint64_t) log_every == 0) {
        log_stats();
    }
    // fork: 不再每轮开头 event_synchronize + 批量转正 —— 异步写回之所以照样阻塞关键路径，就是因为这里每轮
    // 都要等上一轮的全部 pending。转正推迟：非阻塞查一次 event，没完成就原样留着（它们的 L1 slot 摘在 LRU
    // 之外、本轮命中照常用 L1 那份），等真正需要 free slot 时再收尾（reap(blocking = true)，异常路径）。
    reap(im, /*blocking =*/ false);
}

// fork: 收尾 pending 的写回。blocking = false 时只处理不需要等 event 的部分；blocking = true 是异常路径
// （host 暂存池空了，必须等），调用方负责计数与打印诊断。
void llama_moe_cache::wb_state::reap(impl * im, bool blocking) {
    if (pending.empty() && quarantine.empty()) {
        pend_active = false;
        return;
    }
    // abort 的 L1 slot 不需要等 event：它的 host 暂存已作废，DMA 读的是这个 slot 的源，H2D 覆盖它之后 DMA 读到
    // 的是新专家的数据、写进那份作废的暂存 —— 读到什么都无害。所以 L1 slot 立即回链表尾部（可被复用），
    // 暂存本身进 quarantine：它还在被 DMA 写，要等 event 才能释放给别人。
    size_t keep = 0;
    for (size_t i = 0; i < pending.size(); ++i) {
        const pend p = pending[i];
        if (!p.aborted) {
            pending[keep++] = p;
            continue;
        }
        im->groups[(size_t) p.ig].lru.reattach(p.s); // 源继续归那个专家（它本轮被需要），DMA 读到的写进作废的暂存
        quarantine.push_back(p.il*n_expert + p.e);
        n_abort++;
    }
    pending.resize(keep);
    if (!blocking && !event_done()) {
        return; // DMA 还在飞：commit 的转正与 quarantine 的释放都留着
    }
    const int64_t t_block = ggml_time_us();
    if (wb_event != nullptr) {
        ggml_backend_event_synchronize(wb_event);
    }
    if (blocking) {
        block_us += ggml_time_us() - t_block;
    }
    for (const pend & p : pending) {
        moe_cache_lru & lru = im->groups[(size_t) p.ig].lru;
        const int32_t key = p.il*n_expert + p.e;
        if (p.s >= 0 && p.s < lru.n_slots && lru.key_of[(size_t) p.s] == key) {
            lru.slot_map[(size_t) p.il][(size_t) p.e] = -1;
            lru.release(p.s); // 转正：slot 变空，进空闲栈
        } else {
            lru.reattach(p.s); // 仍归 key 或已被别人占用：放回 cold
        }
        set_home_slot(key, p.hslot); // 排他式：L1 的 slot 已经释放，这个专家在 host 的落脚点就是它
        if (slot_seq != nullptr && slot_clock != nullptr && p.hslot >= 0) {
            (*slot_seq)[((size_t) key/(size_t) n_expert)*(size_t) slot_cap + (size_t) p.hslot] = ++(*slot_clock);
        }
        n_commit++;
    }
    pending.clear();
    for (const int32_t key : quarantine) {
        slot_release(key);
    }
    quarantine.clear();
    pend_active = false;
}

// fork: 异常路径：L1 free pool 空了（异步队列堆满），阻塞等后台写回完成。发生的那一刻就打诊断。
// need 是本层本轮还缺多少个 slot：在途写回不够时主动把最冷的 L1 slot 写回下去（不受 R1 水位限制），
// 否则「等」是等不到的 —— 实测 8 GB 档阻塞时 in-flight write-backs 为 0。
void llama_moe_cache::wb_state::block_and_reap(impl * im, int32_t need, int32_t part) {
    n_block++;
    // fork: 两个数都报：这一层 partition 的空闲数（决定 plan() / fetch 能不能拿到 slot）与全部 partition 的
    // 空闲数（只是全局水位）。旧链表下只报后者、而且数的是 key_of < 0 的 slot（含已经从链表消失的），
    // 于是出现「free L1 slots 64 却报 pool empty」这种自相矛盾。
    int32_t n_free_l1   = 0;
    int32_t n_free_part = -1;
    for (const impl::group & g : im->groups) {
        n_free_l1 += g.lru.n_free();
        if (n_free_part < 0 && part >= 0) {
            n_free_part = g.lru.n_free_part(part);
        }
    }
    // fork: 该 partition 的 slot 都在哪：live（可降级）/ 空 / 写回中。free 是 0 而 live 也是 0 就说明它们被
    // admission 锁住或被 GPU pool 保留 —— 那种情况下「降级最冷的」根本无米下锅。
    int32_t n_live_part = 0, n_slots_part = 0;
    for (const impl::group & g : im->groups) {
        if (part < 0 || part >= (int32_t) g.lru.n_part_slots.size()) {
            continue;
        }
        const int32_t base = g.lru.part_base[(size_t) part];
        const int32_t n    = g.lru.n_part_slots[(size_t) part];
        n_slots_part += n;
        for (int32_t i = 0; i < n; ++i) {
            if (g.lru.in_lru[(size_t) (base + i)]) {
                n_live_part++;
            }
        }
    }
    LLAMA_LOG_WARN("moe write-back: BLOCKED: the L1 free pool of partition %d is empty (in-flight write-backs %zu, "
                   "quarantined host stagings %zu, free L1 slots %d in this partition, %d in all partitions, "
                   "live %d of %d slots in this partition): waiting for the DMA to finish -- raise LLAMA_MOE_WB_R1 if "
                   "this is not a transient burst\n",
            part, pending.size(), quarantine.size(), n_free_part, n_free_l1, n_live_part, n_slots_part);
    const int32_t inflight = (int32_t) pending.size();
    if (inflight < need) {
        submit_round(im, need - inflight, part);
    }
    reap(im, /*blocking =*/ true);
}

// fork: 本轮这个专家被需要 -> L1 命中继续用，L2 那边写了一半的副本作废。
void llama_moe_cache::wb_state::note_used(impl * im, int32_t il, const int32_t * ids, size_t n_ids) {
    if (pending.empty()) {
        return;
    }
    for (pend & p : pending) {
        if (p.il != il || p.aborted) {
            continue;
        }
        for (size_t i = 0; i < n_ids; ++i) {
            if (ids[i] == p.e) {
                // 只标记，不动链表：写回的 DMA 还在读这个 slot，放回链表就会让 plan() 在本轮淘汰它、
                // 源被 H2D 覆盖，DMA 读到的就是新专家。slot 到下一轮 begin_round（event 完成）才回链表。
                p.aborted = true;
                break;
            }
        }
    }
}

// fork: 提交本轮的批量写回。写回量按 L1 free slot 的富余程度负反馈：pool 空了就多写回，pool 满（没人要）
// 就少写回 —— 写回是为了提前清空 slot，量应该跟 pool 的富余挂钩，不跟「这轮 miss 多少」挂钩。
void llama_moe_cache::wb_state::submit_round(impl * im, int32_t force_n, int32_t force_part) {
    if (!enabled || wb_backend == nullptr || im == nullptr) {
        return;
    }
    // fork: L1 的分配是 per-partition 的（find_free(part)），水位口径必须一致 —— 全局找最冷会让某个 partition
    // 一直空着（实测 partition 1 的 free 是 0、全局有 343 个，每轮都 BLOCKED）。所以每个 partition 各看各的
    // free 水位，各降级各的最冷 live slot。
    // force_n >= 0 时只在 force_part 上强制降级 force_n 个 —— free pool 在 forward 中间被耗尽时的补救
    // （block_and_reap）：这时在途写回往往为 0，光等没用。
    int32_t n_parts = 0;
    for (const impl::group & g : im->groups) {
        n_parts += (int32_t) g.parts.size();
    }
    // fork: 空闲目标数（缓冲）。水位 = 该 partition 的容量上限 - 空闲目标数：live 超过水位多少就踢多少。
    // fetch 路径每轮至少要 max(8, 1.5*peak+4) 个 slot，所以空闲目标不能低于 8。
    const int32_t level = std::max(8, r1 / std::max(1, n_parts));
    int32_t submitted = 0;
    for (size_t ig = 0; ig < im->groups.size(); ++ig) {
        impl::group & g = im->groups[ig];
        for (size_t ip = 0; ip < g.parts.size(); ++ip) {
            const int32_t part = (int32_t) ip;
            // fork: 该 partition 的 live slot 按 last_used 升序（最冷在前）。
            // partial_sort 是 O(n log want)，want 小时接近 O(n)。
            cand_buf.clear();
            const int32_t base = g.lru.part_base[ip];
            const int32_t n    = g.lru.n_part_slots[ip];
            // fork: 在飞写回 = detach 的 slot（in_lru = 0 但 key_of 还在）。它们已经在腾空间的路上，但还没变成
            //   free —— 空闲目标要靠它们兑现，所以算占用（不减的话 live 刚好等于 cap_target 就误以为够了，
            //   实测 live 2958 / free 0 / in-flight 32，pool 每轮都 BLOCKED 等 DMA）。
            int32_t n_detach = 0;
            for (int32_t i = 0; i < n; ++i) {
                const int32_t s = base + i;
                if (g.lru.in_lru[(size_t) s]) {
                    cand_buf.push_back({g.lru.last_used[(size_t) s], s});
                } else if (g.lru.key_of[(size_t) s] >= 0) {
                    n_detach++;
                }
            }
            // fork: 进来多少踢掉多少 —— live 超过水位多少就踢多少，没有上限。水位只是缓冲：稳态下踢掉的量
            //   等于换入的量，所以水位设 50 / 100 / 200 都一样。
            //   旧的 min(level, level - free) 有两个错：(1) 那个 min 是上限，一轮进来 100 个也只踢 32 个，
            //   水位被突破、积压到下一轮（实测 R1=16 时 BLOCKED 从 39 涨到 744）；(2) 它按 free 算，把 pool
            //   保留 / 写回中的 slot（空着但不在空闲栈里）当成占用，踢得比需要的多。按 live 算两者都没有。
            const int32_t n_tr       = g.lru.n_trans_of.empty() ? 0 : g.lru.n_trans_of[ip];
            // fork: pool 马上要从空闲栈里取走 want_pool 个（上一轮的 miss 峰值估出来的），它们这一轮就不再是空闲了。
            //   不提前算进占用，free 会在 submit_round 之后才被 pool 抽干，而写回要等下一轮开头才转正 —— 永远慢
            //   一拍，pool 每轮都拿不到 slot（实测 BLOCKED 228 次）。写回是为了下一轮的 pool 准备的，所以水位必须
            //   按「这一轮 pool 会要多少」来维持，而不是按「现在还剩多少」。
            const int32_t prow      = g.parts[ip].pool_row;
            const int32_t pool_want = prow < 0 || im->f_peak.empty() ? level
                    : std::min(im->f_pool, std::max(8, (int32_t) (1.5f*im->f_peak[(size_t) prow]) + 4));
            const int32_t cap_target = std::max(0, n - n_tr - level - n_detach - pool_want);
            const int32_t want = force_n >= 0
                    ? (part == force_part ? force_n : 0)
                    : std::max(0, (int32_t) cand_buf.size() - cap_target);
            const size_t n_cand = std::min((size_t) want, cand_buf.size());
            if (n_cand == 0) {
                continue;
            }
            std::partial_sort(cand_buf.begin(), cand_buf.begin() + (long) n_cand, cand_buf.end());
            for (size_t ci = 0; ci < n_cand; ++ci) {
                const int32_t v   = cand_buf[ci].second;
                const int32_t key = g.lru.key_of[(size_t) v];
                const int32_t il  = key / n_expert;
                // fork: 写回只能落锁页 slot（cudaMemcpyAsync D2H 到 pageable 会退化成同步拷贝）。这一层 host 没有锁页
                //   空位时让 host 自己腾一个 —— 级联是自动的（往下一级扔，下一级自己感应到压力），不是回退：
                //   demote_pinned 返回 0 = 丢 L4，源 slot 立刻回空闲栈、可以马上用；返回 1 = 投给后台线程 memcpy，
                //   要等 poll_demote 转正，这一轮拿不到。腾不出来才打诊断（fail loud），并跳过这个候选继续试别的层
                //   —— 停掉整个 partition 会让空闲栈彻底补不上，下一轮 pool 必然 BLOCKED（实测 6873 次）。
                int32_t hslot = slot_alloc(key, /*want_pin =*/ true);
                int32_t d     = -1;
                if (hslot < 0) {
                    d = demote_pinned(il);
                    if (d == 0) {
                        hslot = slot_alloc(key, /*want_pin =*/ true);
                    }
                    if (hslot < 0) {
                        n_pool_fail++;
                        if (n_pool_fail <= 10 || n_pool_fail % 1000 == 0) {
                            LLAMA_LOG_WARN("moe write-back: no page-locked host slot for layer %d (free %zu%s): the L1 "
                                           "demotion skips this expert this round\n",
                                    il, slot_free_pin == nullptr ? (size_t) 0 : (*slot_free_pin)[(size_t) il].size(),
                                    d == 1 ? ", one demotion in flight" : "");
                        }
                        continue;
                    }
                }
                submit(im, (int32_t) ig, il, key % n_expert, v, hslot);
                submitted++;
            }
        }
    }
    if (submitted > 0) {
        ggml_backend_event_record(wb_event, wb_backend);
        pend_active = true;
        rounds_with_wb++;
    }
    // fork: 写回量的实测（LLAMA_MOE_WB_PROF=N：每 N 轮打印一次）。log_stats() 只在析构时跑，server 被强杀
    //   就什么都拿不到 —— 而写回是排他式独有的 D2H 流量，它占的 PCIe 带宽直接决定 decode 被拖慢多少。
    {
        static int64_t wbprof_n = 0, wbprof_sub = 0;
        static const int64_t wbprof_every = getenv("LLAMA_MOE_WB_PROF") ? atoll(getenv("LLAMA_MOE_WB_PROF")) : 0;
        if (wbprof_every > 0) {
            wbprof_n++;
            wbprof_sub += submitted;
            if (wbprof_n % wbprof_every == 0) {
                LLAMA_LOG_WARN("wb-stat: %lld rounds | %.2f experts written back per round | %.2f MiB per round D2H\n",
                        (long long) wbprof_n, (double) wbprof_sub/wbprof_n,
                        (double) wbprof_sub*(double) slot_bytes/1048576.0/wbprof_n);
                wbprof_n = wbprof_sub = 0;
            }
        }
    }

    // fork: host 锁页空位的独立水位：每层低于水位就把该层最冷的锁页专家扔到 pageable 空位。各管各的 ——
    // 这一步不看 L1，L1 的降级也不看它；级联是自动的（往下一级扔，下一级自己感应到水位上升）。
    // 扔不进去就停 + 打诊断：那是「什么东西没调试好」的信号，不是正常路径。
    // 先收已完成的降级（源 slot 回到锁页空闲栈），再看水位。
    poll_demote();
    if (slot_free_pin != nullptr && slot_free_page != nullptr) {
        const int32_t level = std::max(2, r1 / std::max(1, n_layer));
        for (int32_t il = 0; il < (int32_t) slot_free_pin->size(); ++il) {
            // fork: 这一层没有 host slot（MTP / draft 层的专家常驻显存，或者 loader 没给这一层分过级）就跳过。
            //   不跳过的话 demote_pinned 找不到任何 owner 非 -1 的 slot，返回 -1，于是每一轮都空转一次并打一条
            //   WARN（实测 6166 个 token 打 6166 条）。这一层本来就没有「锁页水位」这个概念。
            if (slot_owner != nullptr && slot_cap > 0) {
                bool any_slot = false;
                for (int32_t s = 0; s < slot_cap; ++s) {
                    const size_t j = (size_t) il*(size_t) slot_cap + (size_t) s;
                    if (j < slot_owner->size() && (*slot_owner)[j] >= 0) {
                        any_slot = true;
                        break;
                    }
                }
                if (!any_slot) {
                    continue;
                }
            }
            const int32_t n_pin_free = (int32_t) (*slot_free_pin)[(size_t) il].size();
            // 在途的降级也算了（一次降级占源 + 目标两个 in-flight slot），否则每轮都会重复发起
            int32_t in_flight = 0;
            if (slot_busy != nullptr) {
                for (int32_t s = 0; s < slot_cap; ++s) {
                    const size_t j = (size_t) il*(size_t) slot_cap + (size_t) s;
                    if (j < slot_busy->size() && (*slot_busy)[j]) {
                        in_flight++;
                    }
                }
            }
            for (int32_t i = n_pin_free + in_flight/2; i < level; ++i) {
                if (demote_pinned(il) < 0) {
                    LLAMA_LOG_WARN("moe write-back: layer %d has no page-locked slot to demote to pageable (free "
                                   "pageable %zu): the host page-locked level stays low\n",
                            il, (*slot_free_page)[(size_t) il].size());
                    break;
                }
            }
        }
    }
}

// fork: auto_resident 没了（release_auto_resident / resize 重建）。包含式：pending 作废、L2 / L3 的副本一起丢弃（host 的全集
// slot 才是权威副本）。排他式：L2 / L3 的副本是这些专家在 host 的唯一副本，绝不能丢 —— pending 的写回等 event
// 完成后转正（host 落脚点指向 L2 的副本）；im 非空时把转正专家的 L1 映射清掉（一个专家只有一份）。
void llama_moe_cache::wb_state::abort_all(impl * im) {
    if ((pend_active || !quarantine.empty()) && wb_event) {
        ggml_backend_event_synchronize(wb_event);
    }
    for (const pend & p : pending) {
        const int32_t key = p.il*n_expert + p.e;
        if (p.aborted) {
            // 写回被本轮的 L1 命中中止：专家继续留在 L1，slot 放回 LRU；host 那份作废
            slot_release(key);
            if (im != nullptr && p.ig >= 0 && p.ig < (int32_t) im->groups.size()) {
                im->groups[(size_t) p.ig].lru.reattach(p.s);
            }
            n_abort++;
            continue;
        }
        set_home_slot(key, p.hslot);
        if (slot_seq != nullptr && slot_clock != nullptr && p.hslot >= 0) {
            (*slot_seq)[(size_t) p.il*(size_t) slot_cap + (size_t) p.hslot] = ++(*slot_clock);
        }
        if (im != nullptr && p.ig >= 0 && p.ig < (int32_t) im->groups.size()) {
            moe_cache_lru & lru = im->groups[(size_t) p.ig].lru;
            if (p.s >= 0 && p.s < lru.n_slots && lru.key_of[(size_t) p.s] == key) {
                lru.slot_map[(size_t) p.il][(size_t) p.e] = -1;
                lru.release(p.s);
            } else {
                lru.reattach(p.s);
            }
        }
        n_commit++;
    }
    pending.clear();
    for (const int32_t key : quarantine) {
        slot_release(key);
    }
    quarantine.clear();
    pend_active = false;
}

// fork: 排他式：auto_resident 即将消失（resize 重建 / 显式 release_auto_resident）之前，把 L1 的全部专家写回 L2 / L3。
// L2 / L3 的空位装得下多少就写回多少，装不下的直接算 L4 —— L4 是 GGUF 文件，全集永远在，不会丢数据；
// 硬要「全部写回」的话，L2 -> L3 的 memcpy 与 L3 -> L4 的丢弃会把刚写进去的副本又推掉，纯属白搬。
void llama_moe_cache::wb_state::flush_all(impl * im) {
    if (!enabled || !exclusive || im == nullptr || wb_backend == nullptr) {
        return;
    }
    // 预取换入 L1 的专家占着的预留空位：auto_resident 即将消失，调用方已经同步过上传 stream，这里再同步一次保险，
    // 然后把它们还回空闲池（否则这次写回能用的空位会少一截）
    for (const impl::device & d : im->devices) {
        if (d.backend != nullptr) {
            ggml_backend_synchronize(d.backend);
        }
    }
    if (im->pf_backend != nullptr) {
        ggml_backend_synchronize(im->pf_backend);
    }
    for (int32_t key : deferred) {
        release_slot(key);
    }
    deferred.clear();
    abort_all(im); // 上一轮 pending 的先收尾（转正），否则它们的 L2 空位还占着
    int32_t n_wb   = 0;
    int32_t n_drop = 0;
    for (size_t ig = 0; ig < im->groups.size(); ++ig) {
        impl::group & g = im->groups[ig];
        if (g.n_slots == 0) {
            continue;
        }
        for (int32_t s = 0; s < g.lru.n_slots; ++s) {
            const int32_t key = g.lru.key_of[(size_t) s];
            if (key < 0) {
                continue;
            }
            // fork: 写回只能落锁页 slot。拿不到就丢 L4 —— L4 是 GGUF 文件，全集永远在，不会丢数据。
            // 不在这里替 host 做降级：锁页水位是 submit_round 里独立的一步。
            const int32_t hslot = slot_alloc(key, /*want_pin =*/ true);
            if (hslot < 0) {
                n_drop++;
                n_l4++;
                continue;
            }
            submit(im, (int32_t) ig, key / n_expert, key % n_expert, s, hslot);
            n_wb++;
        }
    }
    if (n_wb > 0) {
        ggml_backend_event_record(wb_event, wb_backend);
        pend_active = true;
    }
    abort_all(im); // 排他式下 = 等 DMA 完成并转正
    n_flush++;
    n_flush_wb += (uint64_t) n_wb;
    n_flush_l4 += (uint64_t) n_drop;
    LLAMA_LOG_WARN("moe write-back: flush before the auto_resident goes away: %d expert(s) written back to host, "
                   "%d dropped to L4 (the GGUF file has them)\n", n_wb, n_drop);
}

void llama_moe_cache::wb_state::log_stats() const {
    if (!enabled || n_round == 0) {
        return;
    }
    if (n_flush > 0) {
        LLAMA_LOG_WARN("moe write-back: %llu flush(es) before the auto_resident went away: %llu expert(s) written back to "
                       "host, %llu dropped to L4\n", (unsigned long long) n_flush, (unsigned long long) n_flush_wb,
                (unsigned long long) n_flush_l4);
    }
    LLAMA_LOG_WARN("moe write-back: %llu rounds (%llu with a batch), submitted %llu, committed %llu, aborted by an L1 hit %llu, "
                   "pinned->pageable %llu, dropped to L4 %llu, lost %llu, %.2f MiB (%.1f experts per round, %.1f MiB per round)\n",
            (unsigned long long) n_round, (unsigned long long) rounds_with_wb,
            (unsigned long long) n_submit, (unsigned long long) n_commit, (unsigned long long) n_abort,
            (unsigned long long) n_l3, (unsigned long long) n_l4, (unsigned long long) n_lost,
            bytes/1048576.0, (double) n_submit/std::max<uint64_t>(1, n_round), bytes/1048576.0/std::max<uint64_t>(1, n_round));
    // fork: 阻塞是异常路径（L1 的 free pool 空了，被迫等 DMA），稳态下应该是 0 —— 一眼可查。
    LLAMA_LOG_WARN("moe write-back: blocked %llu time(s) for %.2f ms in total (the L1 free pool was empty and the async queue "
                   "had to wait for the DMA), %llu time(s) it still could not get a host slot after the wait%s\n",
            (unsigned long long) n_block, block_us/1000.0, (unsigned long long) n_pool_fail,
            n_block > 0 ? " -- raise LLAMA_MOE_WB_R1" : " (as expected: the async path never blocks)");
    LLAMA_LOG_WARN("moe write-back: host demotion (pinned -> pageable): %.2f MiB of memcpy\n", swap_bytes/1048576.0);
}


// fork: the buffer type of the cuda backend for host memory: it allocates page-locked memory
// (cudaMallocHost), so the memory is page-locked by construction and the dma of the experts runs
// at the full pcie bandwidth. nullptr if the backend does not provide it.
ggml_backend_buffer_type_t llama_moe_pinned_host_buffer_type() {
    static ggml_backend_buffer_type_t buft = nullptr;
    if (buft != nullptr) {
        return buft;
    }
    // fork: do not latch a failure. The first call can happen before the backend registry is
    // populated, and a latched nullptr disables the page-locked experts for the whole run:
    // every expert then stays file-backed, the uploads run at 5..16 GB/s instead of the full
    // pcie bandwidth, and the gpu-side MoE cache lookup is switched off as well.
    static int attempts = 0;
    const bool log = attempts++ < 4;

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }
    if (dev == nullptr) {
        if (log) {
            LLAMA_LOG_INFO("%s: attempt %d, no GPU device in the registry yet\n", __func__, attempts);
        }
        return nullptr;
    }

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        if (log) {
            LLAMA_LOG_INFO("%s: attempt %d, device has no backend registry\n", __func__, attempts);
        }
        return nullptr;
    }

    typedef ggml_backend_buffer_type_t (*host_buft_fn_t)();
    auto fn = (host_buft_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_buffer_type");
    if (fn == nullptr) {
        if (log) {
            LLAMA_LOG_INFO("%s: attempt %d, the backend does not export ggml_backend_cuda_host_buffer_type\n",
                    __func__, attempts);
        }
        return nullptr;
    }

    buft = fn();
    if (buft == nullptr) {
        if (log) {
            LLAMA_LOG_INFO("%s: attempt %d, the exported function returned null\n", __func__, attempts);
        }
        return nullptr;
    }

    LLAMA_LOG_INFO("%s: the experts are allocated page-locked (%s) after %d attempt(s)\n", __func__,
            ggml_backend_buft_name(buft), attempts);
    return buft;
}

// fork: 锁页预算（--moe-pin-mib）的状态。计数按 alloc_buffer 实际分配的字节数累加，不用估算值。
static size_t g_moe_pin_budget     = 0; // 0 = 不限
static size_t g_moe_pinned_bytes   = 0; // 已锁页的实际分配字节，只用于预算决策
// 日志用：预算 > 0 时在 alloc_buffer 里按实际分配字节累加；预算 = 0 时由 loader 按张量字节累加。
static size_t g_moe_log_pinned     = 0;
static size_t g_moe_log_pageable   = 0;

// fork: L3（pageable host RAM）的字节预算。(size_t) -1 = 未指定（沿用改动前的 256 slot 容量），0 = 禁用 L3。
// 刻意不参与 llama_moe_expert_host_set_budget 的「清零重记」：L3 的预算只被 moe cache 的 wb_state 在构造时
// 快照一次，之后 draft（MTP）/ -fit 预演再走一次 llama_model_load 也不会改动已经建好的 wb_state。
static size_t g_moe_pageable_budget = (size_t) -1;

void llama_moe_expert_host_set_pageable_budget(size_t bytes) {
    g_moe_pageable_budget = bytes;
}

size_t llama_moe_expert_host_pageable_budget() {
    return g_moe_pageable_budget;
}

void llama_moe_expert_host_set_budget(size_t bytes) {
    g_moe_pin_budget     = bytes;
    g_moe_pinned_bytes   = 0;
    g_moe_log_pinned     = 0;
    g_moe_log_pageable   = 0;
    // fork: -fit 的 memory-fit 预演与真实加载是两次 llama_model_load，两次分配的张量指针不同：
    // 上一次登记的 slot 表必须清掉，否则预演留下的悬空指针会被当成真实 slot。
    llama_moe_expert_slots_reset();
}

void llama_moe_expert_host_add_pinned(size_t bytes) {
    g_moe_log_pinned += bytes;
}

// fork: 专家 slot 表。loader 分配每层的专家 context 时登记，moe cache 的 per-expert host 指针表、
// per-expert device 地址表和 prefill 的 staging ring 都查它。一个 (层, 专家, 张量) = 一个 slot = 一份内存：
// 要么在锁页 arena 段里，要么在 pageable 段里。
//   段内布局：按 (张量, 专家) 顺序地址连续 —— 第 w 个张量的前 n_arena 个专家在 arena 段里连续，
//   后 n_expert - n_arena 个在 pageable 段里连续。两块都按层分段，段间不要求连续。
struct moe_slot_tensor {
    std::vector<const uint8_t *> ptr; // [ne[2]] 每个专家的 host 指针；排他式下 nullptr = 该专家不在 host（L1 / L4）
    std::vector<uint8_t> arena;       // [ne[2]] 1 = 在锁页 arena 段里，0 = pageable 段（或不在 host）
    int64_t n_arena = 0;              // 包含式：前 n_arena 个专家在锁页 arena 段里，其余在 pageable 段
};
struct moe_slot_layer {
    uint8_t * arena_base  = nullptr; // 该层 arena 段的起始地址（nullptr = 该层全在 pageable）
    size_t    arena_bytes = 0;
};
static std::unordered_map<const ggml_tensor *, moe_slot_tensor> g_moe_slots;
static std::unordered_map<int32_t, moe_slot_layer>               g_moe_slot_layers;
static size_t  g_moe_arena_bytes    = 0; // --moe-pin-mib 的锁页预算，0 = 不限（全部专家进 arena）
static int32_t g_moe_arena_layers   = 1; // host 专家层数，arena 按层均分
static size_t  g_moe_expert_bytes_min = 0; // 单个专家的字节数（该层全部专家张量的 nb[2] 之和），各层量化类型不同
static size_t  g_moe_expert_bytes_max = 0;
static int64_t g_moe_arena_experts  = 0; // 日志用：全部层进 arena 的专家数之和
static int64_t g_moe_page_experts   = 0; // 日志用：全部层进 pageable 的专家数之和
// fork: L3（pageable）已经用掉的字节。--moe-pageable-ram-mib 的预算（llama_moe_expert_host_pageable_budget）
//   按层顺序扣，扣完为止；装不下的专家留在 L4（GGUF），ptr[e] 保持 nullptr —— 一个专家只有一份。
//   预算为 0（默认）时 L3 一字节都不分配：锁页配额不够时专家直接留在 L4，而不是悄悄吃掉无上限的
//   pageable 内存（实测 --moe-pageable-ram-mib 2048 时实际分配了 8.13 GiB）。
static size_t  g_moe_pageable_used  = 0;
static int64_t g_moe_arena_min      = -1;
static int64_t g_moe_arena_max      = 0;

// fork: 写回的 L2 预留空位（cudaMemcpyAsync D2H 的目标）。
// 它必须是 page-locked 的：cudaMemcpyAsync D2H 到 pageable 会退化成同步拷贝（驱动先拷到内部 pinned
// buffer），写回因此挡住 decode —— 实测写回开 93.66 t/s vs 写回关 116.07 t/s，-19.0%。
// 但锁页配额是有限的（bench 配置下主模型和 MTP draft 各 pin 一次 13.92 GiB 就满了），所以 L2 预留不能
// 在专家 arena 之外再要 498 MiB，必须从同一个预算里划出来：总量守恒，专家 slot 少 r2 个。
static size_t  g_moe_host_total_bytes = 0; // 这次加载的全部 host 专家字节（预算 = 0 时的隐含预算）
// 剩余的专家 arena 预算与还没分配的层数：每层按「剩余 / 剩余层数」均分，用不完的余量滚到后面的层。
// 不滚动的话，小层（1.69 MiB/专家）用不完的额度会被浪费，大层（1.95 MiB）则多落到 pageable：
// 实测不滚动是 364 个 pageable 专家，滚动后接近必要的 256 个。
static size_t  g_moe_arena_left        = 0;
static int32_t g_moe_arena_left_layers = 0;
static bool    g_moe_arena_capped      = false; // 预算有限（--moe-pin-mib > 0 或划出了 L2 预留）
// fork: ident 层（draft / MTP context 会跑的层）的锁页预算。分配按层号升序，ident 层排在最后，轮到它时
//   g_moe_arena_left 已经被前面的层均分掉了，所以它必须有自己的预留，不能靠「拿全部剩余」。
//   pageable 内存没有 device address，draft 的零拷贝读拿不到 —— 实测不预留时 blk.40 只锁到 141/256 个专家，
//   剩下 115 个落 pageable，一开 MTP 就 0xC0000005。
static size_t  g_moe_ident_reserve     = 0;
// fork: 排他式的加载期分级（见 llama_moe_expert_slots_plan）。只在加载期用，moe cache 构造时读走结果。
//   L1 = auto_resident（显存）：计划内的专家不读进 host，等 auto_resident 换入
//   L2 = 锁页 arena 段：按热度顺序的前 n_arena 个 host 专家
//   L3 = pageable 段：其余的 host 专家
//   L4 = GGUF 文件：L1 计划内的专家（加载期），以及运行时 L2 / L3 都装不下的淘汰专家
struct moe_tier_plan {
    bool    on       = false;
    int32_t n_layer  = 0;       // 模型层数（热度文件的行数）
    int32_t n_expert = 0;
    size_t  l1_bytes = 0;       // L1（auto_resident）的预算
    std::vector<int32_t> il;    // [n_host_layer] 层号
    std::vector<int32_t> n1;    // [n_host_layer] 每层计划进 L1 的专家数
    std::vector<int32_t> order; // [n_host_layer*n_expert] 每层按热度降序的专家编号
    // fork: 该层的 host slot 按专家编号顺序填（物理 slot e = 专家 e）且全部进 host。
    // draft（MTP）context 没有 auto_resident，它的 MoE 层零拷贝读 t->data + e*nb[2]，只有这个布局下那个算术才成立。
    std::vector<uint8_t> ident; // [n_host_layer]
};
static moe_tier_plan g_moe_tier;

static int32_t moe_tier_layer_index(int32_t il) {
    for (size_t i = 0; i < g_moe_tier.il.size(); ++i) {
        if (g_moe_tier.il[i] == il) {
            return (int32_t) i;
        }
    }
    return -1;
}

// fork: 专家张量在 GGUF 文件里的位置（排他式的 L4 读入用）。loader 在 load_all_data 里登记。
struct moe_expert_src {
    std::string path;
    size_t      offs = 0;
};
static std::unordered_map<const ggml_tensor *, moe_expert_src> g_moe_expert_src;

void llama_moe_expert_slots_plan(size_t arena_bytes, int32_t n_host_layer, size_t host_total_bytes, size_t expert_bytes_max,
                                 const llama_moe_expert_layer_info * layers, size_t n_layers, size_t l1_bytes, int32_t n_layer_model,
                                 int32_t il_draft_first) {
    g_moe_arena_bytes   = arena_bytes;
    g_moe_arena_layers  = n_host_layer > 0 ? n_host_layer : 1;
    g_moe_host_total_bytes = host_total_bytes;
    g_moe_expert_bytes_min = 0;
    g_moe_expert_bytes_max = 0;
    g_moe_arena_experts = 0;
    g_moe_page_experts  = 0;
    g_moe_pageable_used = 0;
    g_moe_arena_min     = -1;
    g_moe_arena_max     = 0;
    // 专家 arena 的预算 = 锁页预算（预算 = 0 时锁页预算就是全部 host 专家字节）。
    const size_t total = arena_bytes > 0 ? arena_bytes : host_total_bytes;
    // fork: LLAMA_MOE_PAGEABLE_AUTO=1：没显式给 --moe-pageable-ram-mib（预算 0 = 不启用 L3）时，
    //   把「锁页装不下的那部分」自动给 L3。锁页预算不限（--moe-pin-mib 0）时它是 0，与默认行为一致；
    //   锁页预算有限时它等于 host 专家总量减去锁页预算，装不下的专家仍然留在 L4。
    //   这是给「不想逐个调参」的场景准备的开关，默认不启用 —— L3 预算为 0 时专家直接留在 L4，
    //   每次 miss 读 GGUF（实测每个专家 805~827 us），是 fail loud 的选择。
    if (llama_moe_expert_host_pageable_budget() == 0 && getenv("LLAMA_MOE_PAGEABLE_AUTO") != nullptr) {
        llama_moe_expert_host_set_pageable_budget(host_total_bytes > total ? host_total_bytes - total : 0);
        LLAMA_LOG_WARN("%s: LLAMA_MOE_PAGEABLE_AUTO: the pageable tier gets %.2f GiB (the host experts that the "
                       "%.2f GiB page-locked budget cannot hold)\n",
                __func__, (host_total_bytes > total ? host_total_bytes - total : 0)/1073741824.0, total/1073741824.0);
    }
    g_moe_arena_capped      = arena_bytes > 0;
    g_moe_arena_left        = total;
    g_moe_arena_left_layers = g_moe_arena_layers;

    // fork: ident 层必须全部锁页，先把它们需要的字节从预算里划出来，非 ident 层只均分剩下的。
    //   见 g_moe_ident_reserve 的说明。
    g_moe_ident_reserve = 0;
    if (il_draft_first >= 0 && layers != nullptr) {
        for (size_t i = 0; i < n_layers; ++i) {
            if (layers[i].il >= il_draft_first) {
                g_moe_ident_reserve     += (size_t) layers[i].n_expert*layers[i].leb;
                g_moe_arena_left_layers  = g_moe_arena_left_layers > 0 ? g_moe_arena_left_layers - 1 : 0;
            }
        }
    }
    g_moe_arena_left = g_moe_arena_left > g_moe_ident_reserve ? g_moe_arena_left - g_moe_ident_reserve : 0;

    // fork: 排他式的加载期分级。l1_bytes = 0（没有给 auto_resident 预算 / LLAMA_MOE_EXCL=0）时什么都不做，
    // 布局与 2a/2b 的包含式完全一致。
    g_moe_tier = moe_tier_plan();
    if (l1_bytes == 0 || layers == nullptr || n_layers == 0 || host_total_bytes == 0 || n_layer_model <= 0) {
        return;
    }
    const int32_t n_expert = layers[0].n_expert;
    if (n_expert <= 1) {
        return;
    }
    g_moe_tier.on       = true;
    g_moe_tier.n_layer  = n_layer_model;
    g_moe_tier.n_expert = n_expert;
    g_moe_tier.l1_bytes = l1_bytes;
    g_moe_tier.il.resize(n_layers);
    g_moe_tier.n1.assign(n_layers, 0);
    g_moe_tier.ident.assign(n_layers, 0);
    // fork: LLAMA_MOE_N1_MAX=N 给预排进 L1 的专家数封顶（默认 -1 = 不封顶，行为与改动前一致）。
    //   预排的专家占着 L1 的 slot 但不一定热，留给 LRU 的只有 6254 - 5920 = 334 个；基线是 3911 个
    //   slot 全部由 LRU 管理。实测预排越少越快（n1 = 148 -> 120 -> 96 -> 72：91.17 -> 94.32 -> 97.20
    //   -> 99.83 t/s）。N1_MAX 小于 1 时按 1 算：n1 = 0 是「host 装全集」的包含式退路，已删除。
    static const int n1_max_env = getenv("LLAMA_MOE_N1_MAX") ? atoi(getenv("LLAMA_MOE_N1_MAX")) : -1;
    g_moe_tier.order.resize(n_layers*(size_t) n_expert);
    // fork: 预排按 L1 实际能装载的 slot 数算，不是按预算字节的比例。预算字节只是上限，L1 实际装得下的
    //   专家数要扣三样，缺一样 host 就会少分配、专家被留在 L4（实测预排 6000 / 实际装载 5866，
    //   L1 + host 合计 10234 < 10240，两边零空余）：
    //   1. slot 的字节数用全体专家的平均值 —— 各层 1.69..1.95 MiB，partition 按量化类型分组。
    //   2. transient slots：占 L1 的 slot 但不装载专家（impl 的 f_trans = 24，每个 type partition 一份，
    //      两个 partition 共 48 个）。按字节比例算会把它们也算成能装专家的位置。
    //   3. 预排保留：L1 的实际大小是 min(上限, 空闲显存) - margin，而空闲显存在加载期查不到
    //      （KV cache 与 compute buffer 在 context 创建时才分配），按上限算必然偏高。实测 13000 MiB 的上限
    //      在 16376 MiB 的卡上只装得下 10670 MiB，差 3.3%，这里留 5%。
    //   保守方向是「L1 估小、host 估大」：估小了 host 多出空位（正好是运行时写回要的水位），估大了才有
    //   excl_reconcile 往 late host 区补 —— 那是补丁，不该是常规路径。
    const double avg_leb = (double) host_total_bytes/((double) n_layers*(double) n_expert);
    const double n_trans = 2.0*24.0; // 见 impl 的 f_trans，按 type partition 份数
    const double reserve = 0.05;
    // fork: clamp —— l1_bytes 扣掉 MTP 常驻显存与 margin 之后可能小于 n_trans 个 slot（实测 2 GiB 的 L1
    //   配 MTP 时只剩 0.01 GiB），原来的式子会算出负数（-40 slot、frac -0.4%），n1 被 max(0, ...) 兜成 0。
    //   负数不是「L1 装不下」的正确表达，只是碰巧走到了同一个结果。
    const double l1_slots = std::max(0.0, ((double) l1_bytes/avg_leb - n_trans)*(1.0 - reserve));
    const double frac    = l1_slots/((double) n_layers*(double) n_expert);
    int64_t n1_total = 0;
    for (size_t i = 0; i < n_layers; ++i) {
        g_moe_tier.il[i] = layers[i].il;
        // fork: draft（MTP）context 会跑的层：host 按专家编号顺序填、全部进 host（n1 仍然保留给 L1 预排）
        g_moe_tier.ident[i] = (il_draft_first >= 0 && layers[i].il >= il_draft_first) ? 1 : 0;
        int32_t * ord = &g_moe_tier.order[i*(size_t) n_expert];
        for (int32_t e = 0; e < n_expert; ++e) {
            ord[e] = e;
        }
        // 至少留一个专家在 host：全层都不在 host 的话 tensor->data 没有可指的 slot
        int32_t n1 = std::max(0, std::min((int32_t) std::floor(frac*(double) n_expert), n_expert - 1));
        // fork: 锁页预算（--moe-pin-mib > 0）给的是 n1 的**上界**：host 每层能装
        //   arena_bytes/expert_bytes_max/n_layers 个专家，装不下的必须预排进 L1（否则只在 L4），
        //   装得下的就留给 LRU —— 实测预排越少越快（n1 = 148 -> 120 -> 96 -> 72：91.17 -> 94.32 ->
        //   97.20 -> 99.83 t/s），因为预排占满 L1 时 LRU 只剩 334 个 slot（每轮 decode 正好要
        //   40 x 8 = 320 个），几乎没有动态调整的余地。--moe-pin-mib 0（不限）时这一步不生效。
        if (arena_bytes > 0 && expert_bytes_max > 0 && n_layers > 0) {
            // fork: host 的容量是锁页预算 + L3 pageable 预算，不只是锁页。L3 的专家拿不到 device
            //   address（换入走 box，约 250~320 us，比零拷贝的 91 us 慢），但它们让 n1 变小、L1 留给
            //   LRU 的空间变大。n1 = 72 已经是「只算锁页预算」的下界，更大锁页预算会直接
            //   cudaMallocHost failed；算上 L3 之后 n1 能继续往下降，直到排他式的最小形态 1。
            const size_t page_budget = llama_moe_expert_host_pageable_budget();
            const size_t host_budget = arena_bytes + (page_budget == (size_t) -1 ? 0 : page_budget);
            const int64_t host_cap   = (int64_t) (host_budget/expert_bytes_max/(size_t) n_layers);
            // fork: 下界是 1 不是 0 —— n1 = 0 意味着这一层 host 装全集，布局就退化成包含式了。
            const int32_t n1_opt  = std::max(1, n_expert - (int32_t) host_cap);
            n1 = std::min(n1, n1_opt);
        }
        if (n1_max_env >= 0) {
            n1 = std::min(n1, std::max(1, n1_max_env));
        }
        // fork: fail loud —— 排他式的定义是「每层至少有一个专家只在 L1」，n1 = 0 就是 host 装全集、
        //   淘汰不用写回、miss 零拷贝读 host 的包含式布局。这条退路已删除：预算不够就是配置错，直接失败，
        //   不悄悄换一种布局。
        if (n1 < 1) {
            throw std::runtime_error(format(
                    "moe exclusive: the L1 budget (%.2f GiB after the MTP layers and the margin) cannot hold one "
                    "expert per layer (%.1f slot(s) for %zu layers x %d experts, %.2f MiB per expert). The exclusive "
                    "layout needs at least one expert per layer in L1; with none the host would keep the full set "
                    "and the layout would degrade to the inclusive one. Raise --moe-vram-mib (or drop the MTP "
                    "layers / the margin) until L1 gets at least %.2f MiB per layer.",
                    l1_bytes/1073741824.0, l1_slots, n_layers, n_expert, avg_leb/1048576.0, avg_leb/1048576.0));
        }
        g_moe_tier.n1[i] = n1;
        n1_total += n1;
    }
    LLAMA_LOG_WARN("%s: exclusive layout: the auto_resident (L1) gets %.2f GiB of the %.2f GiB of host experts (%.1f%%): "
                   "%zu host layers x %d experts, %lld expert(s) stay in L4 (GGUF only) and are not loaded into host memory, "
                   "the other %lld go to L2 (page-locked) / L3 (pageable) by %s\n",
            __func__, l1_bytes/1073741824.0, host_total_bytes/1073741824.0, 100.0*frac, n_layers, n_expert,
            (long long) n1_total, (long long) ((int64_t) n_layers*n_expert - n1_total),
            "expert index order");
}

// fork: L2 预留要多少字节。写回关闭（LLAMA_MOE_WB=0）、显式不要锁页（LLAMA_MOE_WB_PIN=0）或 R2 = 0 时
// 返回 0（不预留，专家 arena 拿全部预算）。R2 的默认值与 init_wb 里的一致（256）。
void llama_moe_expert_slots_reset() {
    g_moe_slots.clear();
    g_moe_slot_layers.clear();
    g_moe_tier = moe_tier_plan();
    g_moe_expert_src.clear();
}

const std::vector<const uint8_t *> * llama_moe_expert_slots_of(const struct ggml_tensor * t) {
    const auto it = g_moe_slots.find(t);
    return it == g_moe_slots.end() ? nullptr : &it->second.ptr;
}

int64_t llama_moe_expert_slots_n_arena(const struct ggml_tensor * t) {
    const auto it = g_moe_slots.find(t);
    return it == g_moe_slots.end() ? 0 : it->second.n_arena;
}

const std::vector<uint8_t> * llama_moe_expert_slots_arena_of(const struct ggml_tensor * t) {
    const auto it = g_moe_slots.find(t);
    return it == g_moe_slots.end() ? nullptr : &it->second.arena;
}

bool llama_moe_expert_slots_exclusive() {
    return g_moe_tier.on;
}

void llama_moe_expert_slots_set_src(const struct ggml_tensor * t, const char * path, size_t offs) {
    if (t == nullptr || path == nullptr) {
        return;
    }
    g_moe_expert_src[t] = moe_expert_src{ path, offs };
}

// fork: 分配一层 context 的全部专家 slot 并登记。arena 预算按层均分，所以每层进 arena 的专家数相同、
// 段大小一致（各层专家字节数相同的模型上）。这一步不做热度：每层按专家编号顺序取前 N 个进 arena。
llama_moe_expert_layer_bufs llama_moe_expert_slots_alloc_layer(struct ggml_context * ctx, int32_t il) {
    llama_moe_expert_layer_bufs res;

    std::vector<ggml_tensor *> ts;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        ts.push_back(t);
    }
    if (ts.empty()) {
        return res;
    }

    // 该层单个专家的字节数（gate + up + down 合计）与专家数
    size_t  leb = 0;
    int64_t n_expert = 0;
    for (const ggml_tensor * t : ts) {
        leb += (size_t) t->nb[2];
        n_expert = std::max(n_expert, (int64_t) t->ne[2]);
    }
    if (leb == 0 || n_expert <= 0) {
        throw std::runtime_error(format("layer %d: the expert tensors have no size", il));
    }
    g_moe_expert_bytes_min = g_moe_expert_bytes_min == 0 ? leb : std::min(g_moe_expert_bytes_min, leb);
    g_moe_expert_bytes_max = std::max(g_moe_expert_bytes_max, leb);

    // fork: 排他式：这一层只有 n_host = n_expert - n1 个专家进 host（L1 计划内的专家留在 L4，不读进内存），
    // 并且按热度顺序进：前 n_arena 个进锁页 arena（L2），其余进 pageable（L3）。
    const int32_t tier_i = g_moe_tier.on ? moe_tier_layer_index(il) : -1;
    const bool    ident  = tier_i >= 0 && g_moe_tier.ident[(size_t) tier_i] != 0;
    const int64_t n1     = tier_i >= 0 ? g_moe_tier.n1[(size_t) tier_i] : 0;
    // fork: ident 层（draft context 会跑的层）全部进 host：它没有 auto_resident，零拷贝读 t->data + e*nb[2]
    const int64_t n_host = ident ? n_expert : n_expert - n1;

    int64_t n_arena = n_host;
    // fork: 锁页预算在专家 arena 与写回的 L2 预留之间划分 —— L2 预留先划走，剩下的给 arena。
    // 预算 = 0（不限）时的隐含预算是全部 host 专家字节，L2 预留同样从里面扣，总量守恒不扩容。
    // 每层按「剩余预算 / 剩余层数」均分，余量滚到后面的层。
    if (g_moe_arena_capped && (ident || g_moe_arena_left_layers > 0)) {
        // fork: ident 层用 plan 里给它的预留，不参与「剩余 / 剩余层数」的均分；非 ident 层照旧均分。
        const size_t layer_budget = ident ? g_moe_ident_reserve : g_moe_arena_left/(size_t) g_moe_arena_left_layers;
        n_arena = (int64_t) std::min<size_t>((size_t) n_host, layer_budget/leb);
        const size_t used = (size_t) n_arena*leb;
        if (ident) {
            g_moe_ident_reserve = g_moe_ident_reserve > used ? g_moe_ident_reserve - used : 0;
            // fork: fail loud —— ident 层落 pageable 不是降级而是崩：draft 的零拷贝读拿不到 device address，
            //   实测 0xC0000005。这里直接失败，让调用方看到该加 --moe-pin-mib。
            if (n_arena < n_host) {
                throw std::runtime_error(format(
                        "layer %d: the draft (MTP) layer needs all %lld experts page-locked, but the pin budget only "
                        "covers %lld (%.2f MiB short). pageable memory has no device address, so the draft's "
                        "zero-copy read would fault. Raise --moe-pin-mib.",
                        il, (long long) n_host, (long long) n_arena,
                        (double) ((size_t) (n_host - n_arena)*leb)/1048576.0));
            }
        } else {
            g_moe_arena_left        = g_moe_arena_left > used ? g_moe_arena_left - used : 0;
            g_moe_arena_left_layers--;
        }
    }
    // fork: L3 的预算（--moe-pageable-ram-mib，默认 0 = 不启用 L3）。装不下的专家留在 L4。
    //   只在排他式下生效：包含式的语义就是「host 装全集」，在那里限制 pageable 会让 slot 填充的
    //   else 分支（order == nullptr）用 pw + (e - n_arena)*es 寻址到 pageable buffer 之外 —— 实测
    //   LLAMA_MOE_EXCL=0 + --moe-pageable-ram-mib 12288 时进程在 expert slots 那行之后直接退出。
    int64_t n_page = n_host - n_arena;
    if (tier_i >= 0) {
        const size_t page_budget = llama_moe_expert_host_pageable_budget();
        const size_t page_left   = page_budget > g_moe_pageable_used ? page_budget - g_moe_pageable_used : 0;
        const int64_t n_page_max = leb > 0 ? (int64_t) (page_left/leb) : 0;
        if (n_page > n_page_max) {
            n_page = n_page_max;
        }
        g_moe_pageable_used += (size_t) n_page*leb;
    }
    // 实际进 host 的专家数：L2（锁页）+ L3（pageable）。其余的留在 L4。
    const int64_t n_host_eff = n_arena + n_page;

    if (n_arena > 0) {
        ggml_backend_buffer_type_t pinned = llama_moe_pinned_host_buffer_type();
        if (pinned == nullptr) {
            throw std::runtime_error("no page-locked host buffer type for the expert arena");
        }
        const size_t bytes = (size_t) n_arena*leb;
        res.arena = ggml_backend_buft_alloc_buffer(pinned, bytes);
        if (res.arena == nullptr) {
            throw std::runtime_error(format("layer %d: cannot allocate %.2f MiB of page-locked expert arena", il, bytes/1048576.0));
        }
        g_moe_log_pinned += bytes;
    }
    if (n_page > 0) {
        const size_t bytes = (size_t) n_page*leb;
        res.pageable = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_private_type(), bytes);
        if (res.pageable == nullptr) {
            throw std::runtime_error(format("layer %d: cannot allocate %.2f MiB of pageable expert memory", il, bytes/1048576.0));
        }
        g_moe_log_pageable += bytes;
    }

    g_moe_arena_experts += n_arena;
    g_moe_page_experts  += n_page;
    g_moe_arena_min = g_moe_arena_min < 0 ? n_arena : std::min(g_moe_arena_min, n_arena);
    g_moe_arena_max = std::max(g_moe_arena_max, n_arena);

    uint8_t * abase = res.arena    ? (uint8_t *) ggml_backend_buffer_get_base(res.arena)    : nullptr;
    uint8_t * pbase = res.pageable ? (uint8_t *) ggml_backend_buffer_get_base(res.pageable) : nullptr;
    if (n_arena > 0) {
        g_moe_slot_layers[il] = moe_slot_layer{ abase, (size_t) n_arena*leb };
    }

    // 包含式：tensor->data 指向 arena 段里该张量的起点（n_arena == 0 时指向 pageable 段），所以 e < n_arena 时
    // data + e*nb[2] 仍然是第 e 个专家；e >= n_arena 时它跨到 pageable 段，查表才是唯一正确的地址来源。
    // 排他式：slot 按热度顺序填，ptr[e] == nullptr 表示该专家不在 host（L1 计划内 / L4），
    // tensor->data 只是「该张量第一个 host slot 的地址」，data + e*nb[2] 不再是第 e 个专家 —— 查表是唯一来源。
    const int32_t * order = tier_i >= 0 ? &g_moe_tier.order[(size_t) tier_i*(size_t) n_expert] : nullptr;
    size_t a_off = 0, p_off = 0;
    for (ggml_tensor * t : ts) {
        const size_t  es  = (size_t) t->nb[2];
        const int64_t ne2 = (int64_t) t->ne[2];

        moe_slot_tensor st;
        st.ptr.assign((size_t) ne2, nullptr);
        st.arena.assign((size_t) ne2, 0);
        st.n_arena = std::min(n_arena, ne2);

        const uint8_t * aw = abase ? abase + a_off : nullptr;
        const uint8_t * pw = pbase ? pbase + p_off : nullptr;
        if (order != nullptr) {
            // fork: 只填真正进了 host 的 n_host_eff 个；L3 预算装不下的那些保持 nullptr（留在 L4）。
            for (int64_t i = 0; i < n_host_eff; ++i) {
                // fork: ident 层按专家编号顺序填（物理 slot i = 专家 i），t->data + e*nb[2] 才是第 e 个专家
                const int64_t e = ident ? i : order[n1 + i];
                if (e < 0 || e >= ne2) {
                    continue;
                }
                if (i < n_arena) {
                    st.ptr[(size_t) e]   = aw + (size_t) i*es;
                    st.arena[(size_t) e] = 1;
                } else {
                    st.ptr[(size_t) e]   = pw + (size_t) (i - n_arena)*es;
                }
            }
            st.n_arena = 0; // 排他式下「前 n_arena 个专家在 arena」这个前缀关系不成立
        } else {
            for (int64_t e = 0; e < ne2; ++e) {
                st.ptr[(size_t) e]   = e < st.n_arena ? aw + (size_t) e*es : pw + (size_t) (e - st.n_arena)*es;
                st.arena[(size_t) e] = e < st.n_arena ? 1 : 0;
            }
        }
        a_off += (size_t) std::min(n_arena, ne2)*es;
        p_off += (size_t) (std::min(n_host_eff, ne2) - std::min(n_arena, ne2))*es;

        t->buffer = n_arena > 0 ? res.arena : res.pageable;
        t->data   = (void *) (n_arena > 0 ? aw : pw);
        g_moe_slots[t] = std::move(st);
    }

    LLAMA_LOG_INFO("%s: layer %2d: %lld experts, %lld in the page-locked arena (%.2f MiB at %p), %lld pageable (%.2f MiB at %p)%s\n",
            __func__, il, (long long) n_expert, (long long) n_arena, (double) n_arena*leb/1048576.0, (void *) abase,
            (long long) n_page, (double) n_page*leb/1048576.0, (void *) pbase,
            tier_i >= 0 ? format(", %lld left in L4 (not loaded: %lld planned for L1, %lld over the L3 budget)",
                    (long long) (n_expert - n_host_eff), (long long) n1, (long long) (n_host - n_host_eff)).c_str() : "");

    return res;
}

static const char * llama_moe_expert_host_buft_get_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return "MoE_Expert_Host";
}

static ggml_backend_buffer_t llama_moe_expert_host_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_UNUSED(buft);

    ggml_backend_buffer_type_t pinned = llama_moe_pinned_host_buffer_type();
    // 预算判断就在分配路径上做：已锁页字节 + 本次实际要分配的字节 <= 预算才锁页。loader 让每层的专家
    // 独占一个 context，ctx_map 按层号升序遍历，所以是「按层顺序、先到先得」：前面的层优先锁页，预算
    // 用完后剩下的层自然落到 pageable。
    const bool within_budget = pinned != nullptr &&
        (g_moe_pin_budget == 0 || g_moe_pinned_bytes + size <= g_moe_pin_budget);

    if (within_budget) {
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(pinned, size);
        if (buf != nullptr) {
            g_moe_pinned_bytes += size;
            g_moe_log_pinned   += size;
            return buf;
        }
        // 预算内却分配失败：CUDA_Host 的 alloc_buffer 自己会 GGML_ABORT，走不到这里
    }

    // 预算用尽：普通 malloc（private 内存），不锁页也不 register。register 本身对 private 内存是有效的
    // （实测：device 指针在 kernel 里读回 bit-exact，zero-copy 21.3 GB/s，4 GiB 只让 commit +0.5 GiB），
    // 但它和 cudaMallocHost 抢同一个驱动锁页配额：实测 register 0.48 GiB 之后，staging 的 193 MiB
    // cudaMallocHost 就 OOM，server 直接崩。预算封顶的意义就是不锁那么多，所以 pageable 专家不 register。
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_private_type(), size);
    if (buf != nullptr) {
        g_moe_log_pageable += size;
    }
    return buf;
}

ggml_backend_buffer_type_t llama_moe_expert_host_buffer_type() {
    static ggml_backend_buffer_type_t buft = nullptr;
    if (buft != nullptr) {
        return buft;
    }
    ggml_backend_buffer_type_t pinned = llama_moe_pinned_host_buffer_type();
    if (pinned == nullptr) {
        return nullptr;
    }
    // 对齐 / alloc_size / is_host 全部委托给 CPU buffer type，与 CUDA_Host 的定义保持一致，
    // 这样 alloc_ctx_tensors 算出来的 size 与真正分配的 size 相同，预算计数才是实际分配字节数。
    static struct ggml_backend_buffer_type moe_expert_host_buft = {
        /* .iface    = */ {
            /* .get_name            = */ llama_moe_expert_host_buft_get_name,
            /* .alloc_buffer        = */ llama_moe_expert_host_buft_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_buft_get_device(pinned),
        /* .context  = */ NULL,
    };
    buft = &moe_expert_host_buft;
    return buft;
}

void llama_moe_expert_host_log_stats() {
    if (g_moe_log_pinned == 0 && g_moe_log_pageable == 0) {
        return;
    }
    const double GiB = 1024.0*1024.0*1024.0;
    char budget[128];
    if (g_moe_pin_budget == 0) {
        snprintf(budget, sizeof(budget), "0 (unlimited: every expert goes into the page-locked arena)");
    } else {
        snprintf(budget, sizeof(budget), "%zu MiB (%.2f GiB)", g_moe_pin_budget/(1024*1024), g_moe_pin_budget/GiB);
    }
    // 用 WARN：server 默认 verbosity = 3（WARN），INFO 会被过滤掉
    // 口径：host weights 是所有走 host 的权重，即全部层的专家（41 层全走热度分层）；
    // register 的实际结果见 pin_host_experts_for_model 的日志。
    LLAMA_LOG_WARN("%s: host weights: page-locked %.2f GiB, pageable %.2f GiB | --moe-pin-mib arena = %s\n",
            __func__, g_moe_log_pinned/GiB, g_moe_log_pageable/GiB, budget);
    if (!g_moe_slots.empty()) {
        // fork: slot 分布。内存账的关键一行：page-locked + pageable 必须等于 host 专家的总量，
        // 一个专家只有一份（要么在 arena 段、要么在 pageable 段）。
        LLAMA_LOG_WARN("%s: expert slots: %d host layers, %.2f..%.2f MiB per expert, %lld experts in the arena and "
                       "%lld pageable (per layer min..max in the arena = %lld..%lld)\n",
                __func__, g_moe_arena_layers, g_moe_expert_bytes_min/1048576.0, g_moe_expert_bytes_max/1048576.0,
                (long long) g_moe_arena_experts, (long long) g_moe_page_experts,
                (long long) g_moe_arena_min, (long long) g_moe_arena_max);
    }
}

void llama_moe_cache::pin_host_experts_for_model(
        const llama_model & model,
        const std::vector<ggml_backend_t> & backends,
        std::vector<pinned_range> & pinned) {
    if (!pinned.empty()) {
        return;
    }
    // fork: -fit 的 memory-fit 预演用 no_alloc 加载模型：专家张量只挂 size = 0 的 dummy buffer
    // （buft 就是 loader 给的那个），没有真实内存可锁页，直接跳过。
    if (model.hparams.no_alloc) {
        return;
    }
    const size_t page = 4096;
    typedef bool (*register_host_buffer_t)(void * buffer, size_t size);
    typedef void (*unregister_host_buffer_t)(void * buffer);

    // fork: LLAMA_MOE_PIN_EXPERTS=0 skips the page-locking of the host experts completely. it is the
    // control of the experiment that tells the page-locking of a large private range apart from the
    // private copy itself (the copy is harmless, the locking of tens of GiB is not: it faults the gpu
    // driver with nvlddmkm 153).
    static const bool pin_want = getenv("LLAMA_MOE_PIN_EXPERTS") == nullptr || atoi(getenv("LLAMA_MOE_PIN_EXPERTS")) != 0;
    // fork: LLAMA_MOE_PIN_MAX_GIB caps the number of bytes that are page-locked. it finds the limit of
    // the driver: a range of private memory is locked page by page, and the driver gives up somewhere
    // between 16 and 32 GiB on this machine.
    static const int64_t pin_max_bytes = [] {
        const char * e = getenv("LLAMA_MOE_PIN_MAX_GIB");
        const int64_t gib = e ? atoll(e) : 0;
        return gib > 0 ? gib*(1024*1024*1024) : 0;
    }();
    if (!pin_want) {
        LLAMA_LOG_WARN("%s: LLAMA_MOE_PIN_EXPERTS=0, the host experts are not page-locked\n", __func__);
        return;
    }

    std::vector<ggml_backend_t> gpu_backends;
    for (ggml_backend_t b : backends) {
        const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(b));
        if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            gpu_backends.push_back(b);
        }
    }

    for (ggml_backend_t b : gpu_backends) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(b));
        auto reg_fn   = (register_host_buffer_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto unreg_fn = (unregister_host_buffer_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (!reg_fn || !unreg_fn) {
            LLAMA_LOG_WARN("%s: %s cannot page-lock host memory\n", __func__, ggml_backend_name(b));
            continue;
        }
        if (!getenv("GGML_CUDA_REGISTER_HOST")) {
            _putenv_s("GGML_CUDA_REGISTER_HOST", "1");
        }
        std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
        std::vector<std::pair<uintptr_t, uintptr_t>> locked;
        size_t skip_bytes = 0;
        size_t locked_bytes = 0;
        size_t pageable_bytes = 0;
        const ggml_backend_dev_t dev = ggml_backend_get_device(b);
        for (size_t il = 0; il < model.layers.size(); ++il) {
            if (model.dev_layer(il) != dev) {
                continue;
            }
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            // fork: slot 化之后一个张量横跨锁页 arena 段和 pageable 段，tensor->buffer 只指向其中一段，
            // 按 buffer type 判断不再成立。改为按该层登记的 arena 段统计：arena 段由 cudaMallocHost 分配，
            // 锁页是分配方式保证的，不需要再 register；pageable 段不登记、不 register。
            {
                const auto it_seg = g_moe_slot_layers.find((int32_t) il);
                if (it_seg != g_moe_slot_layers.end() && it_seg->second.arena_base != nullptr) {
                    const uintptr_t a     = (uintptr_t) it_seg->second.arena_base & ~(uintptr_t) (page - 1);
                    const uintptr_t b_end = ((uintptr_t) it_seg->second.arena_base + it_seg->second.arena_bytes + page - 1) & ~(uintptr_t) (page - 1);
                    locked_bytes += b_end - a;
                    locked.emplace_back(a, b_end);
                    for (const ggml_tensor * w : experts) {
                        const auto * slots = llama_moe_expert_slots_of(w);
                        const auto * ar    = llama_moe_expert_slots_arena_of(w);
                        if (slots != nullptr && ar != nullptr) {
                            // 排他式：不在 host 的专家（L1 计划内 / L4）一个字节都不占 host 内存，不计入任何一边
                            for (int64_t e = 0; e < (int64_t) w->ne[2]; ++e) {
                                if ((*slots)[(size_t) e] != nullptr && !(*ar)[(size_t) e]) {
                                    pageable_bytes += (size_t) w->nb[2];
                                }
                            }
                            continue;
                        }
                        const int64_t na = std::min<int64_t>(llama_moe_expert_slots_n_arena(w), (int64_t) w->ne[2]);
                        pageable_bytes += (size_t) ((int64_t) w->ne[2] - na)*w->nb[2];
                    }
                    continue;
                }
            }
            for (const ggml_tensor * w : experts) {
                const ggml_backend_buffer_type_t wt = ggml_backend_buffer_get_type(w->buffer);
                if (wt == llama_moe_pinned_host_buffer_type()) {
                    // fork: the buffer was allocated with cudaMallocHost: it is page-locked by
                    // construction and must not be registered again (that would fail). it goes into the
                    // list of the pinned ranges anyway: the gpu-side lookup needs the device address of
                    // the host memory to read the experts without a copy.
                    const uintptr_t a = (uintptr_t) w->data & ~(uintptr_t) (page - 1);
                    const uintptr_t b_end = ((uintptr_t) w->data + ggml_nbytes(w) + page - 1) & ~(uintptr_t) (page - 1);
                    locked_bytes += b_end - a;
                    locked.emplace_back(a, b_end);
                    continue;
                }
                // fork: 锁页预算（--moe-pin-mib）用尽后的 pageable 专家：普通 malloc 的 private 内存。
                // 实测（RTX 4080 SUPER / CUDA 13.5）：cudaHostRegister 对 private 内存是有效的 —— device 指针
                // 在 kernel 里读回的数据与 host 逐字节一致（1 GiB 0 mismatch），zero-copy 读 21.3 GB/s
                // （cudaMallocHost 24.1 GB/s），H2D 24.9 GB/s（pageable 17.9 GB/s），4 GiB register 只让进程
                // commit +0.5 GiB、退出后回落。loader 注释里的 (a)(b)(c) 三条只对 file-backed mapping 成立。
                // 但它和 cudaMallocHost 抢同一个驱动锁页配额：实测 register 0.48 GiB 之后，staging 的
                // 193 MiB cudaMallocHost 就 OOM，server 崩。预算封顶的意义就是不锁那么多，所以 pageable
                // 专家不登记、不 register：它们的上传走驱动的 bounce buffer（实测 3.7 GB/s）。
                // 它们也拿不到 device 地址（init_fetch 里 dev_of 返回 0），GPU-side lookup 会整条关掉。
                if (wt != ggml_backend_cpu_buffer_private_type()) {
                    ggml_backend_buffer_type_t pb = llama_moe_pinned_host_buffer_type();
                    LLAMA_LOG_ERROR("%s: tensor %s has buffer type '%s' (page-locked = '%s', pageable = '%s'): "
                                    "the selection in the loader was bypassed\n", __func__,
                            w->name,
                            wt ? ggml_backend_buft_name(wt) : "(null)",
                            pb ? ggml_backend_buft_name(pb) : "(null)",
                            ggml_backend_buft_name(ggml_backend_cpu_buffer_private_type()));
                    GGML_ABORT("the expert buffer type is neither page-locked nor the private pageable one");
                }
                pageable_bytes += ggml_nbytes(w);
                continue;
            }
        }
        if (ranges.empty() && skip_bytes == 0 && locked.empty() && pageable_bytes == 0) {
            continue;
        }
        // the ranges that are page-locked already go into the list first: they are not registered, so
        // they need no unregister either (the buffer that owns them frees them)
        for (const auto & r : locked) {
            pinned.push_back({ (void *) r.first, r.second - r.first, nullptr });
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
            size_t len = r.second - r.first;
            if (pin_max_bytes > 0 && (int64_t) (ok_bytes + len) > pin_max_bytes) {
                // fork: the budget is exhausted: only a prefix of the range is locked
                if ((int64_t) ok_bytes < pin_max_bytes) {
                    len = (size_t) (pin_max_bytes - (int64_t) ok_bytes);
                } else {
                    len = 0;
                }
            }
            if (len == 0) {
                skip_bytes += r.second - r.first;
                continue;
            }
            if (reg_fn((void *) r.first, len)) {
                pinned.push_back({ (void *) r.first, len, unreg_fn });
                ok_bytes += len;
            } else {
                fail_bytes += len;
            }
        }
        LLAMA_LOG_WARN("%s: page-locked %.2f GiB of host experts in %zu ranges (%.2f GiB failed, %.2f GiB not pinned: file backed, %.2f GiB page-locked by cudaMallocHost, %.2f GiB pageable: the pin budget is exhausted) in %.2f s\n", __func__,
                (ok_bytes + locked_bytes)/1073741824.0, pinned.size(), fail_bytes/1073741824.0, skip_bytes/1073741824.0,
                locked_bytes/1073741824.0, pageable_bytes/1073741824.0, (ggml_time_us() - t0)/1e6);
    }
}

// fork: 「整层常驻 VRAM」的三个 env 已删除：所有层都走热度分层。检测到旧脚本还在设它们就打 WARN，
// 不静默忽略。只打一次。
static void llama_moe_cache_resident_deprecated_warn() {
    static bool warned = false;
    if (warned) {
        return;
    }
    warned = true;
    if (const char * e = getenv("LLAMA_MOE_RESIDENT")) {
        LLAMA_LOG_WARN("LLAMA_MOE_RESIDENT=%s has no effect anymore: no layer is kept resident in VRAM, "
                       "every layer is tiered by expert heat\n", e);
    }
    if (const char * e = getenv("LLAMA_MOE_RESIDENT_MIB")) {
        LLAMA_LOG_WARN("LLAMA_MOE_RESIDENT_MIB=%s has no effect anymore: no layer is kept resident in VRAM, "
                       "every layer is tiered by expert heat\n", e);
    }
    if (const char * e = getenv("LLAMA_MOE_RESIDENT_RELEASE")) {
        LLAMA_LOG_WARN("LLAMA_MOE_RESIDENT_RELEASE=%s has no effect anymore: there are no resident layers to release\n", e);
    }
}

llama_moe_cache::llama_moe_cache(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, std::vector<pinned_range> * pinned_in) :
    model(&model), backends(backends), bufts(bufts), size_bytes(size) {
    llama_moe_cache_resident_deprecated_warn();
    // fork: 专家热度统计（LLAMA_MOE_HEAT_STATS=1，默认关闭）。关闭时 heat 是空指针，计数器不分配、
    // 各计数点只有一个空指针判断；开启时也只读已经回到 host 的选择结果，不加同步、不加锁
    const char * heat_env = getenv("LLAMA_MOE_HEAT_STATS");
    if (heat_env && atoi(heat_env) != 0 && !model.hparams.no_alloc) {
        heat = std::make_unique<heat_stats>();
        heat->n_layer       = (int32_t) model.layers.size();
        heat->n_expert      = (int32_t) model.hparams.n_expert;
        heat->n_expert_used = (int32_t) model.hparams.n_expert_used_max();
        heat->host.assign((size_t) heat->n_layer*heat->n_expert, 0);
        heat->gpu .assign((size_t) heat->n_layer*heat->n_expert, 0);
        heat->prefill.assign((size_t) heat->n_layer*heat->n_expert, 0);
        heat->prefill_seen.assign(model.layers.size(), 0);
        heat->layer_experts.assign(model.layers.size(), 0);
        heat->layer_host.assign(model.layers.size(), 0);
        heat->layer_expert_bytes.assign(model.layers.size(), 0);
        for (size_t il = 0; il < model.layers.size(); ++il) {
            const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            const size_t n = experts.size();
            heat->n_tensors          += (int32_t) n;
            heat->layer_experts[il]   = n > 0 ? 1 : 0;
            // fork: 该层的专家是否在 host（41 层全走热度分层之后所有 MoE 层都是）；
            // 日志里按「全部层」和「host 专家层」两个口径分别给出
            heat->layer_host[il] = n > 0 &&
                std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight) ? 1 : 0;
            // fork: 单个专家的字节数（gate+up+down 合计），用来把「触及多少专家」换算成 GiB
            uint64_t bytes = 0;
            for (const ggml_tensor * t : experts) {
                bytes += (uint64_t) ggml_nbytes(t);
            }
            heat->layer_expert_bytes[il] = heat->n_expert > 0 ? bytes/(uint64_t) heat->n_expert : 0;
        }
        if (const char * f = getenv("LLAMA_MOE_HEAT_STATS_FILE")) {
            heat->file = f;
        }
        // fork: LLAMA_MOE_HEAT_STATS_DUMP=N：每 N 个 prefill forward 打印一次完整统计（默认 0 = 只在进程
        // 退出时打印）。统计只在析构时打印的话，server 被强行终止就什么都拿不到；这个开关让数据先落盘。
        if (const char * d = getenv("LLAMA_MOE_HEAT_STATS_DUMP")) {
            heat->dump_every = std::max<int64_t>(atoll(d), 1);
        }
        // fork: 用 WARN 而不是 INFO：server 默认 verbosity = 3（WARN），INFO 会被过滤掉
        LLAMA_LOG_WARN("%s: expert heat statistics on: %d layers x %d experts, %d expert tensors\n", __func__,
                heat->n_layer, heat->n_expert, heat->n_tensors);
    }

    // fork: fetch 全局关闭（见 impl 构造里的说明），所以这里不再因为 fetch 去 pin 专家。
    const bool fetch_want = false;
    const bool pin_want   = getenv("LLAMA_MOE_CACHE_PIN") && atoi(getenv("LLAMA_MOE_CACHE_PIN")) != 0;
    if (pinned_in != nullptr && !pinned_in->empty()) {
        // fork: the context has already page-locked the experts (the pin does not belong to the
        // cache: the prefill streams the experts through the staging ring, which only reads the auto_resident
        // storage for the experts that are already in it)
        pinned_ref = pinned_in;
    } else {
        if (!model.hparams.no_alloc && (fetch_want || pin_want)) {
            const int64_t t_pin_us = ggml_time_us();
            pin_host_experts_for_model(model, backends, pinned.ranges);
            LLAMA_LOG_INFO("%s: the host experts are page-locked in %.2f ms\n", __func__, (ggml_time_us() - t_pin_us)/1000.0);
        }
        pinned_ref = &pinned.ranges;
    }
    // fork: the per-expert host pointer table lives in the outer class: the staging ring of the prefill reads
    //   the host experts through this table, and a rebuild of the auto_resident storage (moe_cache_resize in
    //   llama_context) destroys the impl while that table has to survive.
    init_host_ptr(model);
    init_slots(model); // fork: 必须在 init_wb 之前（wb_state 拿这张表的指针），且在 excl_reconcile 之前
    init_wb(model);

    if (size > 0) {
        pimpl.reset(new impl(model, backends, bufts, size, *pinned_ref, heat.get(), &host_ptr, host_ptr_stride, host_n_expert, &host_arena, wb.get()));
        pimpl->set_owner(this);
        if (pimpl->groups.empty()) {
            pimpl.reset();
            size_bytes = 0;
        } else {
            excl_reconcile();
            // fork: 排他式：把 plan 里不进 host 的 n1 个专家从 L4 读进 L1，否则它们只在 GGUF 文件里、
            //   运行时选中就要走 box 读盘。包含式下 n1 = 0，这一步是 no-op。
            prefill_l1();
        }
    }
}

// fork: the page-locking of the host experts is done by the context, not by the cache: the prefill
// streams the experts through the staging ring (FSDP/ZeRO-3 style) and only reads the auto_resident
// storage for the experts that are already in it, so the experts must be page-locked even when there
// is no cache at all (--moe-cache-mib 0). the pin
// used to be a side effect of the constructor of the cache, so a run without a cache uploaded the
// experts from unpinned memory: 3.7 GB/s instead of 28 GB/s, and the prefill was 3x slower.
void llama_moe_cache::pin_host_experts(const llama_model & model, const std::vector<ggml_backend_t> & backends, std::vector<pinned_range> & pinned) {
    pin_host_experts_for_model(model, backends, pinned);
}

void llama_moe_cache::unpin_host_experts(std::vector<pinned_range> & pinned) {
    for (const auto & p : pinned) {
        if (p.unregister_fn && p.addr) {
            p.unregister_fn(p.addr);
        }
    }
    pinned.clear();
}

llama_moe_cache::~llama_moe_cache() {
    log_heat_stats();
    if (wb) {
        wb->log_stats();
    }
    if (late_buf != nullptr) {
        ggml_backend_buffer_free(late_buf);
        late_buf = nullptr;
    }
    if (late_buf_page != nullptr) {
        ggml_backend_buffer_free(late_buf_page);
        late_buf_page = nullptr;
    }
}

// fork: prefill 专家统计（LLAMA_MOE_HEAT_STATS=1）。见头文件与 heat_stats 的说明。
bool llama_moe_cache::heat_prefill_enabled() const {
    return heat != nullptr;
}

// forward 开头：清空本 forward 的「已统计」标记（一层的 gate/up/down 共享 ids，需要去重）
void llama_moe_cache::heat_prefill_reset() const {
    if (!heat) {
        return;
    }
    std::fill(heat->prefill_seen.begin(), heat->prefill_seen.end(), 0);
    heat->prefill_any = false;
}

// 在 sched_copy_experts 里调用：本层本 forward 的 ids 已经算完，立即读回并统计。
// 只统计 prefill 口径的 batch（token 数超过 slot map 能服务的上限，走 staging ring）；decode 的小 batch
// 走 cache lookup，由上面两条 lookup 路径统计，这里不碰。读回会同步一次 backend，只在统计开启时发生。
void llama_moe_cache::heat_prefill_add(ggml_backend_t backend, int32_t il, const ggml_tensor * ids) const {
    if (!heat) {
        return;
    }
    if (il < 0 || il >= heat->n_layer || ids == nullptr || ids->type != GGML_TYPE_I32) {
        return;
    }
    static const int64_t slotmap_max_tok = []() {
        const char * env = getenv("LLAMA_MOE_CACHE_SLOTMAP_MAX_TOK");
        return env ? (int64_t) atoll(env) : (int64_t) 8;
    }();
    const int64_t ne1 = ids->ne[1];
    if (ne1 <= slotmap_max_tok) {
        return; // decode 的小 batch，不属于 prefill 口径
    }
    if (heat->prefill_seen[il]) {
        return; // 这一层的另一个专家张量（gate/up/down），ids 相同，已经统计过
    }
    // fork: ids 是 view（ggml_argsort_top_k 返回 ggml_view_4d，不是连续张量），所以按 ggml_nbytes 整体
    // 读回，再按 nb[0]/nb[1] 索引，和 sched_copy_experts 现有的 readback 路径一样。
    const ggml_tensor * tsrc  = ids->view_src ? ids->view_src : ids;
    const size_t         voff = ids->view_src ? (size_t) ids->view_offs : 0;
    const size_t  nbytes = ggml_nbytes(ids);
    const int64_t ne0    = ids->ne[0];
    if (tsrc->data == nullptr || nbytes == 0 || ne0 <= 0) {
        heat->prefill_skip++;
        return;
    }
    heat->prefill_ids.resize(nbytes/sizeof(int32_t));
    ggml_backend_tensor_get_async(backend, tsrc, heat->prefill_ids.data(), voff, nbytes);
    ggml_backend_synchronize(backend);
    heat->prefill_seen[il] = 1;
    if (!heat->prefill_any) {
        heat->prefill_any = true;
        heat->prefill_fwd++;
    }
    heat->prefill_calls++;
    heat->prefill_tok = std::max<uint64_t>(heat->prefill_tok, (uint64_t) ne1);
    const size_t s0   = ids->nb[0]/sizeof(int32_t);
    const size_t s1   = ids->nb[1]/sizeof(int32_t);
    const size_t base = (size_t) il*heat->n_expert;
    for (int64_t i1 = 0; i1 < ne1; ++i1) {
        for (int64_t i0 = 0; i0 < ne0; ++i0) {
            const int32_t e = heat->prefill_ids[(size_t) i1*s1 + (size_t) i0*s0];
            if (e >= 0 && e < heat->n_expert) {
                heat->prefill[base + e]++;
                heat->prefill_sel++;
            }
        }
    }
}

// forward 末尾：开了 LLAMA_MOE_HEAT_STATS_DUMP 才打印（默认 0 = 只在进程退出时打印）
void llama_moe_cache::heat_prefill_flush() const {
    if (!heat || !heat->prefill_any) {
        return;
    }
    if (heat->dump_every > 0 && heat->prefill_fwd % (uint64_t) heat->dump_every == 0) {
        log_heat_stats();
    }
}

// fork: 进程退出时打印专家热度统计（LLAMA_MOE_HEAT_STATS=1）。纯观测：只读计数器，不影响推理
void llama_moe_cache::log_heat_stats() const {
    if (!heat) {
        return;
    }
    const size_t NL = (size_t) heat->n_layer;
    const size_t NE = (size_t) heat->n_expert;
    const size_t N  = NL*NE;
    if (N == 0) {
        return;
    }

    // 两条路径的计数合并（粒度不同，见 heat_stats 的说明；哪条路径有数据看下面的汇总）
    std::vector<uint64_t> all(N);
    uint64_t total = 0;
    for (size_t i = 0; i < N; ++i) {
        all[i] = heat->host[i] + heat->gpu[i];
        total  += all[i];
    }

    // (a) 覆盖率 -> 累计访问占比：锁住最热的 X% 专家能覆盖多少访问
    std::vector<uint64_t> sorted(all);
    std::sort(sorted.begin(), sorted.end(), std::greater<uint64_t>());
    LLAMA_LOG_WARN("LLAMA_MOE_HEAT_STATS: coverage -> access share\n");
    static const int pcts[] = { 1, 5, 10, 20, 30, 50, 70, 100 };
    size_t   idx = 0;
    uint64_t acc = 0;
    for (int pct : pcts) {
        size_t k = (size_t) std::ceil((double) pct/100.0*(double) N);
        k = std::min(std::max<size_t>(k, 1), N);
        while (idx < k) {
            acc += sorted[idx++];
        }
        LLAMA_LOG_WARN("  top %3d%% of experts -> %5.1f%% of accesses\n", pct,
                total > 0 ? 100.0*(double) acc/(double) total : 0.0);
    }
    size_t never = 0;
    for (size_t i = 0; i < N; ++i) {
        never += sorted[i] == 0 ? 1 : 0;
    }
    LLAMA_LOG_WARN("  never accessed: %zu experts (%.1f%%)\n", never, 100.0*(double) never/(double) N);

    // (b) 层间热度分布：每层的访问占比 + 该层内部 top-10% 专家覆盖该层多少访问
    LLAMA_LOG_WARN("LLAMA_MOE_HEAT_STATS: per-layer\n");
    std::vector<uint64_t> row(NE);
    size_t n_layer_experts = 0, n_layer_counted = 0;
    for (size_t il = 0; il < NL; ++il) {
        const bool has_experts = il < heat->layer_experts.size() && heat->layer_experts[il];
        n_layer_experts += has_experts ? 1 : 0;
        uint64_t lt = 0;
        for (size_t e = 0; e < NE; ++e) {
            row[e] = all[il*NE + e];
            lt    += row[e];
        }
        if (lt == 0) {
            LLAMA_LOG_WARN("  layer %2zu:   0.0%% of accesses, top-10%% experts ->   0.0%% of its accesses%s\n", il,
                    has_experts ? "  (never went through a cache lookup)" : "  (no expert tensors)");
            continue;
        }
        n_layer_counted++;
        std::sort(row.begin(), row.end(), std::greater<uint64_t>());
        const size_t k = std::min(std::max<size_t>((size_t) std::ceil(0.1*(double) NE), 1), NE);
        uint64_t top = 0;
        for (size_t i = 0; i < k; ++i) {
            top += row[i];
        }
        LLAMA_LOG_WARN("  layer %2zu: %5.1f%% of accesses, top-10%% experts -> %5.1f%% of its accesses\n", il,
                100.0*(double) lt/(double) total, 100.0*(double) top/(double) lt);
    }

    // (c) 汇总
    LLAMA_LOG_WARN("LLAMA_MOE_HEAT_STATS: summary\n");
    LLAMA_LOG_WARN("  forwards: %llu (%llu produced a GPU-side trace)\n",
            (unsigned long long) heat->forwards, (unsigned long long) heat->gpu_fwd);
    LLAMA_LOG_WARN("  accesses: %llu (host-side %llu in %llu layer lookups, gpu-side %llu distinct entries)\n",
            (unsigned long long) total, (unsigned long long) heat->host_sel,
            (unsigned long long) heat->host_calls, (unsigned long long) heat->gpu_sel);
    LLAMA_LOG_WARN("  never accessed: %zu of %zu experts (%.1f%%)\n", never, N, 100.0*(double) never/(double) N);
    LLAMA_LOG_WARN("  layers: %zu with experts, %zu counted\n", n_layer_experts, n_layer_counted);

    // (d) prefill：走 staging ring 的 batch，不经过 cache lookup，统计口径见 heat_stats 的说明。
    // 覆盖全部有专家的层（41 层全走热度分层，所有 MoE 层都在 host）。
    // 要回答的问题是「prefill 触及了每层多少个专家」，所以 distinct（计数 > 0）是主口径，token 级频次
    // 只用来算 access share。
    LLAMA_LOG_WARN("LLAMA_MOE_HEAT_STATS: prefill coverage -> access share\n");
    size_t pf_layers = 0;
    for (size_t il = 0; il < NL; ++il) {
        if (il < heat->layer_host.size() && heat->layer_host[il]) {
            pf_layers++;
        }
    }
    const size_t PFN = pf_layers*NE;
    if (heat->prefill_fwd == 0 || PFN == 0) {
        LLAMA_LOG_WARN("  (no prefill batch went through the staging ring)\n");
    } else {
        uint64_t pf_total = 0;
        std::vector<uint64_t> psorted;
        psorted.reserve(PFN);
        for (size_t il = 0; il < NL; ++il) {
            if (!(il < heat->layer_host.size() && heat->layer_host[il])) {
                continue;
            }
            for (size_t e = 0; e < NE; ++e) {
                const uint64_t v = heat->prefill[il*NE + e];
                pf_total += v;
                psorted.push_back(v);
            }
        }
        std::sort(psorted.begin(), psorted.end(), std::greater<uint64_t>());
        size_t   pidx = 0;
        uint64_t pacc = 0;
        for (int pct : pcts) {
            size_t k = (size_t) std::ceil((double) pct/100.0*(double) PFN);
            k = std::min(std::max<size_t>(k, 1), PFN);
            while (pidx < k) {
                pacc += psorted[pidx++];
            }
            const double share = pf_total > 0 ? 100.0*(double) pacc/(double) pf_total : 0.0;
            if (pct == 1) {
                LLAMA_LOG_WARN("  top %3d%% of experts -> %5.1f%% of prefill accesses\n", pct, share);
            } else {
                LLAMA_LOG_WARN("  top %3d%% of experts -> %5.1f%%\n", pct, share);
            }
        }

        // distinct (layer, expert)：按层统计触及的专家数，并换算成字节数
        size_t touched = 0, lmin = (size_t) -1, lmax = 0;
        double bytes = 0.0;
        for (size_t il = 0; il < NL; ++il) {
            if (!(il < heat->layer_host.size() && heat->layer_host[il])) {
                continue;
            }
            size_t cnt = 0;
            for (size_t e = 0; e < NE; ++e) {
                cnt += heat->prefill[il*NE + e] > 0 ? 1 : 0;
            }
            touched += cnt;
            lmin = std::min(lmin, cnt);
            lmax = std::max(lmax, cnt);
            bytes += (double) cnt*(double) heat->layer_expert_bytes[il];
        }
        const size_t never = PFN - touched;
        LLAMA_LOG_WARN("  prefill never touched: %zu experts (%.1f%%)\n", never,
                100.0*(double) never/(double) PFN);
        LLAMA_LOG_WARN("  per layer: 平均触及 %.1f 个专家 / %zu（min..max = %zu..%zu）\n",
                (double) touched/(double) pf_layers, NE, lmin, lmax);
        LLAMA_LOG_WARN("  prefill touched: %zu of %zu experts (%.1f%%) = %.2f GiB\n", touched, PFN,
                100.0*(double) touched/(double) PFN, bytes/1073741824.0);

        // 每层明细：直接看哪些层的专家基本被全覆盖
        LLAMA_LOG_WARN("LLAMA_MOE_HEAT_STATS: prefill per-layer (host-expert layers, staged from pinned memory)\n");
        for (size_t il = 0; il < NL; ++il) {
            if (!(il < heat->layer_host.size() && heat->layer_host[il])) {
                continue;
            }
            size_t cnt = 0;
            for (size_t e = 0; e < NE; ++e) {
                cnt += heat->prefill[il*NE + e] > 0 ? 1 : 0;
            }
            LLAMA_LOG_WARN("  layer %2zu: %3zu/%zu experts touched\n", il, cnt, NE);
        }
        LLAMA_LOG_WARN("LLAMA_MOE_HEAT_STATS: prefill summary\n");
        LLAMA_LOG_WARN("  forwards with a prefill batch: %llu, layer reads: %llu, skipped: %llu\n",
                (unsigned long long) heat->prefill_fwd, (unsigned long long) heat->prefill_calls,
                (unsigned long long) heat->prefill_skip);
        LLAMA_LOG_WARN("  selections: %llu (token x expert), largest prefill ubatch: %llu tokens\n",
                (unsigned long long) heat->prefill_sel, (unsigned long long) heat->prefill_tok);
    }

    // (e) 可选：把原始频次落盘（magic + 指纹 + n_layer*n_expert 个 uint32）
    if (!heat->file.empty()) {
        FILE * f = fopen(heat->file.c_str(), "wb");
        if (!f) {
            LLAMA_LOG_WARN("LLAMA_MOE_HEAT_STATS: cannot write %s\n", heat->file.c_str());
            return;
        }
        const char     magic[8] = { 'M', 'O', 'E', 'H', 'E', 'A', 'T', '1' };
        const uint32_t hdr[4]   = { (uint32_t) heat->n_expert, (uint32_t) heat->n_expert_used,
                                    (uint32_t) heat->n_layer,  (uint32_t) heat->n_tensors };
        std::vector<uint32_t> raw(N);
        for (size_t i = 0; i < N; ++i) {
            raw[i] = (uint32_t) std::min<uint64_t>(all[i], 0xFFFFFFFFull);
        }
        fwrite(magic, 1, sizeof(magic), f);
        fwrite(hdr, sizeof(uint32_t), 4, f);
        fwrite(raw.data(), sizeof(uint32_t), N, f);
        fclose(f);
        LLAMA_LOG_WARN("LLAMA_MOE_HEAT_STATS: wrote %s (magic MOEHEAT1, n_expert %u, n_expert_used %u, n_layer %u, n_tensors %u, %zu x uint32)\n",
                heat->file.c_str(), hdr[0], hdr[1], hdr[2], hdr[3], N);
    }
}

void llama_moe_cache::release_auto_resident() {
    // fork: 排他式：L1 的内容必须先写回 L2 / L3（装不下的算 L4 = GGUF 文件），否则这些专家在 host 里没有副本
    if (wb && wb->enabled && wb->exclusive && pimpl) {
        wb->flush_all(pimpl.get());
    }
    // fork: auto_resident 没了，L1 的 slot 连同内容一起消失：pending 的写回全部作废（等 event 再丢弃）；
    // 排他式下 wb_abort_all 只收尾 pending（转正），L2 / L3 的副本是唯一副本，绝不丢弃
    wb_abort_all();
    if (pimpl) {
        LLAMA_LOG_INFO("%s: releasing the MoE cache auto_resident (%.2f MiB)\n", __func__, size_bytes/1024.0/1024.0);
        pimpl.reset();
    }
    size_bytes = 0;
}

size_t llama_moe_cache::size() const {
    return size_bytes;
}

bool llama_moe_cache::resize(size_t size) {
    if (size == 0) {
        release_auto_resident();
        return true;
    }
    if (pimpl && size == size_bytes) {
        return true;
    }

    LLAMA_LOG_INFO("%s: rebuilding the auto_resident: %.2f MiB -> %.2f MiB\n", __func__,
            size_bytes/1024.0/1024.0, size/1024.0/1024.0);

    const size_t prev = size_bytes;
    // fork: 排他式：L1 即将消失，先把它的内容写回 L2 / L3（装不下的算 L4）
    if (wb && wb->enabled && wb->exclusive && pimpl) {
        wb->flush_all(pimpl.get());
    }
    wb_abort_all();   // fork: L1 即将消失，pending 的写回全部作废
    pimpl.reset(); // the auto_resident storage goes back to the device before the new one is allocated

    try {
        pimpl.reset(new impl(*model, backends, bufts, size, *pinned_ref, heat.get(), &host_ptr, host_ptr_stride, host_n_expert, &host_arena, wb.get()));
        pimpl->set_owner(this);
        if (pimpl->groups.empty()) {
            pimpl.reset();
            size_bytes = 0;
        } else {
            size_bytes = size;
            excl_reconcile();
            // fork: impl 重建后 L1 的 slot 全空，plan 里不进 host 的 n1 个专家又只剩 GGUF 一份 —— 预填一次，
            //   否则运行时选中它们就要走 box 读盘。构造函数里那次调用走不到：主流程是 llama_context
            //   用 resize 设定 L1 的大小，impl 是在这里重建的。
            prefill_l1();
        }
        return true;
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("%s: cannot build the auto_resident with %.2f MiB: %s\n", __func__, size/1024.0/1024.0, err.what());
    }

    if (prev == 0 || prev == size) {
        size_bytes = 0;
        return false;
    }

    try {
        pimpl.reset(new impl(*model, backends, bufts, prev, *pinned_ref, heat.get(), &host_ptr, host_ptr_stride, host_n_expert, &host_arena, wb.get()));
        pimpl->set_owner(this);
        if (pimpl->groups.empty()) {
            pimpl.reset();
            size_bytes = 0;
        } else {
            size_bytes = prev;
        }
        return true;
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("%s: cannot restore the auto_resident of %.2f MiB either: %s\n", __func__, prev/1024.0/1024.0, err.what());
    }
    size_bytes = 0;
    return false;
}

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl ? pimpl->backend(il) : nullptr;
}

ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl ? pimpl->get_slot_map(il, n_tokens, n_expert_used) : nullptr;
}

bool llama_moe_cache::fetch_enabled(int32_t il, int64_t n_tokens) const {
    return pimpl ? pimpl->fetch_enabled(il, n_tokens) : false;
}

double llama_moe_cache::miss_rate() const {
    return pimpl ? pimpl->miss_rate() : 0.0;
}

bool llama_moe_cache::miss_rate_valid() const {
    return pimpl ? pimpl->miss_rate_valid() : false;
}

ggml_tensor * llama_moe_cache::fetch_slots(ggml_context * ctx, int32_t il, ggml_tensor * ids, ggml_tensor * x) const {
    return pimpl ? pimpl->fetch_slots(ctx, il, ids, x) : nullptr;
}

bool llama_moe_cache::cpu_enabled(int32_t il) const {
    return pimpl ? pimpl->cpu_enabled(il) : false;
}

ggml_tensor * llama_moe_cache::cpu_recv(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * slots) const {
    return pimpl ? pimpl->cpu_recv(ctx, experts, slots) : experts;
}

// fork: 一轮的边界（见 wb_state 的说明）：等上一轮的写回 event -> 转正 / 作废暂存 -> 按 L1 free slot
// 的富余提交本轮的批量写回。fetch 关闭时 begin_forward_impl 不跑，这一轮仍然要做。
void llama_moe_cache::begin_forward() {
    // fork: 写回这一段（begin_round + submit_round）不在 impl 的 fwd-prof 计时范围里，而它是排他式独有的
    //   （包含式的基线没有写回）。LLAMA_MOE_FWD_PROF=N 时一并打印，与 impl 的分段对账。
    static const int64_t wb_prof_every = getenv("LLAMA_MOE_FWD_PROF") ? atoll(getenv("LLAMA_MOE_FWD_PROF")) : 0;
    static int64_t wb_prof_n = 0, wb_prof_round = 0, wb_prof_submit = 0;
    const int64_t wb_t0 = wb_prof_every > 0 ? ggml_time_us() : 0;
    if (wb && wb->enabled && pimpl) {
        wb->begin_round(pimpl.get());
        const int64_t wb_t1 = wb_prof_every > 0 ? ggml_time_us() : 0;
        wb->submit_round(pimpl.get());
        if (wb_prof_every > 0) {
            wb_prof_round  += wb_t1 - wb_t0;
            wb_prof_submit += ggml_time_us() - wb_t1;
        }
    }
    if (wb_prof_every > 0) {
        wb_prof_n++;
        if (wb_prof_n % wb_prof_every == 0) {
            LLAMA_LOG_WARN("wb-prof: %lld rounds | begin_round %.1f us | submit_round %.1f us | total %.1f us per round\n",
                    (long long) wb_prof_n, (double) wb_prof_round/wb_prof_n, (double) wb_prof_submit/wb_prof_n,
                    (double) (wb_prof_round + wb_prof_submit)/wb_prof_n);
            wb_prof_n = wb_prof_round = wb_prof_submit = 0;
        }
    }
    if (pimpl) {
        pimpl->begin_forward();
    }
}

bool llama_moe_cache::want_pred(int32_t il) const {
    return pimpl ? pimpl->want_pred(il) : false;
}

int32_t llama_moe_cache::pred_k() const {
    return pimpl ? pimpl->pf_k : 0;
}

void llama_moe_cache::set_pred(int32_t il, ggml_tensor * t) const {
    if (pimpl) {
        pimpl->set_pred(il, t);
    }
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl ? pimpl->get_experts(w) : nullptr;
}

// fork: 排他式 load 期预填 L1。plan 里不进 host 的 n1 个专家（host_ptr 为 nullptr）此刻只在 GGUF 文件里，
//   不装进 L1 的话运行时路由一旦选中它们就要走 box 读盘（实测 250~320 us/次，稳态每 5 个 forward 1~2 次）。
//   装进 L1 之后每个专家要么在 L1 要么在 host，miss 永远零拷贝读 host，一次盘都不读。
//   预填按专家编号顺序取（load 期没有热度信息），所以分布是错的 —— 但 decode 每层每 token 只用
//   n_expert_used 个专家，LRU 8 个 8 个地换很快就收敛到稳态，不需要按热度重排。
void llama_moe_cache::prefill_l1() {
    if (!excl || pimpl == nullptr || model == nullptr || host_ptr.empty() || host_ptr_stride <= 0 || host_n_expert <= 0) {
        return;
    }
    const int64_t t0 = ggml_time_us();
    int64_t n_fill    = 0;
    int64_t n_noroom  = 0;
    for (auto & g : pimpl->groups) {
        for (size_t ip = 0; ip < g.parts.size(); ++ip) {
            auto & p = g.parts[ip];
            if (p.auto_resident.empty() || p.n_slots == 0) {
                continue;
            }
            for (int32_t il : p.layers) {
                if (il < 0 || il >= (int32_t) model->layers.size()) {
                    continue;
                }
                const auto experts = llama_moe_cache_layer_experts(model->layers[il]);
                if (experts.empty() || experts[0] == nullptr) {
                    continue;
                }
                // 不在 host 的专家（= plan 里预排进 L1 的那 n1 个）逐个拿 L1 的空 slot，按专家编号取。
                //   试过按 prefill 热度降序取：实测 89.38 t/s，与按编号的 88.50~89.25 t/s 持平，prefill
                //   的热度对 decode 没有预测力，所以不做。
                std::vector<int32_t> cand;
                for (int32_t e = 0; e < host_n_expert; ++e) {
                    if (host_ptr[(il*(size_t) host_n_expert + (size_t) e)*(size_t) host_ptr_stride] == nullptr) {
                        cand.push_back(e);
                    }
                }
                if (cand.empty()) {
                    continue;
                }
                std::vector<int64_t> es;
                std::vector<int32_t> sl;
                for (int32_t e : cand) {
                    const int32_t s = g.lru.find_free((int32_t) ip);
                    if (s < 0) {
                        n_noroom++;
                        break; // 这一层的 L1 slot 用完了
                    }
                    g.lru.occupy(s, il*host_n_expert + e);
                    g.lru.slot_map[il][e] = s - p.base;
                    es.push_back(e);
                    sl.push_back(s - p.base);
                }
                if (es.empty()) {
                    continue;
                }
                for (size_t w = 0; w < experts.size() && w < p.auto_resident.size(); ++w) {
                    std::vector<size_t> off(es.size());
                    for (size_t i = 0; i < es.size(); ++i) {
                        off[i] = (size_t) sl[i]*(size_t) experts[w]->nb[2];
                    }
                    l4_upload_at(gpu_backend, experts[w], p.auto_resident[w], il, (int32_t) w, es, off);
                }
                n_fill += (int64_t) es.size();
            }
        }
    }
    LLAMA_LOG_WARN("%s: %lld experts read from L4 into L1 in %.2f s (%lld layer(s) ran out of L1 slots)\n",
            __func__, (long long) n_fill, (ggml_time_us() - t0)/1e6, (long long) n_noroom);
}

// fork: 见头文件。排他式下 loader 把每层的 host slot 按热度顺序填（物理 slot i 存专家 order[i]），
//   并且只装 n_expert - n1 个专家；只有 ident 层（draft context 会跑的层）是「物理 slot 号 = 专家编号
//   且全部专家都在 host」。这两种之外的层，CPU 的 mul_mat_id 用 data + e*nb[2] 定位专家就是错的。
bool llama_moe_cache::host_layout_identity(int32_t il) const {
    // fork: 专家常驻显存的层（MTP / draft 层、LLAMA_MOE_RESIDENT_LAYERS 的前 N 层）不在 host 的 slot 表里，
    //   它们不能走 L1（会与主模型的专家抢 slot，而 MTP 层的专家与主模型完全不同），交给 mul_mat_id 直接读
    //   显存里的张量。判据与 init_slots 一致：slot 表里没有这一层 = 它不是 host 专家层。
    if (model != nullptr && il >= 0 && il < (int32_t) model->layers.size()) {
        const auto experts = llama_moe_cache_layer_experts(model->layers[il]);
        if (experts.empty() || experts[0] == nullptr || llama_moe_expert_slots_of(experts[0]) == nullptr) {
            return true;
        }
    }
    // fork: 包含式：专家都在 host，L1 是它们的缓存，必须走 fetch。原来这里无条件返回 true，graph 就早退
    //   不建 fetch op，L1 的 slot 全部闲置、每次 MoE 都零拷贝读 host —— 实测 8192 MiB 档 20.00 t/s，
    //   而 fetch 生效时同配置是 89.86 t/s（origin 0cfdef4 的包含式 fetch 一直生效，hit 98.9%）。
    if (!excl) {
        return false;
    }
    for (size_t i = 0; i < plan_il.size(); ++i) {
        if (plan_il[i] == il) {
            return i < plan_ident.size() && plan_ident[i] != 0;
        }
    }
    // 不在加载期的分级计划里：这一层的专家不在 host（MTP / draft 层常驻显存），或者 loader 没给这一层分过级
    // （布局是包含式的）。两种情况都可以直接读张量本身。
    return true;
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl ? pimpl->copy(backend, src, dst, graph) : false;
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl ? pimpl->copy_experts(backend, w, dst, e, last) : 0;
}

// fork: 建 per-expert host 指针表（见头文件里 host_ptr 的说明）。表项 = t->data + e*t->nb[2]，在当前布局下
//   与改动前的算术逐字节恒等，只是把「地址怎么算」换成「地址查表」。
// fork: 建 per-expert host 指针表与 arena 标记表（见头文件里 host_ptr / host_arena 的说明）。
//   表项来自 loader 登记的 slot 表（llama_moe_expert_slots_of）：一个专家只有一份内存，前 n_arena 个在
//   锁页 arena 段里、其余在 pageable 段里。不在 slot 表里的张量（no_alloc、非 host 专家层）退回
//   t->data + e*t->nb[2]，与改动前逐字节恒等。
void llama_moe_cache::init_host_ptr(const llama_model & model) {
    excl = llama_moe_expert_slots_exclusive();
    // 快照 loader 的全局量（draft 模型的加载会把它们清空，见头文件里 l4_src 的说明）
    l4_src.clear();
    for (const auto & [t, s] : g_moe_expert_src) {
        l4_src[t] = std::make_pair(s.path, s.offs);
    }
    plan_il        = g_moe_tier.il;
    plan_n1        = g_moe_tier.n1;
    plan_order     = g_moe_tier.order;
    plan_ident     = g_moe_tier.ident;
    plan_n_expert  = g_moe_tier.n_expert;
    // fork: 这个 context 的 GPU backend。auto_resident 不存在时 impl 也没了，backend(il) 只能返回 nullptr，而把
    //   排他式层的 MoE 算子钉在 GPU 上恰恰是 auto_resident 不存在时才需要，所以在这里挑一次存外层。
    gpu_backend = nullptr;
    for (ggml_backend_t be : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(be);
        if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpu_backend = be;
            break;
        }
    }
    host_pinned_bytes   = g_moe_log_pinned;
    host_pageable_bytes = g_moe_log_pageable;
    // fork: 锁页预算与已锁页字节的快照（late 区的预算判断用）。已锁页 = host 专家的锁页段 + 写回的 L2 预留：
    // 后者同样是 cudaMallocHost 分配的，占同一个驱动锁页配额，只是单独记账、不进 g_moe_log_pinned。
    host_pin_budget     = g_moe_pin_budget;
    host_pin_used       = g_moe_log_pinned;
    host_ptr_stride = 0;
    for (size_t il = 0; il < model.layers.size(); ++il) {
        host_ptr_stride = std::max(host_ptr_stride, (int32_t) llama_moe_cache_layer_experts(model.layers[il]).size());
    }
    host_n_expert = (int32_t) model.hparams.n_expert;
    if (host_ptr_stride <= 0 || host_n_expert <= 0) {
        return;
    }
    // fork: 排他式下一层的 host 落脚点来自三处（锁页 arena 段 / pageable 段 / late 区），按「编号连续且地址连续」
    // 切段最多可以切出 n_expert 段；调用点的数组按 LLAMA_MOE_MAX_SEGS 开，装不下时 host_segments 返回 0，调用方
    // 退回「t->data + e*nb[2]」的单段算术 —— 那个算术在排他式下是错的（专家不在 host 连续）。直接失败，不让它
    // 静默算错。（这个保护原先在 init_tier 里，随 tier_lru 一起删掉了，这里补回来。）
    if (excl && host_n_expert > LLAMA_MOE_MAX_SEGS) {
        GGML_ABORT("moe exclusive: %d experts per layer exceed LLAMA_MOE_MAX_SEGS (%d): host_segments cannot return "
                   "more segments than the call sites can hold, and the fallback arithmetic is wrong in the "
                   "exclusive layout", host_n_expert, LLAMA_MOE_MAX_SEGS);
    }
    const size_t n_tab = model.layers.size()*(size_t) host_n_expert*(size_t) host_ptr_stride;
    host_ptr.assign(n_tab, nullptr);
    host_arena.assign(n_tab, 0);
    for (size_t il = 0; il < model.layers.size(); ++il) {
        const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
        for (size_t ip = 0; ip < experts.size(); ++ip) {
            const ggml_tensor * t = experts[ip];
            // no_alloc 时 data 是 NULL：表项留空，调用方退回原来的算术
            if (!t || !t->data || t->ne[2] > host_n_expert) {
                continue;
            }
            const auto * slots = llama_moe_expert_slots_of(t);
            const auto * arena = llama_moe_expert_slots_arena_of(t);
            for (int32_t e = 0; e < (int32_t) t->ne[2]; ++e) {
                const size_t k = (il*(size_t) host_n_expert + (size_t) e)*(size_t) host_ptr_stride + ip;
                if (slots) {
                    // 排他式：slot 指针为 nullptr = 这个专家不在 host（L1 计划内 / L4）
                    host_ptr[k]   = (*slots)[(size_t) e];
                    host_arena[k] = (arena != nullptr && (*arena)[(size_t) e]) ? 1 : 0;
                } else {
                    host_ptr[k] = (const uint8_t *) t->data + (size_t) e*t->nb[2];
                }
            }
        }
    }
}

// fork: 建 host arena slot 表（见头文件里 slot_ptr 的说明）。slot 的物理地址来自 host_ptr：排他式下每层
//   只有 n_host = n_expert - n1 个专家在 host（按热度顺序填进锁页 arena 段和 pageable 段），所以「host_ptr
//   非空的专家」恰好就是「一个物理 slot」。slot 编号按专家编号升序，登记之后物理地址再也不会变 —— 复用只改
//   slot_owner / key_slot。late 区（excl_reconcile 补读进来的专家）不是 slot，不登记。
void llama_moe_cache::init_slots(const llama_model & model) {
    slot_cap = 0;
    slot_ptr.clear();
    slot_pin.clear();
    slot_owner.clear();
    slot_seq.clear();
    slot_busy.clear();
    slot_clock = 0;
    key_slot.clear();
    slot_free_pin.clear();
    slot_free_page.clear();
    if (!excl || host_ptr.empty() || host_ptr_stride <= 0 || host_n_expert <= 0) {
        return;
    }
    const size_t n_layer = model.layers.size();
    std::vector<int32_t> n_slot(n_layer, 0);
    for (size_t il = 0; il < n_layer; ++il) {
        // fork: 只有 loader 登记进 slot 表的层才是 host 专家层。显存常驻层不在表里，init_host_ptr 会退回
        // data + e*nb[2] 的算术、256 个专家全部非空 —— 把它们当成 host slot 会让写回往显存里写。
        const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
        if (experts.empty() || experts[0] == nullptr || llama_moe_expert_slots_of(experts[0]) == nullptr) {
            continue;
        }
        for (int32_t e = 0; e < host_n_expert; ++e) {
            if (host_ptr[(il*(size_t) host_n_expert + (size_t) e)*(size_t) host_ptr_stride] != nullptr) {
                n_slot[il]++;
            }
        }
        slot_cap = std::max(slot_cap, n_slot[il]);
    }
    if (slot_cap <= 0) {
        return;
    }
    const size_t n_tab = n_layer*(size_t) slot_cap;
    slot_ptr.assign(n_tab*(size_t) host_ptr_stride, nullptr);
    slot_pin.assign(n_tab, 0);
    slot_owner.assign(n_tab, -1);
    slot_seq.assign(n_tab, 0);
    slot_busy.assign(n_tab, 0);
    key_slot.assign(n_layer*(size_t) host_n_expert, -1);
    slot_free_pin.assign(n_layer, std::vector<int32_t>());
    slot_free_page.assign(n_layer, std::vector<int32_t>());
    int32_t n_pin = 0, n_page = 0;
    for (size_t il = 0; il < n_layer; ++il) {
        if (n_slot[il] <= 0) {
            continue; // 显存常驻层 / 不在 host 的层：没有 slot
        }
        int32_t s = 0;
        for (int32_t e = 0; e < host_n_expert && s < slot_cap; ++e) {
            const size_t k = (il*(size_t) host_n_expert + (size_t) e)*(size_t) host_ptr_stride;
            const uint8_t * p = host_ptr[k];
            if (p == nullptr) {
                continue;
            }
            const size_t j = il*(size_t) slot_cap + (size_t) s;
            // 按 (slot, 张量) 逐个存地址：arena 段的布局是「按 (张量, 专家) 顺序」，slot 内的张量不连续
            const size_t jp = j*(size_t) host_ptr_stride;
            for (int32_t w = 0; w < host_ptr_stride; ++w) {
                slot_ptr[jp + (size_t) w] = host_ptr[k + (size_t) w];
            }
            slot_pin[j]   = host_arena[k];
            slot_owner[j] = (int32_t) (il*(size_t) host_n_expert + (size_t) e);
            slot_seq[j]   = ++slot_clock;
            key_slot[il*(size_t) host_n_expert + (size_t) e] = s;
            n_pin  += host_arena[k] ? 1 : 0;
            n_page += host_arena[k] ? 0 : 1;
            s++;
        }
    }
    LLAMA_LOG_WARN("%s: host arena slots: %d per layer (max), %d page-locked + %d pageable, reusable after the expert goes to L1\n",
            __func__, slot_cap, n_pin, n_page);
}

const uint8_t * llama_moe_cache::host_expert(int32_t il, int64_t e, int32_t w) const {
    if (host_ptr.empty() || model == nullptr || il < 0 || il >= (int32_t) model->layers.size() ||
            e < 0 || e >= host_n_expert || w < 0 || w >= host_ptr_stride) {
        return nullptr;
    }
    return host_ptr[((size_t) il*(size_t) host_n_expert + (size_t) e)*(size_t) host_ptr_stride + (size_t) w];
}

// fork: 把 [e0, e1) 切成连续 host 内存的段。slot 化之后一层的专家最多两段（锁页 arena 段 + pageable 段），
// 一次 H2D 上传必须按段切分，否则会越过段的边界读到别的专家。
// fork: 把 [e0, e1) 切成连续 host 内存的段，0 = 表里没有这一项（调用方退回单段算术）。
// 段内保证：专家编号连续（first, first+1, ...）且 host 地址连续（每段一次传输）。段内 LRU 换区之后
// 「专家编号顺序」与「段内 slot 顺序」不再一致，所以这里按地址连续性切段，而不是按 arena / pageable
// 标记切段：标记切段在 2a 的初始布局下与地址切段等价，换区之后会把物理上不相邻的 slot 当成一段传出去。
int32_t llama_moe_cache::host_segments(int32_t il, int32_t w, int64_t e0, int64_t e1, host_segment * out, int32_t max) const {
    if (host_ptr.empty() || model == nullptr ||
            il < 0 || il >= (int32_t) model->layers.size() ||
            w < 0 || w >= host_ptr_stride || e0 < 0 || e1 <= e0 || e1 > host_n_expert || max <= 0) {
        return 0;
    }
    const auto experts = llama_moe_cache_layer_experts(model->layers[il]);
    if (w >= (int32_t) experts.size() || experts[w] == nullptr) {
        return 0;
    }
    const size_t es = (size_t) experts[w]->nb[2];
    const size_t st = (size_t) host_ptr_stride;
    int32_t n = 0;
    for (int64_t e = e0; e < e1; ) {
        const uint8_t * p0 = host_ptr[((size_t) il*(size_t) host_n_expert + (size_t) e)*st + (size_t) w];
        if (p0 == nullptr) {
            return 0;
        }
        int64_t end = e + 1;
        while (end < e1 &&
               host_ptr[((size_t) il*(size_t) host_n_expert + (size_t) end)*st + (size_t) w] == p0 + (size_t) (end - e)*es) {
            end++;
        }
        if (n >= max) {
            return 0;
        }
        out[n].ptr   = p0;
        out[n].first = e;
        out[n].n     = end - e;
        n++;
        e = end;
    }
    return n;
}


// fork: 排他式 L4 读入的 reader：按文件路径懒打开，一个文件一个
llama_direct_reader * llama_moe_cache::l4_reader(const std::string & path) {
    for (size_t i = 0; i < l4_paths.size(); ++i) {
        if (l4_paths[i] == path) {
            return l4_readers[i].get();
        }
    }
    auto rd = std::make_unique<llama_direct_reader>();
    if (!rd->open(path)) {
        LLAMA_LOG_ERROR("%s: cannot open %s for the L4 reads of the experts\n", __func__, path.c_str());
        return nullptr;
    }
    l4_paths.push_back(path);
    l4_readers.push_back(std::move(rd));
    return l4_readers.back().get();
}

// fork: 排他式：从 GGUF 读 (il, w) 第 e 个专家的 [off, off+len) 字节到 out（prefill 的 padding 用）
bool llama_moe_cache::l4_read(int32_t il, int32_t w, int64_t e, size_t off, size_t len, void * out) {
    // fork: box 路径的 worker 线程与主线程共用 l4_readers / l4_stage，见 l4_mtx 的说明
    std::lock_guard<std::mutex> lk(l4_mtx);
    if (!excl || model == nullptr || out == nullptr || il < 0 || il >= (int32_t) model->layers.size()) {
        return false;
    }
    const auto experts = llama_moe_cache_layer_experts(model->layers[il]);
    if (w < 0 || w >= (int32_t) experts.size() || experts[w] == nullptr) {
        return false;
    }
    const ggml_tensor * t = experts[w];
    const auto it = l4_src.find(t);
    if (it == l4_src.end()) {
        return false;
    }
    llama_direct_reader * rd = l4_reader(it->second.first);
    if (rd == nullptr) {
        return false;
    }
    std::vector<llama_io_req> reqs(1);
    reqs[0].offset = it->second.second + (size_t) e*(size_t) t->nb[2] + off;
    reqs[0].dst    = out;
    reqs[0].len    = len;
    rd->read_decode(reqs);
    return true;
}

// fork: 排他式：把 experts 里的专家从 GGUF 读进 staging，再同步上传到 dst 的 dst_off[i] 处。
// 读与上传都是同步的，所以 staging（l4_stage）在返回后可以立刻复用，不会有在飞的 DMA 读它。
void llama_moe_cache::l4_upload_at(ggml_backend_t backend, const ggml_tensor * t, ggml_tensor * dst, int32_t il, int32_t w,
                                   const std::vector<int64_t> & experts, const std::vector<size_t> & dst_off) {
    // fork: 与 box worker 线程的 l4_read 互斥，见 l4_mtx 的说明
    std::lock_guard<std::mutex> lk(l4_mtx);
    if (!excl || t == nullptr || dst == nullptr || experts.empty() || experts.size() != dst_off.size()) {
        return;
    }
    const auto it = l4_src.find(t);
    if (it == l4_src.end()) {
        GGML_ABORT("moe L4: tensor %s has no recorded file offset, the exclusive layout cannot read it back", ggml_get_name(t));
    }
    llama_direct_reader * rd = l4_reader(it->second.first);
    if (rd == nullptr) {
        GGML_ABORT("moe L4: cannot open %s for the expert reads", it->second.first.c_str());
    }
    const size_t es = (size_t) t->nb[2];
    l4_stage.resize(experts.size()*es);
    std::vector<llama_io_req> reqs(experts.size());
    for (size_t i = 0; i < experts.size(); ++i) {
        reqs[i].offset = it->second.second + (size_t) experts[i]*es;
        reqs[i].dst    = l4_stage.data() + i*es;
        reqs[i].len    = es;
    }
    // 行级直读的两条路径按规模选：decode 一次几个专家，prefill 一批几十上百个
    if (experts.size() <= 8) {
        rd->read_decode(reqs);
    } else {
        rd->read_prefill(reqs);
    }
    for (size_t i = 0; i < experts.size(); ++i) {
        ggml_backend_tensor_set_async(backend, dst, l4_stage.data() + i*es, dst_off[i], es);
    }
    ggml_backend_synchronize(backend);
    l4_reads += experts.size();
    l4_bytes += experts.size()*es;
}

// fork: 排他式：(il, w) 的 [e0, e1) 里不在 host 的专家读进 dst（布局与 t 相同：第 e 个专家在 e*nb[2]）
int64_t llama_moe_cache::l4_upload(ggml_backend_t backend, const ggml_tensor * t, ggml_tensor * dst, int32_t il, int32_t w, int64_t e0, int64_t e1) {
    if (!excl || t == nullptr || dst == nullptr) {
        return 0;
    }
    const size_t es = (size_t) t->nb[2];
    std::vector<int64_t> miss;
    std::vector<size_t>  off;
    for (int64_t e = e0; e < e1; ++e) {
        if (host_expert(il, e, w) == nullptr) {
            miss.push_back(e);
            off.push_back((size_t) e*es);
        }
    }
    if (miss.empty()) {
        return 0;
    }
    l4_upload_at(backend, t, dst, il, w, miss, off);
    return (int64_t) miss.size();
}

// fork: 排他式：auto_resident 建好之后与加载期的预排对账。加载发生在 moe cache 构造之前，auto_resident 的
// 实际大小 = min(空闲显存 - margin, --moe-cache-mib-max) 要等第一次 decode 的 moe_cache_fit_to_free() 才知道，
// 所以加载期只能按上限预排。预排进 L1 的专家比实际建出来的 slot 多时，多出来的那部分既不在 host 也不在
// auto_resident，每次访问都要从 GGUF 读；这里把它们补读进一块 host 内存（late 区），让 host 恰好等于「全集 - L1」。
// 只做一次：之后的 auto_resident 重建（resize）不再改变 host 的布局。
// late 区用 pageable 内存：锁页配额已经被 arena 与 L2 预留吃掉，cudaMallocHost 失败是 GGML_ABORT，不能赌。
void llama_moe_cache::excl_reconcile() {
    if (!excl || reconciled || pimpl == nullptr || model == nullptr || plan_n1.empty()) {
        return;
    }
    int64_t n_slots = 0;
    for (const impl::group & g : pimpl->groups) {
        n_slots += g.n_slots;
    }
    if (n_slots <= 0) {
        return; // 动态 auto_resident 还没建出来（预算为 0），等真正建出来再对账
    }
    reconciled = true;
    int64_t planned = 0;
    for (size_t i = 0; i < plan_n1.size(); ++i) {
        planned += plan_n1[i];
    }
    if (planned <= 0 || n_slots >= planned) {
        LLAMA_LOG_WARN("moe exclusive: the auto_resident has %lld slot(s), the load planned %lld for L1: no reconciliation needed\n",
                (long long) n_slots, (long long) planned);
        return;
    }
    const int64_t excess    = planned - n_slots;
    const int32_t n_expert  = plan_n_expert;
    const size_t  n_layers  = plan_n1.size();
    // 每层按比例把预排里最冷的那些专家降到 host（已经在 host 的 —— 上一个 flush 写回 L2 / L3 的 —— 不用再读）
    std::vector<std::vector<int32_t>> to_read(n_layers);
    std::vector<size_t> late_leb(n_layers, 0); // [i] 该层单个专家的字节数（该层全部专家张量的 nb[2] 之和）
    size_t  late_bytes = 0;
    int64_t n_late     = 0;
    for (size_t i = 0; i < n_layers; ++i) {
        const int32_t il      = plan_il[i];
        const int32_t n1      = plan_n1[i];
        const auto    experts = llama_moe_cache_layer_experts(model->layers[il]);
        size_t leb = 0;
        for (const ggml_tensor * w : experts) {
            leb += (size_t) w->nb[2];
        }
        late_leb[i] = leb;
        int32_t d = (int32_t) std::llround((double) excess*(double) n1/(double) planned);
        d = std::min(d, n1);
        for (int32_t k = 0; k < d; ++k) {
            const int32_t e = plan_order[i*(size_t) n_expert + (size_t) (n1 - 1 - k)];
            if (host_expert(il, e, 0) == nullptr) {
                to_read[i].push_back(e);
                late_bytes += leb;
                n_late++;
            }
        }
    }
    if (n_late == 0 || late_bytes == 0) {
        LLAMA_LOG_WARN("moe exclusive: the auto_resident has %lld slot(s), the load planned %lld for L1, nothing left in L4 to move\n",
                (long long) n_slots, (long long) planned);
        return;
    }
    // fork: late 区的专家是加载期预排进 L1、被 auto_resident 的实际大小挤出来的热专家，不是冷专家。
    // 锁页内存有 device address，GPU 侧零拷贝读；pageable 没有，换入要走 box（CPU memcpy 到 staging 再 DMA），
    // 慢一个档。所以预算内优先锁页，按层先到先得，预算用完的层才落 pageable。
    // 预算判断必须在分配之前做完：CUDA_Host 的 alloc_buffer 失败是 GGML_ABORT，不能先试再回退。
    // 用主模型加载期的快照（host_pin_used / host_pin_budget）：draft（MTP）模型的加载会把 loader 的全局计数器
    // 清零重记，而对账发生在第一次 decode，那时全局量已经属于 draft 模型。
    ggml_backend_buffer_type_t pinned = llama_moe_pinned_host_buffer_type();
    std::vector<uint8_t> late_pin(n_layers, 0); // [i] 该层的 late 专家进锁页块
    size_t  pin_bytes  = 0;
    size_t  page_bytes = 0;
    int64_t n_pin      = 0;
    for (size_t i = 0; i < n_layers; ++i) {
        if (to_read[i].empty()) {
            continue;
        }
        const size_t b = to_read[i].size()*late_leb[i];
        if (pinned != nullptr && (host_pin_budget == 0 || host_pin_used + pin_bytes + b <= host_pin_budget)) {
            late_pin[i] = 1;
            pin_bytes  += b;
            n_pin      += (int64_t) to_read[i].size();
        } else {
            page_bytes += b;
        }
    }
    ggml_backend_buffer_t pin_buf  = nullptr;
    ggml_backend_buffer_t page_buf = nullptr;
    if (pin_bytes > 0) {
        pin_buf = ggml_backend_buft_alloc_buffer(pinned, pin_bytes);
    }
    if (page_bytes > 0) {
        page_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_private_type(), page_bytes);
    }
    if ((pin_bytes > 0 && pin_buf == nullptr) || (page_bytes > 0 && page_buf == nullptr)) {
        // 整块放弃：只读进来一半的 late 区没有意义，专家全部留在 L4（与改动前分配失败时的行为一致）
        if (pin_buf  != nullptr) {
            ggml_backend_buffer_free(pin_buf);
        }
        if (page_buf != nullptr) {
            ggml_backend_buffer_free(page_buf);
        }
        LLAMA_LOG_ERROR("%s: cannot allocate the late host region (%.2f GiB page-locked + %.2f GiB pageable), "
                        "%lld expert(s) stay in L4\n",
                __func__, pin_bytes/1073741824.0, page_bytes/1073741824.0, (long long) n_late);
        return;
    }
    late_buf      = pin_buf;
    late_buf_page = page_buf;
    // fork: 锁页的那块要登记进 pinned ranges，dev_of 才认得它；登记成功才能把 host_arena 标 1（GPU 侧零拷贝读）。
    // 登记不上（fetch 关闭、拿不到 device address）就保持 pageable 语义：内存仍是锁页的（H2D 传输快），
    // 但换入继续走 box —— host_arena 标 1 而地址表项是 0 的话，kernel 会读到垃圾。
    bool late_dev = false;
    if (pin_buf != nullptr && pimpl != nullptr) {
        late_dev = pimpl->add_late_pinned(ggml_backend_buffer_get_base(pin_buf), pin_bytes);
        if (!late_dev) {
            LLAMA_LOG_WARN("moe exclusive: the late page-locked region (%.2f GiB) has no device address: its experts keep "
                           "the box path until the auto_resident is rebuilt\n", pin_bytes/1073741824.0);
        }
    }
    uint8_t * p_pin  = pin_buf  ? (uint8_t *) ggml_backend_buffer_get_base(pin_buf)  : nullptr;
    uint8_t * p_page = page_buf ? (uint8_t *) ggml_backend_buffer_get_base(page_buf) : nullptr;
    const int64_t t0 = ggml_time_us();
    for (size_t i = 0; i < n_layers; ++i) {
        if (to_read[i].empty()) {
            continue;
        }
        const int32_t il      = plan_il[i];
        const auto    experts = llama_moe_cache_layer_experts(model->layers[il]);
        std::vector<size_t> off_w(experts.size(), 0);
        size_t leb = 0;
        for (size_t w = 0; w < experts.size(); ++w) {
            off_w[w] = leb;
            leb += (size_t) experts[w]->nb[2];
        }
        uint8_t * p = late_pin[i] ? p_pin : p_page; // 该层的 late 专家落在哪一块
        std::vector<llama_io_req> reqs;
        reqs.reserve(to_read[i].size()*experts.size());
        for (size_t j = 0; j < to_read[i].size(); ++j) {
            for (size_t w = 0; w < experts.size(); ++w) {
                const auto it = l4_src.find(experts[w]);
                if (it == l4_src.end()) {
                    GGML_ABORT("moe exclusive: tensor %s has no recorded file offset, the reconciliation cannot read it",
                            ggml_get_name(experts[w]));
                }
                llama_io_req req;
                req.offset = it->second.second + (size_t) to_read[i][j]*(size_t) experts[w]->nb[2];
                req.dst    = p + j*leb + off_w[w];
                req.len    = (size_t) experts[w]->nb[2];
                reqs.push_back(req);
            }
        }
        llama_direct_reader * rd = l4_reader(l4_src.find(experts[0])->second.first);
        if (rd == nullptr) {
            GGML_ABORT("moe exclusive: cannot open the GGUF file for the reconciliation");
        }
        rd->read_prefill(reqs);
        for (size_t j = 0; j < to_read[i].size(); ++j) {
            for (size_t w = 0; w < experts.size(); ++w) {
                const size_t k = ((size_t) il*(size_t) host_n_expert + (size_t) to_read[i][j])*(size_t) host_ptr_stride + w;
                host_ptr[k]   = p + j*leb + off_w[w];
                // 锁页且登记进 pinned ranges 的那块才有 device address（GPU 侧零拷贝读），其余走 box
                host_arena[k] = (late_pin[i] && late_dev) ? 1 : 0;
                host_ptr_epoch++; // 落脚点变了，per-expert device 地址表要重填
            }
        }
        if (late_pin[i]) {
            p_pin  += to_read[i].size()*leb;
        } else {
            p_page += to_read[i].size()*leb;
        }
    }
    // fork: 补上 late 专家的 device 地址表项（sync_expert_addr 查 dev_of，登记成功才有值）
    if (late_dev) {
        for (size_t i = 0; i < n_layers; ++i) {
            if (!late_pin[i]) {
                continue;
            }
            for (const int32_t e : to_read[i]) {
                pimpl->sync_expert_addr(plan_il[i], e);
            }
        }
    }
    host_pinned_bytes   += pin_bytes;
    host_pageable_bytes += page_bytes;
    LLAMA_LOG_WARN("moe exclusive: reconciled with the auto_resident: %lld slot(s) built, %lld planned for L1: %lld expert(s) moved "
                   "from L4 into a late host region (%.2f GiB read from the GGUF in %.2f s): %lld expert(s) page-locked "
                   "(%.2f GiB%s), %lld pageable (%.2f GiB): "
                   "host weights now page-locked %.2f GiB, pageable %.2f GiB\n",
            (long long) n_slots, (long long) planned, (long long) n_late, late_bytes/1073741824.0,
            (ggml_time_us() - t0)/1e6, (long long) n_pin, pin_bytes/1073741824.0,
            late_dev ? ", zero-copy" : ", no device address", (long long) (n_late - n_pin), page_bytes/1073741824.0,
            host_pinned_bytes/1073741824.0, host_pageable_bytes/1073741824.0);
}



// fork: 初始化排他式写回的状态（见 wb_state 的说明）。
// L2 预留空位用 malloc + ggml_backend_register_host_buffer 锁页，而不是 cudaMallocHost：CUDA_Host 的
// alloc_buffer 失败会 GGML_ABORT，而锁页配额在 --moe-pin-mib 之外再要几百 MiB 很容易不够（实测 register
// 0.48 GiB 之后 staging 的 193 MiB cudaMallocHost 就 OOM）。register 失败就保持 pageable：写回会退化成
// 同步拷贝、挡住 decode，但不崩。
void llama_moe_cache::init_wb(const llama_model & model) {
    if (model.hparams.no_alloc) {
        return;
    }
    const bool   excl   = llama_moe_expert_slots_exclusive();
    const char * wb_env = getenv("LLAMA_MOE_WB");
    if (wb_env != nullptr && atoi(wb_env) == 0) {
        if (!excl) {
            LLAMA_LOG_INFO("%s: LLAMA_MOE_WB=0, the eviction stays free (the experts are dropped from L1)\n", __func__);
            return;
        }
        // fork: 排他式下 host 不装全集，L1 淘汰的专家必须先在 L2 / L3 落一份副本，否则每次都要从 GGUF 读
        LLAMA_LOG_WARN("%s: LLAMA_MOE_WB=0 is ignored: the exclusive layout has no full host copy, the eviction must write back\n", __func__);
    }
    ggml_backend_t be = nullptr;
    for (ggml_backend_t b : backends) {
        const auto t = ggml_backend_dev_type(ggml_backend_get_device(b));
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            be = b;
            break;
        }
    }
    if (be == nullptr) {
        return;
    }
    auto t = std::make_unique<wb_state>();
    t->n_layer  = (int32_t) model.layers.size();
    t->n_expert = (int32_t) model.hparams.n_expert;
    t->stride   = host_ptr_stride;

    // 单专家字节数：各层量化类型不同（1.69..1.95 MiB），L2 / L3 的 slot 按最大的那个分配
    size_t slot_bytes = 0;
    bool any = false;
    for (size_t il = 0; il < model.layers.size(); ++il) {
        const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
        if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
            continue;
        }
        size_t leb = 0;
        for (const ggml_tensor * w : experts) {
            leb += (size_t) w->nb[2];
        }
        slot_bytes = std::max(slot_bytes, leb);
        any = true;
    }
    if (!any || slot_bytes == 0 || t->n_expert <= 0) {
        return;
    }
    t->slot_bytes = slot_bytes;
    // fork: 排他式：L2 / L3 预留空位里的副本是这些专家在 host 的唯一副本，落脚点要写进外层的两张表
    t->exclusive  = excl;
    t->host_ptr   = excl ? &host_ptr   : nullptr;
    t->host_arena = excl ? &host_arena : nullptr;
    t->host_ptr_epoch = excl ? &host_ptr_epoch : nullptr;
    // fork: slot 复用表（只在排他式下有意义：包含式下 host 装全集，slot 不需要复用，写回也不需要）
    if (excl && slot_cap > 0) {
        t->slot_ptr       = &slot_ptr;
        t->slot_stride    = host_ptr_stride;
        t->slot_pin       = &slot_pin;
        t->slot_owner     = &slot_owner;
        t->key_slot       = &key_slot;
        t->slot_free_pin  = &slot_free_pin;
        t->slot_free_page = &slot_free_page;
        t->slot_cap       = slot_cap;
        t->slot_seq       = &slot_seq;
        t->slot_clock     = &slot_clock;
        t->slot_busy      = &slot_busy;
    }
    if (excl) {
        const int32_t st = std::max(1, t->stride);
        t->n_w.assign((size_t) t->n_layer, 0);
        t->w_off.assign((size_t) t->n_layer*(size_t) st, 0);
        for (int32_t il = 0; il < t->n_layer; ++il) {
            const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            size_t off = 0;
            for (size_t w = 0; w < experts.size() && (int32_t) w < st; ++w) {
                t->w_off[(size_t) il*(size_t) st + w] = off;
                off += (size_t) experts[w]->nb[2];
            }
            t->n_w[(size_t) il] = (int32_t) experts.size();
        }
    }
    if (const char * s = getenv("LLAMA_MOE_WB_R1")) {
        t->r1 = std::max(0, atoi(s));
    }
    if (t->r1 <= 0) {
        LLAMA_LOG_WARN("%s: LLAMA_MOE_WB_R1=%d, the write-back needs it > 0\n", __func__, t->r1);
        return;
    }
    if (const char * s = getenv("LLAMA_MOE_WB_LOG")) {
        t->log_every = std::max<int64_t>(0, atoll(s)); // 诊断用：每 N 轮打印一次写回统计
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(be);

    // 写回走同一 device 的第二个 backend 实例（独立 stream）：DMA 引擎不占 SM，也不排在计算的 stream 上，
    // 所以写回能藏在计算里（实测 burn + D2H 300.137 ms vs burn 300.163 ms，零拖慢）。
    t->wb_backend = ggml_backend_dev_init(dev, nullptr);
    t->wb_event   = t->wb_backend ? ggml_backend_event_new(dev) : nullptr;
    if (t->wb_backend == nullptr || t->wb_event == nullptr) {
        LLAMA_LOG_WARN("%s: no second stream or events on %s, the write-back is off\n", __func__, ggml_backend_dev_name(dev));
        return;
    }
    t->enabled = true;
    t->demote_th = std::thread(&wb_state::demote_loop, t.get());
    LLAMA_LOG_WARN("%s: exclusive write-back on: R1=%d (the L1 free slot level), the write-back lands directly in a "
                   "page-locked host arena slot (no staging pool), a layer whose page-locked slots are full demotes "
                   "its coldest page-locked expert to a pageable slot, one slot = %.2f MiB\n",
            __func__, t->r1, slot_bytes/1048576.0);
    wb = std::move(t);
}

// fork: auto_resident 没了（release_auto_resident / resize 重建）：L1 的 slot 连同内容一起消失，所有 pending 作废。
void llama_moe_cache::wb_abort_all() {
    if (wb) {
        wb->abort_all();
    }
}


std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    if (!pimpl) {
        return res;
    }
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
