#include "llama-moe-cache.h"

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
            for (int w = 0; w < nw; ++w) {
                const size_t es  = w_size[(size_t) il*(size_t) stride + (size_t) w];
                uint8_t * dst    = stage + area_off[(size_t) w] + (size_t) k*max_size[(size_t) w];
                const uint8_t * src = h_ptr ? h_ptr[((size_t) il*(size_t) h_n_expert + (size_t) e)*(size_t) h_ptr_stride + (size_t) w] : nullptr;
                if (src != nullptr) {
                    memcpy(dst, src, es);
                } else if (owner != nullptr) {
                    // fork: L4 —— 这个专家不在 host，从 GGUF 文件读（同步读；staging 的 slot 归这个 job 独占）
                    owner->l4_read(il, w, e, 0, es, dst);
                    st_l4++;
                }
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
    // fork: the slot maps, the free pools, the trace and the misses hold the index of the slot inside the banks
    // of the partition (they are used as the row index of mul_mat_id on the bank view), the lists below are
    // indexed by the slot of the whole group: lru = local + part_base[part]
    std::vector<int32_t>   part_base;    // [n_part] first slot of each partition

    // doubly linked list of the slots of each partition, its head is the least recently used slot of the
    // partition. a slot can only serve the layers of its own type layout, so the eviction order of a slot
    // is the order of its own partition: the lists are per partition, the hot experts of the layers of a
    // type layout share the budget of their partition.
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<int32_t> part_head;   // [n_part] least recently used slot of the partition
    std::vector<int32_t> part_tail;   // [n_part] most recently used slot of the partition
    std::vector<int32_t> n_trans_of;  // [n_part] transient slots of the partition (not in the list)

    std::vector<uint32_t> seen; // [n_expert]
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;

    // the slots of the resident layers are pinned: they hold the experts of a layer that stays in
    // VRAM for good, so they must never be evicted
    std::vector<char> pinned; // [n_slots]

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        part_of.assign(n_slots, -1);
        n_part_slots.clear();
        part_base.clear();
        part_head.clear();
        part_tail.clear();
        n_trans_of.clear();
        pinned.assign(n_slots, 0);
        prev.assign(n_slots, -1);
        next.assign(n_slots, -1);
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

    // rebuild the LRU list of every partition without the pinned slots (they are never evicted) and without
    // the transient slots of the GPU-side lookup (they are never offered to the host side)
    void rebuild_list() {
        part_head.assign(n_part_slots.size(), -1);
        part_tail.assign(n_part_slots.size(), -1);
        int32_t base = 0;
        for (size_t ip = 0; ip < n_part_slots.size(); ++ip) {
            const int32_t n     = n_part_slots[ip];
            const int32_t n_tr  = n_trans_of.empty() ? 0 : n_trans_of[ip];
            for (int32_t i = 0; i < n; ++i) {
                const int32_t s = base + i;
                if (pinned[s] || i >= n - n_tr) {
                    prev[s] = next[s] = -1;
                    continue;
                }
                prev[s] = part_tail[ip];
                next[s] = -1;
                if (part_tail[ip] >= 0) {
                    next[part_tail[ip]] = s;
                } else {
                    part_head[ip] = s;
                }
                part_tail[ip] = s;
            }
            base += n;
        }
    }

    // give the slots [base, base+n_expert) of layer il to its experts, they are never evicted
    void pin_layer(int32_t il, int32_t base) {
        int32_t * slots = slot_map[il];
        for (int32_t e = 0; e < n_expert; ++e) {
            const int32_t s = base + e;
            if (s < 0 || s >= n_slots) {
                continue;
            }
            slots[e]     = s;
            key_of[s]    = il*n_expert + e;
            pinned[s]    = 1;
        }
        rebuild_list();
    }

    // move slot s to the tail of its partition (most recently used)
    void touch(int32_t s) {
        const int32_t ip = part_of[s];
        if (ip < 0 || s == part_tail[ip]) {
            return;
        }
        // fork: a slot that is not in the list (pinned or transient) cannot be moved
        if (prev[s] < 0 && next[s] < 0) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            part_head[ip] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            part_tail[ip] = prev[s];
        }

        prev[s] = part_tail[ip];
        next[s] = -1;
        if (part_tail[ip] >= 0) {
            next[part_tail[ip]] = s;
        } else {
            part_head[ip] = s;
        }
        part_tail[ip] = s;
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

    // fork: slot 是否在它所在 partition 的链表里（pinned / transient / 写回中的 slot 不在）
    bool in_list(int32_t s) const {
        const int32_t ip = part_of[s];
        if (ip < 0 || s < 0 || s >= n_slots) {
            return false;
        }
        return prev[s] >= 0 || next[s] >= 0 || part_head[ip] == s;
    }

    // fork: 把 slot 从链表中摘掉。写回中的 slot 必须摘掉：host-side lookup 的 plan() 直接从 part_head 取
    // 最冷的 slot 淘汰，没有 free pool 挡住它，不摘掉就会把正在被 DMA 读的源覆盖掉。
    void unlink(int32_t s) {
        if (!in_list(s)) {
            return;
        }
        const int32_t ip = part_of[s];
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            part_head[ip] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            part_tail[ip] = prev[s];
        }
        prev[s] = next[s] = -1;
    }

    // fork: 放回链表尾部（最近使用）。写回被本轮的 L1 命中中止时用：专家继续留在 L1。
    void relink_tail(int32_t s) {
        if (part_of[s] < 0 || s < 0 || s >= n_slots) {
            return;
        }
        const int32_t ip = part_of[s];
        prev[s] = part_tail[ip];
        next[s] = -1;
        if (part_tail[ip] >= 0) {
            next[part_tail[ip]] = s;
        } else {
            part_head[ip] = s;
        }
        part_tail[ip] = s;
    }

    // fork: 放回链表头部（最久未用）。写回转正后 L1 slot 释放用：free slot 排在最前面，下一次 miss 优先
    // 取到它，不再淘汰别人。
    void relink_head(int32_t s) {
        if (part_of[s] < 0 || s < 0 || s >= n_slots) {
            return;
        }
        const int32_t ip = part_of[s];
        prev[s] = -1;
        next[s] = part_head[ip];
        if (part_head[ip] >= 0) {
            prev[part_head[ip]] = s;
        } else {
            part_tail[ip] = s;
        }
        part_head[ip] = s;
    }

    // give a slot to each expert selected by ids in layer il, the misses evict the least recently used experts
    // returns false if the ids select more distinct experts than there are slots
    // fork: evicts（可选）记录被淘汰的 (il, e, slot)，排他式写回要按它把 L1 的专家同步写回 L2
    bool plan(int32_t il, int32_t part, const int32_t * ids, size_t n_ids, std::vector<fill> & fills, size_t & n_hit, std::vector<evict> * evicts = nullptr) {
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
            // fork: the least recently used slot of the partition of this layer
            const int32_t s = part_head[part];
            if (s < 0) {
                // all the slots of the partition are pinned (a resident layer), this layer cannot use the cache
                return false;
            }
            if (key_of[s] >= 0) {
                // fork: 记账被淘汰的专家：排他式下它必须先写回 L2，调用方（copy）负责做这件事。
                // 写回中的 slot 已经从链表里摘掉（见 unlink），所以 part_head 不会取到它。
                if (evicts != nullptr) {
                    evicts->push_back({ key_of[s] / n_expert, key_of[s] % n_expert, s });
                }
                slot_map[key_of[s] / n_expert][key_of[s] % n_expert] = -1;
            }
            key_of[s] = il*n_expert + e;
            slots[e] = s - pb;
            touch(s);
            fills.push_back({ e, s - pb });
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
// part of the grouping: every type layout gets its own set of banks and its own slots (a partition) inside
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
// 两条 lookup 路径都不覆盖：prefill 的大 batch（> LLAMA_MOE_CACHE_SLOTMAP_MAX_TOK 个 token，走
// staging ring，不经过 cache lookup）和 resident 层（专家常驻 VRAM，slot 就是专家本身，不查表）。
// 所以 prefill 单独统计，不混进上面两个数组——用途也不同：decode 的目的是「缓存热度」，prefill 的
// 目的是「要加载哪些专家」。prefill 走 staging ring 时整层上传、不读回 ids（upload_min_tokens 以上
// 的快速路径），所以选择结果要另外读回：读回点在 sched_copy_experts（staging ring 真正搬运专家的
// 地方，见 heat_prefill_*）。不要在图构建时登记张量指针、等 forward 结束再读回——ggml 会复用
// context 建两张图，登记下来的指针到那时已经失效（data 是 NULL）。
// 只覆盖专家在 host 的层：-ncmoe 之外的层专家常驻 GPU，不走 staging ring，也不占锁页内存。
// fork: 段内 LRU —— 锁页 arena 段与 pageable 段之间按热度交换专家的 slot。
// 不做全局 slot 池 + 全局 LRU：每层在 arena 里已经有一段、在 pageable 里已经有一段，段内地址连续。换区只交换
// 两个专家的 slot（一个在 arena、一个在 pageable），交换后每个专家仍然只占一个 slot、slot 之间地址连续，
// prefill 的大块上传因此仍然成立（段数从 2 变成 2 + 2k，k 是该层累计交换对数）。
// 换区之后「专家编号顺序」与「段内 slot 顺序」不再一致，host_segments 必须按地址连续性切段（见该函数）。
// 状态全部放在 llama_moe_cache 外层：prefill 时 release_banks() 会销毁 impl，而换区状态跨 forward 存活。
struct llama_moe_cache::tier_lru {
    bool    enabled  = false; // 访问统计是否开（换区关闭时仍然统计，基线对照要用）
    bool    swap_on  = true;  // LLAMA_MOE_LRU=0：只统计不换区，布局保持 2a 的均匀分配
    int32_t n_layer  = 0;
    int32_t n_expert = 0;
    int32_t stride   = 0; // host_ptr_stride

    std::vector<uint8_t>  layer_ok; // [n_layer] 该层参与换区（host 专家层，arena 段既非空也非满）
    std::vector<int32_t>  n_arena;  // [n_layer] arena 段的 slot 数，slot < n_arena 在 arena 段里
    std::vector<uint64_t> leb;      // [n_layer] 单个专家的字节数（该层全部专家张量的 nb[2] 之和）

    // slot 的 host 地址，固定不变：[(il*n_expert + s)*stride + w]
    std::vector<const uint8_t *> slot_ptr;
    // 专家当前在哪个 slot：[(il*n_expert + e)]，换区会改
    std::vector<int32_t> expert_slot;
    // 近期访问计数：[(il*n_expert + e)]，每个换区批次结束后右移 1 位
    std::vector<uint32_t> cnt;

    // 统计。口径：按 (token, expert) 选中次数算（host-side lookup 读回的完整 ids 列表），不是按 distinct 专家
    uint64_t acc_total    = 0; // 落在 host 专家层的 (token, expert) 选中总数
    uint64_t acc_pageable = 0; // 其中选中那一刻专家位于 pageable 段的次数
    // 最近一个换区窗口的同一组计数：累计值会被收敛之前的高占比拉高，稳态占比要看窗口值
    uint64_t win_total    = 0;
    uint64_t win_pageable = 0;
    uint64_t n_swap       = 0; // 累计交换对数
    uint64_t swap_bytes   = 0; // 累计 memcpy 字节（一次交换 3 段：arena->tmp、pageable->arena、tmp->pageable）
    int64_t  swap_us      = 0; // 累计换区耗时（含同步 backends）
    uint64_t n_batch      = 0; // 评估过的批次数
    uint64_t n_batch_swap = 0; // 真正发生交换的批次数

    uint64_t fwd_access  = 0;     // 有 host-side lookup 的 forward 数
    bool     fwd_touched = false; // 本 forward 是否出现过 host-side lookup
    bool     due         = false; // tier_prepare() 判定本 forward 开头要换区（swap_on 为真时）
    bool     log_due     = false; // tier_prepare() 判定本 forward 开头要处理（换区或只出统计）

    // 换区策略，理由见 tier_swap 的注释
    int64_t every        = 8;           // 每多少个有访问的 forward 评估一次
    int64_t budget_bytes = 64ll << 20;  // 每批次 memcpy 预算
    int64_t ratio        = 2;           // cnt_hot > ratio*cnt_cold + 1 才换
    int64_t min_hot      = 0;           // cnt_hot 至少这么大才换（0 = 不设绝对阈值）。cnt_cold 为 0 时纯相对阈值
                                        // 退化成 cnt_hot >= 2，2 次访问换 5.5 MiB memcpy 是净亏损
    int64_t decay_every  = 8;           // 每多少个批次把计数右移 1 位（衰减周期长 = 热度估计样本多、噪声小）

    std::vector<uint8_t> tmp; // 单专家大小的交换缓冲

    // fork: 冷启动热度文件（LLAMA_MOE_LRU_HEAT_FILE）。落盘的是整个运行期的累计选中次数（heat_acc，不衰减），
    // 下次加载时按它把每层最热的 n_arena 个专家直接放进 arena 段，跳过「从均匀分配开始」的收敛期。
    // 它只决定初始布局：cnt 仍然从 0 开始，运行时的动态换区照常，热度漂移照样能追。
    std::string heat_file;
    int64_t heat_dump_every = 64;       // 每多少个批次落盘一次热度。server 被 terminate 时析构不跑，只靠析构
                                        // 落盘会丢掉整份热度，所以定期落盘
    std::vector<uint64_t> heat_acc;     // [n_layer*n_expert] 整个运行期的累计选中次数，不衰减，只用于落盘
    const llama_model * model = nullptr; // 换区按层取专家张量用

    // fork: 排他式：热度统计只看「这个专家在不在 host、是不是锁页」（外层的两张表），不再看 slot 号 ——
    // 排他式下专家可能根本不在 host（L1 / L4），slot 号没有意义。运行时换区在排他式下关闭（见 init_tier）。
    bool exclusive = false;
    const std::vector<const uint8_t *> * host_ptr   = nullptr;
    const std::vector<uint8_t> *          host_arena = nullptr;

    // fork: 交换两个专家的 slot：e_hot 在 pageable 段、e_cold 在 arena 段。交换后每个专家仍然只占一个 slot、
    // slot 之间地址连续（段内物理连续性不变），两张表跟着 slot 位置更新（device 地址表由 impl 的
    // sync_expert_addr 按新的 host 指针重算；impl 重建时 init_fetch 会整张重填）。
    void swap_slots(int32_t il, int32_t e_hot, int32_t e_cold,
                    std::vector<const uint8_t *> & host_ptr, std::vector<uint8_t> & host_arena) {
        const size_t  base   = (size_t) il*(size_t) n_expert;
        const size_t  st     = (size_t) stride;
        const int32_t s_hot  = expert_slot[base + (size_t) e_hot];  // pageable 段的 slot
        const int32_t s_cold = expert_slot[base + (size_t) e_cold]; // arena 段的 slot
        const auto experts = llama_moe_cache_layer_experts(model->layers[il]);
        for (size_t ip = 0; ip < experts.size(); ++ip) {
            const size_t es = (size_t) experts[ip]->nb[2];
            const uint8_t * pa = slot_ptr[(base + (size_t) s_cold)*st + ip];
            const uint8_t * pp = slot_ptr[(base + (size_t) s_hot)*st + ip];
            memcpy(tmp.data(), pa, es);
            memcpy((void *) pa, pp, es);
            memcpy((void *) pp, tmp.data(), es);
            const size_t k_hot  = (base + (size_t) e_hot)*st + ip;
            const size_t k_cold = (base + (size_t) e_cold)*st + ip;
            host_ptr[k_hot]    = pa;
            host_arena[k_hot]  = 1;
            host_ptr[k_cold]   = pp;
            host_arena[k_cold] = 0;
        }
        expert_slot[base + (size_t) e_hot]  = s_cold;
        expert_slot[base + (size_t) e_cold] = s_hot;
    }

    // fork: 落盘累计热度（进程退出时）。格式：magic "MOELRU01" + n_layer / n_expert 两个 uint32 +
    // n_layer 个 uint32 的每层 arena slot 数（指纹）+ n_layer*n_expert 个 uint32 的累计选中次数。
    // 跨进程读回见 load_heat。
    void dump_heat() const {
        if (heat_file.empty() || !enabled) {
            return;
        }
        FILE * f = fopen(heat_file.c_str(), "wb");
        if (!f) {
            LLAMA_LOG_WARN("tier LRU: cannot write the heat file %s\n", heat_file.c_str());
            return;
        }
        const char     magic[8] = { 'M', 'O', 'E', 'L', 'R', 'U', '0', '1' };
        const uint32_t hdr[2]   = { (uint32_t) n_layer, (uint32_t) n_expert };
        std::vector<uint32_t> na((size_t) n_layer);
        for (int32_t il = 0; il < n_layer; ++il) {
            na[(size_t) il] = (uint32_t) n_arena[(size_t) il];
        }
        std::vector<uint32_t> raw((size_t) n_layer*(size_t) n_expert);
        for (size_t i = 0; i < raw.size(); ++i) {
            raw[i] = (uint32_t) std::min<uint64_t>(heat_acc[i], 0xFFFFFFFFull);
        }
        fwrite(magic, 1, sizeof(magic), f);
        fwrite(hdr, sizeof(uint32_t), 2, f);
        fwrite(na.data(), sizeof(uint32_t), na.size(), f);
        fwrite(raw.data(), sizeof(uint32_t), raw.size(), f);
        fclose(f);
        LLAMA_LOG_WARN("tier LRU: wrote the heat file %s (magic MOELRU01, %d layers x %d experts)\n",
                heat_file.c_str(), n_layer, n_expert);
    }

    // fork: 读回累计热度并按它重排初始布局（init_tier 里调用，此时 impl 还没构造、没有 GPU 在读 host slot）。
    // 每层把热度最高的 n_arena 个专家放进 arena 段：需要换的对数 = |目标集合 \ 当前 arena 集合|，逐对交换
    // slot 数据。指纹（n_layer / n_expert / 每层 n_arena）不一致说明布局不同（换了 --moe-pin-mib 或模型），
    // 直接跳过，退回均匀分配。swap_on 为假（LLAMA_MOE_LRU=0）时不重排，布局必须保持 2a 的均匀分配。
    void load_heat(std::vector<const uint8_t *> & host_ptr, std::vector<uint8_t> & host_arena) {
        if (heat_file.empty() || !swap_on) {
            return;
        }
        FILE * f = fopen(heat_file.c_str(), "rb");
        if (!f) {
            LLAMA_LOG_WARN("tier LRU: no heat file %s, starting from the uniform layout\n", heat_file.c_str());
            return;
        }
        char     magic[8] = { 0 };
        uint32_t hdr[2]   = { 0, 0 };
        std::vector<uint32_t> na((size_t) n_layer);
        std::vector<uint32_t> raw((size_t) n_layer*(size_t) n_expert);
        const bool ok = fread(magic, 1, sizeof(magic), f) == sizeof(magic) &&
                        memcmp(magic, "MOELRU01", 8) == 0 &&
                        fread(hdr, sizeof(uint32_t), 2, f) == 2 &&
                        fread(na.data(), sizeof(uint32_t), na.size(), f) == na.size() &&
                        fread(raw.data(), sizeof(uint32_t), raw.size(), f) == raw.size();
        fclose(f);
        if (!ok || (int32_t) hdr[0] != n_layer || (int32_t) hdr[1] != n_expert) {
            LLAMA_LOG_WARN("tier LRU: the heat file %s does not match this model, starting from the uniform layout\n",
                    heat_file.c_str());
            return;
        }
        for (int32_t il = 0; il < n_layer; ++il) {
            if ((int32_t) na[(size_t) il] != n_arena[(size_t) il]) {
                LLAMA_LOG_WARN("tier LRU: the heat file %s was written with another --moe-pin-mib, "
                               "starting from the uniform layout\n", heat_file.c_str());
                return;
            }
        }
        const int64_t t0 = ggml_time_us();
        size_t n_pairs = 0;
        size_t n_bytes = 0;
        std::vector<int32_t> order;
        std::vector<uint8_t> want;
        std::vector<int32_t> to_arena;
        std::vector<int32_t> to_page;
        for (int32_t il = 0; il < n_layer; ++il) {
            if (!layer_ok[il]) {
                continue;
            }
            const size_t  base = (size_t) il*(size_t) n_expert;
            const int32_t na_i = n_arena[(size_t) il];
            order.resize((size_t) n_expert);
            for (int32_t e = 0; e < n_expert; ++e) {
                order[(size_t) e] = e;
            }
            // 热度降序；同热度按专家编号升序（stable_sort + 初始升序），保证跨进程结果一致
            std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                return raw[base + (size_t) a] > raw[base + (size_t) b];
            });
            want.assign((size_t) n_expert, 0);
            for (int32_t i = 0; i < na_i; ++i) {
                want[(size_t) order[(size_t) i]] = 1;
            }
            to_arena.clear();
            to_page.clear();
            for (int32_t e = 0; e < n_expert; ++e) {
                const bool in_arena = expert_slot[base + (size_t) e] < na_i;
                if (want[(size_t) e] && !in_arena) {
                    to_arena.push_back(e);
                } else if (!want[(size_t) e] && in_arena) {
                    to_page.push_back(e);
                }
            }
            const size_t n = std::min(to_arena.size(), to_page.size());
            for (size_t i = 0; i < n; ++i) {
                swap_slots(il, to_arena[i], to_page[i], host_ptr, host_arena);
                n_pairs++;
                n_bytes += 3*(size_t) leb[(size_t) il];
            }
        }
        LLAMA_LOG_WARN("tier LRU: cold start from %s: %zu pair(s) moved, %.2f GiB of memcpy in %.2f s\n",
                heat_file.c_str(), n_pairs, n_bytes/1073741824.0, (ggml_time_us() - t0)/1e6);
    }

    ~tier_lru() {
        if (!enabled) {
            return;
        }
        dump_heat();
        const double pct = acc_total > 0 ? 100.0*(double) acc_pageable/(double) acc_total : 0.0;
        const double win = win_total > 0 ? 100.0*(double) win_pageable/(double) win_total : 0.0;
        LLAMA_LOG_WARN("tier LRU summary: %llu pairs swapped in %llu/%llu batches, %.2f MiB of memcpy in %.2f ms | "
                       "pageable share of accesses: last window %.2f%% (%llu/%llu), cumulative %.2f%% (%llu/%llu (token, expert) selections)\n",
                (unsigned long long) n_swap, (unsigned long long) n_batch_swap, (unsigned long long) n_batch,
                swap_bytes/1048576.0, swap_us/1000.0, win,
                (unsigned long long) win_pageable, (unsigned long long) win_total, pct,
                (unsigned long long) acc_pageable, (unsigned long long) acc_total);
    }

    // 记一次 host-side lookup 的 (token, expert) 选择列表（ids 是这条路径已经读回 host 的完整列表，
    // 这里只是计数，不引入任何同步）
    void note(int32_t il, const int32_t * ids, size_t n_ids) {
        if (!enabled || il < 0 || il >= n_layer || !layer_ok[il]) {
            return;
        }
        const size_t  base = (size_t) il*(size_t) n_expert;
        const int32_t na   = n_arena[il];
        for (size_t i = 0; i < n_ids; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert) {
                continue;
            }
            cnt[base + (size_t) e]++;
            heat_acc[base + (size_t) e]++;
            acc_total++;
            win_total++;
            if (exclusive) {
                const size_t k = (base + (size_t) e)*(size_t) stride;
                if (host_ptr != nullptr && (*host_ptr)[k] != nullptr && host_arena != nullptr && !(*host_arena)[k]) {
                    acc_pageable++;
                    win_pageable++;
                }
            } else if (expert_slot[base + (size_t) e] >= na) {
                acc_pageable++;
                win_pageable++;
            }
        }
        fwd_touched = true;
    }
};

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
// L1 = banks 的 slot（VRAM），L2 = host 侧专家 slot + 预留空位，L3 = host 侧第二块（pageable），L4 = GGUF 文件。
// 排他式的含义：L1 的专家只存在于 banks，淘汰它必须先在 L2 落一份副本（DMA），L1 的 slot 才能被覆盖。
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

    int32_t r1 = 64;    // 一轮写回量的上限
    int32_t r2 = 256;   // L2 预留空位
    int32_t r3 = 256;   // L3 预留空位
    size_t  slot_bytes = 0; // 单个专家的字节数（各层量化类型不同，取最大）

    // fork: 排他式：host_ptr / host_arena 是外层的权威表。L2 / L3 预留空位里的副本是这些专家在 host 的
    // 唯一副本，所以「专家在 host 的落脚点」每次变化都要改这两张表（转正 / L2->L3 / L3->L4 / 上传到 L1）。
    bool exclusive = false;
    std::vector<const uint8_t *> * host_ptr   = nullptr;
    std::vector<uint8_t> *          host_arena = nullptr;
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
    uint64_t n_flush    = 0;    // release_banks 前的整体写回次数
    uint64_t n_flush_wb = 0;    // 其中真正写回 L2 / L3 的专家数
    uint64_t n_flush_l4 = 0;    // 其中直接丢到 L4 的专家数（L2 / L3 都满了）
    std::vector<int32_t> deferred; // 预取换入 L1 的专家：落脚点已作废，预留空位等下一轮开头再还

    // ---- L2 预留空位（锁页：cudaMemcpyAsync D2H 到 pageable 会退化成同步拷贝）----
    ggml_backend_buffer_ptr l2_buf;
    uint8_t * l2_base = nullptr;
    bool l2_pinned = false; // L2 是否是 cudaMallocHost 的锁页内存
    std::vector<int32_t> l2_owner; // [r2] il*n_expert+e，-1 = 空
    std::vector<int32_t> l2_free;  // 空闲 slot 栈

    // ---- L3（pageable malloc，惰性分配：稳态下 L2 不会满，不占内存）----
    ggml_backend_buffer_ptr l3_buf;
    uint8_t * l3_base = nullptr;
    std::vector<int32_t> l3_owner; // [r3] il*n_expert+e，-1 = 空
    std::vector<int32_t> l3_free;
    std::vector<int32_t> l3_order; // 进入 L3 的先后（丢 L4 时丢最早的）
    std::vector<uint8_t> l3_busy;  // [r3] worker 正在往这个 slot 里 memcpy（排他式下不能被丢到 L4）
    size_t l3_head = 0;

    // ---- 写回 stream（同一 device 的第二个 backend 实例，独立 stream，不和计算抢）----
    ggml_backend_t       wb_backend = nullptr;
    ggml_backend_event_t wb_event   = nullptr;

    // ---- pending：上一轮提交的写回（暂存状态）----
    struct pend {
        int32_t ig;      // group
        int32_t il;
        int32_t e;
        int32_t s;       // L1 slot（group 内）
        int32_t l2;      // L2 预留空位
        int32_t hslot;   // fork: 写回目标是 host arena slot（>= 0）还是 L2 预留空位（-1）
        bool    aborted; // 本轮被 L1 命中 -> L2 的暂存作废
    };
    std::vector<pend> pending;
    bool pend_active = false;

    // ---- L2 -> L3 的 worker（182 us/专家的 memcpy 不能挡住 decode）----
    struct l3_job {
        int32_t l2;
        int32_t l3;
    };
    std::mutex              mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<l3_job>     jobs; // 待做
    std::vector<l3_job>     done; // 已完成，等主线程 apply
    std::thread             th;
    bool                    stop = false;

    // ---- 统计 ----
    uint64_t n_round    = 0;
    uint64_t n_submit   = 0; // 提交写回的专家数
    uint64_t n_commit   = 0; // 转正（DMA 完成，L1 slot 释放）
    uint64_t n_abort    = 0; // 本轮被 L1 命中，暂存作废
    uint64_t n_sync     = 0; // plan() 淘汰触发的同步写回
    uint64_t n_l3       = 0; // L2 -> L3 的推送
    uint64_t n_l4       = 0; // L3 -> L4 的丢弃
    uint64_t n_lost     = 0; // 没能写回就被淘汰（排他式下是丢数据）
    uint64_t bytes      = 0;
    uint64_t rounds_with_wb = 0;
    int64_t  log_every  = 0; // LLAMA_MOE_WB_LOG=N：每 N 轮打印一次统计（诊断用，默认关闭）


    // fork: L2 预留空位的分配延迟到第一次真正写回时再做，用 cudaMallocHost（llama_moe_pinned_host_buffer_type）。
    // 两条都是实测定的：
    //   * 延迟：moe cache 构造时就锁 498 MiB 会抢光驱动锁页配额，prefill 的 staging ring 随后
    //     cudaMallocHost 193 MiB 直接 OOM（CUDA_Host 的 alloc_buffer 失败是 GGML_ABORT，进程崩）。
    //     staging 在 moe cache 之后才分配，推迟到第一次写回时它已经就位。
    //   * cudaMallocHost 而不是 malloc + cudaHostRegister：register 一块 malloc 内存之后，
    //     cudaMemcpyAsync D2H 到它报 "invalid argument"（实测），cudaMallocHost 的内存没有这个问题。
    // fork: 接管 model load 阶段从锁页预算里划出来的 L2 预留（见 llama_moe_expert_l2_reserve_*）。
    // 接管之后 l2_ensure() 直接返回 true，不再走下面的延迟分配。
    // 预留的 slot 数以 buffer 的实际大小为准（它决定 l2_base + slot*slot_bytes 的上界），不用 r2。
    bool l2_adopt(ggml_backend_buffer_t buf, int32_t n_slots) {
        if (buf == nullptr || n_slots <= 0) {
            return false;
        }
        l2_buf.reset(buf);
        l2_base   = (uint8_t *) ggml_backend_buffer_get_base(buf);
        l2_pinned = true;
        r2        = n_slots;
        l2_owner.assign((size_t) n_slots, -1);
        l2_free.reserve((size_t) n_slots);
        for (int32_t i = n_slots - 1; i >= 0; --i) {
            l2_free.push_back(i);
        }
        return l2_base != nullptr;
    }

    bool l2_ensure() {
        if (l2_base != nullptr) {
            return true;
        }
        // fork: 这条延迟分配的路径只在 model load 阶段没有划出 L2 预留时才走（LLAMA_MOE_WB_PIN=0、
        // 没有走 slot 化分配、或 R2 在两次读取之间变了）。正常路径见 l2_adopt：L2 预留由 loader 从
        // --moe-pin-mib 的预算里划出来，page-locked 且总量守恒。
        // 这里默认用 pageable（malloc）：锁页配额已经被专家 arena 占满，L2 再要几百 MiB 的 cudaMallocHost
        // 直接失败，而 CUDA_Host 的 alloc_buffer 失败是 GGML_ABORT（进程崩），不能拿它做默认路径。
        // LLAMA_MOE_WB_PIN=1 显式改用 cudaMallocHost（页对齐，D2H 真异步），锁页不够时会崩，自担风险。
        // 注意：malloc 的内存不能靠 cudaHostRegister 补锁页 —— 实测 register 之后 cudaMemcpyAsync D2H
        // 到它报 "invalid argument"。pageable 的 D2H 是同步的，写回会挡住 decode，见报告。
        const char * pin_env = getenv("LLAMA_MOE_WB_PIN");
        const bool want_pin = pin_env != nullptr && atoi(pin_env) != 0;
        ggml_backend_buffer_type_t buft = want_pin ? llama_moe_pinned_host_buffer_type() : ggml_backend_cpu_buffer_private_type();
        if (buft == nullptr) {
            buft = ggml_backend_cpu_buffer_private_type();
        }
        const size_t bytes = (size_t) r2*slot_bytes;
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, bytes);
        if (buf == nullptr) {
            return false;
        }
        l2_buf.reset(buf);
        l2_base = (uint8_t *) ggml_backend_buffer_get_base(buf);
        l2_pinned = buft != ggml_backend_cpu_buffer_private_type() && want_pin;
        l2_owner.assign((size_t) r2, -1);
        l2_free.reserve((size_t) r2);
        for (int32_t i = r2 - 1; i >= 0; --i) {
            l2_free.push_back(i);
        }
        LLAMA_LOG_WARN("moe write-back: L2 slots allocated: %d x %.2f MiB = %.2f MiB (%s)\n",
                r2, slot_bytes/1048576.0, bytes/1048576.0, l2_pinned ? "page-locked" : "PAGEABLE: the D2H copies will block the decode");
        return true;
    }

    // fork: L3 惰性分配：稳态下 L2 不会满（这一步 host 仍装全集），L3 一个字节都不占。
    bool l3_ensure() {
        if (l3_base != nullptr) {
            return true;
        }
        if (r3 <= 0) {
            return false;
        }
        const size_t bytes = (size_t) r3*slot_bytes;
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_private_type(), bytes);
        if (buf == nullptr) {
            return false;
        }
        l3_buf.reset(buf);
        l3_base = (uint8_t *) ggml_backend_buffer_get_base(buf);
        l3_owner.assign((size_t) r3, -1);
        l3_busy.assign((size_t) r3, 0);
        l3_free.reserve((size_t) r3);
        for (int32_t i = r3 - 1; i >= 0; --i) {
            l3_free.push_back(i);
        }
        if (!th.joinable()) {
            th = std::thread(&wb_state::worker_loop, this);
        }
        return true;
    }

    ~wb_state() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        if (th.joinable()) {
            th.join();
        }
        l2_base = nullptr;
        if (wb_event) {
            ggml_backend_event_free(wb_event);
        }
        if (wb_backend) {
            ggml_backend_synchronize(wb_backend);
            ggml_backend_free(wb_backend);
        }
    }

    int32_t l2_alloc() {
        if (l2_free.empty()) {
            return -1;
        }
        const int32_t s = l2_free.back();
        l2_free.pop_back();
        return s;
    }

    void l2_release(int32_t s) {
        if (s < 0 || s >= (int32_t) l2_owner.size()) {
            return;
        }
        l2_owner[(size_t) s] = -1;
        l2_free.push_back(s);
    }

    // fork: 排他式：把专家 key 的 host 落脚点设成 base（一个 L2 / L3 预留空位的起始地址）。
    // 预留空位里的布局与 submit / evict_sync 的拼装一致：按该层专家张量的顺序首尾相接。
    void set_home(int32_t key, const uint8_t * base, bool pinned) {
        if (!exclusive || host_ptr == nullptr || host_arena == nullptr || key < 0) {
            return;
        }
        const int32_t il = key / n_expert;
        const int32_t nw = n_w.empty() ? 0 : n_w[(size_t) il];
        for (int32_t w = 0; w < nw && w < stride; ++w) {
            const size_t k = (size_t) key*(size_t) stride + (size_t) w;
            (*host_ptr)[k]   = base + w_off[(size_t) il*(size_t) stride + (size_t) w];
            (*host_arena)[k] = pinned ? 1 : 0;
        }
    }

    // fork: 排他式：专家进了 L1（banks），host 的副本作废 —— 一个专家只有一份。
    void clear_home(int32_t key) {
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
        for (int32_t i = 0; i < (int32_t) l2_owner.size(); ++i) {
            if (l2_owner[(size_t) i] == key) {
                l2_release(i);
                break;
            }
        }
        for (int32_t i = 0; i < (int32_t) l3_owner.size(); ++i) {
            if (l3_owner[(size_t) i] == key) {
                l3_release(i);
                break;
            }
        }
        slot_release(key);
    }

    // fork: 专家 key 占的 host slot 变成可复用。key 不占任何 slot（late 区的专家 / 已经在 L2 / L3 预留空位里）
    // 时是 no-op。
    void slot_release(int32_t key) {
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
    // 读完它才能还 —— 现在就还的话，下一次 evict_sync 的写回 DMA 会把预取正在读的内存覆盖掉。
    // 归还推迟到下一轮开头（begin_round，那时上一个 forward 的上传早已结束）。
    void defer_release(int32_t key) {
        if (!exclusive) {
            return;
        }
        clear_home(key);
        deferred.push_back(key);
    }

    void l3_release(int32_t s) {
        if (s < 0 || s >= (int32_t) l3_owner.size()) {
            return;
        }
        l3_owner[(size_t) s] = -1;
        l3_free.push_back(s);
        // 从 FIFO 里摘掉：不然 l3_alloc 丢 L4 时会再次拿到这个 slot（那时它可能已经分给了别人）
        for (size_t i = l3_head; i < l3_order.size(); ++i) {
            if (l3_order[i] == s) {
                l3_order.erase(l3_order.begin() + (long) i);
                break;
            }
        }
    }

    // fork: L3 还能不能再收一个专家（不丢任何人的前提下）。整体写回时用它决定「还写不写得动」。
    bool l3_has_room() {
        return l3_base == nullptr ? r3 > 0 : !l3_free.empty();
    }

    // fork: L3 的一个空位；满了就丢 L4 —— GGUF 一定有它，free + 字节计数归零，下次从文件
    // read_at_unbuffered 读（这一步 host 仍装全集，L2 的全集 slot 是权威副本，所以不会真的缺数据）。
    int32_t l3_alloc(int32_t key) {
        if (!l3_ensure()) {
            return -1;
        }
        if (!l3_free.empty()) {
            const int32_t s = l3_free.back();
            l3_free.pop_back();
            l3_owner[(size_t) s] = key;
            l3_order.push_back(s);
            return s;
        }
        // 满了：丢最早进入 L3 的那个专家到 L4。排他式下在途（worker 正在 memcpy 进去）的 slot 不能丢：
        // 那个专家的 host 落脚点还是它的 L2 空位，丢它会把别人的数据当成它的 —— 在途的挪到 FIFO 尾巴。
        int32_t s = -1;
        for (size_t guard = 0; guard < l3_order.size() && s < 0; ++guard) {
            if (l3_head >= l3_order.size()) {
                return -1;
            }
            const int32_t c = l3_order[l3_head++];
            if (!l3_busy.empty() && l3_busy[(size_t) c]) {
                l3_order.push_back(c);
                continue;
            }
            s = c;
        }
        if (s < 0) {
            return -1;
        }
        if (l3_head > 4096) {
            l3_order.erase(l3_order.begin(), l3_order.begin() + (long) l3_head);
            l3_head = 0;
        }
        const int32_t old = l3_owner[(size_t) s];
        if (old >= 0) {
            clear_home(old); // 排他式：它现在只在 L4（GGUF 文件）里
        }
        l3_owner[(size_t) s] = key;
        l3_order.push_back(s);
        n_l4++;
        return s;
    }

    void worker_loop() {
        for (;;) {
            l3_job job;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&] { return stop || !jobs.empty(); });
                if (stop) {
                    return;
                }
                job = jobs.back();
                jobs.pop_back();
            }
            memcpy(l3_base + (size_t) job.l3*slot_bytes, l2_base + (size_t) job.l2*slot_bytes, slot_bytes);
            {
                std::lock_guard<std::mutex> lk(mtx);
                done.push_back(job);
            }
            cv_done.notify_all();
        }
    }

    // 把已完成的 L2 -> L3 拷贝 apply：L2 的那个预留空位回到空闲池。
    void poll_l3() {
        std::vector<l3_job> d;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (done.empty()) {
                return;
            }
            d.swap(done);
        }
        for (const l3_job & j : d) {
            if (!l3_busy.empty()) {
                l3_busy[(size_t) j.l3] = 0;
            }
            if (exclusive) {
                // 排他式：拷贝完成，这个专家的 host 落脚点从 L2 空位换成 L3 空位（L3 是 pageable）
                const int32_t key = l3_owner[(size_t) j.l3];
                if (key >= 0) {
                    set_home(key, l3_base + (size_t) j.l3*slot_bytes, false);
                }
            }
            l2_release(j.l2);
            n_l3++;
        }
    }

    // 同步推一个 L2 预留空位到 L3（evict_sync 拿不到空位时用）。返回腾出来的 L2 slot，-1 = 推不动。
    int32_t force_l3(int32_t key) {
        int32_t l2 = -1;
        // 找一个已转正的 L2 预留空位（owner >= 0 的），把它挪到 L3
        for (int32_t i = 0; i < (int32_t) l2_owner.size(); ++i) {
            if (l2_owner[(size_t) i] >= 0) {
                l2 = i;
                break;
            }
        }
        if (l2 < 0) {
            return -1;
        }
        const int32_t old_key = l2_owner[(size_t) l2];
        const int32_t l3 = l3_alloc(old_key);
        if (l3 < 0) {
            return -1;
        }
        memcpy(l3_base + (size_t) l3*slot_bytes, l2_base + (size_t) l2*slot_bytes, slot_bytes);
        if (exclusive && old_key >= 0) {
            // 排他式：同步拷贝，这个专家的 host 落脚点从 L2 空位换成 L3 空位
            set_home(old_key, l3_base + (size_t) l3*slot_bytes, false);
        }
        n_l3++;
        // 只清 owner，不放回空闲栈：调用方（evict_sync）立刻就要占用这个 slot 做 DMA 的目标。
        // 放回空闲栈的话，下一次 l2_alloc() 会取到它并把它刚写好的副本覆盖掉（实测就是这样）。
        l2_owner[(size_t) l2] = -1;
        return l2;
    }

    // 一轮的入口（定义在 impl 之后：要用 impl 的 bank / LRU）
    void submit(impl * im, int32_t ig, int32_t il, int32_t e, int32_t s, int32_t l2, int32_t hslot);
    void begin_round(impl * im);
    void note_used(impl * im, int32_t il, const int32_t * ids, size_t n_ids);
    void evict_sync(impl * im, int32_t ig, const moe_cache_lru::evict & ev);
    void submit_round(impl * im);
    // fork: 排他式：banks 即将消失（prefill 的 release_banks / resize 重建）之前，把 L1 的全部专家写回 L2 / L3
    void flush_all(impl * im);
    void log_stats() const;

    // banks 没了：L1 的 slot 连同内容一起消失，所有 pending 作废，L2 的写回副本也作废。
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

    // layers of the same device with the same expert tensor shapes share the LRU of a group
    struct group {
        // fork: one partition per type layout of the expert tensors. the slots of a partition live in its own
        // banks (the type of a ggml tensor cannot change), the slots are numbered globally inside the group so
        // that the LRU, the slot maps and the free pools of the GPU-side lookup need no rewriting.
        struct part {
            std::vector<ggml_tensor *> ref;   // expert tensors of the first layer of this type layout
            std::vector<ggml_tensor *> banks; // device storage of the slots of this layout, one per expert tensor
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
        bool resident = false;            // the layer stays in VRAM for good, it has its own bank
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t ip = -1;                    // partition of the group, -1 if the layer is not cached
        bool resident = false;              // the experts of the layer stay in VRAM for good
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
    std::vector<moe_cache_lru::evict> evicts;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    const llama_model & model_ref;
    impl(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, std::vector<llama_moe_cache::pinned_range> & pinned, bool want_resident = true, llama_moe_cache::heat_stats * heat_in = nullptr, const std::vector<const uint8_t *> * host_ptr_in = nullptr, int32_t host_ptr_stride_in = 0, int32_t host_n_expert_in = 0, const std::vector<uint8_t> * host_arena_in = nullptr, llama_moe_cache::tier_lru * tier_in = nullptr, llama_moe_cache::wb_state * wb_in = nullptr) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), model_ref(model), pinned(pinned), heat(heat_in),
            host_ptr(host_ptr_in), host_ptr_stride(host_ptr_stride_in), host_n_expert(host_n_expert_in), host_arena(host_arena_in), tier(tier_in), wb(wb_in) {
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
        // fork: the size of the banks of one partition (the slots of the partitions have different sizes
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

        // the resident layers: their experts stay in VRAM for good. the prefill reads them from the
        // cache instead of uploading them, and the decode does not have to upload them either.
        // they are spread over the layers, so the PCIe traffic of the prefill is spread over the
        // whole forward pass instead of arriving in one burst.
        // LLAMA_MOE_RESIDENT=0 disables them, LLAMA_MOE_RESIDENT=N sets their number
        // LLAMA_MOE_RESIDENT_MIB is the VRAM budget for them, it is taken from the free VRAM and not
        // from the budget of the dynamic cache, which keeps its hot experts for the decode
        const char * resident_env_s = getenv("LLAMA_MOE_RESIDENT");
        const int resident_env = resident_env_s ? atoi(resident_env_s) : -1;
        const char * resident_mib_s = getenv("LLAMA_MOE_RESIDENT_MIB");
        const size_t resident_size = resident_mib_s ? (size_t) atoll(resident_mib_s)*1024*1024 : 0;

        const int32_t n_expert_all = cands[0].experts[0]->ne[2];

        std::vector<char> is_res(cands.size(), 0);
        if (want_resident && resident_env != 0) {
            for (size_t id = 0; id < devices.size(); ++id) {
                device & d = devices[id];
                if (d.host_bytes == 0) {
                    continue;
                }
                const size_t budget = (size_t) ((double) size*d.split/split_sum);
                // the resident layers have their own budget, they do not take anything from the dynamic cache
                const size_t budget_res = (size_t) ((double) resident_size*d.split/split_sum);

                // the layers of this device, in layer order
                std::vector<size_t> idx;
                for (size_t i = 0; i < cands.size(); ++i) {
                    if (cands[i].id == (int32_t) id) {
                        idx.push_back(i);
                    }
                }
                if (idx.empty()) {
                    continue;
                }

                // the size of a bank with one slot per expert, and the minimum the dynamic cache needs
                const size_t alignment = ggml_backend_buft_get_alignment(d.buft);
                size_t layer_cost = 0;
                for (const ggml_tensor * t : cands[idx[0]].experts) {
                    layer_cost += GGML_PAD(t->nb[2]*(n_expert_all + 1 + (cpu ? 1 : 0)), alignment);
                }

                size_t n_res = 0;
                if (resident_env > 0) {
                    n_res = std::min((size_t) resident_env, idx.size());
                } else if (budget_res > layer_cost) {
                    n_res = std::min(budget_res/layer_cost, idx.size());
                }
                for (size_t k = 0; k < n_res; ++k) {
                    // spread the resident layers over the layers of the device
                    is_res[idx[(k*idx.size())/n_res]] = 1;
                }
            }
        }

        // form the groups: every resident layer gets its own bank, the other layers share one group, the
        // layers of a group with different types go to different partitions of it
        for (size_t i = 0; i < cands.size(); ++i) {
            const moe_cand & c = cands[i];
            if (is_res[i]) {
                groups.emplace_back();
                group & g = groups.back();
                g.id         = c.id;
                g.layers.push_back(c.il);
                g.host_bytes = c.bytes;
                g.resident   = true;
                g.n_slots    = n_expert_all;
                group::part & p = g.parts.emplace_back();
                p.ref        = c.experts;
                p.layers.push_back(c.il);
                p.host_bytes = c.bytes;
                p.n_slots    = n_expert_all;
                continue;
            }
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
                return !g.resident && g.id == c.id && llama_moe_cache_same_layout(g.parts[0].ref, c.experts);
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

        // the resident layers have their own budget, the dynamic cache keeps the whole budget for itself
        std::vector<size_t> res_bytes(devices.size(), 0);
        std::vector<size_t> dyn_bytes(devices.size(), 0);
        for (size_t i = 0; i < cands.size(); ++i) {
            if (is_res[i]) {
                res_bytes[cands[i].id] += cands[i].bytes;
            } else {
                dyn_bytes[cands[i].id]  += cands[i].bytes;
            }
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            if (res_bytes[id] > 0) {
                size_t n_res = 0;
                for (size_t i = 0; i < cands.size(); ++i) {
                    if (is_res[i] && cands[i].id == (int32_t) id) {
                        n_res++;
                    }
                }
                LLAMA_LOG_INFO("%s: %zu resident layers use %.2f MiB of VRAM\n", __func__, n_res, res_bytes[id]/1024.0/1024.0);
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        bool has_dynamic = false;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert = g.parts[0].ref[0]->ne[2];
            if (g.resident) {
                // the layer has its own bank with one slot per expert, the slots are pinned
                g.lru.init(model.layers.size(), n_expert, g.n_slots);
                g.lru.set_parts({ g.n_slots }, { 0 });
                n_tensors[g.id] += g.parts[0].ref.size()*(1 + g.layers.size());
                n_tensors_host  += g.layers.size();
                continue;
            }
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
                    // fork: 整个 partition 置零 = 那批层的每个专家每个 token 都要走 PCIe，比 banks 没建更隐蔽，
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
                    p.banks.push_back(bank);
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
                    l.resident = g.resident;
                    l.experts  = llama_moe_cache_layer_experts(model.layers[il]);
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        ggml_tensor * bank   = p.banks[ip];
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
            const int64_t t_pin_us = ggml_time_us();
            pin_host_experts();
            LLAMA_LOG_INFO("%s: the host experts are page-locked in %.2f ms\n", __func__,
                    (ggml_time_us() - t_pin_us)/1000.0);
        }

        // the resident layers: upload their experts into their own bank and pin their slots, so that
        // the prefill and the decode read them from VRAM without any PCIe traffic
        if (!model.hparams.no_alloc) {
            for (group & g : groups) {
                if (!g.resident) {
                    continue;
                }
                for (int32_t il : g.layers) {
                    layer & l = layers[il];
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        const ggml_tensor * w    = l.experts[ip];
                        ggml_tensor       * bank = g.parts[l.ip].banks[ip];
                        // the experts of the layer, one slot each
                        // fork: slot 化之后一层的专家在 host 内存里最多两段（锁页 arena 段 + pageable 段），
                        // 整层上传必须按段切分。查不到分段信息时退回原来的单段算术。
                        llama_moe_cache::host_segment segs[LLAMA_MOE_MAX_SEGS];
                        const int32_t n_seg = host_segments(il, (int32_t) ip, 0, (int64_t) w->ne[2], segs, LLAMA_MOE_MAX_SEGS);
                        if (n_seg > 0) {
                            for (int32_t s = 0; s < n_seg; ++s) {
                                ggml_backend_tensor_set(bank, segs[s].ptr, (size_t) segs[s].first*w->nb[2], (size_t) segs[s].n*w->nb[2]);
                            }
                        } else {
                            const uint8_t * h = host_expert(il, 0, (int32_t) ip);
                            ggml_backend_tensor_set(bank, h ? h : (const uint8_t *) w->data, 0, w->nb[2]*w->ne[2]);
                        }
                    }
                    // the slot of an expert is the expert itself, the slots are never evicted
                    g.lru.pin_layer(il, 0);
                }
            }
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
            size_t n_res = 0;
            size_t res_mib = 0;
            for (const group & g : groups) {
                if (g.id == (int32_t) id && g.resident) {
                    n_res    += g.layers.size();
                    res_mib += g.parts[0].banks.empty() ? 0 : ggml_nbytes(g.parts[0].banks[0])*g.parts[0].banks.size()/1024/1024;
                }
            }
            if (n_res > 0) {
                LLAMA_LOG_INFO("%s: %10s %2zu resident layers, %.2f MiB of VRAM\n", __func__, ggml_backend_buft_name(d.buft), n_res, res_mib);
            }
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
                    LLAMA_LOG_INFO("%s: %2zu layers, %-20s: %5d slots (%.1f%%), %zu banks, %.2f MiB%s\n", __func__,
                        p.layers.size(), types.c_str(), p.n_slots, 100.0*p.n_slots/(p.layers.size()*p.ref[0]->ne[2]),
                        p.banks.size(), part_size(g, p, p.n_slots)/1024.0/1024.0,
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

    // fork: 热度统计的状态（由外层 llama_moe_cache 持有，banks 重建时不变），nullptr 表示统计关闭
    llama_moe_cache::heat_stats * heat = nullptr;
    // fork: 外层的段内 LRU 状态（不随 impl 重建而销毁，见 llama_moe_cache 的成员注释）。impl 只借用它：
    //   copy() 回调把已经读回 host 的 ids 交给它计数，不引入任何新的同步
    llama_moe_cache::tier_lru * tier = nullptr;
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

    // fork: L2 预留空位的 device 基址（cudaMallocHost 分配，拿得到 device address）。排他式下专家写回之后
    //   host 的落脚点就是 L2 的一个预留空位，GPU 侧零拷贝读的就是它 —— dev_of 必须认得这块内存。
    const uint8_t * l2_host  = nullptr;
    size_t          l2_bytes = 0;
    uintptr_t       l2_dev   = 0;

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
        // fork: L2 预留空位（排他式写回的落点），见 l2_host 的说明
        if (l2_host != nullptr && l2_dev != 0 && (uintptr_t) p >= (uintptr_t) l2_host &&
                (uintptr_t) p < (uintptr_t) l2_host + l2_bytes) {
            return l2_dev + ((uintptr_t) p - (uintptr_t) l2_host);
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

    // fork: 外层的 per-expert host 指针表（不随 impl 重建而销毁，见 llama_moe_cache 的成员注释）。
    //   impl 只借用它：banks 重建（resize，以及 prefill 时 llama_context 主动 release_banks）会销毁 impl，
    //   而 prefill 走 staging ring 恰恰是最需要这张表的路径。
    const std::vector<const uint8_t *> * host_ptr = nullptr;
    int32_t host_ptr_stride = 0; // 每层的专家张量数，各层相同，取最大值 (max over layers)
    int32_t host_n_expert   = 0;
    // fork: 与 host_ptr 同布局的 arena 标记（1 = 锁页 arena 段，0 = pageable 段），见 llama_moe_cache::host_arena
    const std::vector<uint8_t> * host_arena = nullptr;
    // fork: 排他式：外层（持有 L4 的 reader 与 host 落脚点表）。impl 只借用，banks 重建时会换一个新的 impl。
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
                    const uint8_t * h = host_expert(il, e, (int32_t) ip);
                    const uintptr_t a = h ? dev_of(h) : dev_of((const uint8_t *) l.experts[ip]->data + (size_t) e*l.experts[ip]->nb[2]);
                    addr[((size_t) il*f_n_expert + e)*n_w_stride + ip] = (int64_t) a;
                }
                desc[16*il + 2 + 3*ip] = (int64_t) l.experts[ip]->nb[2];
                // fork: the banks of the partition of this layer (its type layout), the slots of the layer are
                // the slots of this partition
                desc[16*il + 3 + 3*ip] = (int64_t) (uintptr_t) p.banks[ip]->data;
                desc[16*il + 10 + ip]   = (int64_t) l.experts[ip]->type;
                GGML_ASSERT(p.banks[ip]->type == l.experts[ip]->type && p.banks[ip]->nb[2] == l.experts[ip]->nb[2]);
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
        // indices are the indices of the banks of the partition)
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
        // fork: L2 预留空位可能是延迟分配的（wb_state::l2_ensure），每轮重新取一次
        if (wb != nullptr && wb->l2_base != nullptr) {
            l2_host  = wb->l2_base;
            l2_bytes = (size_t) wb->l2_owner.size()*wb->slot_bytes;
            if (l2_dev == 0) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[0].backend));
                typedef void * (*dev_ptr_t)(void *);
                auto dev_ptr = (dev_ptr_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_buffer_device_ptr");
                if (dev_ptr) {
                    l2_dev = (uintptr_t) dev_ptr(wb->l2_base);
                }
            }
        }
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
            if (heat) {
                heat->gpu_fwd++;
            }
        }
        f_calls++;

        // 0. the experts admitted by DMA during the last forward are mapped to their slots
        if (!adm_pending.empty()) {
            ggml_backend_event_synchronize(adm_event);
            for (const adm_entry & a : adm_pending) {
                group & g = groups[a.ig];
                adm_lock[a.row][a.s] = 0;
                if (g.lru.slot_map[a.il][a.e] >= 0 || g.lru.key_of[a.s] >= 0) {
                    f_admit_dup++; // cached meanwhile (copied by the GPU), the slot stays free
                    continue;
                }
                g.lru.key_of[a.s]         = a.il*NE + a.e;
                g.lru.slot_map[a.il][a.e] = a.s;
                g.lru.touch(a.s);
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
                        g.lru.key_of[old + pb] = -1;
                    }
                    g.lru.key_of[sg]      = key;
                    g.lru.slot_map[il][e] = s;
                    g.lru.touch(sg);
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
                std::fill(reserved.begin(), reserved.end(), 0);
                int32_t * pl = &f_pool_host[(size_t) (1 + f_pool)*p.pool_row];
                int32_t n = 0;
                const int32_t left = read ? std::min(std::max(pl[0], 0), f_pool) : 0;
                // fork: the pool holds the index of the slot inside the partition (the kernel uses it as the row
                // of the bank), the LRU lists are indexed by the slot of the whole group
                const int32_t pb = p.base;
                for (int32_t i = 0; i < left; ++i) {
                    const int32_t s = pl[1 + i];
                    if (s >= 0 && s < p.n_slots && g.lru.key_of[s + pb] < 0 &&
                            !reserved[s + pb] && !(!adm_lock.empty() && adm_lock[p.pool_row][s + pb])) {
                        reserved[s + pb] = 1;
                        pl[1 + n++] = s;
                    }
                }
                if (read) {
                    f_peak[p.pool_row] = std::max((float) miss_g[p.pool_row], 0.9f*f_peak[p.pool_row]);
                }
                const int32_t want = std::min(f_pool, std::max(8, (int32_t) (1.5f*f_peak[p.pool_row]) + 4));
                // fork: the least recently used slot of this partition
                for (int32_t guard = 0; n < want && guard < g.lru.n_slots; ++guard) {
                    const int32_t v = g.lru.part_head[k];
                    if (v < 0) {
                        break;
                    }
                    g.lru.touch(v);
                    if (reserved[v] || (!adm_lock.empty() && adm_lock[p.pool_row][v])) {
                        continue;
                    }
                    const int32_t key = g.lru.key_of[v];
                    if (key >= 0) {
                        // fork: 排他式：fetch（GPU-side lookup）路径的淘汰也必须写回 —— 不写回的话这个专家
                        // 只剩 L4（GGUF 文件），下次用到它要走 box 读文件（实测 ~740 us/专家），而写回只要
                        // 一次 D2H（~77 us）。写回是同步的（evict_sync 内部 event_synchronize）：这个 slot
                        // 马上进 free pool，下一轮 GPU 换入会覆盖它，DMA 必须先读完。函数开头已经
                        // ggml_backend_synchronize(be)，GPU 此刻空闲，这段不与计算 overlap。
                        if (wb != nullptr && wb->exclusive) {
                            moe_cache_lru::evict ev;
                            ev.il   = key / NE;
                            ev.e    = key % NE;
                            ev.slot = v;
                            wb->evict_sync(this, (int32_t) ig, ev);
                        }
                        g.lru.slot_map[key / NE][key % NE] = -1;
                        g.lru.key_of[v] = -1;
                        f_evict++;
                    }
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
                int32_t v = -1;
                for (int32_t guard = 0; guard < g.lru.n_slots; ++guard) {
                    const int32_t c = g.lru.part_head[l.ip];
                    if (c < 0) {
                        break;
                    }
                    g.lru.touch(c);
                    if (!f_reserved[row][c] && !adm_lock[row][c]) {
                        v = c;
                        break;
                    }
                }
                if (v < 0) {
                    continue;
                }
                const int32_t key = g.lru.key_of[v];
                if (key >= 0) {
                    g.lru.slot_map[key / NE][key % NE] = -1;
                    g.lru.key_of[v] = -1;
                    f_evict++;
                }
                adm_lock[row][v] = 1;
                // fork: the banks of the partition, the slots are indexed from p.base
                for (size_t ipx = 0; ipx < l.experts.size(); ++ipx) {
                    const size_t es = l.experts[ipx]->nb[2];
                    if (adm_copy_list && n_list < adm_list_cap && es % 16 == 0) {
                        copy_entry & c = adm_list_host[n_list++];
                        c.src = (const void *) (uintptr_t) f_addr_host[((size_t) il*f_n_expert + e)*f_addr_stride + ipx]; // fork: 查 per-expert 地址表 (table lookup)
                        c.dst = (uint8_t *) p.banks[ipx]->data + (size_t) (v - p.base)*es;
                        c.n16 = (long long) (es/16);
                    } else {
                        // fork: 查 per-expert host 指针表 (table lookup)，查不到退回原来的算术
                        const uint8_t * h = host_expert(il, e, (int32_t) ipx);
                        ggml_backend_tensor_set_async(adm_backend, p.banks[ipx], h ? h : (const uint8_t *) l.experts[ipx]->data + (size_t) e*es, (size_t) (v - p.base)*es, es);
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
        rebuild_addr_table();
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

    bool is_resident(int32_t il) const {
        return il >= 0 && il < (int32_t) layers.size() && layers[il].resident;
    }

    bool has_resident() const {
        return std::any_of(groups.begin(), groups.end(), [](const group & g) { return g.resident; });
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        // fork: the copy has to be issued on the backend that owns the bank: the bank and the destination
        // of the copy must live in the same cuda context, a device to device copy across two contexts
        // is not allowed and silently produces garbage. the upload stream is a second instance of the
        // device, so the copies are skipped there and the experts are uploaded over pcie instead.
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

        // fork: the banks of the partition of the layer, the slot map holds the index inside the partition
        const group::part & p = g.parts[layers[b.il].ip];
        ggml_tensor * bank = p.banks[b.ip];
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
        evicts.clear();
        // fork: 排他式写回。本轮被需要的专家如果正在写回 -> L1 命中继续用，L2 的暂存作废（先于 plan()，
        // 这样 plan() 看到的链表里它已经回到尾部）；plan() 淘汰的专家必须先在 L2 落一份副本，L1 的 slot
        // 才能被下面的 H2D 覆盖 —— 淘汰路径的写回是同步的（DMA 读源必须先于覆盖完成）。
        if (wb) {
            wb->note_used(this, il, ids.data(), ids.size());
        }
        if (!g.lru.plan(il, l.ip, ids.data(), ids.size(), fills, n_hit, &evicts)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (wb) {
            for (const moe_cache_lru::evict & ev : evicts) {
                wb->evict_sync(this, l.ig, ev);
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

        // fork: 段内 LRU 的访问计数：同一份已经读回 host 的 ids，不引入任何新的同步。换区状态在外层，
        // impl 被 release_banks() 销毁也不会丢
        if (tier) {
            tier->note(il, ids.data(), ids.size());
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        // fork: into the banks of the partition of this layer
        const group::part & part = g.parts[l.ip];
        size_t bytes = 0;
        // fork: 排他式：换入 L1 的专家里，不在 host 的那些（L4）从 GGUF 读进 staging 再上传；在 host 的那些
        // 上传完就把 host 的落脚点作废（一个专家只有一份）。抢占的写回在 fills 之前已经做完（evict_sync），
        // 所以这里作废的落脚点不会被本轮的写回拿去当目标。
        const bool excl = wb != nullptr && wb->exclusive && owner != nullptr && owner->exclusive();
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = part.banks[ip];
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
            std::vector<moe_cache_lru::evict> pf_evicts;
            if (gn.lru.plan(il + 1, ln.ip, pf_ids.data(), pf_ids.size(), pf_fills, n_hit_pf, &pf_evicts) && !pf_fills.empty()) {
                // fork: prefetch 也会淘汰：排他式下同样要写回
                if (wb) {
                    for (const moe_cache_lru::evict & ev : pf_evicts) {
                        wb->evict_sync(this, ln.ig, ev);
                    }
                }
                for (size_t ip = 0; ip < ln.experts.size(); ++ip) {
                    const ggml_tensor * w    = ln.experts[ip];
                    ggml_tensor       * bank = pn.banks[ip];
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
// L1 的 slot 立刻从 LRU 链表里摘掉：host-side lookup 的 plan() 直接从 part_head 取最冷的 slot 淘汰，
// 没有 free pool 挡住它，不摘掉就会把正在被 DMA 读的源覆盖掉。摘掉之后 slot 仍然有效（key_of 不变），
// 本轮命中照常用。
void llama_moe_cache::wb_state::submit(impl * im, int32_t ig, int32_t il, int32_t e, int32_t s, int32_t l2, int32_t hslot) {
    impl::group & g = im->groups[(size_t) ig];
    const impl::layer & l = im->layers[(size_t) il];
    const impl::group::part & p = g.parts[(size_t) l.ip];
    // fork: 写回目标要么是一个复用的 host arena slot（hslot >= 0），要么是 L2 的预留空位（hslot < 0）
    const int32_t key = il*n_expert + e;
    size_t off = 0;
    GGML_ASSERT(s >= p.base && s < p.base + p.n_slots);
    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
        const size_t es = (size_t) l.experts[ip]->nb[2];
        GGML_ASSERT(ip < p.banks.size());
        // fork: 复用的 host slot 按 (slot, 张量) 查地址；L2 预留空位是 slot 内首尾相接的布局
        uint8_t * dst = hslot >= 0 ? (uint8_t *) (uintptr_t) slot_ptr_of(key, hslot, (int32_t) ip)
                                   : l2_base + (size_t) l2*slot_bytes + off;
        ggml_backend_tensor_get_async(wb_backend, p.banks[ip], dst, (size_t) (s - p.base)*es, es);
        off += es;
    }
    GGML_ASSERT(off <= slot_bytes);
    bytes += off;
    n_submit++;
    g.lru.unlink(s);
    pending.push_back({ ig, il, e, s, l2, hslot, false });
}

// fork: 一轮的开头（begin_forward）。等上一轮的写回 event，按事务语义收尾：
//   * 本轮被 L1 命中（aborted）-> L2 的暂存作废，slot 回空闲池，L1 slot 留在链表尾部（note_used 已处理）
//   * 没被需要 -> DMA 完成，L2 副本转正，L1 slot 才释放，回链表头部（下次 miss 优先取到它）
void llama_moe_cache::wb_state::begin_round(impl * im) {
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
    poll_l3();
    if (!pend_active || pending.empty()) {
        pend_active = false;
        return;
    }
    ggml_backend_event_synchronize(wb_event);
    for (const pend & p : pending) {
        moe_cache_lru & lru = im->groups[(size_t) p.ig].lru;
        const int32_t key = p.il*n_expert + p.e;
        if (p.aborted) {
            // 事务语义：本轮被 L1 命中 -> L1 的 slot 必须仍然有效（key_of 没被动过），L2 的暂存丢弃。
            // slot 到现在才回到链表尾部：写回期间它一直摘在链表外，plan() 取不到它，DMA 的源不会被覆盖。
            lru.relink_tail(p.s);
            if (p.hslot >= 0) {
                slot_release(key); // fork: 复用的 host slot 回到空闲栈（DMA 已完成，见上面的 event_synchronize）
            } else {
                l2_release(p.l2);
            }
            n_abort++;
            continue;
        }
        if (p.s >= 0 && p.s < lru.n_slots && lru.key_of[(size_t) p.s] == key) {
            lru.slot_map[(size_t) p.il][(size_t) p.e] = -1;
            lru.key_of[(size_t) p.s] = -1;
        }
        lru.relink_head(p.s);
        if (p.hslot >= 0) {
            // fork: 复用的 host arena slot 转正 —— 这个专家在 host 的落脚点就是它
            set_home_slot(key, p.hslot);
        } else if (p.l2 >= 0 && p.l2 < (int32_t) l2_owner.size()) {
            l2_owner[(size_t) p.l2] = key; // L2 的副本转正
            // fork: 排他式：L1 的 slot 已经释放，这个专家在 host 的落脚点就是 L2 的这个空位
            set_home(key, l2_base + (size_t) p.l2*slot_bytes, l2_pinned);
        }
        n_commit++;
    }
    pending.clear();
    pend_active = false;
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

// fork: plan() 淘汰了一个专家：排他式下必须先在 L2 落一份副本，L1 的 slot 才能被覆盖。
// 这条路径是同步的（同一个 slot 紧接着就要被 H2D 覆盖，DMA 必须先读完）。稳态下 L1 的 free slot 水位够用，
// 走不到这里；它只在 miss 超过 free slot 时触发。
void llama_moe_cache::wb_state::evict_sync(impl * im, int32_t ig, const moe_cache_lru::evict & ev) {
    if (wb_backend == nullptr) {
        return;
    }
    const int32_t key = ev.il*n_expert + ev.e;
    // fork: 优先复用 host arena 的空闲 slot（锁页：写回是 cudaMemcpyAsync D2H，目标是 pageable 会退化成
    // 同步拷贝）。只有它用完了才去要 L2 / L3 的预留空位 —— 预留空位只有 512 个，稳态下不够。
    const int32_t hslot = slot_alloc(key, /*want_pin =*/ true);
    int32_t l2 = -1;
    if (hslot < 0) {
        if (!l2_ensure()) {
            return;
        }
        l2 = l2_alloc();
        if (l2 < 0) {
            l2 = force_l3(-1);
        }
        if (l2 < 0) {
            // L2 / L3 都没有空位。包含式下 host 仍装全集（全集 slot 是权威副本），所以不会算错；
            // 排他式下这个专家只剩 L4（GGUF 文件），不是丢数据，只是下次要用它得从文件读。
            if (exclusive) {
                n_l4++;
            } else {
                n_lost++;
            }
            return;
        }
    }
    const impl::group & g = im->groups[(size_t) ig];
    const impl::layer & l = im->layers[(size_t) ev.il];
    const impl::group::part & p = g.parts[(size_t) l.ip];
    size_t off = 0;
    GGML_ASSERT(ev.slot >= p.base && ev.slot < p.base + p.n_slots);
    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
        const size_t es = (size_t) l.experts[ip]->nb[2];
        GGML_ASSERT(ip < p.banks.size());
        // fork: 复用的 host slot 按 (slot, 张量) 查地址；L2 预留空位是 slot 内首尾相接的布局
        uint8_t * dst = hslot >= 0 ? (uint8_t *) (uintptr_t) slot_ptr_of(key, hslot, (int32_t) ip)
                                   : l2_base + (size_t) l2*slot_bytes + off;
        ggml_backend_tensor_get_async(wb_backend, p.banks[ip], dst, (size_t) (ev.slot - p.base)*es, es);
        off += es;
    }
    ggml_backend_event_record(wb_event, wb_backend);
    ggml_backend_event_synchronize(wb_event);
    bytes += off;
    // fork: 排他式：L1 的 slot 马上被 H2D 覆盖，这个专家在 host 的落脚点就是写回的目标
    if (hslot >= 0) {
        set_home_slot(key, hslot);
    } else {
        l2_owner[(size_t) l2] = key;
        set_home(key, l2_base + (size_t) l2*slot_bytes, l2_pinned);
    }
    n_sync++;
}

// fork: 提交本轮的批量写回。写回量按 L1 free slot 的富余程度负反馈：pool 空了就多写回，pool 满（没人要）
// 就少写回 —— 写回是为了提前清空 slot，量应该跟 pool 的富余挂钩，不跟「这轮 miss 多少」挂钩。
void llama_moe_cache::wb_state::submit_round(impl * im) {
    if (!enabled || wb_backend == nullptr || im == nullptr) {
        return;
    }
    if (!l2_ensure()) {
        return;
    }
    int32_t n_free = 0;
    for (const impl::group & g : im->groups) {
        if (g.resident) {
            continue;
        }
        for (int32_t s = 0; s < g.lru.n_slots; ++s) {
            if (g.lru.key_of[(size_t) s] < 0) {
                n_free++;
            }
        }
    }
    // 水位 = R1：free slot 低于 R1 就补到 R1，高于 R1 说明没人要，不写回
    const int32_t want = std::min(r1, std::max(0, r1 - n_free));
    if (want <= 0) {
        return;
    }
    int32_t submitted = 0;
    bool l2_empty = false;
    std::vector<int32_t> skipped; // 本轮为了往下看而 touch 走的空 slot，结束时放回链表头部
    for (size_t ig = 0; ig < im->groups.size() && submitted < want && !l2_empty; ++ig) {
        impl::group & g = im->groups[ig];
        if (g.resident || g.n_slots == 0) {
            continue;
        }
        skipped.clear();
        // guard：touch 对「partition 链表里只有它一个」的 slot 是 no-op（prev = next = -1），不加计数会死循环
        for (int32_t guard = 0; guard < g.lru.n_slots && submitted < want && !l2_empty; ++guard) {
            bool any = false;
            for (size_t k = 0; k < g.parts.size() && submitted < want && !l2_empty; ++k) {
                const int32_t v = g.lru.part_head[k];
                if (v < 0) {
                    continue;
                }
                if (g.lru.key_of[(size_t) v] < 0) {
                    // 已经是空 slot：不用写回。touch 到尾部才能看到下一个候选，结束时放回头部（miss 优先取空 slot）
                    skipped.push_back(v);
                    g.lru.touch(v);
                    any = true;
                    continue;
                }
                const int32_t l2 = l2_alloc();
                if (l2 < 0) {
                    l2_empty = true; // L2 的预留空位用完了，本轮不再写回（积压留给下一轮）
                    break;
                }
                const int32_t key = g.lru.key_of[(size_t) v];
                // fork: 这里刻意不用 host arena slot。submit_round 是「提前清空 L1 slot」的主动写回，量由
                // free slot 水位定（稳态下 L1 满 -> 每轮 r1 = 64 个）。原来它受 L2 预留 256 个的限制很快
                // 就停下来；给了它 3379 个 slot 之后写回永不停止，每轮 64 x 1.82 MiB 的 D2H 在
                // begin_round 的 event 同步里挡住 decode（实测 65.3 -> 31.8 t/s）。slot 复用只给「必须写回」
                // 的两条路径：evict_sync（L1 淘汰，fetch 与 host-side 两条路径都走）和 flush_all（banks 消失）。
                submit(im, (int32_t) ig, key / n_expert, key % n_expert, v, l2, -1);
                submitted++;
                any = true;
            }
            if (!any) {
                break;
            }
        }
        for (int32_t v : skipped) {
            g.lru.unlink(v);
            g.lru.relink_head(v);
        }
    }
    if (submitted > 0) {
        ggml_backend_event_record(wb_event, wb_backend);
        pend_active = true;
        rounds_with_wb++;
    }

    // fork: L2 满了 -> 把 L2 里最冷的一个已转正副本交给 worker，memcpy 到 L3 的预留空位（182 us/专家，
    // 不挡 decode）。拷贝完成前 L2 的那个 slot 标记 -2（在途），apply 在下一轮开头的 poll_l3()。
    // L3 也满了 -> l3_alloc 丢最早进入 L3 的那个专家到 L4（free + 计数归零）。
    if ((int32_t) l2_free.size() < r2/2) {
        int32_t l2 = -1;
        for (int32_t i = 0; i < (int32_t) l2_owner.size(); ++i) {
            if (l2_owner[(size_t) i] >= 0) {
                l2 = i;
                break;
            }
        }
        if (l2 >= 0) {
            const int32_t l3 = l3_alloc(l2_owner[(size_t) l2]);
            if (l3 >= 0) {
                l2_owner[(size_t) l2] = -2; // 在途：worker 正在读它
                if (!l3_busy.empty()) {
                    l3_busy[(size_t) l3] = 1; // 在途：worker 正在写它，排他式下不能被丢到 L4
                }
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    jobs.push_back({ l2, l3 });
                }
                cv_work.notify_one();
            }
        }
    }
}

// fork: banks 没了（release_banks / resize 重建）。包含式：pending 作废、L2 / L3 的副本一起丢弃（host 的全集
// slot 才是权威副本）。排他式：L2 / L3 的副本是这些专家在 host 的唯一副本，绝不能丢 —— pending 的写回等 event
// 完成后转正（host 落脚点指向 L2 的副本）；im 非空时把转正专家的 L1 映射清掉（一个专家只有一份）。
void llama_moe_cache::wb_state::abort_all(impl * im) {
    if (pend_active && wb_event) {
        ggml_backend_event_synchronize(wb_event);
    }
    for (const pend & p : pending) {
        if (!exclusive) {
            l2_release(p.l2);
            continue;
        }
        const int32_t key = p.il*n_expert + p.e;
        if (p.aborted) {
            if (p.hslot >= 0) {
                slot_release(key);
            } else {
                l2_release(p.l2);
            }
            n_abort++;
            continue;
        }
        if (p.hslot >= 0) {
            set_home_slot(key, p.hslot);
        } else {
            if (p.l2 < 0 || p.l2 >= (int32_t) l2_owner.size()) {
                continue;
            }
            l2_owner[(size_t) p.l2] = key;
            set_home(key, l2_base + (size_t) p.l2*slot_bytes, l2_pinned);
        }
        if (im != nullptr && p.ig >= 0 && p.ig < (int32_t) im->groups.size()) {
            moe_cache_lru & lru = im->groups[(size_t) p.ig].lru;
            if (p.s >= 0 && p.s < lru.n_slots && lru.key_of[(size_t) p.s] == key) {
                lru.slot_map[(size_t) p.il][(size_t) p.e] = -1;
                lru.key_of[(size_t) p.s] = -1;
            }
        }
        n_commit++;
    }
    pending.clear();
    pend_active = false;
    if (exclusive) {
        return;
    }
    // 已转正的 L2 副本和 L3 里的副本同样作废：它们的来源（L1 的 slot）已经随 banks 消失。
    // 包含式下 host 仍装全集，L2 的全集 slot 才是权威副本。
    for (int32_t i = 0; i < (int32_t) l2_owner.size(); ++i) {
        if (l2_owner[(size_t) i] >= 0) {
            l2_release(i);
        }
    }
    for (int32_t i = 0; i < (int32_t) l3_owner.size(); ++i) {
        if (l3_owner[(size_t) i] >= 0) {
            l3_owner[(size_t) i] = -1;
            l3_free.push_back(i);
        }
    }
    l3_order.clear();
    l3_head = 0;
}

// fork: 排他式：banks 即将消失（prefill 的 release_banks / resize 重建）之前，把 L1 的全部专家写回 L2 / L3。
// L2 / L3 的空位装得下多少就写回多少，装不下的直接算 L4 —— L4 是 GGUF 文件，全集永远在，不会丢数据；
// 硬要「全部写回」的话，L2 -> L3 的 memcpy 与 L3 -> L4 的丢弃会把刚写进去的副本又推掉，纯属白搬。
void llama_moe_cache::wb_state::flush_all(impl * im) {
    if (!enabled || !exclusive || im == nullptr || wb_backend == nullptr) {
        return;
    }
    // 预取换入 L1 的专家占着的预留空位：banks 即将消失，调用方已经同步过上传 stream，这里再同步一次保险，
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
    if (!l2_ensure()) {
        return;
    }
    int32_t n_wb   = 0;
    int32_t n_drop = 0;
    for (size_t ig = 0; ig < im->groups.size(); ++ig) {
        impl::group & g = im->groups[ig];
        if (g.resident || g.n_slots == 0) {
            continue;
        }
        for (int32_t s = 0; s < g.lru.n_slots; ++s) {
            const int32_t key = g.lru.key_of[(size_t) s];
            if (key < 0 || g.lru.pinned[(size_t) s]) {
                continue;
            }
            // fork: 优先复用 host arena 的空闲 slot。删掉原来的 `if (!l3_has_room())` 前置检查：
            // L3 满时 l3_alloc() 自己会挤掉 FIFO 最早的那个专家（那个专家回 L4），前置检查把它挡在门外
            // 等于绕过「挤掉最早」这条逻辑、L3 一满就全部丢 L4。
            const int32_t hslot = slot_alloc(key, /*want_pin =*/ true);
            int32_t l2 = -1;
            if (hslot < 0) {
                l2 = l2_alloc();
                if (l2 < 0) {
                    // L2 的空位用完了：先把在途的写回收尾（转正），force_l3 才有已转正的 L2 空位可以往 L3 推
                    settle(im);
                    l2 = force_l3(key);
                    if (l2 < 0) {
                        n_drop++;
                        n_l4++;
                        continue;
                    }
                }
            }
            submit(im, (int32_t) ig, key / n_expert, key % n_expert, s, l2, hslot);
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
    LLAMA_LOG_WARN("moe write-back: flush before the banks go away: %d expert(s) written back to L2/L3, "
                   "%d dropped to L4 (the GGUF file has them)\n", n_wb, n_drop);
}

void llama_moe_cache::wb_state::log_stats() const {
    if (!enabled || n_round == 0) {
        return;
    }
    if (n_flush > 0) {
        LLAMA_LOG_WARN("moe write-back: %llu flush(es) before the banks went away: %llu expert(s) written back to L2/L3, "
                       "%llu dropped to L4\n", (unsigned long long) n_flush, (unsigned long long) n_flush_wb,
                (unsigned long long) n_flush_l4);
    }
    LLAMA_LOG_WARN("moe write-back: %llu rounds (%llu with a batch), submitted %llu, committed %llu, aborted by an L1 hit %llu, "
                   "sync evictions %llu, L2->L3 %llu, L3->L4 %llu, lost %llu, %.2f MiB (%.1f experts per round, %.1f MiB per round)\n",
            (unsigned long long) n_round, (unsigned long long) rounds_with_wb,
            (unsigned long long) n_submit, (unsigned long long) n_commit, (unsigned long long) n_abort,
            (unsigned long long) n_sync, (unsigned long long) n_l3, (unsigned long long) n_l4, (unsigned long long) n_lost,
            bytes/1048576.0, (double) n_submit/std::max<uint64_t>(1, n_round), bytes/1048576.0/std::max<uint64_t>(1, n_round));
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
static size_t g_moe_resident_bytes = 0;

// fork: L2 预留的全局量与释放函数定义在下面（要用到 slot 表的类型），这里是前置声明。
// MSVC 下命名空间作用域的 static 变量只能有一处定义，所以定义放在这里。
static size_t g_moe_l2_reserve_bytes = 0; // 本次加载划给 L2 预留的字节数
static void llama_moe_expert_l2_reserve_release_all();

void llama_moe_expert_host_set_budget(size_t bytes) {
    g_moe_pin_budget     = bytes;
    g_moe_pinned_bytes   = 0;
    g_moe_log_pinned     = 0;
    g_moe_log_pageable   = 0;
    g_moe_resident_bytes = 0;
    // fork: -fit 的 memory-fit 预演与真实加载是两次 llama_model_load，两次分配的张量指针不同：
    // 上一次登记的 slot 表必须清掉，否则预演留下的悬空指针会被当成真实 slot。
    llama_moe_expert_slots_reset();
    // 同理：上一次加载留下的、没被 moe cache take 走的 L2 预留要放掉，否则这次加载会叠一块。
    llama_moe_expert_l2_reserve_release_all();
    g_moe_l2_reserve_bytes = 0;
}

void llama_moe_expert_host_add_pinned(size_t bytes) {
    g_moe_log_pinned += bytes;
}

void llama_moe_expert_host_add_resident(size_t bytes) {
    g_moe_resident_bytes += bytes;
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
// g_moe_l2_reserve_bytes 的定义在上面（set_budget 之前）
// 按 model 指针登记：一次加载一块。moe cache 构造时按自己的 model 指针 take 走。
static std::unordered_map<const void *, ggml_backend_buffer_t> g_moe_l2_reserve_bufs;
static std::unordered_map<const void *, int32_t>               g_moe_l2_reserve_slots;

// fork: 排他式的加载期分级（见 llama_moe_expert_slots_plan）。只在加载期用，moe cache 构造时读走结果。
//   L1 = banks（显存）：计划内的专家不读进 host，等 banks 换入
//   L2 = 锁页 arena 段：按热度顺序的前 n_arena 个 host 专家
//   L3 = pageable 段：其余的 host 专家
//   L4 = GGUF 文件：L1 计划内的专家（加载期），以及运行时 L2 / L3 都装不下的淘汰专家
struct moe_tier_plan {
    bool    on       = false;
    int32_t n_layer  = 0;       // 模型层数（热度文件的行数）
    int32_t n_expert = 0;
    size_t  l1_bytes = 0;       // L1（banks）的预算
    std::vector<int32_t> il;    // [n_host_layer] 层号
    std::vector<int32_t> n1;    // [n_host_layer] 每层计划进 L1 的专家数
    std::vector<int32_t> order; // [n_host_layer*n_expert] 每层按热度降序的专家编号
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

// fork: 读 2b 落盘的热度文件（MOELRU01：magic + n_layer / n_expert + 每层 n_arena 指纹 + n_layer*n_expert 个
// uint32 累计选中次数）。指纹只校验 n_expert 与「文件里的层数覆盖了这次加载的 host 层」：
//   * 排他式下每层的 arena 大小由本次的预算决定，n_arena 不再是布局的一部分；
//   * 落盘用的是 model.layers.size()（含 MTP 层），与 hparams.n_layer() 可能差 1，所以不要求层数相等，
//     只要求文件里的层数 > 最大的 host 层号。raw 按文件自己的层数分配，调用方按 (层号, 专家号) 索引。
static bool moe_load_heat_file(const char * path, int32_t n_expert, int32_t max_il, std::vector<uint32_t> & raw) {
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        LLAMA_LOG_WARN("moe tier plan: no heat file %s, the experts go to the tiers by index order\n", path);
        return false;
    }
    char     magic[8] = { 0 };
    uint32_t hdr[2]   = { 0, 0 };
    const bool hdr_ok = fread(magic, 1, sizeof(magic), f) == sizeof(magic) &&
                        memcmp(magic, "MOELRU01", 8) == 0 &&
                        fread(hdr, sizeof(uint32_t), 2, f) == 2;
    if (!hdr_ok || (int32_t) hdr[1] != n_expert || (int32_t) hdr[0] <= max_il) {
        fclose(f);
        LLAMA_LOG_WARN("moe tier plan: the heat file %s does not match this model (%u x %u, want more than %d layers x %d experts), "
                       "the experts go to the tiers by index order\n", path, hdr[0], hdr[1], max_il, n_expert);
        return false;
    }
    const size_t fn = (size_t) hdr[0];
    std::vector<uint32_t> na(fn);
    raw.assign(fn*(size_t) n_expert, 0);
    const bool ok = fread(na.data(), sizeof(uint32_t), na.size(), f) == na.size() &&
                    fread(raw.data(), sizeof(uint32_t), raw.size(), f) == raw.size();
    fclose(f);
    if (!ok) {
        LLAMA_LOG_WARN("moe tier plan: the heat file %s is truncated, the experts go to the tiers by index order\n", path);
        raw.clear();
        return false;
    }
    return true;
}

// fork: 专家张量在 GGUF 文件里的位置（排他式的 L4 读入用）。loader 在 load_all_data 里登记。
struct moe_expert_src {
    std::string path;
    size_t      offs = 0;
};
static std::unordered_map<const ggml_tensor *, moe_expert_src> g_moe_expert_src;

void llama_moe_expert_slots_plan(size_t arena_bytes, int32_t n_host_layer, size_t host_total_bytes, size_t expert_bytes_max,
                                 const llama_moe_expert_layer_info * layers, size_t n_layers, size_t l1_bytes, int32_t n_layer_model) {
    g_moe_arena_bytes   = arena_bytes;
    g_moe_arena_layers  = n_host_layer > 0 ? n_host_layer : 1;
    g_moe_host_total_bytes = host_total_bytes;
    g_moe_expert_bytes_min = 0;
    g_moe_expert_bytes_max = 0;
    g_moe_arena_experts = 0;
    g_moe_page_experts  = 0;
    g_moe_arena_min     = -1;
    g_moe_arena_max     = 0;
    // 专家 arena 的预算 = 锁页预算 - L2 预留（预算 = 0 时锁页预算就是全部 host 专家字节）。
    const size_t total = arena_bytes > 0 ? arena_bytes : host_total_bytes;
    g_moe_arena_capped      = arena_bytes > 0 || g_moe_l2_reserve_bytes > 0;
    g_moe_arena_left        = total > g_moe_l2_reserve_bytes ? total - g_moe_l2_reserve_bytes : 0;
    g_moe_arena_left_layers = g_moe_arena_layers;

    // fork: 排他式的加载期分级。l1_bytes = 0（没有给 banks 预算 / LLAMA_MOE_EXCL=0）时什么都不做，
    // 布局与 2a/2b 的包含式完全一致。
    g_moe_tier = moe_tier_plan();
    if (l1_bytes == 0 || layers == nullptr || n_layers == 0 || host_total_bytes == 0 || n_layer_model <= 0) {
        return;
    }
    const int32_t n_expert = layers[0].n_expert;
    if (n_expert <= 1) {
        return;
    }
    // 热度文件：没有文件 / 文件对不上就按专家编号顺序（均匀分配的退化形式）
    std::vector<uint32_t> heat;
    bool have_heat = false;
    if (const char * hf = getenv("LLAMA_MOE_LRU_HEAT_FILE")) {
        int32_t max_il = 0;
        for (size_t i = 0; i < n_layers; ++i) {
            max_il = std::max(max_il, layers[i].il);
        }
        have_heat = moe_load_heat_file(hf, n_expert, max_il, heat);
    }
    g_moe_tier.on       = true;
    g_moe_tier.n_layer  = n_layer_model;
    g_moe_tier.n_expert = n_expert;
    g_moe_tier.l1_bytes = l1_bytes;
    g_moe_tier.il.resize(n_layers);
    g_moe_tier.n1.assign(n_layers, 0);
    g_moe_tier.order.resize(n_layers*(size_t) n_expert);
    // L1 的预算按「每层同一个比例」分：banks 的 slot 是同一 partition 的各层共享的一个池（见 impl 的
    // group/part），各层热度分布接近（实测 31 层各占 2.9%..3.7%），所以按比例估每层能占多少 slot。
    const double frac = (double) l1_bytes/(double) host_total_bytes;
    int64_t n1_total = 0;
    for (size_t i = 0; i < n_layers; ++i) {
        g_moe_tier.il[i] = layers[i].il;
        int32_t * ord = &g_moe_tier.order[i*(size_t) n_expert];
        for (int32_t e = 0; e < n_expert; ++e) {
            ord[e] = e;
        }
        if (have_heat) {
            // 热度降序；同热度按专家编号升序（stable_sort + 初始升序），保证跨进程结果一致
            const size_t base = (size_t) layers[i].il*(size_t) n_expert;
            std::stable_sort(ord, ord + n_expert, [&](int32_t a, int32_t b) {
                return heat[base + (size_t) a] > heat[base + (size_t) b];
            });
        }
        // 至少留一个专家在 host：全层都不在 host 的话 tensor->data 没有可指的 slot
        const int32_t n1 = std::max(0, std::min((int32_t) std::floor(frac*(double) n_expert), n_expert - 1));
        g_moe_tier.n1[i] = n1;
        n1_total += n1;
    }
    LLAMA_LOG_WARN("%s: exclusive layout: the banks (L1) get %.2f GiB of the %.2f GiB of host experts (%.1f%%): "
                   "%zu host layers x %d experts, %lld expert(s) stay in L4 (GGUF only) and are not loaded into host memory, "
                   "the other %lld go to L2 (page-locked) / L3 (pageable) by %s\n",
            __func__, l1_bytes/1073741824.0, host_total_bytes/1073741824.0, 100.0*frac, n_layers, n_expert,
            (long long) n1_total, (long long) ((int64_t) n_layers*n_expert - n1_total),
            have_heat ? "the heat file" : "expert index order (no heat file)");
}

// fork: L2 预留要多少字节。写回关闭（LLAMA_MOE_WB=0）、显式不要锁页（LLAMA_MOE_WB_PIN=0）或 R2 = 0 时
// 返回 0（不预留，专家 arena 拿全部预算）。R2 的默认值与 init_wb 里的一致（256）。
size_t llama_moe_expert_l2_reserve_plan(size_t expert_bytes_max, bool force) {
    g_moe_l2_reserve_bytes = 0;
    if (expert_bytes_max == 0) {
        return 0;
    }
    // fork: 排他式下 host 不装全集，L1 淘汰的专家必须先在 L2 落一份副本，所以写回不能被关掉（force）。
    if (!force) {
        const char * wb_env = getenv("LLAMA_MOE_WB");
        if (wb_env != nullptr && atoi(wb_env) == 0) {
            return 0;
        }
        // LLAMA_MOE_WB_PIN=0 退回 pageable 的延迟分配（写回会挡 decode，仅用于对照）
        const char * pin_env = getenv("LLAMA_MOE_WB_PIN");
        if (pin_env != nullptr && atoi(pin_env) == 0) {
            return 0;
        }
    }
    int32_t r2 = 256;
    if (const char * s = getenv("LLAMA_MOE_WB_R2")) {
        r2 = std::max(0, atoi(s));
    }
    if (r2 <= 0) {
        return 0;
    }
    g_moe_l2_reserve_bytes = (size_t) r2*expert_bytes_max;
    return g_moe_l2_reserve_bytes;
}

// fork: 真正分配 L2 预留（cudaMallocHost）。在所有专家层分配之前调用：此时锁页配额还是空的，
// 而专家 arena 随后会少分配同样多的字节，所以总量与之前实测能成功的配置相同。
ggml_backend_buffer_t llama_moe_expert_l2_reserve_alloc(const void * owner, size_t bytes, int32_t n_slots) {
    if (owner == nullptr || bytes == 0) {
        return nullptr;
    }
    ggml_backend_buffer_type_t pinned = llama_moe_pinned_host_buffer_type();
    if (pinned == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(pinned, bytes);
    if (buf == nullptr) {
        return nullptr;
    }
    g_moe_l2_reserve_bufs[owner]  = buf;
    g_moe_l2_reserve_slots[owner] = n_slots;
    // 不计入 g_moe_log_pinned：那是 host 专家权重的账（一个专家一份），L2 预留是写回副本的落点，
    // 单独一行报告，否则 host weights 的 page-locked + pageable 会虚增 498 MiB。
    LLAMA_LOG_WARN("%s: the write-back L2 reserve: %d slots x %.2f MiB = %.2f MiB page-locked (cudaMallocHost), "
                   "carved out of the --moe-pin-mib budget\n",
            __func__, n_slots, bytes/(double) std::max<int32_t>(1, n_slots)/1048576.0, bytes/1048576.0);
    return buf;
}

// fork: moe cache 取走属于自己那次加载的 L2 预留 buffer（所有权转移，调用方负责释放）。
ggml_backend_buffer_t llama_moe_expert_l2_reserve_take(const void * owner, int32_t * n_slots) {
    const auto it = g_moe_l2_reserve_bufs.find(owner);
    if (it == g_moe_l2_reserve_bufs.end()) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = it->second;
    g_moe_l2_reserve_bufs.erase(it);
    if (n_slots != nullptr) {
        const auto is = g_moe_l2_reserve_slots.find(owner);
        *n_slots = is == g_moe_l2_reserve_slots.end() ? 0 : is->second;
    }
    g_moe_l2_reserve_slots.erase(owner);
    return buf;
}

// fork: 释放没有被 take 走的 L2 预留（no_alloc 预演、或那个 model 根本没有建 moe cache）。
static void llama_moe_expert_l2_reserve_release_all() {
    for (auto & [owner, buf] : g_moe_l2_reserve_bufs) {
        GGML_UNUSED(owner);
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
        }
    }
    g_moe_l2_reserve_bufs.clear();
    g_moe_l2_reserve_slots.clear();
}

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
    const int64_t n1     = tier_i >= 0 ? g_moe_tier.n1[(size_t) tier_i] : 0;
    const int64_t n_host = n_expert - n1;

    int64_t n_arena = n_host;
    // fork: 锁页预算在专家 arena 与写回的 L2 预留之间划分 —— L2 预留先划走，剩下的给 arena。
    // 预算 = 0（不限）时的隐含预算是全部 host 专家字节，L2 预留同样从里面扣，总量守恒不扩容。
    // 每层按「剩余预算 / 剩余层数」均分，余量滚到后面的层。
    if (g_moe_arena_capped && g_moe_arena_left_layers > 0) {
        const size_t layer_budget = g_moe_arena_left/(size_t) g_moe_arena_left_layers;
        n_arena = (int64_t) std::min<size_t>((size_t) n_host, layer_budget/leb);
        const size_t used = (size_t) n_arena*leb;
        g_moe_arena_left        = g_moe_arena_left > used ? g_moe_arena_left - used : 0;
        g_moe_arena_left_layers--;
    }
    const int64_t n_page = n_host - n_arena;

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
            for (int64_t i = 0; i < n_host; ++i) {
                const int64_t e = order[n1 + i];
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
        p_off += (size_t) (std::min(n_host, ne2) - std::min(n_arena, ne2))*es;

        t->buffer = n_arena > 0 ? res.arena : res.pageable;
        t->data   = (void *) (n_arena > 0 ? aw : pw);
        g_moe_slots[t] = std::move(st);
    }

    LLAMA_LOG_INFO("%s: layer %2d: %lld experts, %lld in the page-locked arena (%.2f MiB at %p), %lld pageable (%.2f MiB at %p)%s\n",
            __func__, il, (long long) n_expert, (long long) n_arena, (double) n_arena*leb/1048576.0, (void *) abase,
            (long long) n_page, (double) n_page*leb/1048576.0, (void *) pbase,
            tier_i >= 0 ? format(", %lld left in L4 for the banks (not loaded)", (long long) n1).c_str() : "");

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
    if (g_moe_log_pinned == 0 && g_moe_log_pageable == 0 && g_moe_resident_bytes == 0) {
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
    // 口径：host weights 是所有走 host 的权重，即 LLAMA_MOE_PRIVATE_EXPERTS=N>0 的前 N 层专家
    // （env unset / 0 时专家按正常 buft 选择，一个字节都不进这里）；register 的实际结果见
    // pin_host_experts_for_model 的日志。
    LLAMA_LOG_WARN("%s: host weights: page-locked %.2f GiB, pageable %.2f GiB | "
                   "VRAM-resident experts %.2f GiB | --moe-pin-mib arena = %s\n",
            __func__, g_moe_log_pinned/GiB, g_moe_log_pageable/GiB, g_moe_resident_bytes/GiB, budget);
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

static bool llama_moe_cache_resident_configured() {
    const char * res_env = getenv("LLAMA_MOE_RESIDENT");
    if (res_env && atoi(res_env) == 0) {
        return false;
    }
    const char * res_mib = getenv("LLAMA_MOE_RESIDENT_MIB");
    return (res_env && atoi(res_env) > 0) || (res_mib && atoll(res_mib) > 0);
}

static bool llama_moe_cache_resident_released() {
    const char * rel = getenv("LLAMA_MOE_RESIDENT_RELEASE");
    return rel == nullptr || atoi(rel) != 0;
}

llama_moe_cache::llama_moe_cache(const llama_model & model, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, std::vector<pinned_range> * pinned_in, bool resident) :
    model(&model), backends(backends), bufts(bufts), size_bytes(size) {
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
            // fork: 该层的专家是否在 host。-ncmoe 之外的层专家常驻 GPU，prefill 也不走 staging ring，
            // 不占锁页内存；日志里按「全部层」和「host 专家层」两个口径分别给出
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
        // cache: the prefill streams the experts through the staging ring and never reads the banks)
        pinned_ref = pinned_in;
    } else {
        if (!model.hparams.no_alloc && (fetch_want || pin_want)) {
            const int64_t t_pin_us = ggml_time_us();
            pin_host_experts_for_model(model, backends, pinned.ranges);
            LLAMA_LOG_INFO("%s: the host experts are page-locked in %.2f ms\n", __func__, (ggml_time_us() - t_pin_us)/1000.0);
        }
        pinned_ref = &pinned.ranges;
    }
    // fork: the per-expert host pointer table lives in the outer class: the prefill releases the banks
    //   (moe_cache_resize(0) in llama_context) and destroys the impl, and that is exactly when the staging
    //   ring reads the host experts through this table.
    init_host_ptr(model);
    init_tier(model);
    init_slots(model); // fork: 必须在 init_wb 之前（wb_state 拿这张表的指针），且在 excl_reconcile 之前
    init_wb(model);

    const bool want_res = resident && llama_moe_cache_resident_configured();
    if (size > 0 || want_res) {
        pimpl.reset(new impl(model, backends, bufts, size, *pinned_ref, want_res, heat.get(), &host_ptr, host_ptr_stride, host_n_expert, &host_arena, tier.get(), wb.get()));
        pimpl->set_owner(this);
        if (pimpl->groups.empty()) {
            pimpl.reset();
            size_bytes = 0;
            resident_active = false;
        } else {
            resident_active = pimpl->has_resident();
            excl_reconcile();
        }
    }
}

// fork: the page-locking of the host experts is done by the context, not by the cache: the prefill
// streams the experts through the staging ring (FSDP/ZeRO-3 style) and never reads the cache banks,
// so the experts must be page-locked even when there is no cache at all (--moe-cache-mib 0). the pin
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
    // 只覆盖专家在 host 的层：-ncmoe 之外的层专家常驻 GPU，不走 staging ring，也不占锁页内存。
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

void llama_moe_cache::release_banks() {
    // fork: 排他式：L1 的内容必须先写回 L2 / L3（装不下的算 L4 = GGUF 文件），否则这些专家在 host 里没有副本
    if (wb && wb->enabled && wb->exclusive && pimpl) {
        wb->flush_all(pimpl.get());
    }
    // fork: banks 没了，L1 的 slot 连同内容一起消失：pending 的写回全部作废（等 event 再丢弃）；
    // 排他式下 wb_abort_all 只收尾 pending（转正），L2 / L3 的副本是唯一副本，绝不丢弃
    wb_abort_all();
    if (pimpl) {
        LLAMA_LOG_INFO("%s: releasing the MoE cache banks (%.2f MiB%s)\n", __func__, size_bytes/1024.0/1024.0,
                resident_active ? " + resident" : "");
        pimpl.reset();
    }
    size_bytes = 0;
    resident_active = false;
}

size_t llama_moe_cache::size() const {
    return size_bytes;
}

bool llama_moe_cache::resize(size_t size, bool resident) {
    const bool want_res = resident && llama_moe_cache_resident_configured();
    if (size == 0 && !want_res) {
        release_banks();
        return true;
    }
    if (pimpl && size == size_bytes && want_res == resident_active) {
        return true;
    }

    LLAMA_LOG_INFO("%s: rebuilding the banks: %.2f MiB (res=%d) -> %.2f MiB (res=%d)\n", __func__,
            size_bytes/1024.0/1024.0, resident_active ? 1 : 0, size/1024.0/1024.0, want_res ? 1 : 0);

    const size_t prev = size_bytes;
    const bool   prev_res = resident_active;
    // fork: 排他式：L1 即将消失，先把它的内容写回 L2 / L3（装不下的算 L4）
    if (wb && wb->enabled && wb->exclusive && pimpl) {
        wb->flush_all(pimpl.get());
    }
    wb_abort_all();   // fork: L1 即将消失，pending 的写回全部作废
    pimpl.reset(); // the banks go back to the device before the new ones are allocated
    resident_active = false;

    try {
        pimpl.reset(new impl(*model, backends, bufts, size, *pinned_ref, want_res, heat.get(), &host_ptr, host_ptr_stride, host_n_expert, &host_arena, tier.get(), wb.get()));
        pimpl->set_owner(this);
        if (pimpl->groups.empty()) {
            pimpl.reset();
            size_bytes = 0;
            resident_active = false;
        } else {
            size_bytes = size;
            resident_active = pimpl->has_resident();
            excl_reconcile();
        }
        return true;
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("%s: cannot build the banks with %.2f MiB: %s\n", __func__, size/1024.0/1024.0, err.what());
    }

    if ((prev == 0 && !prev_res) || (prev == size && prev_res == want_res)) {
        size_bytes = 0;
        resident_active = false;
        return false;
    }

    try {
        pimpl.reset(new impl(*model, backends, bufts, prev, *pinned_ref, prev_res, heat.get(), &host_ptr, host_ptr_stride, host_n_expert, &host_arena, tier.get(), wb.get()));
        pimpl->set_owner(this);
        if (pimpl->groups.empty()) {
            pimpl.reset();
            size_bytes = 0;
            resident_active = false;
        } else {
            size_bytes = prev;
            resident_active = pimpl->has_resident();
        }
        return true;
    } catch (const std::exception & err) {
        LLAMA_LOG_WARN("%s: cannot restore the banks of %.2f MiB either: %s\n", __func__, prev/1024.0/1024.0, err.what());
    }
    size_bytes = 0;
    resident_active = false;
    return false;
}

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl ? pimpl->backend(il) : nullptr;
}

ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl ? pimpl->get_slot_map(il, n_tokens, n_expert_used) : nullptr;
}

bool llama_moe_cache::is_resident(int32_t il) const {
    return pimpl ? pimpl->is_resident(il) : false;
}

bool llama_moe_cache::has_resident() const {
    return pimpl ? pimpl->has_resident() : false;
}

bool llama_moe_cache::resident_configured() const {
    return llama_moe_cache_resident_configured();
}

bool llama_moe_cache::resident_released() const {
    return llama_moe_cache_resident_released();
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
    if (wb && wb->enabled && pimpl) {
        wb->begin_round(pimpl.get());
        wb->submit_round(pimpl.get());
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
    plan_n_expert  = g_moe_tier.n_expert;
    host_pinned_bytes   = g_moe_log_pinned;
    host_pageable_bytes = g_moe_log_pageable;
    host_ptr_stride = 0;
    for (size_t il = 0; il < model.layers.size(); ++il) {
        host_ptr_stride = std::max(host_ptr_stride, (int32_t) llama_moe_cache_layer_experts(model.layers[il]).size());
    }
    host_n_expert = (int32_t) model.hparams.n_expert;
    if (host_ptr_stride <= 0 || host_n_expert <= 0) {
        return;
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

// fork: 排他式：banks 建好之后与加载期的预排对账。加载发生在 moe cache 构造之前，banks 的实际大小
// = min(空闲显存 - margin, --moe-cache-mib-max) 要等第一次 decode 的 moe_cache_fit_to_free() 才知道，
// 所以加载期只能按上限预排。预排进 L1 的专家比实际建出来的 slot 多时，多出来的那部分既不在 host 也不在
// banks，每次访问都要从 GGUF 读；这里把它们补读进一块 host 内存（late 区），让 host 恰好等于「全集 - L1」。
// 只做一次：之后的 banks 重建（prefill 释放再 fit）不再改变 host 的布局。
// late 区用 pageable 内存：锁页配额已经被 arena 与 L2 预留吃掉，cudaMallocHost 失败是 GGML_ABORT，不能赌。
void llama_moe_cache::excl_reconcile() {
    if (!excl || reconciled || pimpl == nullptr || model == nullptr || plan_n1.empty()) {
        return;
    }
    int64_t n_slots = 0;
    for (const impl::group & g : pimpl->groups) {
        if (!g.resident) {
            n_slots += g.n_slots;
        }
    }
    if (n_slots <= 0) {
        return; // 动态 banks 还没建出来（只有常驻层 / 预算为 0），等真正建出来再对账
    }
    reconciled = true;
    int64_t planned = 0;
    for (size_t i = 0; i < plan_n1.size(); ++i) {
        planned += plan_n1[i];
    }
    if (planned <= 0 || n_slots >= planned) {
        LLAMA_LOG_WARN("moe exclusive: the banks have %lld slot(s), the load planned %lld for L1: no reconciliation needed\n",
                (long long) n_slots, (long long) planned);
        return;
    }
    const int64_t excess    = planned - n_slots;
    const int32_t n_expert  = plan_n_expert;
    const size_t  n_layers  = plan_n1.size();
    // 每层按比例把预排里最冷的那些专家降到 host（已经在 host 的 —— 上一个 flush 写回 L2 / L3 的 —— 不用再读）
    std::vector<std::vector<int32_t>> to_read(n_layers);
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
        LLAMA_LOG_WARN("moe exclusive: the banks have %lld slot(s), the load planned %lld for L1, nothing left in L4 to move\n",
                (long long) n_slots, (long long) planned);
        return;
    }
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_private_type(), late_bytes);
    if (buf == nullptr) {
        LLAMA_LOG_ERROR("%s: cannot allocate %.2f GiB for the late host region, %lld expert(s) stay in L4\n",
                __func__, late_bytes/1073741824.0, (long long) n_late);
        return;
    }
    late_buf = buf;
    uint8_t * p = (uint8_t *) ggml_backend_buffer_get_base(buf);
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
                host_arena[k] = 0; // late 区是 pageable 的（L3）
            }
        }
        p += to_read[i].size()*leb;
    }
    host_pageable_bytes += late_bytes;
    LLAMA_LOG_WARN("moe exclusive: reconciled with the banks: %lld slot(s) built, %lld planned for L1: %lld expert(s) moved "
                   "from L4 into a late pageable host region (%.2f GiB read from the GGUF in %.2f s): "
                   "host weights now page-locked %.2f GiB, pageable %.2f GiB\n",
            (long long) n_slots, (long long) planned, (long long) n_late, late_bytes/1073741824.0,
            (ggml_time_us() - t0)/1e6, host_pinned_bytes/1073741824.0, host_pageable_bytes/1073741824.0);
}

// fork: 初始化段内 LRU 的状态（见 tier_lru 的说明）。只有「该层全部专家张量都在 loader 登记的 slot 表里、
// 且 arena 段既非空也非满」的层参与换区：全在 arena 或全在 pageable 时没有可交换的对。
// n_expert 超过 LLAMA_MOE_MAX_SEGS 的模型不启用换区：换区后 host_segments 最多要返回 n_expert 段，
// 调用点的数组开不下就会退回单段算术，那是错的。
void llama_moe_cache::init_tier(const llama_model & model) {
    tier.reset();
    if (host_ptr.empty() || host_ptr_stride <= 0 || host_n_expert <= 0) {
        return;
    }
    if (host_n_expert > LLAMA_MOE_MAX_SEGS) {
        LLAMA_LOG_INFO("%s: %d experts per layer exceed LLAMA_MOE_MAX_SEGS (%d): the tier LRU stays off, "
                       "the layout stays the uniform one of 2a\n", __func__, host_n_expert, LLAMA_MOE_MAX_SEGS);
        return;
    }
    // LLAMA_MOE_LRU=0 只关掉换区，访问统计照常（基线对照需要「均匀分配下 pageable 承担多少访问」）
    const bool swap_on = getenv("LLAMA_MOE_LRU") == nullptr || atoi(getenv("LLAMA_MOE_LRU")) != 0;

    auto t = std::make_unique<tier_lru>();
    t->n_layer  = (int32_t) model.layers.size();
    t->n_expert = host_n_expert;
    t->stride   = host_ptr_stride;
    t->layer_ok.assign((size_t) t->n_layer, 0);
    t->n_arena.assign((size_t) t->n_layer, 0);
    t->leb.assign((size_t) t->n_layer, 0);

    const size_t n_tab = (size_t) t->n_layer*(size_t) t->n_expert*(size_t) t->stride;
    t->slot_ptr.assign(n_tab, nullptr);
    t->expert_slot.assign((size_t) t->n_layer*(size_t) t->n_expert, -1);
    t->cnt.assign((size_t) t->n_layer*(size_t) t->n_expert, 0);
    t->heat_acc.assign((size_t) t->n_layer*(size_t) t->n_expert, 0);
    if (const char * e = getenv("LLAMA_MOE_LRU_HEAT_FILE")) {
        t->heat_file = e;
    }
    if (const char * e = getenv("LLAMA_MOE_LRU_HEAT_DUMP_EVERY")) {
        t->heat_dump_every = std::max<int64_t>(1, atoll(e));
    }

    if (const char * e = getenv("LLAMA_MOE_LRU_EVERY")) {
        t->every = std::max<int64_t>(1, atoll(e));
    }
    if (const char * e = getenv("LLAMA_MOE_LRU_BUDGET_MIB")) {
        t->budget_bytes = std::max<int64_t>(1, atoll(e)) << 20;
    }
    if (const char * e = getenv("LLAMA_MOE_LRU_RATIO")) {
        t->ratio = std::max<int64_t>(1, atoll(e));
    }
    if (const char * e = getenv("LLAMA_MOE_LRU_MIN_HOT")) {
        t->min_hot = std::max<int64_t>(0, atoll(e));
    }
    if (const char * e = getenv("LLAMA_MOE_LRU_DECAY_EVERY")) {
        t->decay_every = std::max<int64_t>(1, atoll(e));
    }

    if (excl) {
        // fork: 排他式：loader 已经按热度把专家分到 L1 / L2 / L3 / L4，运行时换区（arena <-> pageable）关闭 ——
        // 换区要处理「落脚点在预留空位里的专家」，这一步不做。热度统计与落盘照常（下一个进程的冷启动要用）。
        size_t n_ok_e = 0;
        for (int32_t il = 0; il < t->n_layer; ++il) {
            const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty()) {
                continue;
            }
            bool     ok  = true;
            uint64_t leb = 0;
            for (const ggml_tensor * w : experts) {
                if (w == nullptr || w->data == nullptr || w->ne[2] != host_n_expert || llama_moe_expert_slots_of(w) == nullptr) {
                    ok = false;
                    break;
                }
                leb += (uint64_t) w->nb[2];
            }
            if (!ok) {
                continue;
            }
            t->layer_ok[il] = 1;
            t->n_arena[il]  = 0;
            t->leb[il]      = leb;
            n_ok_e++;
        }
        if (n_ok_e == 0) {
            return;
        }
        t->enabled     = true;
        t->swap_on     = false;
        t->model       = &model;
        t->exclusive   = true;
        t->host_ptr    = &host_ptr;
        t->host_arena  = &host_arena;
        tier = std::move(t);
        LLAMA_LOG_INFO("%s: exclusive layout: the runtime swap between the page-locked and the pageable segment is off "
                       "for %zu layer(s) (the loader placed the experts by heat), the access statistics and the heat file stay on\n",
                __func__, n_ok_e);
        return;
    }

    size_t n_ok    = 0;
    size_t leb_max = 0;
    for (int32_t il = 0; il < t->n_layer; ++il) {
        const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
        if (experts.empty()) {
            continue;
        }
        bool     ok  = true;
        int64_t  na  = -1;
        uint64_t leb = 0;
        for (const ggml_tensor * w : experts) {
            if (w == nullptr || w->data == nullptr || w->ne[2] != host_n_expert) {
                ok = false;
                break;
            }
            if (llama_moe_expert_slots_of(w) == nullptr) {
                ok = false;
                break;
            }
            const int64_t n = llama_moe_expert_slots_n_arena(w);
            if (na < 0) {
                na = n;
            } else if (na != n) {
                ok = false;
                break;
            }
            leb += (uint64_t) w->nb[2];
        }
        if (!ok || na <= 0 || na >= host_n_expert) {
            continue;
        }
        t->layer_ok[il] = 1;
        t->n_arena[il]  = (int32_t) na;
        t->leb[il]      = leb;
        leb_max = std::max(leb_max, (size_t) leb);
        const size_t base = (size_t) il*(size_t) host_n_expert;
        for (size_t ip = 0; ip < experts.size(); ++ip) {
            const auto * slots = llama_moe_expert_slots_of(experts[ip]);
            for (int32_t s = 0; s < host_n_expert; ++s) {
                // 初始布局：专家 s 就在 slot s，所以 slot s 的地址就是专家 s 的地址
                t->slot_ptr[(base + (size_t) s)*(size_t) host_ptr_stride + ip] = (*slots)[(size_t) s];
                t->expert_slot[base + (size_t) s] = s;
            }
        }
        n_ok++;
    }
    if (n_ok == 0) {
        return;
    }
    t->tmp.resize(leb_max);
    t->enabled = true;
    t->swap_on = swap_on;
    t->model   = &model;
    // 冷启动：按热度文件把热专家直接放进 arena 段（跳过收敛期）。必须在 tmp 分配之后、impl 构造之前：
    // 此时没有 GPU 在读 host slot，impl 构造时会从外层的 host 指针表把 device 地址表整张重填一遍。
    t->load_heat(host_ptr, host_arena);
    tier = std::move(t);
    if (swap_on) {
        LLAMA_LOG_INFO("%s: the tier LRU is on for %zu layer(s): every %lld forwards, %.0f MiB of memcpy per batch, "
                       "swap when cnt_hot > %lld*cnt_cold + 1, counts decay every %lld batch(es)\n", __func__, n_ok,
                (long long) tier->every, tier->budget_bytes/1048576.0, (long long) tier->ratio,
                (long long) tier->decay_every);
    } else {
        LLAMA_LOG_INFO("%s: LLAMA_MOE_LRU=0, the layout stays the uniform one of 2a for %zu layer(s) "
                       "(the access statistics still run)\n", __func__, n_ok);
    }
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
    if (const char * s = getenv("LLAMA_MOE_WB_R2")) {
        t->r2 = std::max(0, atoi(s));
    }
    if (const char * s = getenv("LLAMA_MOE_WB_R3")) {
        t->r3 = std::max(0, atoi(s));
    }
    if (t->r1 <= 0 || t->r2 <= 0) {
        LLAMA_LOG_WARN("%s: LLAMA_MOE_WB_R1=%d / LLAMA_MOE_WB_R2=%d, the write-back needs both > 0\n", __func__, t->r1, t->r2);
        return;
    }
    if (const char * s = getenv("LLAMA_MOE_WB_LOG")) {
        t->log_every = std::max<int64_t>(0, atoll(s)); // 诊断用：每 N 轮打印一次写回统计
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    const size_t l2_bytes = (size_t) t->r2*slot_bytes;

    // fork: L2 预留优先用 loader 从 --moe-pin-mib 预算里划出来的那块 page-locked buffer（cudaMallocHost）。
    // cudaMemcpyAsync D2H 到 pageable 会退化成同步拷贝，写回因此挡住 decode（实测 -19.0%），所以这块必须
    // 锁页；而锁页配额装不下「专家 arena + 额外的 498 MiB」，所以它是从 arena 的预算里划出来的，总量守恒。
    // 拿不到（LLAMA_MOE_WB_PIN=0、没有走 slot 化分配、或 R2 在两次读取之间变了）就退回 wb_state::l2_ensure
    // 的延迟分配（默认 pageable，不崩）。
    bool l2_adopted = false;
    {
        int32_t n_slots = 0;
        ggml_backend_buffer_t buf = llama_moe_expert_l2_reserve_take(&model, &n_slots);
        if (buf != nullptr) {
            const size_t got = ggml_backend_buffer_get_size(buf);
            if (n_slots > 0 && (size_t) n_slots*slot_bytes == got) {
                l2_adopted = t->l2_adopt(buf, n_slots);
            }
            if (!l2_adopted) {
                // 大小对不上（env 变了 / 单专家字节数与 loader 扫到的不一致）：放掉，走延迟分配，不泄漏
                ggml_backend_buffer_free(buf);
            }
        }
    }

    // 写回走同一 device 的第二个 backend 实例（独立 stream）：DMA 引擎不占 SM，也不排在计算的 stream 上，
    // 所以写回能藏在计算里（实测 burn + D2H 300.137 ms vs burn 300.163 ms，零拖慢）。
    t->wb_backend = ggml_backend_dev_init(dev, nullptr);
    t->wb_event   = t->wb_backend ? ggml_backend_event_new(dev) : nullptr;
    if (t->wb_backend == nullptr || t->wb_event == nullptr) {
        LLAMA_LOG_WARN("%s: no second stream or events on %s, the write-back is off\n", __func__, ggml_backend_dev_name(dev));
        return;
    }
    t->enabled = true;
    LLAMA_LOG_WARN("%s: exclusive write-back on: R1=%d (batch per round), R2=%d L2 slots (%.2f MiB, %s), "
                   "R3=%d L3 slots (lazy, %.2f MiB when used), one slot = %.2f MiB\n",
            __func__, t->r1, t->r2, l2_bytes/1048576.0,
            l2_adopted ? "page-locked, carved out of the --moe-pin-mib budget"
                       : "not reserved at load time: allocated lazily, pageable unless LLAMA_MOE_WB_PIN=1",
            t->r3, (double) t->r3*slot_bytes/1048576.0, slot_bytes/1048576.0);
    wb = std::move(t);
}

// fork: banks 没了（release_banks / resize 重建）：L1 的 slot 连同内容一起消失，所有 pending 作废。
void llama_moe_cache::wb_abort_all() {
    if (wb) {
        wb->abort_all();
    }
}

// fork: 推进 forward 计数并判定本 forward 开头是否要换区。纯统计，不同步、不分配。
bool llama_moe_cache::tier_prepare() {
    if (!tier || !tier->enabled) {
        return false;
    }
    tier_lru & t = *tier;
    if (t.fwd_touched) {
        t.fwd_access++;
    }
    t.fwd_touched = false;
    t.log_due = t.fwd_access > 0 && t.fwd_access % (uint64_t) t.every == 0;
    t.due     = t.log_due && t.swap_on;
    return t.log_due;
}

bool llama_moe_cache::tier_wants_swap() const {
    // fork: 排他式下换区关闭（due 恒为 false），但每 every 个 forward 仍要走一次 tier_swap 的统计与热度落盘
    return tier && tier->enabled && (tier->due || (tier->exclusive && tier->log_due));
}

// fork: 段内 LRU 的一个换区批次。
// 策略与理由：
//   * 触发时机：每 every（默认 8）个「有 host-side lookup 的 forward」评估一次，不是每个 forward 都换。
//     一次交换要搬 3 段单专家（arena->tmp、pageable->arena、tmp->pageable），单专家 1.69..1.95 MiB，一次
//     交换约 5.5 MiB memcpy；decode 预算是 8.4 ms/token，每个 forward 都换会直接吃掉预算。8 个 forward 的
//     样本量是 8*31 层*8 专家 = 1984 次选中，足够把热 / 冷分开，同时把换区前的 backends 同步摊销成每 8 个
//     forward 一次。
//   * 阈值：只换 cnt_hot > ratio*cnt_cold + 1（默认 ratio = 2）的对。两个专家计数接近时换区收益接近 0，
//     却要付 5.5 MiB 的 memcpy，下一批次热度稍有漂移还会换回来（抖动）。2 倍阈值 + 每个批次结束计数右移
//     1 位（指数衰减，只看近期热度）把抖动压住。
//   * 批量大小：每批次 memcpy 预算 budget_bytes（默认 64 MiB，约 11 对交换），预算而不是固定对数，因为各层
//     单专家字节数不同（1.69..1.95 MiB）。64 MiB @ ~10 GB/s ≈ 6.4 ms，摊到 8 个 forward 是 0.8 ms/token；
//     收敛之后候选为空，换区次数趋近 0，代价消失。
//   * 选谁：每层把 pageable 段里最热的专家与 arena 段里最冷的专家一一配对，全局按收益（cnt_hot - cnt_cold）
//     降序排，预算内从收益最大的开始换。层间热度均匀（实测 31 个被统计层各占 2.9%..3.7%，理论均匀值 3.23%），
//     所以按层分配不损失覆盖率。
void llama_moe_cache::tier_swap() {
    if (!tier || !tier->enabled || !tier->log_due) {
        return;
    }
    tier_lru & t = *tier;
    // swap_on = false（LLAMA_MOE_LRU=0）时只走统计：候选为空、不换区、不同步 backends，布局保持 2a 的均匀分配
    const bool do_swap = t.due && t.swap_on;
    t.due     = false;
    t.log_due = false;
    t.n_batch++;
    const uint64_t n_swap_before = t.n_swap;
    const int64_t  swap_us_before = t.swap_us;

    struct cand {
        int32_t il;
        int32_t e_hot;
        int32_t e_cold;
        int64_t gain;
    };
    std::vector<cand>    cands;
    std::vector<int32_t> arena_e;
    std::vector<int32_t> page_e;
    for (int32_t il = 0; do_swap && il < t.n_layer; ++il) {
        if (!t.layer_ok[il]) {
            continue;
        }
        const size_t  base = (size_t) il*(size_t) t.n_expert;
        const int32_t na   = t.n_arena[il];
        arena_e.clear();
        page_e.clear();
        for (int32_t e = 0; e < t.n_expert; ++e) {
            if (t.expert_slot[base + (size_t) e] < na) {
                arena_e.push_back(e);
            } else {
                page_e.push_back(e);
            }
        }
        std::stable_sort(arena_e.begin(), arena_e.end(), [&](int32_t a, int32_t b) {
            return t.cnt[base + (size_t) a] < t.cnt[base + (size_t) b];
        });
        std::stable_sort(page_e.begin(), page_e.end(), [&](int32_t a, int32_t b) {
            return t.cnt[base + (size_t) a] > t.cnt[base + (size_t) b];
        });
        const size_t n = std::min(arena_e.size(), page_e.size());
        for (size_t i = 0; i < n; ++i) {
            const int64_t c_hot  = (int64_t) t.cnt[base + (size_t) page_e[i]];
            const int64_t c_cold = (int64_t) t.cnt[base + (size_t) arena_e[i]];
            if (c_hot <= t.ratio*c_cold + 1 || c_hot < t.min_hot) {
                break; // 降序排列，后面的更不满足
            }
            cands.push_back({ il, page_e[i], arena_e[i], c_hot - c_cold });
        }
    }

    int64_t batch_bytes = 0;
    if (!cands.empty()) {
        std::stable_sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) {
            return a.gain > b.gain;
        });
        // 换区期间没有 GPU 在读 host slot：fetch 是关闭的（GPU kernel 不读 host 内存），但 decode 的 miss 上传
        // 与 prefill 的 staging ring 上传都是 ggml_backend_tensor_set_async 的异步 DMA。调用方
        // （llama_context::decode）已经同步了 prefill 的 upload stream，这里同步 moe cache 自己的 backends，
        // 等它们把 host slot 读完再改写。
        for (ggml_backend_t b : backends) {
            ggml_backend_synchronize(b);
        }
        const int64_t t0 = ggml_time_us();
        for (const cand & c : cands) {
            const int64_t cost = 3*(int64_t) t.leb[c.il];
            if (batch_bytes > 0 && batch_bytes + cost > t.budget_bytes) {
                break;
            }
            // 交换 slot（两张表跟着 slot 位置更新：host 指针表 = 该 slot 的 host 指针；arena 标记 = 是否在
            // arena 段；device 地址表由 impl 的 sync_expert_addr 按新的 host 指针重算）
            t.swap_slots(c.il, c.e_hot, c.e_cold, host_ptr, host_arena);
            t.n_swap++;
            batch_bytes += cost;
            if (pimpl) {
                pimpl->sync_expert_addr(c.il, c.e_hot);
                pimpl->sync_expert_addr(c.il, c.e_cold);
            }
        }
        t.n_batch_swap++;
        t.swap_bytes += (uint64_t) batch_bytes;
        t.swap_us    += ggml_time_us() - t0;
    }

    static const bool log_lru = getenv("LLAMA_MOE_LRU_LOG") != nullptr;
    if (log_lru) {
        const double win = t.win_total > 0 ? 100.0*(double) t.win_pageable/(double) t.win_total : 0.0;
        const double pct = t.acc_total > 0 ? 100.0*(double) t.acc_pageable/(double) t.acc_total : 0.0;
        LLAMA_LOG_WARN("tier LRU batch %llu: %zu candidate(s), %lld pair(s), %.2f MiB in %.2f ms | "
                       "pageable share: last window %.2f%% (%llu/%llu), cumulative %.2f%% (%llu/%llu) | "
                       "total %llu pairs, %.2f GiB in %.2f s\n",
                (unsigned long long) t.n_batch, cands.size(), (long long) (t.n_swap - n_swap_before),
                batch_bytes/1048576.0, (double) (t.swap_us - swap_us_before)/1000.0, win,
                (unsigned long long) t.win_pageable, (unsigned long long) t.win_total, pct,
                (unsigned long long) t.acc_pageable, (unsigned long long) t.acc_total,
                (unsigned long long) t.n_swap, t.swap_bytes/1073741824.0, t.swap_us/1e6);
    }
    t.win_total    = 0;
    t.win_pageable = 0;

    // fork: 定期落盘热度（冷启动文件）。server 被 terminate 时析构不跑，只靠析构落盘会丢掉整份热度。
    if (!t.heat_file.empty() && t.n_batch % (uint64_t) t.heat_dump_every == 0) {
        t.dump_heat();
    }

    // 计数衰减：只保留近期热度，避免很早的一次热点把专家永久钉在 arena 里。衰减周期比评估周期长
    // （默认 8 个批次 = 64 个 forward ≈ 3.2 万次选中）：每个批次都衰减的话计数只相当于 8 个 forward 的
    // 样本，热度估计噪声大，LRU 会一直在追噪声而不是追真实漂移。
    if (t.n_batch % (uint64_t) t.decay_every == 0) {
        for (uint32_t & v : t.cnt) {
            v >>= 1;
        }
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
