#include "moe-fetch.cuh"

// GPU side of the MoE expert cache (fork): see ggml_moe_fetch in ggml.h.
// Plan (one block): the first id of each distinct expert owns it; owners look up the slot map, take a slot from the free pool of the
// group for a miss (or a transient slot when the pool is empty), and append to the trace and to the miss list.
// Copy: FETCH_COPY_BLOCKS blocks stride over all the bytes of all the misses (zero-copy reads of the page-locked host experts peak at
// a small grid); the expert sizes are multiples of 16 bytes for the types this is used with, the tail is copied bytewise anyway.
// CPU help (ggml_moe_fetch_set_cpu): the misses beyond the first max_pcie of a layer (ranked by their number of tokens, then by first
// use, so the choice does not depend on the order of the threads) are left to the CPU worker: they get the all-zero slot, are traced
// with MOE_FETCH_CPU and become jobs in the box; x and the jobs are written to the box and the bell is rung.

#define MOE_FETCH_NEW   (1 << 30)
#define MOE_FETCH_TRANS (1 << 29)
#define MOE_FETCH_CPU   (1 << 28)
#define FETCH_COPY_BLOCKS 12
#define MOE_FETCH_PLAN_PRE 16   // ids whose global loads the plan kernel issues together (0 = off)

static __device__ __forceinline__ uint64_t moe_globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// statistics of the copies (folded into the box by the plan of layer 0 when the CPU help is on)
static __device__ unsigned long long g_cp_t0, g_cp_ns, g_cp_n;
static __device__ unsigned int g_cp_done;

struct moe_fetch_cpu_args {
    bool                      on;
    int                       zero_slot;
    int                       max_pcie;  // the first misses (most tokens first) always go over PCIe
    int                       max_jobs;  // at most this many (token, expert) jobs per layer for the CPU
    int                       max_tok;   // only experts used by at most this many tokens of the batch go to the CPU
    int                       flags;
    ggml_moe_cpu_box        * box;
    const float * __restrict__ x;
    int                       n_embd;
    int                       n_tok;
    int                       il;
};

static __global__ void k_moe_fetch_plan(const int32_t * __restrict__ ids, const int n_ids, int32_t * __restrict__ st,
        int32_t * __restrict__ pool, const int n_expert, const int n_trace, const int tbase, const int n_trans, int32_t * __restrict__ out,
        const bool fixed, const int n_pre_max, const moe_fetch_cpu_args cpu) {
    extern __shared__ int32_t shm[];
    __shared__ uint64_t s_t0;
    __shared__ int32_t s_pre_e[MOE_FETCH_PLAN_PRE]; // thread 0 only: ids[i]
    __shared__ int32_t s_pre_s[MOE_FETCH_PLAN_PRE]; // thread 0 only: map[ids[i]]
    __shared__ int32_t s_pre_p[MOE_FETCH_PLAN_PRE]; // thread 0 only: pool[1 + pool0 - 1 - k]
    int pool0    = 0; // thread 0 only: pool[0] at entry
    int pool_top = 0; // thread 0 only: running value of pool[0]
    if (threadIdx.x == 0) {
        s_t0 = moe_globaltimer();
    }
    int32_t * owner = shm;            // [n_expert]: smallest index of the ids that select the expert, then -2 - slot
    int32_t * cnt   = shm + n_expert; // [n_expert]: number of ids that select the expert (CPU help only)
    __shared__ int s_nt, s_nm, s_tr, s_nmo, s_nj;
    __shared__ int s_mo[GGML_MOE_CPU_MAX_JOBS]; // the experts of the misses (CPU help only)
    __shared__ int s_cpu[GGML_MOE_CPU_MAX_JOBS];

    int32_t * map   = st;
    int32_t * p_nt  = st + n_expert;
    int32_t * trace = p_nt + 1;
    int32_t * p_nm  = trace + 2*n_trace;
    int32_t * miss  = p_nm + 1;

    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        owner[e] = 0x7fffffff;
        if (cpu.on) {
            cnt[e] = 0;
        }
    }
    if (threadIdx.x == 0) {
        s_nt  = 0;
        s_nm  = 0;
        s_tr  = 0;
        s_nmo = 0;
        s_nj  = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int e = fixed ? i % 10 : ids[i];
        atomicMin(&owner[e], i);
        if (cpu.on) {
            atomicAdd(&cnt[e], 1);
        }
    }
    __syncthreads();

    // CPU help: rank the misses, the ones past max_pcie go to the CPU
    if (cpu.on) {
        for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
            const int e = fixed ? i % 10 : ids[i];
            if (owner[e] == i && map[e] < 0) {
                const int m = atomicAdd(&s_nmo, 1);
                if (m < GGML_MOE_CPU_MAX_JOBS) {
                    s_mo[m] = e;
                }
            }
        }
        __syncthreads();
        const int nmo = min(s_nmo, GGML_MOE_CPU_MAX_JOBS);
        for (int m = threadIdx.x; m < nmo; m += blockDim.x) {
            const int e = s_mo[m];
            int rank = 0;
            for (int m2 = 0; m2 < nmo; ++m2) {
                const int e2 = s_mo[m2];
                rank += cnt[e2] > cnt[e] || (cnt[e2] == cnt[e] && owner[e2] < owner[e]);
            }
            s_cpu[m] = rank >= cpu.max_pcie && cnt[e] <= cpu.max_tok ? 1 : 0;
        }
        __syncthreads();
        // among the candidates, the fewest tokens first (then first use), while the jobs fit
        for (int m = threadIdx.x; m < nmo; m += blockDim.x) {
            if (!s_cpu[m]) {
                continue;
            }
            const int e = s_mo[m];
            int cum = cnt[e];
            for (int m2 = 0; m2 < nmo; ++m2) {
                const int e2 = s_mo[m2];
                if (m2 != m && s_cpu[m2] && (cnt[e2] < cnt[e] || (cnt[e2] == cnt[e] && owner[e2] < owner[e]))) {
                    cum += cnt[e2];
                }
            }
            s_cpu[m] = cum <= cpu.max_jobs ? 2 : 1;
        }
        __syncthreads();
        for (int m = threadIdx.x; m < nmo; m += blockDim.x) {
            s_cpu[m] = s_cpu[m] == 2;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        // Every global load the loop below needs is known before it starts: ids[i] for i < n_ids,
        // map[ids[i]] (an expert is read at most once, because only the smallest id that selects it
        // owns it) and the free slots, whose indices are pool0-1, pool0-2, ... in the order the
        // misses take them. The loop writes map[] itself, so the compiler cannot hoist these loads
        // and each of the n_ids iterations pays for its own round trips; issuing them together
        // turns that into three. n_pre_max = 0 restores the plain loop.
        const int n_pre = min(n_ids, n_pre_max);
        pool0    = pool[0];
        pool_top = pool0;
        #pragma unroll
        for (int k = 0; k < MOE_FETCH_PLAN_PRE; ++k) {
            if (k < n_pre) {
                const int e = fixed ? k % 10 : ids[k];
                s_pre_e[k] = e;
                s_pre_s[k] = map[e];
            }
        }
        #pragma unroll
        for (int k = 0; k < MOE_FETCH_PLAN_PRE; ++k) {
            if (k < n_pre && pool0 - 1 - k >= 0) {
                s_pre_p[k] = pool[1 + (pool0 - 1 - k)];
            }
        }

        int n_take = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int e = i < n_pre ? s_pre_e[i] : (fixed ? i % 10 : ids[i]);
            if (owner[e] != i) {
                continue;
            }
            int s    = i < n_pre ? s_pre_s[i] : map[e];
            int flag = 0;
            if (s < 0) {
                bool to_cpu = false;
                if (cpu.on) {
                    const int nmo = min(s_nmo, GGML_MOE_CPU_MAX_JOBS);
                    for (int m = 0; m < nmo; ++m) {
                        if (s_mo[m] == e) {
                            to_cpu = s_cpu[m];
                            break;
                        }
                    }
                }
                if (to_cpu && !(cpu.flags & GGML_MOE_CPU_VERIFY)) {
                    s    = cpu.zero_slot;
                    flag = MOE_FETCH_CPU;
                } else {
                    if (pool_top > 0) {
                        const int f = --pool_top;
                        s      = n_take < n_pre ? s_pre_p[n_take] : pool[1 + f];
                        n_take++;
                        map[e] = s;
                        flag   = MOE_FETCH_NEW;
                    } else {
                        const int t = s_tr++;
                        s    = tbase + min(t, n_trans - 1);
                        flag = MOE_FETCH_TRANS;
                    }
                    const int m = s_nm++;
                    if (m < n_trace) {
                        miss[2*m + 0] = e;
                        miss[2*m + 1] = s;
                    }
                }
                if (to_cpu) {
                    cnt[e] = -1; // marks a CPU expert for the jobs below
                }
            }
            const int t = s_nt++;
            if (t < n_trace) {
                trace[2*t + 0] = e;
                trace[2*t + 1] = s | flag;
            }
            owner[e] = -2 - s;
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int e = fixed ? i % 10 : ids[i];
        out[i] = -2 - owner[e];
        if (cpu.on && cnt[e] == -1) {
            const int j = atomicAdd(&s_nj, 1);
            if (j < GGML_MOE_CPU_MAX_JOBS) {
                cpu.box->job_i[j] = i;
                cpu.box->job_e[j] = e;
            }
        }
    }
    if (threadIdx.x == 0) {
        *p_nt = min(s_nt, n_trace);
        *p_nm = min(s_nm, n_trace);
        if (pool_top != pool0) {
            pool[0] = pool_top;
        }
        if (pool[0] < 0) {
            pool[0] = 0;
        }
    }
    if (!cpu.on) {
        return;
    }
    __syncthreads();
    const int nj = min(s_nj, GGML_MOE_CPU_MAX_JOBS);
    if (nj > 0) {
        float * bx = (float *) ((char *) cpu.box + GGML_MOE_CPU_HDR);
        const int n = cpu.n_embd*cpu.n_tok;
        for (int k = threadIdx.x; k < n; k += blockDim.x) {
            bx[k] = cpu.x[k];
        }
    }
    int32_t * dev_jobs = st + n_expert + 1 + 2*n_trace + 1 + 2*n_trace; // [0] jobs, [1] bell sequence
    if (nj == 0) {
        // no job: nothing crosses PCIe
        if (threadIdx.x == 0) {
            dev_jobs[0] = 0;
            if (cpu.flags & GGML_MOE_CPU_STATS) {
                volatile ggml_moe_cpu_box * b = cpu.box;
                const uint64_t now = moe_globaltimer();
                if (cpu.il == 0) {
                    b->sum_copy_ns = b->sum_copy_ns + g_cp_ns;
                    b->n_copy      = b->n_copy + g_cp_n;
                    g_cp_ns = 0;
                    g_cp_n  = 0;
                    if (b->t_first != 0 && b->t_lastplan > b->t_first) {
                        b->sum_span = b->sum_span + (b->t_lastplan - b->t_first);
                        b->n_span   = b->n_span + 1;
                    }
                    b->t_first = now;
                }
                b->t_lastplan = now;
            }
        }
        return;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile ggml_moe_cpu_box * b = cpu.box;
        if (cpu.flags & GGML_MOE_CPU_STATS) {
            const uint64_t now = moe_globaltimer();
            if (cpu.il == 0) {
                b->sum_copy_ns = b->sum_copy_ns + g_cp_ns;
                b->n_copy      = b->n_copy + g_cp_n;
                g_cp_ns = 0;
                g_cp_n  = 0;
                if (b->t_first != 0 && b->t_lastplan > b->t_first) {
                    b->sum_span = b->sum_span + (b->t_lastplan - b->t_first);
                    b->n_span   = b->n_span + 1;
                }
                b->t_first = now;
            }
            b->t_lastplan = now;
            b->t_send = now;
            b->sum_plan_ns = b->sum_plan_ns + (now - s_t0);
            b->n_plan      = b->n_plan + 1;
        }
        const uint32_t seq = (uint32_t) dev_jobs[1] + 1;
        dev_jobs[0] = nj;
        dev_jobs[1] = (int32_t) seq;
        b->il     = cpu.il;
        b->n_jobs = nj;
        b->n_tok  = cpu.n_tok;
        b->n_used = n_ids / cpu.n_tok;
        b->n_embd = cpu.n_embd;
        b->flags  = cpu.flags & GGML_MOE_CPU_VERIFY;
        __threadfence_system();
        b->req = seq;
    }
}

static __global__ void k_moe_fetch_copy(const int32_t * __restrict__ p_nm, const int64_t * __restrict__ desc) {
    const int n_miss = p_nm[0];
    if (n_miss == 0) {
        return;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        g_cp_t0 = moe_globaltimer();
    }
    const int32_t * miss = p_nm + 1;
    const int n_w = (int) desc[0];
    // fork: per-expert address table (desc[14]) replaces the old "base + e*size" arithmetic
    //   主机内存里第 e 个专家的地址不再用 base + e*size 算，因为那假设一层的专家在主机内存里连续存放 (contiguous)
    //   热专家放锁页内存、冷专家放 pageable 内存之后这个假设不成立，所以改为查 desc[14] 指向的地址表 (table lookup)
    //   表在 page-locked host memory 里，GPU 零拷贝读; desc[1 + 3*w] 仍由 host 侧填写，这个 kernel 不再用它 (unused here)
    const int64_t * addr = (const int64_t *) desc[14];
    // fork: the slots of a layer are the slots of its type partition (the bank the host side points desc[3 + 3*w]
    // at holds the experts of the type layout of this layer, the type of each expert tensor is in desc[10..12]).
    // the indices of the slot map, of the free pool, of the trace and of the misses are all the indices of
    // that bank, so nothing changes here: the partition only exists on the host side (its LRU and its pool row).
    // the 16-byte units of one expert over all its tensors
    int64_t per = 0;
    for (int w = 0; w < n_w; ++w) {
        per += desc[2 + 3*w] / 16;
    }
    const int64_t total = per*n_miss;
    for (int64_t u = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; u < total; u += (int64_t) gridDim.x*blockDim.x) {
        const int     m = (int) (u / per);
        int64_t       r = u - (int64_t) m*per;
        int           w = 0;
        while (r >= desc[2 + 3*w] / 16) {
            r -= desc[2 + 3*w] / 16;
            w++;
        }
        const int64_t size = desc[2 + 3*w];
        const uint4 * src = (const uint4 *) addr[miss[2*m + 0]*n_w + w];
        uint4       * dst = (uint4 *)       ((uint8_t *)       desc[3 + 3*w] + (int64_t) miss[2*m + 1]*size);
        dst[r] = src[r];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&g_cp_done, 1u) == gridDim.x - 1) {
            g_cp_ns += moe_globaltimer() - g_cp_t0;
            g_cp_n  += n_miss;
            g_cp_done = 0;
        }
    }
    // tails (sizes not a multiple of 16)
    if (blockIdx.x == 0) {
        for (int m = 0; m < n_miss; ++m) {
            for (int w = 0; w < n_w; ++w) {
                const int64_t size = desc[2 + 3*w];
                const uint8_t * src = (const uint8_t *) addr[miss[2*m + 0]*n_w + w];
                uint8_t       * dst = (uint8_t *)       desc[3 + 3*w] + (int64_t) miss[2*m + 1]*size;
                for (int64_t i = (size/16)*16 + threadIdx.x; i < size; i += blockDim.x) {
                    dst[i] = src[i];
                }
            }
        }
    }
}

static ggml_moe_cpu_box * moe_cpu_box_ptr(const int32_t * p) {
    return (ggml_moe_cpu_box *) (uintptr_t) (((uint64_t) (uint32_t) p[1] << 32) | (uint32_t) p[0]);
}

void ggml_cuda_op_moe_fetch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids   = dst->src[0];
    ggml_tensor       * state = dst->src[1];
    const ggml_tensor * desc  = dst->src[2];
    ggml_tensor       * pool  = dst->src[3];
    const ggml_tensor * x     = dst->src[4];

    const int32_t * p = (const int32_t *) dst->op_params;
    const int n_expert = p[0];
    const int n_trace  = p[1];
    const int tbase    = p[2];
    const int n_trans  = p[3];

    moe_fetch_cpu_args cpu = {};
    cpu.on = p[4] != 0 && x != nullptr;
    if (cpu.on) {
        cpu.zero_slot = p[5];
        cpu.max_pcie  = p[6];
        cpu.max_jobs  = p[11] >= 0 ? p[11] : GGML_MOE_CPU_MAX_JOBS;
        cpu.max_tok   = p[12] > 0 ? p[12] : GGML_MOE_CPU_MAX_TOK;
        cpu.flags     = p[7];
        cpu.box       = moe_cpu_box_ptr(p + 8);
        cpu.x         = (const float *) x->data;
        cpu.n_embd    = (int) x->ne[0];
        cpu.n_tok     = (int) x->ne[1];
        cpu.il        = p[10];
    }

    const int n_ids = (int) ggml_nelements(ids);
    cudaStream_t stream = ctx.stream();

    int32_t * st = (int32_t *) state->data;
    static const int plan_pre = getenv("GGML_MOE_FETCH_PLAN_PRE") ? atoi(getenv("GGML_MOE_FETCH_PLAN_PRE")) : MOE_FETCH_PLAN_PRE;
    k_moe_fetch_plan<<<1, 256, 2*n_expert*sizeof(int32_t), stream>>>((const int32_t *) ids->data, n_ids, st, (int32_t *) pool->data,
            n_expert, n_trace, tbase, n_trans, (int32_t *) dst->data, getenv("GGML_MOE_FETCH_FIXED") != nullptr,
            plan_pre < 0 ? 0 : (plan_pre > MOE_FETCH_PLAN_PRE ? MOE_FETCH_PLAN_PRE : plan_pre), cpu);
    CUDA_CHECK(cudaGetLastError());

    static const bool nocopy = getenv("GGML_MOE_FETCH_NOCOPY") != nullptr; // measurement only: wrong outputs
    if (nocopy) {
        return;
    }
    const int32_t * p_nm = st + n_expert + 1 + 2*n_trace;
    k_moe_fetch_copy<<<FETCH_COPY_BLOCKS, 256, 0, stream>>>(p_nm, (const int64_t *) desc->data);
    CUDA_CHECK(cudaGetLastError());
}

// waits for the CPU worker, then adds its rows (or, GGML_MOE_CPU_VERIFY, compares them with the GPU's).
// One block per possible job (blockIdx.y): blocks past the job count leave after one read of the header; the others wait for the
// acknowledgement, read their job's index once and add the row with 16-byte loads (the rows are in page-locked host memory, so
// every load crosses PCIe: they are issued together, not one after another).
static __global__ void k_moe_cpu_recv(float * __restrict__ experts, ggml_moe_cpu_box * box, const int32_t * __restrict__ dev_jobs,
        const int verify, const int stats, const int n_embd) {
    __shared__ int   s_go, s_i, s_nj, s_ne;
    __shared__ float s_dmax[32], s_gmax[32];
    volatile ggml_moe_cpu_box * b = box;
    const int j = blockIdx.y;
    if (threadIdx.x == 0) {
        s_go = 0;
        const int nj = dev_jobs[0];
        s_nj = nj;
        if (j < nj) {
            const uint32_t want = (uint32_t) dev_jobs[1];
            const long long t0 = clock64();
            const uint64_t g0 = moe_globaltimer();
            for (;;) {
                if (b->ack == want) {
                    s_go = 1;
                    if (j == 0 && stats) {
                        const uint64_t g1 = moe_globaltimer();
                        b->sum_window = b->sum_window + (g0 - b->t_send);
                        b->sum_wait   = b->sum_wait + (g1 - g0);
                        b->n_wait     = b->n_wait + 1;
                    }
                    break;
                }
                // about 1-2 s at the GPU clock: never hang the GPU (Windows resets the driver after 2 s)
                if (clock64() - t0 > 2000000000LL) {
                    if (j == 0) {
                        b->flags = b->flags | GGML_MOE_CPU_TIMEOUT;
                    }
                    break;
                }
                __nanosleep(200);
            }
            if (s_go) {
                __threadfence_system();
                s_i  = b->job_i[j];
                s_ne = n_embd;
            }
        }
    }
    __syncthreads();
    if (!s_go) {
        return;
    }
    // n_embd: kernel argument
    const float * d  = (const float *) ((const char *) box + GGML_MOE_CPU_HDR) + (size_t) GGML_MOE_CPU_MAX_TOK*n_embd;
    float       * row = experts + (size_t) s_i*n_embd;
    const float * src = d + (size_t) j*n_embd;
    float dmax = 0.0f, gmax = 0.0f;
    // n_embd is a multiple of 4 for the models this is used with; rows of the box are 16-byte aligned (n_embd*4 bytes each)
    for (int c4 = blockIdx.x*blockDim.x + threadIdx.x; c4 < n_embd/4; c4 += gridDim.x*blockDim.x) {
        const float4 v = ((const float4 *) src)[c4];
        float4 r = ((float4 *) row)[c4];
        if (verify) {
            dmax = fmaxf(dmax, fmaxf(fmaxf(fabsf(r.x - v.x), fabsf(r.y - v.y)), fmaxf(fabsf(r.z - v.z), fabsf(r.w - v.w))));
            gmax = fmaxf(gmax, fmaxf(fmaxf(fabsf(r.x), fabsf(r.y)), fmaxf(fabsf(r.z), fabsf(r.w))));
        } else {
            r.x += v.x; r.y += v.y; r.z += v.z; r.w += v.w;
            ((float4 *) row)[c4] = r;
        }
    }
    if (!verify) {
        return;
    }
    for (int o = 16; o > 0; o >>= 1) {
        dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffff, dmax, o));
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffff, gmax, o));
    }
    if (threadIdx.x % 32 == 0) {
        s_dmax[threadIdx.x / 32] = dmax;
        s_gmax[threadIdx.x / 32] = gmax;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) blockDim.x / 32; ++w) {
            dmax = fmaxf(dmax, s_dmax[w]);
            gmax = fmaxf(gmax, s_gmax[w]);
        }
        const float e = gmax > 0.0f ? dmax / gmax : 0.0f;
        b->err = e;
        if (e > b->err_max) {
            b->err_max = e;
        }
        __threadfence_system();
    }
}

// a list of copies (src device address, dst device address, bytes, all multiples of 16), read from page-locked host memory
struct moe_copy_entry { const uint4 * src; uint4 * dst; long long n16; };

static __global__ void k_copy_list(const moe_copy_entry * __restrict__ list, const int n) {
    for (int e = 0; e < n; ++e) {
        const moe_copy_entry c = list[e];
        for (long long u = (long long) blockIdx.x*blockDim.x + threadIdx.x; u < c.n16; u += (long long) gridDim.x*blockDim.x) {
            c.dst[u] = c.src[u];
        }
    }
}

void ggml_cuda_copy_list(cudaStream_t stream, const void * list_dev, int n) {
    if (n <= 0) {
        return;
    }
    k_copy_list<<<FETCH_COPY_BLOCKS, 256, 0, stream>>>((const moe_copy_entry *) list_dev, n);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_moe_cpu_recv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t * p = (const int32_t *) dst->op_params;
    ggml_moe_cpu_box * box = moe_cpu_box_ptr(p);
    // in place: dst is a view of the expert outputs [n_embd, n_used, n_tokens]: one block column per possible job
    const int n_jobs_max = (int) std::min<int64_t>(dst->ne[1]*dst->ne[2], GGML_MOE_CPU_MAX_JOBS);
    const int32_t * dev_jobs = (const int32_t *) dst->src[2]->data + p[3];
    k_moe_cpu_recv<<<dim3(1, n_jobs_max), 256, 0, ctx.stream()>>>((float *) dst->data, box, dev_jobs, p[2] & GGML_MOE_CPU_VERIFY,
            (p[2] & GGML_MOE_CPU_STATS) != 0, (int) dst->ne[0]);
    CUDA_CHECK(cudaGetLastError());
}
