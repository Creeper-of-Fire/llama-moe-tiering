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

// fork: box 路径的 bell 序号，device 全局计数器（见 k_moe_fetch_plan 的 box 分支）.
//   不能用 dev_jobs[1] 递增：dev_jobs 在 per-layer 的 state row 里，各层独立从 0 开始，而 box 的 ack
//   是全局的 —— 上一层留下的 ack 恰好等于本层的第一个序号，k_moe_box_wait 会立刻返回，copy kernel
//   读到 staging 里上一个层的专家. 一个全局计数器保证每次 ring bell 的序号都不同.
static __device__ unsigned int g_box_seq;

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
    // fork: box 路径的参数不在这个结构体里，也不在 op_params 里：op_params 只有 GGML_MAX_OP_PARAMS 字.
    //   (16 个 I32)，CPU help 已经用到 p[12]，box 的 64 位地址装不下。它们在 state row 的尾.
    //   (见 ggml_moe_fetch_state_size)，plan kernel 直接从 state 读；地址表从 desc[14] 读.
};

// fork: box 参数在 state row 里的布局：boxp[0..1] box 的 device 地址，boxp[2..3] staging 地址表.
//   device 地址，boxp[4] staging 容量 | (force_box << 30)，boxp[5] 层号。dev_jobs 紧跟其后.
// GPU-side time of one MoE fetch op: from the first instruction of the plan kernel to the end of
// the copy kernel, i.e. both kernels plus the gap between them. Measured with %globaltimer inside
// the kernels, so it works inside CUDA graphs (CUDA events do not: recording an event on a
// capturing stream and then synchronizing it fails with "operation not permitted on an event last
// recorded in a capturing stream"). The host reads the accumulators between forwards, outside the
// capture, with cudaMemcpyFromSymbol.
__device__ unsigned long long g_moe_fetch_t0 = 0;
__device__ unsigned long long g_moe_fetch_ns = 0;
__device__ unsigned long long g_moe_fetch_n  = 0;
// One whole MoE layer on the GPU: from this layer's plan kernel to the next layer's plan kernel,
// which covers the fetch op plus the router, the three mul_mat_id (gate/up/down), the swiglu and the
// weighted sum. The last layer of a forward is not counted (no next plan kernel to close it).
__device__ unsigned long long g_moe_layer_t0 = 0;
__device__ unsigned long long g_moe_layer_ns = 0;
__device__ unsigned long long g_moe_layer_n  = 0;

static __device__ __forceinline__ int32_t * moe_fetch_boxp(int32_t * st, const int n_expert, const int n_trace) {
    return st + n_expert + 1 + 2*n_trace + 1 + 2*n_trace;
}

static __global__ void k_moe_fetch_plan(const int32_t * __restrict__ ids, const int n_ids, int32_t * __restrict__ st,
        int32_t * __restrict__ pool, const int n_expert, const int n_trace, const int tbase, const int n_trans, int32_t * __restrict__ out,
        const bool fixed, const int n_pre_max, const moe_fetch_cpu_args cpu, const int64_t * __restrict__ desc,
        const int prof) {
    extern __shared__ int32_t shm[];
    __shared__ uint64_t s_t0;
    __shared__ int32_t s_pre_e[MOE_FETCH_PLAN_PRE]; // thread 0 only: ids[i]
    __shared__ int32_t s_pre_s[MOE_FETCH_PLAN_PRE]; // thread 0 only: map[ids[i]]
    __shared__ int32_t s_pre_p[MOE_FETCH_PLAN_PRE]; // thread 0 only: pool[1 + pool0 - 1 - k]
    int pool0    = 0; // thread 0 only: pool[0] at entry
    int pool_top = 0; // thread 0 only: running value of pool[0]
    if (threadIdx.x == 0) {
        s_t0 = moe_globaltimer();
        if (prof) {
            const unsigned long long now = moe_globaltimer();
            // close the previous layer; the very first one has no predecessor to close
            if (g_moe_layer_n > 0) {
                atomicAdd(&g_moe_layer_ns, now - g_moe_layer_t0);
            }
            atomicAdd(&g_moe_layer_n, 1ull);
            g_moe_layer_t0  = now;
            g_moe_fetch_t0  = now;
        }
    }
    int32_t * owner = shm;            // [n_expert]: smallest index of the ids that select the expert, then -2 - slot
    int32_t * cnt   = shm + n_expert; // [n_expert]: number of ids that select the expert (CPU help only)
    __shared__ int s_nt, s_nm, s_tr, s_nmo, s_nj;
    __shared__ int s_mo[GGML_MOE_CPU_MAX_JOBS]; // the experts of the misses (CPU help only)
    __shared__ int s_cpu[GGML_MOE_CPU_MAX_JOBS];
    // fork: box 路径的 job：s_box_e[j] 是第 j 个 box job 的专家号，j 本身就是它的 staging slot 号.
    //   只在 thread 0 的串行主循环里写，不需要原子操作.
    __shared__ int s_nbox;
    __shared__ int s_box_e[GGML_MOE_CPU_MAX_JOBS];

    int32_t * map   = st;
    int32_t * p_nt  = st + n_expert;
    int32_t * trace = p_nt + 1;
    int32_t * p_nm  = trace + 2*n_trace;
    int32_t * miss  = p_nm + 1;

    // fork: box 路径的参数（state row 尾部，见 moe_fetch_boxp）+ 该层的 per-expert device 地址表（desc[14]）.
    //   表项 0 = 这个专家没有 device address（L3 pageable / L4 GGUF），copy kernel 读不到它.
    const int32_t * boxp     = moe_fetch_boxp(st, n_expert, n_trace);
    int32_t       * dev_jobs = (int32_t *) boxp + 6; // [0] jobs, [1] bell sequence
    const bool      box_on   = (boxp[0] | boxp[1]) != 0;
    ggml_moe_cpu_box * box_h = (ggml_moe_cpu_box *) (uintptr_t) (((uint64_t) (uint32_t) boxp[1] << 32) | (uint32_t) boxp[0]);
    const int       box_max   = boxp[4] & 0x3fffffff;
    const bool      force_box = (boxp[4] >> 30) != 0;
    const int       box_il    = boxp[5];
    const int64_t * addr      = (const int64_t *) desc[14];
    const int       n_w       = (int) desc[0];

    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        owner[e] = 0x7fffffff;
        if (cpu.on) {
            cnt[e] = 0;
        }
    }
    if (threadIdx.x == 0) {
        s_nt   = 0;
        s_nm   = 0;
        s_tr   = 0;
        s_nmo  = 0;
        s_nj   = 0;
        s_nbox = 0;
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
                    // fork: 查 per-expert device 地址表。表项非 0 -> 现有的 copy 路径，语义不变（copy kernel
                    //   读的地址一定有效）；表项为 0 -> 这个专家没有 device address（L3 pageable / L4 GGUF）,
                    //   copy kernel 读不到它，必须由 CPU worker 搬进 staging、GPU 自旋等 ack（box 路径）.
                    //   这不是「挑哪些给 CPU」（那套是 s_cpu 的三重条件，为「CPU 算专家」设计的），是「必须给 CPU」:
                    //   不搬就读垃圾，没有选择余地。box 的 job 上限是 staging 容量，不沿用 cpu.max_jobs.
                    int box_j = -1;
                    if (box_on && (force_box || addr[(size_t) e*(size_t) n_w] == 0)) {
                        if (s_nbox < box_max) {
                            box_j = s_nbox++;
                            s_box_e[box_j] = e;
                        } else {
                            // fork: staging 溢出。fetch_enabled 保证一层的 distinct 专家数 <= n_tokens*n_expert_used
                            //   <= f_trans，而 box_max = f_trans，所以这条分支在正常配置下走不到.
                            //   置标志位让 host 在下一轮开头 fail loud，而不是静默读地址 0 的垃圾.
                            box_h->flags = box_h->flags | GGML_MOE_CPU_TIMEOUT;
                        }
                    }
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
                        // fork: 负的源索引 = staging slot（-1 - box_j），copy kernel 据此换源.
                        miss[2*m + 0] = box_j >= 0 ? -(1 + box_j) : e;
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
    // fork: box 路径：把本层的 (专家, staging slot) 写进 box，ring bell。CPU worker 收到后把专家.
    //   L3 / L4 搬进 staging 的对应 slot，然后 ack；k_moe_box_wait 在 copy kernel 之前等这个 ack.
    //   握手协议与 CPU help 完全一样（req / ack / il / n_jobs / job_e / job_i），数据区一个字节都不用:
    //   box 只搬字节、不算专家，所以 box 的 buffer 只有 header 那 4 KiB（CPU help 的 box 要 852 KiB 的 x 副本 + 结果）.
    //   dev_jobs（state row 末尾的两个 I32：job 数 + bell 序号）与 CPU help 共用，两条路径互斥.
    if (box_on) {
        if (threadIdx.x == 0) {
            const int nb = min(s_nbox, box_max);
            if (nb == 0) {
                dev_jobs[0] = 0; // 本层没有 box job：k_moe_box_wait 读一次就返.
            } else {
                volatile ggml_moe_cpu_box * b = box_h;
                for (int j = 0; j < nb; ++j) {
                    b->job_i[j] = j;          // staging slot
                    b->job_e[j] = s_box_e[j]; // expert
                }
                __threadfence_system();
                // fork: 全局唯一的 bell 序号（见 g_box_seq）. 只有 thread 0 走到这里，原子加一.
                const uint32_t seq = atomicAdd(&g_box_seq, 1u) + 1u;
                dev_jobs[0] = nb;
                dev_jobs[1] = (int32_t) seq;
                b->il     = box_il;
                b->n_jobs = nb;
                b->n_used = 0;
                b->n_tok  = 0;
                b->n_embd = 0;
                __threadfence_system();
                b->req = seq;
            }
        }
        return;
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

// fork: miss entry 的源地址。miss[2*m + 0] >= 0 是专家号，查该层的 per-expert device 地址表（desc[14]）;
//   < 0 是 staging slot（plan kernel 写的 -(1 + box_j)），查 staging 的静态地址表.
//   两张表分开：per-expert 表随 host 落脚点变化（forward 之间由 host 重建），staging 的表是静态的.
static __device__ __forceinline__ const void * moe_fetch_src(const int64_t * addr, const int64_t * stage_tab,
        const int k, const int n_w, const int w) {
    const int64_t * tab = k < 0 ? stage_tab : addr;
    const int      idx = k < 0 ? -1 - k : k;
    return (const void *) tab[(size_t) idx*(size_t) n_w + (size_t) w];
}

// fork: box path wait: wait for the CPU worker to move this layer's box job into staging and ack,
//   only then may the copy read staging. This used to be a separate k_moe_box_wait kernel; fusing it
//   into the copy kernel saves one launch per layer (about 3 us each, 123 us/token over 41 layers),
//   and in the steady state the wait returns after reading dev_jobs[0] once.
//   The 2 s TDR guard (Windows resets the driver after 2 s) and the __nanosleep(200) backoff are
//   taken from the kernel this replaces.
static __device__ __forceinline__ void moe_box_wait_dev(const int32_t * st, const int n_expert, const int n_trace) {
    const int32_t * wboxp = moe_fetch_boxp(const_cast<int32_t *>(st), n_expert, n_trace);
    if ((wboxp[0] | wboxp[1]) == 0) {
        return; // no box path
    }
    const int32_t * wjobs = wboxp + 6;
    if (wjobs[0] <= 0) {
        return; // no box job for this layer
    }
    ggml_moe_cpu_box * wbox = (ggml_moe_cpu_box *) (uintptr_t) (((uint64_t) (uint32_t) wboxp[1] << 32) | (uint32_t) wboxp[0]);
    volatile ggml_moe_cpu_box * wb = wbox;
    const uint32_t wwant = (uint32_t) wjobs[1];
    const long long wt0 = clock64();
    for (;;) {
        if (wb->ack == wwant) {
            __threadfence_system();
            return;
        }
        // about 1-2 s at the GPU clock: never hang the GPU (Windows resets the driver after 2 s)
        if (clock64() - wt0 > 2000000000LL) {
            wb->flags = wb->flags | GGML_MOE_CPU_TIMEOUT;
            return;
        }
        __nanosleep(200);
    }
}

static __global__ void k_moe_fetch_copy(const int32_t * __restrict__ p_nm, const int64_t * __restrict__ desc,
        const int32_t * __restrict__ st, const int n_expert, const int n_trace, const int prof) {
    // fork: the box path wait is fused into this kernel (see moe_box_wait_dev). Every block waits once
    //   on its thread 0 (same cache line, read only, no contention), then synchronizes inside the block.
    if (threadIdx.x == 0) {
        moe_box_wait_dev(st, n_expert, n_trace);
    }
    __syncthreads();
    const int n_miss = p_nm[0];
    if (prof && threadIdx.x == 0 && blockIdx.x == 0) {
        // the steady state is n_miss == 0, so this is where the op ends in practice
        atomicAdd(&g_moe_fetch_ns, (unsigned long long) (moe_globaltimer() - g_moe_fetch_t0));
        atomicAdd(&g_moe_fetch_n,  1ull);
    }
    if (n_miss == 0) {
        return;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        g_cp_t0 = moe_globaltimer();
    }
    const int32_t * miss = p_nm + 1;
    const int n_w = (int) desc[0];
    // fork: staging 的 device 地址表在 state row 尾部（box 参数的第 2、3 个 I32），见 moe_fetch_boxp.
    const int32_t * boxp = moe_fetch_boxp(const_cast<int32_t *>(st), n_expert, n_trace);
    const int64_t * stage_tab = (const int64_t *) (uintptr_t) (((uint64_t) (uint32_t) boxp[3] << 32) | (uint32_t) boxp[2]);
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
        const uint4 * src = (const uint4 *) moe_fetch_src(addr, stage_tab, miss[2*m + 0], n_w, w);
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
                const uint8_t * src = (const uint8_t *) moe_fetch_src(addr, stage_tab, miss[2*m + 0], n_w, w);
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
    // CPU-side cost of one MoE fetch op: argument decoding + 3 kernel launches.
    // GGML_MOE_FETCH_PROF=N prints the average every N calls (default off).
    static int64_t prof_us = 0, prof_n = 0;
    static const int64_t prof_every = getenv("GGML_MOE_FETCH_PROF") ? atoll(getenv("GGML_MOE_FETCH_PROF")) : 0;
    const int64_t prof_t0 = prof_every > 0 ? ggml_time_us() : 0;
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
    // getenv walks the whole environment on every call: it has to be hoisted into a static, or it
    // costs about a microsecond per layer per token (41 layers -> tens of microseconds per token).
    static const bool fetch_fixed = getenv("GGML_MOE_FETCH_FIXED") != nullptr;
    // GPU-side timing is off unless asked for: the kernels take it as a parameter (constant bank) so
    // that the default path pays nothing for it.
    static const int fetch_gpu_prof = getenv("GGML_MOE_FETCH_GPUPROF") != nullptr ? 1 : 0;
    k_moe_fetch_plan<<<1, 256, 2*n_expert*sizeof(int32_t), stream>>>((const int32_t *) ids->data, n_ids, st, (int32_t *) pool->data,
            n_expert, n_trace, tbase, n_trans, (int32_t *) dst->data, fetch_fixed,
            plan_pre < 0 ? 0 : (plan_pre > MOE_FETCH_PLAN_PRE ? MOE_FETCH_PLAN_PRE : plan_pre), cpu, (const int64_t *) desc->data,
            fetch_gpu_prof);

    // fork: box 路径的等待已经并进 k_moe_fetch_copy（见那里的注释），这里不再单独发射。

    static const bool nocopy = getenv("GGML_MOE_FETCH_NOCOPY") != nullptr; // measurement only: wrong outputs
    if (nocopy) {
        return;
    }
    const int32_t * p_nm = st + n_expert + 1 + 2*n_trace;
    k_moe_fetch_copy<<<FETCH_COPY_BLOCKS, 256, 0, stream>>>(p_nm, (const int64_t *) desc->data, st, n_expert, n_trace, fetch_gpu_prof);
    CUDA_CHECK(cudaGetLastError());

    if (prof_every > 0) {
        prof_us += ggml_time_us() - prof_t0;
        prof_n++;
        if (prof_n % prof_every == 0) {
            fprintf(stderr, "fetch-prof: %lld calls | %.2f us per call\n", (long long) prof_n, (double) prof_us/prof_n);
            prof_us = prof_n = 0;
        }
    }
}

// Read the GPU-side accumulators of the MoE fetch op. Must be called outside a CUDA graph capture:
// cudaMemcpyFromSymbol is a synchronous API and fails inside a capture.
extern "C" __declspec(dllexport) void ggml_cuda_moe_fetch_gpu_stats(int64_t * ns, int64_t * n,
        int64_t * layer_ns, int64_t * layer_n) {
    unsigned long long v_ns = 0, v_n = 0, l_ns = 0, l_n = 0;
    cudaMemcpyFromSymbol(&v_ns, g_moe_fetch_ns, sizeof(v_ns));
    cudaMemcpyFromSymbol(&v_n,  g_moe_fetch_n,  sizeof(v_n));
    cudaMemcpyFromSymbol(&l_ns, g_moe_layer_ns, sizeof(l_ns));
    cudaMemcpyFromSymbol(&l_n,  g_moe_layer_n,  sizeof(l_n));
    *ns       = (int64_t) v_ns;
    *n        = (int64_t) v_n;
    *layer_ns = (int64_t) l_ns;
    *layer_n  = (int64_t) l_n;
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
