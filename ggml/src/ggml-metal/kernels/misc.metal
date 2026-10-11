#include "common.h"

kernel void kernel_argmax_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint  tgpig[[threadgroup_position_in_grid]],
        uint  tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint    ntg[[threads_per_threadgroup]]) {
    device const float * x_row = (device const float *) ((device const char *) src0 + tgpig * args.nb01);

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i00 = tpitg; i00 < args.ne00; i00 += ntg) {
        if (x_row[i00] > lmax) {
            lmax = x_row[i00];
            larg = i00;
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    device int32_t * dst_i32 = (device int32_t *) dst;

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        dst_i32[tgpig] = arg_val_reduced;

        return;
    }

    dst_i32[tgpig] = arg_val;
}

kernel void kernel_diag_f32(
        constant ggml_metal_kargs_diag & args,
        device   const char * src0,
        device         char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;

    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *)(src0 +                i2*args.nb02 + i3*args.nb03);
    device       float * dst_ptr  = (device       float *)(dst  + i1*args.nb01 + i2*args.nb2  + i3*args.nb3);

    for (int i0 = tiitg; i0 < args.ne0; i0 += NW) {
        dst_ptr[i0] = i0 == i1 ? src0_ptr[i0] : 0.0f;
    }
}

kernel void kernel_roll_f32(
    constant ggml_metal_kargs_roll & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *) src0;
    device       float * dst_ptr  = (device       float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        // apply shifts and wrap around
        int64_t i00 = i0 - args.s0;
        int64_t i01 = i1 - args.s1;
        int64_t i02 = i2 - args.s2;
        int64_t i03 = i3 - args.s3;

        if (i00 < 0) { i00 += args.ne00; } else if (i00 >= args.ne00) { i00 -= args.ne00; }
        if (i01 < 0) { i01 += args.ne01; } else if (i01 >= args.ne01) { i01 -= args.ne01; }
        if (i02 < 0) { i02 += args.ne02; } else if (i02 >= args.ne02) { i02 -= args.ne02; }
        if (i03 < 0) { i03 += args.ne03; } else if (i03 >= args.ne03) { i03 -= args.ne03; }

        int64_t src_idx = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00 + i00;
        int64_t dst_idx = i3 *args.ne2 *args.ne1 *args.ne0  + i2 *args.ne1 *args.ne0  + i1 *args.ne0  + i0;

        dst_ptr[dst_idx] = src0_ptr[src_idx];
    }
}

constant bool FC_pad_circular [[function_constant(FC_PAD + 0)]];

// circular means on a torus, so the coordinates wrap around
static inline int32_t wrap_around(int32_t coord, int32_t size) {
    return (coord + size) % size;
}

kernel void kernel_pad_f32(
    constant ggml_metal_kargs_pad & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {
    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t k0 = tgpig.x/args.ne1;
    const int32_t i1 = tgpig.x - k0*args.ne1;

    const int32_t ne00 = args.ne00;
    const int32_t ne01 = args.ne01;
    const int32_t ne02 = args.ne02;
    const int32_t ne03 = args.ne03;

    int32_t i01 = i1 - args.lp1;
    int32_t i02 = i2 - args.lp2;
    int32_t i03 = i3 - args.lp3;

    if (FC_pad_circular) {
        i01 = wrap_around(i01, ne01);
        i02 = wrap_around(i02, ne02);
        i03 = wrap_around(i03, ne03);
    }

    device float * dst_ptr = (device float *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1);

    // the row lies in the padded region, so no source row backs it
    if (i01 < 0 || i01 >= ne01 ||
        i02 < 0 || i02 >= ne02 ||
        i03 < 0 || i03 >= ne03) {
        for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
            const int32_t i0 = k0*1024 + tpitg.x + l0;
            if (i0 >= args.ne0) {
                break;
            }

            dst_ptr[i0] = 0.0f;
        }

        return;
    }

    device const char * src0_row = src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01;

    for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
        const int32_t i0 = k0*1024 + tpitg.x + l0;
        if (i0 >= args.ne0) {
            break;
        }

        int32_t i00 = i0 - args.lp0;

        if (FC_pad_circular) {
            i00 = wrap_around(i00, ne00);
        }

        dst_ptr[i0] = i00 >= 0 && i00 < ne00 ? *((device const float *) (src0_row + i00*args.nb00)) : 0.0f;
    }
}

// TODO: this is slow - optimize
kernel void kernel_pad_reflect_1d_f32(
    constant   ggml_metal_kargs_pad_reflect_1d & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3  tgpg[[threadgroups_per_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    const int64_t i03 = i3;
    const int64_t i02 = i2;
    const int64_t i01 = i1;

    device const float * src0_ptr = (device const float *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       float * dst_ptr  = (device       float *) (dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1);

    if (i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
        for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
            if (i0 < args.p0) {
                dst_ptr[i0] = src0_ptr[args.p0 - i0];
            } else if (i0 < args.ne0 - args.p1) {
                dst_ptr[i0] = src0_ptr[i0 - args.p0];
            } else {
                dst_ptr[i0] = src0_ptr[(args.ne0 - args.p1 - args.p0) - (args.p1 + 1 - (args.ne0 - i0)) - 1];
            }
        }
    }
}

kernel void kernel_arange_f32(
    constant   ggml_metal_kargs_arange & args,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    device float * dst_ptr = (device float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_ptr[i0] = args.start + args.step * i0;
    }
}

kernel void kernel_timestep_embedding_f32(
    constant  ggml_metal_kargs_timestep_embedding & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    int i = tgpig.x;
    device float * embed_data = (device float *)(dst + i*args.nb1);

    int half_ = args.dim / 2;
    for (int j = tpitg.x; j < half_; j += ntg.x) {
        float timestep = ((device float *)src0)[i];
        float freq = (float)exp(-log((float)args.max_period) * j / half_);
        float arg = timestep * freq;
        embed_data[j        ] = cos(arg);
        embed_data[j + half_] = sin(arg);
    }

    if (args.dim % 2 != 0 && tpitg.x == 0) {
        embed_data[2 * half_] = 0.f;
    }
}

kernel void kernel_opt_step_adamw_f32(
        constant    ggml_metal_kargs_opt_step_adamw & args,
        device       float * x,
        device const float * g,
        device       float * g_m,
        device       float * g_v,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    const float alpha  = pars[0];
    const float beta1  = pars[1];
    const float beta2  = pars[2];
    const float eps    = pars[3];
    const float wd     = pars[4];
    const float beta1h = pars[5];
    const float beta2h = pars[6];

    const float gi = g[gid];
    const float gmi = g_m[gid] * beta1 +      gi * (1.0f - beta1);
    const float gvi = g_v[gid] * beta2 + gi * gi * (1.0f - beta2);

    g_m[gid] = gmi;
    g_v[gid] = gvi;

    const float mh =      gmi * beta1h;
    const float vh = sqrt(gvi * beta2h) + eps;

    x[gid] = x[gid] * (1.0f - alpha * wd) - alpha * mh / vh;
}

kernel void kernel_opt_step_sgd_f32(
        constant    ggml_metal_kargs_opt_step_sgd & args,
        device       float * x,
        device const float * g,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    x[gid] = x[gid] * (1.0f - pars[0] * pars[1]) - pars[0] * g[gid];
}

template<typename T>
kernel void kernel_memset(
        constant ggml_metal_kargs_memset & args,
        device T * dst,
        uint tpig[[thread_position_in_grid]]) {
    dst[tpig] = args.val;
}

typedef decltype(kernel_memset<int64_t>) kernel_memset_t;

template [[host_name("kernel_memset_i64")]] kernel kernel_memset_t kernel_memset<int64_t>;

constant short FC_count_equal_nsg [[function_constant(FC_COUNT_EQUAL + 0)]];

template<typename T>
kernel void kernel_count_equal(
        constant ggml_metal_kargs_count_equal & args,
        device   const char * src0,
        device   const char * src1,
        device   atomic_int * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const short NSG = FC_count_equal_nsg;

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    if (i3 >= args.ne03 || i2 >= args.ne02 || i1 >= args.ne01) {
        return;
    }

    int sum = 0;

    device const char * base0 = src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03;
    device const char * base1 = src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13;

    for (int64_t i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        const T v0 = *(device const T *)(base0 + i0*args.nb00);
        const T v1 = *(device const T *)(base1 + i0*args.nb10);
        sum += (v0 == v1);
    }

    sum = simd_sum(sum);

    if (tiisg == 0) {
        shmem_i32[sgitg] = sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = 0.0f;
        if (tpitg.x < NSG) {
            v = shmem_i32[tpitg.x];
        }

        float total = simd_sum(v);
        if (tpitg.x == 0) {
            atomic_fetch_add_explicit(dst, (int32_t) total, memory_order_relaxed);
        }
    }
}

typedef decltype(kernel_count_equal<int32_t>) kernel_count_equal_t;

template [[host_name("kernel_count_equal_i32")]] kernel kernel_count_equal_t kernel_count_equal<int32_t>;

template <typename T>
kernel void kernel_snake(
        constant ggml_metal_kargs_snake & args,
        device const T     * x,
        device const float * a,
        device const float * inv_b,
        device       T     * dst,
        uint         tgpig [[threadgroup_position_in_grid]],
        uint         tpitg [[thread_position_in_threadgroup]],
        uint         ntg   [[threads_per_threadgroup]]) {

    const int idx = tgpig * ntg + tpitg;
    if (idx >= args.T * args.C) {
        return;
    }

    const int   c  = idx / args.T;  // x is [T, C], a / inv_b collapse to [1, C]
    const float xi = float(x[idx]);
    const float si = sin(a[c] * xi);
    dst[idx] = T(xi + si * si * inv_b[c]);
}

template [[host_name("kernel_snake_f32")]]  kernel void kernel_snake<float>(constant ggml_metal_kargs_snake &, device const float *, device const float *, device const float *, device float *, uint, uint, uint);
template [[host_name("kernel_snake_f16")]]  kernel void kernel_snake<half>(constant ggml_metal_kargs_snake &, device const half *, device const float *, device const float *, device half *, uint, uint, uint);
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_snake_bf16")]] kernel void kernel_snake<bfloat>(constant ggml_metal_kargs_snake &, device const bfloat *, device const float *, device const float *, device bfloat *, uint, uint, uint);
#endif

template<int N, typename src_t>
kernel void kernel_fwht(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NW;

    const float scale = 1.0f / sqrt((float) N);

    const int sg_per_tg = ntg.x / NW;
    const int64_t r = tgpig.x * sg_per_tg + sgitg;
    if (r >= args.nrows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int lane = tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = float(src[i*NW + lane])*scale;
    }
    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = val2 - val + 2*((lane & i) == 0)*val;
        }
    }

    for (int i = NW; i < N; i *= 2) {
        const int step = i / NW;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NW + lane] = reg[i];
    }
}

// Wide blocks: one row per threadgroup instead of per simdgroup, so each thread keeps
// N/NT values rather than N/32. Butterflies below the simdgroup width still shuffle;
// those up to NT go through threadgroup memory; the rest stay in registers.
// TODO: try avoiding branch https://github.com/ggml-org/llama.cpp/pull/29094#discussion_r4049563223
// TODO: try to unroll loops
template<int N, int NT, typename src_t>
kernel void kernel_fwht_tg(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NT;

    threadgroup float shmem[N];

    const float scale = 1.0f / sqrt((float) N);

    const int64_t r = tgpig.x;
    if (r >= args.nrows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid = sgitg * NW + tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = float(src[i*NT + tid])*scale;
    }

    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
    }

    for (int i = NW; i < NT; i *= 2) {
        for (int j = 0; j < NE; j++) {
            shmem[j*NT + tid] = reg[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = shmem[j*NT + (tid ^ i)];
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = NT; i < N; i *= 2) {
        const int step = i / NT;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NT + tid] = reg[i];
    }
}

typedef decltype(kernel_fwht<64, float>) kernel_fwht_f32_t;
typedef decltype(kernel_fwht<64, half>)  kernel_fwht_f16_t;

template [[host_name("kernel_fwht_f32_64")]]  kernel kernel_fwht_f32_t kernel_fwht<64,  float>;
template [[host_name("kernel_fwht_f32_128")]] kernel kernel_fwht_f32_t kernel_fwht<128, float>;
template [[host_name("kernel_fwht_f32_256")]] kernel kernel_fwht_f32_t kernel_fwht<256, float>;

template [[host_name("kernel_fwht_f16_64")]]  kernel kernel_fwht_f16_t kernel_fwht<64,  half>;
template [[host_name("kernel_fwht_f16_128")]] kernel kernel_fwht_f16_t kernel_fwht<128, half>;
template [[host_name("kernel_fwht_f16_256")]] kernel kernel_fwht_f16_t kernel_fwht<256, half>;

template [[host_name("kernel_fwht_f32_512")]]  kernel kernel_fwht_f32_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_1024")]] kernel kernel_fwht_f32_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_2048")]] kernel kernel_fwht_f32_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_4096")]] kernel kernel_fwht_f32_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_8192")]] kernel kernel_fwht_f32_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, float>;

template [[host_name("kernel_fwht_f16_512")]]  kernel kernel_fwht_f16_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_1024")]] kernel kernel_fwht_f16_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_2048")]] kernel kernel_fwht_f16_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_4096")]] kernel kernel_fwht_f16_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_8192")]] kernel kernel_fwht_f16_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, half>;

constant int FC_dsv4_hc_n_hc [[function_constant(FC_DSV4_HC + 0)]];

kernel void kernel_dsv4_hc_comb_f32(
        constant ggml_metal_kargs_dsv4_hc_comb & args,
        device const char * mixes,
        device const char * scale,
        device const char * base,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;
    constexpr ushort comb_offset = 2*hc;

    const int it = tgpig.x*ntg.y + sgitg;
    if (it >= args.n_tokens) {
        return;
    }

    float scale_lane = 0.0f;
    if (tiisg == 0) {
        scale_lane = *(device const float *) (scale + 2*args.nb_s0);
    }
    const float scale_comb = simd_shuffle(scale_lane, 0);

    float v = 0.0f;
    if (tiisg < hc*hc) {
        v = *(device const float *) (mixes + (comb_offset + tiisg)*args.nb_m0 + it*args.nb_m1)*scale_comb
          + *(device const float *) (base   + (comb_offset + tiisg)*args.nb_b0);
    }

    // Softmax across destinations (the four contiguous lanes for each source).
    float vmax = max(v, simd_shuffle_xor(v, 1));
    vmax = max(vmax, simd_shuffle_xor(vmax, 2));
    v = exp(v - vmax);

    float sum = v + simd_shuffle_xor(v, 1);
    sum += simd_shuffle_xor(sum, 2);
    v = v/sum + args.eps;

    // Normalize columns: equal destination indices are four lanes apart.
    sum = v + simd_shuffle_xor(v, 4);
    sum += simd_shuffle_xor(sum, 8);
    v /= sum + args.eps;

    for (int i = 1; i < args.n_iter; ++i) {
        sum = v + simd_shuffle_xor(v, 1);
        sum += simd_shuffle_xor(sum, 2);
        v /= sum + args.eps;

        sum = v + simd_shuffle_xor(v, 4);
        sum += simd_shuffle_xor(sum, 8);
        v /= sum + args.eps;
    }

    if (tiisg < hc*hc) {
        const ushort idst = tiisg & 3;
        const ushort isrc = tiisg >> 2;
        *(device float *) (dst + idst*args.nb_d0 + isrc*args.nb_d1 + it*args.nb_d2) = v;
    }
}

kernel void kernel_dsv4_hc_pre_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * weights,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x + i0*args.nb_x0 + it*args.nb_x2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        const float wv = *(device const float *) (weights + ih*args.nb_w0 + it*args.nb_w1);
        result = fma(xv, wv, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

kernel void kernel_dsv4_hc_pre_gated_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * gate,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x    + i0*args.nb_x0 + it*args.nb_x2;
    device const char * gb = gate + i0*args.nb_w0 + it*args.nb_w2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float g  = 1.0f/(1.0f + exp(-*(device const float *) (gb + ih*args.nb_w1)));
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        result = fma(xv, g, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

#if defined(GGML_METAL_HAS_BF16) && __METAL_VERSION__ >= 320

#define HC_MIX_NSG 8

// grid-wide barrier for a dispatch whose threadgroups are all resident.
// data written before it by any threadgroup is visible after it (coherent(device) + device fences)
static inline void hc_grid_sync(device atomic_uint * arrive, uint target, ushort tid, device atomic_uint * err) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_fetch_add_explicit(arrive, 1u, memory_order_relaxed);
        uint spins = 0;
        while (atomic_load_explicit(arrive, memory_order_relaxed) < target) {
            if (++spins > (1u << 24)) {
                atomic_store_explicit(err, 1u, memory_order_relaxed);
                break;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

// decode hyper-connection mix, hc = 4, one token:
//   xn  = rms_norm(x)*w_norm                       (per stream)
//   inj = W_inject xn,  lo = silu(s_in*(W_down xn) + b_in)
//   mixed[i] = pre_scale * sum_c xn[i,c]*sigmoid((W_up lo)[c*n_embd + i])
// 8 bf16 (one 16-byte load) -> two float4
static inline void hc_bf16x8(uint4 u, thread float4 & lo, thread float4 & hi) {
    lo = float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xffff0000u),
                as_type<float>(u.y << 16), as_type<float>(u.y & 0xffff0000u));
    hi = float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xffff0000u),
                as_type<float>(u.w << 16), as_type<float>(u.w & 0xffff0000u));
}

kernel void kernel_hc_mix_bf16(
        constant ggml_metal_kargs_hc_mix & args,
        device const char * x,
        device const char * wn,
        device const char * wd,
        device const char * wi,
        device const char * wu,
        device       char * inj,
        device       char * mixed,
        device coherent(device) char * sync,
        threadgroup float * shmem [[threadgroup(0)]],
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int hc = 4;
    constexpr int RB = 4;       // rows per simdgroup in phase 1
    constexpr int KS = 2*hc;    // K segments in phase 1 (two per stream)
    constexpr int NO = 4;       // outputs per simdgroup in phase 2
    constexpr int L1 = 5;       // 16-byte loads per lane and row, phase 1: (n_embd/2)/8/32
    constexpr int L2 = 5;       // 16-byte loads per lane and row, phase 2: n_lo/8/8

    device atomic_uint * arrive = (device atomic_uint *) sync + 2*args.slot;
    device atomic_uint * exitc  = (device atomic_uint *) sync + 2*args.slot + 1;
    device atomic_uint * err    = (device atomic_uint *) sync + 2*256;
    device coherent(device) float * part = (device coherent(device) float *) (sync + 4096); // [n_rows][KS]
    device coherent(device) float * sqp  = part + 1032*KS;                                  // [KS]

    const int n_embd  = args.n_embd;
    const int n_lo    = args.n_lo;
    const int n_rows  = n_lo + hc;
    const int n_rb    = n_rows/RB;
    const int g       = tgpig*HC_MIX_NSG + sgitg;
    const int n_sg    = args.n_tg*HC_MIX_NSG;
    const int seg     = n_embd/2;
    const int n_items = n_rb*KS;

    const int it0 = min((int) tgpig*HC_MIX_NSG, n_items - 1);
    const int it1 = min((int) tgpig*HC_MIX_NSG + HC_MIX_NSG - 1, n_items - 1);
    const int kl  = it0 / n_rb;
    const int kh  = it1 / n_rb;

    if (args.phases & 12) {
        device const float4 * w4 = (device const float4 *) ((args.phases & 4) ? wd : wu);
        const uint n4  = (uint) (n_lo*hc*n_embd*2/16);
        const uint gsz = args.n_tg*32*HC_MIX_NSG;
        const uint gid = tgpig*32*HC_MIX_NSG + tid;
        float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0; uint j = gid;
        for (; j + 3*gsz < n4; j += 4*gsz) { a0 += w4[j]; a1 += w4[j+gsz]; a2 += w4[j+2*gsz]; a3 += w4[j+3*gsz]; }
        for (; j < n4; j += gsz) a0 += w4[j];
        const float4 aa = a0 + a1 + a2 + a3;
        if (aa.x == 12345.0f) { *(device float *) mixed = aa.y; }
    }

    // ---- phase 1: item = (segment ks, row block rb)
    if (args.phases & 1) {
        const int  item = g;
        const bool has  = item < n_items;
        const int  ks   = has ? item / n_rb : 0;
        const int  rb   = has ? item % n_rb : 0;
        const int  c    = ks / 2;
        const int  i0   = (ks % 2)*seg;

        // weight loads first: they do not depend on anything computed here
        uint4 u[RB][L1];
        if (has) {
            FOR_UNROLL (int r = 0; r < RB; ++r) {
                const int row = rb*RB + r;
                device const uint4 * wr = (device const uint4 *) ((row < n_lo
                    ? (device const bfloat *) (wd + row*args.nb_down1)
                    : (device const bfloat *) (wi + (row - n_lo)*args.nb_inj1)) + c*n_embd + i0);
                FOR_UNROLL (int k = 0; k < L1; ++k) {
                    u[r][k] = wr[tiisg + 32*k];
                }
            }
        }

        // y = x*w_norm for this threadgroup's segments, and the sum of squares of x per segment
        threadgroup float * qs = shmem + 2*seg;   // [2][HC_MIX_NSG]
        float q[2] = { 0.0f, 0.0f };
        for (int e = tid*4; !(args.phases & 16) && e < (kh - kl + 1)*seg; e += 32*HC_MIX_NSG*4) {
            const int kse = kl + e/seg;
            const int ce  = kse/2;
            const int ie  = (kse%2)*seg + e%seg;
            const float4 xv = *(device const float4 *) (x  + ce*args.nb_x1  + ie*sizeof(float));
            const float4 wv = *(device const float4 *) (wn + ce*args.nb_wn1 + ie*sizeof(float));
            *(threadgroup float4 *) (shmem + e) = xv*wv;
            if (e < seg) { q[0] += dot(xv, xv); } else { q[1] += dot(xv, xv); }
        }
        q[0] = simd_sum(q[0]);
        q[1] = simd_sum(q[1]);
        if (tiisg == 0) {
            qs[sgitg] = q[0];
            qs[HC_MIX_NSG + sgitg] = q[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2 && kl + (int) tid <= kh) {
            const int kse = kl + tid;
            // the threadgroup holding row block 0 of a segment publishes its sum
            if (kse*n_rb >= it0 && kse*n_rb <= it1) {
                float t = 0.0f;
                for (int k = 0; k < HC_MIX_NSG; ++k) {
                    t += qs[tid*HC_MIX_NSG + k];
                }
                sqp[kse] = t;
            }
        }

        if (has) {
            threadgroup const float * ys = shmem + (ks - kl)*seg;
            float acc[RB] = { 0.0f };
            if (args.phases & 32) {
                FOR_UNROLL (int k = 0; k < L1; ++k) {
                    FOR_UNROLL (int r = 0; r < RB; ++r) {
                        acc[r] += as_type<float>(u[r][k].x ^ u[r][k].y ^ u[r][k].z ^ u[r][k].w);
                    }
                }
            } else
            FOR_UNROLL (int k = 0; k < L1; ++k) {
                const int j = tiisg + 32*k;
                const float4 y0 = *(threadgroup const float4 *) (ys + 8*j);
                const float4 y1 = *(threadgroup const float4 *) (ys + 8*j + 4);
                FOR_UNROLL (int r = 0; r < RB; ++r) {
                    float4 lo, hi;
                    hc_bf16x8(u[r][k], lo, hi);
                    acc[r] += dot(lo, y0) + dot(hi, y1);
                }
            }
            FOR_UNROLL (int r = 0; r < RB; ++r) {
                acc[r] = simd_sum(acc[r]);
            }
            if (tiisg == 0) {
                FOR_UNROLL (int r = 0; r < RB; ++r) {
                    part[(rb*RB + r)*KS + ks] = acc[r];
                }
            }

        }
    }

    // ---- phase 2 weights into registers before the sync: row (cs*n_embd + io), lane part8 reads
    //      the 16-byte chunks part8, part8 + 8, ... so 8 lanes cover one 128-byte line per step
    const int cs    = tiisg/8;
    const int part8 = tiisg%8;
    uint4 v[NO][L2];
    const bool p2 = (args.phases & 2) != 0;
    if (p2) {
        FOR_UNROLL (int o = 0; o < NO; ++o) {
            const int io = min(g + o*n_sg, n_embd - 1);
            device const uint4 * wrow = (device const uint4 *) (wu + (cs*n_embd + io)*args.nb_up1);
            FOR_UNROLL (int k = 0; k < L2; ++k) {
                v[o][k] = wrow[part8 + 8*k];
            }
        }
    }

    float xe[NO];
    float we[NO];
    FOR_UNROLL (int o = 0; o < NO; ++o) {
        const int io = min(g + o*n_sg, n_embd - 1);
        xe[o] = *(device const float *) (x  + cs*args.nb_x1  + io*sizeof(float));
        we[o] = *(device const float *) (wn + cs*args.nb_wn1 + io*sizeof(float));
    }

    hc_grid_sync(arrive, (uint) args.n_tg, tid, err);

    // ---- per threadgroup: rms scales, silu(down) into threadgroup memory, inject from tg 0
    float r[hc];
    FOR_UNROLL (int c = 0; c < hc; ++c) {
        const float mean = (sqp[2*c] + sqp[2*c + 1])/n_embd;
        r[c] = 1.0f/sqrt(mean + args.eps);
    }
    for (int k = tid; k < n_rows; k += 32*HC_MIX_NSG) {
        const float4 pa = *(device coherent(device) const float4 *) (part + k*KS);
        const float4 pb = *(device coherent(device) const float4 *) (part + k*KS + 4);
        const float vv = (pa.x + pa.y)*r[0] + (pa.z + pa.w)*r[1] + (pb.x + pb.y)*r[2] + (pb.z + pb.w)*r[3];
        if (k < n_lo) {
            const float t = args.s_in*vv + args.b_in;
            shmem[k] = t / (1 + exp(-t));
        } else if (tgpig == 0) {
            *(device float *) (inj + (k - n_lo)*args.nb_inj_d0) = vv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- phase 2: gate rows and the gated mean over the streams
    if (p2) {
        float sacc[NO];
        FOR_UNROLL (int o = 0; o < NO; ++o) {
            sacc[o] = 0.0f;
        }
        FOR_UNROLL (int k = 0; k < L2; ++k) {
            const int e = 8*(part8 + 8*k);
            const float4 a0 = *(threadgroup const float4 *) (shmem + e);
            const float4 a1 = *(threadgroup const float4 *) (shmem + e + 4);
            FOR_UNROLL (int o = 0; o < NO; ++o) {
                float4 lo, hi;
                hc_bf16x8(v[o][k], lo, hi);
                sacc[o] += dot(lo, a0) + dot(hi, a1);
            }
        }

        FOR_UNROLL (int o = 0; o < NO; ++o) {
            const int io = g + o*n_sg;
            float so = sacc[o];
            so += simd_shuffle_xor(so, 1);
            so += simd_shuffle_xor(so, 2);
            so += simd_shuffle_xor(so, 4);
            if (io >= n_embd) {
                continue;
            }

            const float xn = (xe[o]*r[cs])*we[o];
            const float gt = 1.0f/(1.0f + exp(-so));

            float result = 0.0f;
            FOR_UNROLL (int cc = 0; cc < hc; ++cc) {
                result = fma(simd_shuffle(xn, cc*8), simd_shuffle(gt, cc*8), result);
            }
            if (tiisg == 0) {
                *(device float *) (mixed + io*args.nb_mix_d0) = args.pre_scale*result;
            }
        }
    }

    // last threadgroup out resets the counter pair for the next dispatch on this slot
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        const uint old = atomic_fetch_add_explicit(exitc, 1u, memory_order_relaxed);
        if (old == (uint) args.n_tg - 1) {
            atomic_store_explicit(arrive, 0u, memory_order_relaxed);
            atomic_store_explicit(exitc,  0u, memory_order_relaxed);
        }
    }
}

#endif

// profiling: copy the [n_used, n_tok] expert ids of a MUL_MAT_ID into a snapshot area
kernel void kernel_prof_ids(
        constant int4 & a,            // n_used, n_tok, row stride in int32, snapshot offset in int32
        device const int32_t * ids,
        device       int32_t * snap,
        ushort tid [[thread_index_in_threadgroup]]) {
    for (int k = tid; k < a.x*a.y; k += 64) {
        snap[a.w + k] = ids[(k / a.x)*a.z + (k % a.x)];
    }
}

kernel void kernel_dsv4_hc_post_nocomb_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float post_lane = 0.0f;
    if (tiisg < hc) {
        post_lane = *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1);
        if (args.post_gate) {
            post_lane = args.post_s_in*post_lane + args.post_b_in;
            post_lane = 1 / (1 + exp(-post_lane));
            post_lane = args.post_s_out*post_lane + args.post_b_out;
        }
    }

    float post_reg[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(post_lane, idst);
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        const float rv = *(device const float *) (rb + idst*args.nb_r1);
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = xv*post_reg[idst] + rv;
    }
}

kernel void kernel_dsv4_hc_post_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device const char * comb,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float coeff_lane = 0.0f;
    if (tiisg < hc) {
        coeff_lane = *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1);
    } else if (tiisg < hc + hc*hc) {
        const ushort idx  = tiisg - hc;
        const ushort idst = idx & 3;
        const ushort isrc = idx >> 2;
        coeff_lane = *(device const float *) (comb + idst*args.nb_c0 + isrc*args.nb_c1 + it*args.nb_c2);
    }

    float post_reg[hc];
    float comb_reg[hc][hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(coeff_lane, idst);
    }
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            comb_reg[isrc][idst] = simd_shuffle(coeff_lane, hc + idst + hc*isrc);
        }
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    float result[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        result[idst] = xv*post_reg[idst];
    }

    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        const float rv = *(device const float *) (rb + isrc*args.nb_r1);
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            result[idst] = fma(rv, comb_reg[isrc][idst], result[idst]);
        }
    }

    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = result[idst];
    }
}

// read-only touch of a weight range (SLC prefetch); the sink write never happens in practice
kernel void kernel_prefetch_w(
        device const uint4 * src  [[buffer(0)]],
        device       uint  * sink [[buffer(1)]],
        constant     uint  & n    [[buffer(2)]],
        uint tid  [[thread_position_in_grid]],
        uint ntot [[threads_per_grid]]) {
    uint4 acc = uint4(0);
    for (uint i = tid; i < n; i += ntot) {
        acc ^= src[i];
    }
    if (acc.x == 0x9E3779B9u && acc.y == 0x7F4A7C15u && acc.z == 0x85EBCA6Bu && acc.w == 0xC2B2AE35u) {
        sink[tid & 255] = acc.x;
    }
}

// gated hyper-connection combine followed by the grouped RMS norm and its gamma of the next mixer
//   res[s] = x*post_s + residual[s];  xn[s] = (res[s]*rsqrt(mean(res[s]^2) + eps))*w[s]
// threadgroup (stream s, token t), args.n_embd/4 threads, one float4 each
kernel void kernel_hc_post_norm_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        constant float & eps,
        device const char * x,
        device const char * residual,
        device const char * post,
        device       char * dst,
        device const char * w,
        device       char * dst_n,
        constant uint64_t & nb_w1,
        constant uint64_t & nb_n1,
        constant uint64_t & nb_n2,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int is = tgpig.x;   // stream
    const int it = tgpig.y;   // token

    float p = *(device const float *) (post + is*args.nb_p0 + it*args.nb_p1);
    if (args.post_gate) {
        p = args.post_s_in*p + args.post_b_in;
        p = 1 / (1 + exp(-p));
        p = args.post_s_out*p + args.post_b_out;
    }

    const int i4 = tpitg.x;
    device const float4 * xv = (device const float4 *) (x + it*args.nb_x1);
    device const float4 * rv = (device const float4 *) (residual + is*args.nb_r1 + it*args.nb_r2);
    device       float4 * dv = (device       float4 *) (dst + is*args.nb_d1 + it*args.nb_d2);

    float4 v = 0.0f;
    float sumf = 0.0f;
    if (i4 < args.n_embd/4) {
        const float4 a = xv[i4], b = rv[i4];
        v = float4(a[0]*p + b[0], a[1]*p + b[1], a[2]*p + b[2], a[3]*p + b[3]);
        dv[i4] = v;
        sumf = dot(v, v);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.n_embd;
    const float scale = 1.0f/sqrt(mean + eps);

    if (i4 < args.n_embd/4) {
        device const float4 * wv = (device const float4 *) (w + is*nb_w1);
        device       float4 * nv = (device       float4 *) (dst_n + is*nb_n1 + it*nb_n2);
        nv[i4] = (v*scale)*wv[i4];
    }
}
