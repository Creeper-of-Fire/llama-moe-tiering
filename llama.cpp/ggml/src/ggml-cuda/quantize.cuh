#pragma once

#include "common.cuh"
#include "mmq.cuh"

#include <cstdint>
#include <vector>

#define CUDA_QUANTIZE_BLOCK_SIZE     256
#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

static_assert(MATRIX_ROW_PADDING %    CUDA_QUANTIZE_BLOCK_SIZE      == 0, "Risk of out-of-bounds access.");
static_assert(MATRIX_ROW_PADDING % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

typedef void (*quantize_cuda_t)(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_row_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// rms_norm -> quantize_q8_1.
//
// A quantized matmul that reads the result of an rms_norm as its src1 can skip its own
// quantization when the rms_norm writes the Q8_1 copy as well: both are one pass over a small
// tensor, so what they cost is the launch, not the bytes. The copies live in one device buffer
// that is allocated before a capture starts and never freed, because a captured CUDA graph keeps
// the addresses baked in and replays into them long after the build returned.
struct ggml_cuda_preq_slot {
    const ggml_tensor * src1;   // the tensor ggml_cuda_mul_mat_vec_q reads
    const ggml_tensor * writer; // the tensor whose producer writes the Q8_1 copy
    void *             q8_1;
    int64_t            ne10;
};

// resets the bump allocator and the table; call it before a graph build, outside a capture
void ggml_cuda_preq_begin();

// nbytes of Q8_1 blocks, or nullptr when the buffer is full (the caller then leaves the fusion off)
void * ggml_cuda_preq_alloc(size_t nbytes);

void ggml_cuda_preq_add(const ggml_tensor * src1, const ggml_tensor * writer, void * q8_1, int64_t ne10);

const ggml_cuda_preq_slot * ggml_cuda_preq_find_src1(const ggml_tensor * src1);
const ggml_cuda_preq_slot * ggml_cuda_preq_find_writer(const ggml_tensor * writer);

void quantize_mmq_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_mmq_fp4_cuda(const float *   x,
                             const int32_t * ids,
                             void *          vy,
                             float *         scale,
                             ggml_type       type_src0,
                             bool            use_aligned_float8,
                             int64_t         ne00,
                             int64_t         s01,
                             int64_t         s02,
                             int64_t         s03,
                             int64_t         ne0,
                             int64_t         ne1,
                             int64_t         ne2,
                             int64_t         ne3,
                             cudaStream_t    stream);

// quantize each token once and scatter the block to its compact rows (via the inverse map)
void quantize_scatter_mmq_fp4_cuda(const float *   x,
                                   const int32_t * ids_src1_inv,
                                   void *          vy,
                                   float *         scale,
                                   ggml_type       type_src0,
                                   bool            use_aligned_float8,
                                   int64_t         ne00,
                                   int64_t         stride_token,
                                   int64_t         ne0,
                                   int64_t         n_tokens,
                                   int64_t         nrows_dst,
                                   int             n_expert_used,
                                   cudaStream_t    stream);

void quantize_scatter_mmq_q8_1_cuda(const float *   x,
                                    const int32_t * ids_src1_inv,
                                    void *          vy,
                                    ggml_type       type_src0,
                                    int64_t         ne00,
                                    int64_t         stride_token,
                                    int64_t         ne0,
                                    int64_t         n_tokens,
                                    int64_t         nrows_dst,
                                    int             n_expert_used,
                                    cudaStream_t    stream);
