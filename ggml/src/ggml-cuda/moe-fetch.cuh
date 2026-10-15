#pragma once

#include "common.cuh"

void ggml_cuda_op_moe_fetch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_moe_cpu_recv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_copy_list(cudaStream_t stream, const void * list_dev, int n);
