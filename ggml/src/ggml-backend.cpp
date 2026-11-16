// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <map>
#include <unordered_map>
#include <vector>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

// shared planning logic for allocating a list of tensors into one or more buffers of the given type
struct ggml_backend_buft_alloc_buffer_n_plan_item {
    size_t size;  // total bytes for this buffer
    int    first; // first tensor index (inclusive)
    int    last;  // last tensor index (exclusive)
};

using ggml_backend_buft_alloc_buffer_n_plan_t = std::vector<ggml_backend_buft_alloc_buffer_n_plan_item>;

static ggml_backend_buft_alloc_buffer_n_plan_t ggml_backend_buft_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_buft_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = ggml_backend_buft_get_max_size(buft);

    size_t cur_buf_size = 0;
    int    first        = 0;

    for (int i = 0; i < n_tensors; i++) {
        size_t this_size = 0;
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        // flush the current buffer if adding this tensor would exceed max_size
        if (cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            plan.push_back({ cur_buf_size, first, i });
            cur_buf_size = this_size;
            first        = i;
        } else {
            cur_buf_size += this_size;
        }
    }

    if (cur_buf_size > 0) {
        plan.push_back({ cur_buf_size, first, n_tensors });
    }

    return plan;
}

// default implementation of alloc_buffer_n
// allocates tensors from a list into one or more buffers of the given type
static ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        // allocate tensors in the current buffer
        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    // view of a pre-allocated tensor
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

// default implementation of get_alloc_size_n
// returns the total size that alloc_buffer_n_default would allocate for the given tensors
static size_t ggml_backend_buft_get_alloc_size_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        total += item.size;
    }
    return total;
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.alloc_buffer_n) {
        return buft->iface.alloc_buffer_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_alloc_buffer_n_default(buft, tensors, n_tensors);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

size_t ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.get_alloc_size_n) {
        return buft->iface.get_alloc_size_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_get_alloc_size_n_default(buft, tensors, n_tensors);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    GGML_ASSERT(buf->iface.memset_tensor != NULL && "memset not implemented by backend buffer");

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

// fork: number of "split done" events kept for the streaming of the host weights
// the upload of a split reuses the buffer of the split that was computed 2 splits ago
#define GGML_SCHED_COPY_DONE_EVENTS 4
// fork: one event per split, in a ring. the ring must be larger than the number of splits between two
// uses of the same destination buffer, so that the event of the last use is still in the ring
#define GGML_SCHED_COPY_SPLIT_EVENTS 256
// fork: a ring of events for the uploads. every host weight copy gets its own event, so that the
// event of an upload is never overwritten before the compute of the split has waited for it
#define GGML_SCHED_UPLOAD_EVENTS 8

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor ** inputs;
    int n_inputs;
    int inputs_capacity;
    // graph view of this split
    struct ggml_cgraph graph;
};

struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids; // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;      // [hash_set.size][n_backends][n_copies]

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    ggml_backend_sched_copy_callback callback_copy;
    void * callback_copy_user_data;

    // fork: streaming of the host weights on a second stream (FSDP/ZeRO-3 style)
    // the host weights of a split are uploaded on `copy_upload_backend` while the compute of the
    // previous split is still running on the compute backend
    ggml_backend_t       copy_upload_backend;
    ggml_backend_event_t copy_upload_event;              // recorded on the upload stream after an upload
    ggml_backend_event_t copy_upload_events[GGML_SCHED_UPLOAD_EVENTS]; // ring of upload events
    int                  copy_upload_event_idx;          // next free slot of the ring of upload events
    ggml_backend_event_t copy_done_events[GGML_SCHED_COPY_DONE_EVENTS]; // recorded on the compute stream after a split
    int                  copy_split_id;                   // index of the split that is currently being copied
    ggml_backend_event_t copy_graph_done_event;           // recorded on the compute stream after every split of a graph
    bool                 copy_graph_pending;              // true until the first host weight copy of the current graph
    // fork: the destination buffers of the host weight copies are reused by the splits that follow, and
    // the address of a buffer is only known once it has been allocated. the upload of a split must wait
    // for the compute of the split that used the same buffer last, so the last use of every address is
    // tracked here together with the event of the split that used it.
    // the map is only updated when a split is finished: a buffer that is used twice in the same split
    // must still see the event of the split before, otherwise the upload would not be ordered at all.
    std::unordered_map<void *, int64_t> copy_dst_last_use;
    std::vector<void *> copy_split_dst;                  // destinations that were copied in the current split
    ggml_backend_event_t copy_split_events[GGML_SCHED_COPY_SPLIT_EVENTS]; // one event per split, in a ring
    int64_t             copy_split_seq;                   // monotonically increasing counter of the computed splits
    // fork: dedicated staging buffer for the destinations of the host weight copies.
    // the destinations must not share memory with the temporaries of the compute: the allocator carves the
    // temporaries out of the blocks that it frees, so a block that held a host weight copy can be given to
    // a temporary of a later split. the upload of that split then writes into the address that the compute
    // of the split before is still reading, which corrupts the weights.
    // the staging buffer is a dedicated device buffer with a ring of slots: the copies of split i use the
    // slot i % n_slots, so that the upload of a split can be in flight while the compute of the previous
    // splits is still running (FSDP/ZeRO-3 style double buffering).
    ggml_backend_buffer_t copy_stage_buf;    // the staging buffer (device memory)
    size_t                copy_stage_size;   // size of the staging buffer in bytes
    size_t                copy_stage_slot;   // size of one slot in bytes
    int                   copy_stage_slots;  // number of slots of the ring
    // the slot of the staging buffer is the unit of reuse: the copies of the splits i and i+n_slots use
    // the same slot, so the upload of a split must wait for the compute of the split that used the slot
    // last. the map holds the sequence number of that split (-1 if the slot was never used).
    std::vector<int64_t>  copy_slot_last_use;
    std::unordered_map<void *, void *> copy_stage_last_addr;
    bool                  copy_stage_slot_used; // the current split uses the slot of the staging buffer

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    int debug;

    // used for debugging graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int debug_realloc;
    int debug_graph_size;
    int debug_prev_graph_size;
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

static bool ggml_backend_sched_is_host_weight(const struct ggml_tensor * t);
static void ggml_backend_sched_stage_host_weights(ggml_backend_sched_t sched);

// fork: number of previous splits whose host weight copies are kept alive by the allocator. this is the
// reuse distance of the destination buffers of the host weight copies: the upload of a split must not
// write into a buffer that the compute of a previous split is still reading. with a distance of 2 the
// upload of a split never touches a buffer of the split before, so the upload and the compute can run
// at the same time (double buffering, FSDP/ZeRO-3 style).
static int ggml_backend_sched_copy_keep_splits() {
    static const int n = getenv("GGML_SCHED_KEEP_SPLITS") ? atoi(getenv("GGML_SCHED_KEEP_SPLITS")) : 2;
    return n < 1 ? 1 : n;
}

// fork: the host weight copies that must be kept alive while the copies of split i are allocated.
// the copies of the previous `GGML_SCHED_KEEP_SPLITS` splits (that use the same backend) are kept alive, so
// that the allocator has to use a different destination buffer for each of them. without this the upload of
// split i (which runs on a second stream) could overwrite a buffer that the compute of a previous split is
// still reading.
// this function is the SINGLE source of truth: it is used to compute the budget of the graph node array
// (n_stream_dep_nodes) and to emit the dependency nodes. if the two ever disagree, the node array is
// overrun and the heap is corrupted, so they must not be computed separately.
static void ggml_backend_sched_copy_keep_list(
        ggml_backend_sched_t sched,
        int i,
        std::vector<struct ggml_tensor *> & keep) {
    const int n_keep = ggml_backend_sched_copy_keep_splits();
    for (int p = 1; p <= n_keep && i - p >= 0; p++) {
        struct ggml_backend_sched_split * prev = &sched->splits[i-p];
        if (prev->backend_id != sched->splits[i].backend_id) {
            continue;
        }
        for (int j = 0; j < prev->n_inputs; j++) {
            struct ggml_tensor * input = prev->inputs[j];
            if (!ggml_backend_sched_is_host_weight(input)) {
                continue;
            }
            const size_t input_id = hash_id(input);
            // only the copy that is actually used by the graph is a real node, keeping the others alive
            // would allocate additional (huge) weight buffers in VRAM for nothing
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, prev->backend_id, sched->cur_copy);
            if (input_cpy == NULL) {
                // no copy was created for this input (it is used directly by the backend)
                continue;
            }
            keep.push_back(input_cpy);
        }
    }
}

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    split->inputs_capacity = new_cap;
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                ggml_backend_t src_backend = ggml_backend_sched_get_tensor_backend(sched, src);
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL && *cur_backend_id == -1) {
            *cur_backend_id = tensor_backend_id(node->view_src);
            SET_CAUSE(node, "4.vsrc");
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        int cur_backend_id = split->backend_id;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            bool need_new_split = false;
            if (node_backend_id == cur_backend_id && split->n_inputs > 0) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                cur_backend_id = node_backend_id;
            }

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            if (sched->n_copies > 1) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        if (n_inputs >= split->inputs_capacity) {
                            ggml_backend_sched_split_inputs_grow(split);
                        }
                        split->inputs[n_inputs] = src;
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // pass 6: collect all input tensors into graph_inputs
    //         this includes inputs not consumed by any node (e.g. the embeddings input of a text-only batch) so that
    //         the graph composition does not depend on which inputs are used, which would otherwise cause graph
    //         reallocations when switching between different types of batches [GGML_SCHED_DEBUG_REALLOC]
    if (sched->n_copies > 1) {
        for (int i = 0; i < graph->n_leafs; i++) {
            struct ggml_tensor * leaf = graph->leafs[i];
            if ((leaf->flags & GGML_TENSOR_FLAG_INPUT) == 0) {
                continue;
            }

            const size_t leaf_id = hash_id(leaf);
            const int leaf_backend_id = tensor_backend_id(leaf);
            GGML_ASSERT(leaf_backend_id != -1); // all leafs should be assigned by now

            if (tensor_id_copy(leaf_id, leaf_backend_id, 0) == NULL) {
                ggml_backend_t backend = sched->backends[leaf_backend_id];
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * tensor_copy;
                    if (c == sched->cur_copy) {
                        tensor_copy = leaf; // use the original tensor as the current copy
                    } else {
                        tensor_copy = ggml_dup_tensor_layout(sched->ctx, leaf);
                        ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), leaf->name, c);
                    }
                    ggml_set_input(tensor_copy);
                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                    tensor_id_copy(leaf_id, leaf_backend_id, c) = tensor_copy;
                    SET_CAUSE(tensor_copy, "6.cpy");
                }
            }

            int n_graph_inputs = sched->n_graph_inputs++;
            if (n_graph_inputs >= sched->graph_inputs_capacity) {
                ggml_backend_sched_graph_inputs_grow(sched);
            }
            sched->graph_inputs[n_graph_inputs] = leaf;
        }
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & deps = *(std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> *) user_data;
            std::vector<ggml_tensor *> & keep = deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .user_data     = */ &alloc_deps,
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
    }

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }

    // fork: dependency nodes that keep the host weight copies of the previous split alive until the copies of
    // the current split have been allocated. This makes the copies of two consecutive splits use different
    // buffers, so that the upload of the current split (on a second stream) never overwrites the buffer that
    // the compute of the previous split is still reading.
    int n_stream_dep_nodes = 0;
    if (sched->copy_upload_backend != NULL) {
        std::vector<struct ggml_tensor *> keep;
        for (int i = 1; i < sched->n_splits; i++) {
            keep.clear();
            ggml_backend_sched_copy_keep_list(sched, i, keep);
            if (!keep.empty()) {
                n_stream_dep_nodes += (int) ((keep.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC);
            }
        }
    }

    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + n_dep_nodes + n_stream_dep_nodes;

    // remember the actual graph_size for performing reallocation checks later [GGML_SCHED_DEBUG_REALLOC]
    sched->debug_prev_graph_size = sched->debug_graph_size;
    sched->debug_graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;
    int n_stream_dep_nodes_added = 0;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        // fork: keep the host weight copies of the previous splits alive until the copies of this split
        // have been allocated (see n_stream_dep_nodes above). the number of splits that are kept alive
        // is the reuse distance of the destination buffers: the upload of a split writes into a buffer
        // that the compute of a previous split may still be reading. if the buffers of the split before
        // are alive, the allocator has to use a different buffer, and the upload of this split does not
        // have to wait for the compute of the split before at all.
        if (sched->copy_upload_backend != NULL && i > 0) {
            std::vector<struct ggml_tensor *> keep;
            ggml_backend_sched_copy_keep_list(sched, i, keep);
            if (!keep.empty()) {
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        dep->src[s] = keep[k + s];
                    }
                    // GGML_ASSERT and not assert: in a release build assert is compiled out and the node
                    // array would silently be overrun (heap corruption) instead of failing loudly
                    GGML_ASSERT(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_stream_dep_nodes_added++;
                }
                static const bool dep_log = getenv("GGML_SCHED_LOG_COPIES") != nullptr;
                if (dep_log) {
                    fprintf(stderr, "sched-dep: split %d keeps %zu tensors of %d previous splits\n", i, keep.size(), ggml_backend_sched_copy_keep_splits());
                }
            }
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(graph->nodes[j]);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);
    // fork: the same check for the dependency nodes that keep the host weight copies alive. if this ever
    // fails the node array was overrun and the heap is corrupted
    GGML_ASSERT(n_stream_dep_nodes_added == n_stream_dep_nodes);

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
    }

    // fork: the destinations of the host weight copies go into the dedicated staging buffer, so that the
    // allocator can not give their memory to a temporary of the compute (which would corrupt the weights
    // when the upload of a later split writes into the same address)
    ggml_backend_sched_stage_host_weights(sched);
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    if (backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        if (sched->debug_realloc > 0) {
            // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
            // example: https://github.com/ggml-org/llama.cpp/pull/17143
            const bool unexpected = !backend_ids_changed && sched->debug_prev_graph_size == sched->debug_graph_size;

            if (unexpected || sched->debug_realloc > 1) {
                GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                        sched->debug_graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
            }
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        for (int i = 0; i < sched->n_backends; i++) {
            ggml_backend_synchronize(sched->backends[i]);
        }
        // fork: the upload stream may still be writing into the buffers that are about to be recycled
        if (sched->copy_upload_backend != NULL) {
            ggml_backend_synchronize(sched->copy_upload_backend);
        }

        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

static bool ggml_backend_sched_is_host_weight(const struct ggml_tensor * t) {
    return t->buffer != NULL &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// fork: registry of the live staging buffers. the graph cache creates a scheduler per cached graph, so
// several schedulers stage their copies at the same time. if two of them get the same address the
// copies of one overwrite the copies of the other: the weights that are read then are the wrong ones.
struct ggml_stage_region {
    void * owner;   // the scheduler that owns the region
    size_t size;
};
static std::map<void *, ggml_stage_region> g_stage_regions;

// fork: put the destinations of the host weight copies into a dedicated staging buffer.
//
// The destinations of the host weight copies must not share memory with the temporaries of the compute:
// the allocator carves the temporaries out of the blocks that it frees, so a block that held a host
// weight copy can be given to a temporary of a later split. the upload of that split then writes into the
// address that the compute of the split before is still reading, which corrupts the weights.
//
// The staging buffer is a dedicated device buffer with a ring of slots. The copies of split i use the slot
// i % n_slots, so that the upload of a split can be in flight while the compute of the previous splits is
// still running (FSDP/ZeRO-3 style double buffering). The upload waits for the compute of the split that
// used the same slot last: the address of a slot is only ever used by a host weight copy, so the map of the
// last use (copy_dst_last_use) is exact for these addresses.
//
// The tensor is given a data pointer and a buffer of its own, so the allocator does not touch it at all
// (ggml_gallocr_is_allocated() is true for a tensor with data != NULL): the destination is never given to
// a temporary of the compute and the compute buffer does not have to hold it.
static void ggml_backend_sched_stage_host_weights(ggml_backend_sched_t sched) {
    if (sched->copy_upload_backend == NULL) {
        // the streaming path is not used: the copies are done synchronously, there is no race
        return;
    }

    // fork: GGML_SCHED_STAGE_OFF=1 disables the staging buffer completely, so that the destinations of
    // the host weight copies are allocated by the graph allocator as they were upstream. it tells
    // whether the staging is needed at all for correctness.
    static const bool stage_off = getenv("GGML_SCHED_STAGE_OFF") != nullptr;
    if (stage_off) {
        return;
    }

    static const int n_slots_env = getenv("GGML_SCHED_STAGE_SLOTS") ? atoi(getenv("GGML_SCHED_STAGE_SLOTS")) : 3;
    const int n_slots = n_slots_env < 1 ? 1 : n_slots_env;

    struct stage_copy {
        struct ggml_tensor * dst;
        const char * name;
        size_t nbytes;
        size_t alloc_bytes;
        size_t align;
    };

    std::vector<struct stage_copy> copies;    // the host weight copies of all splits, in order
    std::vector<int>              copy_split; // the split of every copy
    std::vector<size_t>           slot_used;  // the bytes used by the copies of every split
    size_t slot_size = 0;
    size_t max_align = 128;
    int    backend_id = -1;
    ggml_backend_buffer_type_t buft = NULL;

    slot_used.resize(sched->n_splits, 0);

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        for (int j = 0; j < split->n_inputs; j++) {
            struct ggml_tensor * input = split->inputs[j];
            if (!ggml_backend_sched_is_host_weight(input)) {
                continue;
            }
            struct ggml_tensor * input_cpy = tensor_id_copy(hash_id(input), split->backend_id, sched->cur_copy);
            if (input_cpy == NULL) {
                // no copy was created for this input (it is used directly by the backend)
                continue;
            }
            ggml_backend_buffer_type_t copy_buft = ggml_backend_get_default_buffer_type(sched->backends[split->backend_id]);
            if (ggml_backend_buft_is_host(copy_buft)) {
                // the copy goes to the host, it is not streamed
                continue;
            }
            if (backend_id == -1) {
                backend_id = split->backend_id;
                buft = copy_buft;
            } else if (split->backend_id != backend_id) {
                GGML_LOG_ERROR("%s: the host weight copies go to more than one backend, staging is disabled\n", __func__);
                return;
            }
            const size_t align       = std::max<size_t>(128, ggml_backend_buft_get_alignment(copy_buft));
            const size_t nbytes      = ggml_nbytes(input);
            const size_t alloc_bytes = std::max(nbytes, ggml_backend_buft_get_alloc_size(copy_buft, input_cpy));
            max_align = std::max(max_align, align);
            struct stage_copy c = { input_cpy, input->name, nbytes, alloc_bytes, align };
            copies.push_back(c);
            copy_split.push_back(i);
            slot_used[i] = GGML_PAD(slot_used[i], align) + alloc_bytes;
        }
        slot_used[i] = GGML_PAD(slot_used[i], max_align);
        slot_size = std::max(slot_size, slot_used[i]);
    }

    if (slot_size == 0) {
        return;
    }

    // the layout of the slots must not change between the graphs, otherwise the addresses of the copies
    // change and the map of the last use becomes useless. the slot size only grows.
    slot_size = std::max(slot_size, sched->copy_stage_slot);

    // fork: GGML_SCHED_STAGE_FLOOR_MIB forces the size of one slot from the very first allocation. the
    // staging buffer must reach its final size in a single allocation: freeing a small one and asking
    // for a big one lets the cuda allocator hand out a virtual address range that the compute buffer of
    // the scheduler gets as well, and the uploads then overwrite the temporaries of the compute.
    static const size_t floor_bytes = []() {
        const char * env = getenv("GGML_SCHED_STAGE_FLOOR_MIB");
        return env ? (size_t) atoll(env) * 1024 * 1024 : (size_t) 0;
    }();
    slot_size = std::max(slot_size, floor_bytes);

    // fork: GGML_SCHED_STAGE_PAD_MIB inflates the staging buffer without changing the slot layout: the
    // extra bytes are allocated after the last slot and are never used. it tells a defect of the ring
    // (the addresses, the reuse) apart from a defect of the total footprint of the staging buffer (an
    // overlap with the kv cache or with the compute buffer of the scheduler).
    static const size_t pad_bytes = []() {
        const char * env = getenv("GGML_SCHED_STAGE_PAD_MIB");
        return env ? (size_t) atoll(env) * 1024 * 1024 : (size_t) 0;
    }();

    const size_t needed = slot_size * n_slots + pad_bytes;
    if (sched->copy_stage_buf == NULL || sched->copy_stage_size < needed) {
        if (sched->copy_stage_buf != NULL) {
            // fork: the region of the old buffer must be unregistered before the buffer is freed,
            // otherwise the freed address is still reported as an overlap with the new buffer
            g_stage_regions.erase(ggml_backend_buffer_get_base(sched->copy_stage_buf));
            // fork: the addresses of the copies change with the buffer. a CUDA graph that was captured
            // with the old addresses keeps reading from the old buffer, which is freed here.
            fprintf(stderr, "stage-buf-realloc: %p -> %p (%.2f MiB)\n",
                    (void *) ggml_backend_buffer_get_base(sched->copy_stage_buf), NULL,
                    sched->copy_stage_size/1024.0/1024.0);
            ggml_backend_buffer_free(sched->copy_stage_buf);
            sched->copy_stage_buf = NULL;
            sched->copy_stage_size = 0;
            // the addresses of the copies change, the map of the last use is stale
            sched->copy_dst_last_use.clear();
            sched->copy_stage_last_addr.clear();
        }
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, needed);
        if (buf == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate a staging buffer of %.2f MiB\n", __func__, needed/1024.0/1024.0);
            sched->copy_stage_buf = NULL;
            return;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        sched->copy_stage_buf  = buf;
        sched->copy_stage_size = needed;
        sched->copy_slot_last_use.assign(n_slots, -1);

        // fork: register the region and check that it does not overlap another one
        {
            void * base_new = ggml_backend_buffer_get_base(buf);
            for (const auto & kv : g_stage_regions) {
                const char * other = (const char *) kv.first;
                const char * mine = (const char *) base_new;
                if (mine < other + kv.second.size && other < mine + needed) {
                    GGML_LOG_ERROR("%s: the staging buffer of %p at %p (%.2f MiB) overlaps the one of %p at %p (%.2f MiB)\n",
                            __func__, (void *) sched, base_new, needed/1024.0/1024.0,
                            kv.second.owner, kv.first, kv.second.size/1024.0/1024.0);
                }
            }
            g_stage_regions[base_new] = { (void *) sched, needed };
        }
        GGML_LOG_INFO("%s: staging buffer of %.2f MiB, %d slots of %.2f MiB (sched %p at %p)\n", __func__,
                needed/1024.0/1024.0, n_slots, slot_size/1024.0/1024.0, (void *) sched,
                ggml_backend_buffer_get_base(buf));
    }

    sched->copy_stage_slot  = slot_size;
    sched->copy_stage_slots = n_slots;

    // assign the destinations of the copies to the slots of the ring
    char * const base = (char *) ggml_backend_buffer_get_base(sched->copy_stage_buf);
    // fork: GGML_SCHED_STAGE_FLAT=1 puts every copy at the start of the staging buffer while keeping the
    // slot count (and therefore the reuse barrier) unchanged. it tells a defect of the slot addresses
    // apart from a defect of the reuse barrier.
    static const bool stage_flat = getenv("GGML_SCHED_STAGE_FLAT") != nullptr;
    std::vector<size_t> off(sched->n_splits, 0);
    for (int i = 0; i < sched->n_splits; i++) {
        off[i] = stage_flat ? 0 : (size_t)(i % n_slots) * slot_size;
    }
    for (size_t k = 0; k < copies.size(); k++) {
        const int i = copy_split[k];
        struct ggml_tensor * dst = copies[k].dst;
        dst->buffer = sched->copy_stage_buf;
        dst->data   = base + off[i];
        off[i] = GGML_PAD(off[i], copies[k].align) + GGML_PAD(copies[k].alloc_bytes, copies[k].align);
    }

    // fork: the address of a staged copy must not change from one compute to the next: a CUDA graph
    // that was captured with an older address keeps reading from the old one. the check is always on
    // (one map lookup per copy), it is the only way to see this class of defect.
    {
        auto & last_addr = sched->copy_stage_last_addr;
        int64_t n_changed = 0;
        for (size_t k = 0; k < copies.size(); k++) {
            void * p = (void *) copies[k].dst;
            void * a = copies[k].dst->data;
            auto it = last_addr.find(p);
            if (it != last_addr.end() && it->second != a) {
                n_changed++;
                if (n_changed <= 20) {
                    fprintf(stderr, "stage-addr-changed: %-40s %p -> %p (base %p)\n",
                            copies[k].name, it->second, a, (void *) base);
                }
            }
            last_addr[p] = a;
        }
        if (n_changed > 0) {
            fprintf(stderr, "stage-addr-changed: %lld copies changed their address (base %p)\n",
                    (long long) n_changed, (void *) base);
        }
    }

    // fork: report the copies whose destination address changed since the last graph
    {
        static std::map<void *, void *> prev_addr;
        static int addr_log_left = getenv("GGML_SCHED_LOG_ADDR") ? atoi(getenv("GGML_SCHED_LOG_ADDR")) : 0;
        for (size_t k = 0; k < copies.size(); k++) {
            void * p = (void *) copies[k].dst;
            void * a = copies[k].dst->data;
            auto it = prev_addr.find(p);
            if (it != prev_addr.end() && it->second != a) {
                if (addr_log_left > 0) {
                    addr_log_left--;
                    fprintf(stderr, "sched-addr: %-40s %p -> %p\n", copies[k].name, it->second, a);
                }
            }
            prev_addr[p] = a;
        }
    }

    static const bool stage_log = getenv("GGML_SCHED_LOG_STAGE") != nullptr;
    {
        static int64_t stage_graph = 0;
        stage_graph++;
        static int64_t stage_cb_count = 0;
        int64_t cb_now = stage_cb_count;
        GGML_LOG_INFO("%s: staging graph %lld: %d splits, %zu host weight copies, %lld callbacks so far, slot %.2f MiB x %d (sched %p)\n",
                __func__, (long long) stage_graph, sched->n_splits, copies.size(), (long long) cb_now,
                slot_size/1024.0/1024.0, n_slots, (void *) sched);
    }
    static int stage_cb_total = 0;
    stage_cb_total++;
    if (sched->copy_split_id == 0) {
        GGML_LOG_INFO("%s: callback count total %d (split %d of graph)\n", __func__, stage_cb_total, sched->copy_split_id);
    }
    if (stage_log) {
        // fork: report which splits read a staged destination. a destination that is read by a split
        // other than the one that owns it is not protected by the slot reuse: the slot may be
        // overwritten while that split is still computing.
        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            for (int k = 0; k < split->graph.n_nodes; k++) {
                struct ggml_tensor * node = split->graph.nodes[k];
                for (int s = 0; s < GGML_MAX_SRC; s++) {
                    if (node->src[s] == NULL) {
                        continue;
                    }
                    for (size_t c = 0; c < copies.size(); c++) {
                        if (copies[c].dst == node->src[s]) {
                            fprintf(stderr, "sched-use: split %d node %-30s reads %-40s owner split %d slot %d addr %p\n",
                                    i, node->name, copies[c].name, copy_split[c],
                                    copy_split[c] % n_slots, (void *) copies[c].dst->data);
                        }
                    }
                }
            }
        }
        size_t total = 0;
        for (size_t k = 0; k < copies.size(); k++) {
            total += copies[k].nbytes;
            fprintf(stderr, "sched-stage: split %d slot %d %-48s %.2f MiB -> %p\n", copy_split[k],
                    copy_split[k] % n_slots, copies[k].name, copies[k].nbytes/1024.0/1024.0,
                    (void *) copies[k].dst->data);
        }
        fprintf(stderr, "sched-stage: %zu copies, %.2f MiB, slot %.2f MiB, buffer %.2f MiB\n",
                copies.size(), total/1024.0/1024.0, slot_size/1024.0/1024.0, sched->copy_stage_size/1024.0/1024.0);
    }
}

static void ggml_backend_sched_copy_input(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, struct ggml_tensor * input) {
    const int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];
    ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
    struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);
    // fork: fine grained profiling of the host weight copy path
    static bool hw_prof = getenv("GGML_SCHED_HW_PROF") != nullptr;
    static double hw_evt = 0, hw_cb = 0, hw_rest = 0;
    static int64_t hw_n = 0;
    const int64_t hw_t0 = hw_prof ? ggml_time_us() : 0;
    {
        // fork: GGML_SCHED_LOG_COPIES=N logs the first N input copies of the splits (name, size, kind)
        static int log_left = getenv("GGML_SCHED_LOG_COPIES") ? atoi(getenv("GGML_SCHED_LOG_COPIES")) : 0;
        if (log_left > 0) {
            log_left--;
            fprintf(stderr, "sched-copy: [%d] %s %s %zu B flags %d from %s (host %d) to %s, op %s dst %p\n", sched->copy_split_id, input->name, ggml_type_name(input->type), ggml_nbytes(input),
                    input->flags, input_backend ? ggml_backend_name(input_backend) : "-", input->buffer ? (int) ggml_backend_buffer_is_host(input->buffer) : -1,
                    ggml_backend_name(split_backend), ggml_op_name(input->op), (void *) input_cpy->data);
        }
    }

    // fork: a view of a user input (e.g. a reshape) holds user data too
    const struct ggml_tensor * input_root = input;
    while (input_root->view_src) {
        input_root = input_root->view_src;
    }
    if ((input->flags & GGML_TENSOR_FLAG_INPUT) || (input_root->flags & GGML_TENSOR_FLAG_INPUT)) {
        // fork: host inputs to a backend with asynchronous set: copy in stream order without waiting (the user, llama, synchronizes the
        // scheduler before it writes the inputs again). GGML_SCHED_ASYNC_INPUTS=0: the synchronous copies below.
        static const bool async_inputs = !getenv("GGML_SCHED_ASYNC_INPUTS") || atoi(getenv("GGML_SCHED_ASYNC_INPUTS")) != 0;
        if (async_inputs && split_backend->iface.set_tensor_async && input->buffer && ggml_backend_buffer_is_host(input->buffer) &&
            input_cpy->buffer && !ggml_backend_buffer_is_host(input_cpy->buffer) && ggml_is_contiguous(input) && sched->n_copies == 1) {
            ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
            return;
        }
        // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(split_backend);
        }
        ggml_backend_tensor_copy(input, input_cpy);
        return;
    }

    // wait for the split backend to finish using the input before overwriting it
    const int64_t hw_t1 = hw_prof ? ggml_time_us() : 0;
    if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
        ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
    } else {
        ggml_backend_synchronize(split_backend);
    }
    const int64_t hw_t2 = hw_prof ? ggml_time_us() : 0;

    if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input)) {
        // fork: the callback may stage the copy of the host weight on a second stream, so that the upload
        // overlaps with the compute of the previous split
        ggml_backend_sched_copy_ctx ctx;
        ctx.upload_backend = sched->copy_upload_backend;
        // fork: GGML_SCHED_UPLOAD_INLINE=1 issues the upload of the host weights on the compute stream
        // instead of the upload stream. the ordering of the copies is then guaranteed by the stream
        // itself, which is a diagnostic: it tells a missing event apart from a wrong destination.
        static const bool upload_inline = getenv("GGML_SCHED_UPLOAD_INLINE") != nullptr;
        if (upload_inline) {
            ctx.upload_backend = NULL;
        }
        ctx.reuse_event    = NULL;
        ctx.upload_event   = NULL;
        ctx.staged_event   = NULL;
        ctx.copy_split_id  = sched->copy_split_id;
        // fork: GGML_SCHED_COPY_REUSE_OFFSET=N: how many splits ago the destination buffer of a copy may
        // have been used. the upload must not overwrite a buffer that the compute of that split is still
        // reading. the default (-1) uses the event of the split that used the same destination address
        // last, which is the exact protection that is needed.
        static const int reuse_offset = getenv("GGML_SCHED_COPY_REUSE_OFFSET") ? atoi(getenv("GGML_SCHED_COPY_REUSE_OFFSET")) : -1;
        if (sched->copy_upload_backend != NULL) {
            // every host weight copy gets its own event: the event of an upload must not be overwritten
            // before the compute of the split has waited for it
            ctx.upload_event = sched->copy_upload_events[sched->copy_upload_event_idx % GGML_SCHED_UPLOAD_EVENTS];
            sched->copy_upload_event_idx++;
            if (reuse_offset >= 0) {
                if (sched->copy_split_id >= reuse_offset) {
                    ctx.reuse_event = sched->copy_done_events[(sched->copy_split_id - reuse_offset) % GGML_SCHED_COPY_DONE_EVENTS];
                }
            } else if (input_cpy->buffer == sched->copy_stage_buf && sched->copy_stage_slots > 0) {
                // fork: the destination is a slot of the staging buffer. the slot is used by the splits
                // that have the same index modulo the number of slots, so the upload must wait for the
                // compute of the split that used the slot last. the slot is the unit of reuse (the
                // offsets of the copies inside the slot are not the same in every split), so the wait
                // must not be based on the address of the destination.
                const int slot = sched->copy_split_id % sched->copy_stage_slots;
                const int64_t last = sched->copy_slot_last_use[slot];
                if (last >= 0) {
                    if (last >= sched->copy_split_seq - GGML_SCHED_COPY_SPLIT_EVENTS) {
                        ctx.reuse_event = sched->copy_split_events[last % GGML_SCHED_COPY_SPLIT_EVENTS];
                    } else {
                        // the event of the last use is not in the ring anymore, fall back to the event
                        // of the most recent split, which is always a safe barrier
                        ctx.reuse_event = sched->copy_graph_done_event;
                    }
                }
                static const bool stage_wait_log = getenv("GGML_SCHED_LOG_STAGE") != nullptr;
                if (stage_wait_log) {
                    fprintf(stderr, "stage-wait: split %d slot %d last-seq %lld seq %lld event %p\n",
                            sched->copy_split_id, slot, (long long) last, (long long) sched->copy_split_seq,
                            (void *) ctx.reuse_event);
                }
                // the slot is used by this split
                sched->copy_stage_slot_used = true;
            } else {
                // the destination buffers of the copies are reused by the splits that follow, and the
                // address of a buffer is only known once it has been allocated. the upload must wait for
                // the compute of the split that used this address last.
                // the map holds the sequence number of the split that used the address last. the map is
                // only updated when a split is finished, so that a buffer that is used twice in the same
                // split still sees the event of the split before.
                if (ggml_backend_get_device(split_backend) == ggml_backend_get_device(sched->copy_upload_backend)) {
                    const auto it = sched->copy_dst_last_use.find((void *) input_cpy->data);
                    if (it != sched->copy_dst_last_use.end()) {
                        const int64_t seq = it->second;
                        if (seq >= sched->copy_split_seq - GGML_SCHED_COPY_SPLIT_EVENTS) {
                            ctx.reuse_event = sched->copy_split_events[seq % GGML_SCHED_COPY_SPLIT_EVENTS];
                        } else {
                            // the event of the last use is not in the ring anymore, fall back to the event
                            // of the most recent split, which is always a safe barrier
                            ctx.reuse_event = sched->copy_graph_done_event;
                        }
                    }
                    sched->copy_split_dst.push_back((void *) input_cpy->data);
                }
            }
            static int hw_log_left = getenv("GGML_SCHED_LOG_HW") ? atoi(getenv("GGML_SCHED_LOG_HW")) : 0;
            if (hw_log_left > 0) {
                hw_log_left--;
                fprintf(stderr, "sched-hw: split %d waits for split %d, dst %p, %s\n", sched->copy_split_id, sched->copy_split_id - reuse_offset,
                        (void *) input_cpy->data, input->name);
            }
        }
        if (sched->copy_upload_backend != NULL && sched->copy_graph_pending) {
            // the first host weight copy of this graph must wait for the compute of the previous graph to
            // finish: the destination buffers of the copies are the same in every graph, and the compute of
            // the previous graph may still be reading them. note that this can not be done at split 0, the
            // first splits of a graph usually have no host weights at all.
            sched->copy_graph_pending = false;
            if (sched->copy_graph_done_event != NULL) {
                ggml_backend_event_wait(sched->copy_upload_backend, sched->copy_graph_done_event);
            }
        }
        // fork: the upload is issued on the upload stream, so the wait of the split backend above (which
        // protects the destination buffer against the compute of the previous split) does not order the
        // upload. the upload stream must observe the event of the split that used the same destination
        // buffer last (ctx.reuse_event), otherwise it would overwrite a buffer that the compute of that
        // split is still reading. the wait of the previous split (sched->events[...]) is NOT used here:
        // it would serialize the upload completely with the compute.
        // fork: GGML_SCHED_LOG_REUSE=1 logs the destination buffer of every host weight copy together with
        // the split that used it the last time, to check the reuse distance
        static int reuse_log_left = getenv("GGML_SCHED_LOG_REUSE") ? atoi(getenv("GGML_SCHED_LOG_REUSE")) : 0;
        if (reuse_log_left > 0) {
            reuse_log_left--;
            int64_t last = -1;
            const auto lit = sched->copy_dst_last_use.find((void *) input_cpy->data);
            if (lit != sched->copy_dst_last_use.end()) {
                last = lit->second;
            }
            fprintf(stderr, "sched-reuse: split %d seq %lld dst %p last-seq %lld distance %lld %s\n", sched->copy_split_id,
                    (long long) sched->copy_split_seq, (void *) input_cpy->data, (long long) last,
                    (long long) (last >= 0 ? sched->copy_split_seq - last : -1), input->name);
        }
        if (sched->callback_copy(split_backend, input, input_cpy, &split->graph, &ctx, sched->callback_copy_user_data)) {
            if (ctx.staged_event != NULL) {
                // the compute of this split must wait for the staged upload
                ggml_backend_event_wait(split_backend, ctx.staged_event);
            }
            if (hw_prof) {
                const int64_t hw_t3 = ggml_time_us();
                hw_evt  += (hw_t2 - hw_t1)/1000.0;
                hw_cb   += (hw_t3 - hw_t2)/1000.0;
                hw_rest += (hw_t1 - hw_t0)/1000.0;
                hw_n    += 1;
                if (hw_n % 144 == 0) {
                    fprintf(stderr, "sched-hw: n=%lld  pre=%.1f ms  event-wait=%.1f ms  callback=%.1f ms\n",
                            (long long) hw_n, hw_rest, hw_evt, hw_cb);
                    hw_evt = 0; hw_cb = 0; hw_rest = 0;
                }
        }
        return;
    }
    }

    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
        ggml_backend_synchronize(input_backend);
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(split_backend);
        }
        ggml_backend_tensor_copy(input, input_cpy);
    }
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    struct ggml_backend_sched_split * splits = sched->splits;

    int prev_backend_id = -1;

    static const int prof_every = getenv("GGML_SCHED_PROF") ? atoi(getenv("GGML_SCHED_PROF")) : 0;
    static double prof_t[8][GGML_SCHED_MAX_BACKENDS] = {}; // 0 inputs, 1 host weights, 2 launch, 3 sync, 4 splits, 5 wall
    static int prof_n = 0;
    const bool prof = prof_every > 0 && sched->n_splits > 8;
    const int64_t prof_t_start = prof ? ggml_time_us() : 0;
    int64_t prof_ta = 0;

    // fork: the first host weight copy of this graph waits for the compute of the previous graph
    sched->copy_graph_pending = true;

    // fork: the destinations of the host weight copies have to be assigned for the graph that is
    // computed now. the copy tensors are shared between the graphs (the graph of the prompt processing
    // and the graph of the token generation), so the staging that was done when the graphs were built
    // belongs to the graph that was built last. staging the graph again fixes the destinations.
    ggml_backend_sched_stage_host_weights(sched);

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];
        if (prof) { prof_ta = ggml_time_us(); prof_t[4][split_backend_id] += 1; }

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits
        if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
            if (sched->events[prev_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_synchronize(sched->events[prev_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_synchronize(sched->backends[prev_backend_id]);
            }
        }

        if (prof) { const int64_t t = ggml_time_us(); prof_t[3][split_backend_id] += (t - prof_ta)/1000.0; prof_ta = t; }
        // fork: the copy callback needs to know which split is being copied
        sched->copy_split_id = split_id;
        // copy the input tensors to the split backend
        // the weights in host memory are copied last, so that the copy callback can read the other inputs of the split
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            if (!ggml_backend_sched_is_host_weight(split->inputs[input_id])) {
                ggml_backend_sched_copy_input(sched, split, split->inputs[input_id]);
            }
        }
        if (prof) { const int64_t t = ggml_time_us(); prof_t[0][split_backend_id] += (t - prof_ta)/1000.0; prof_ta = t; }
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            if (ggml_backend_sched_is_host_weight(split->inputs[input_id])) {
                ggml_backend_sched_copy_input(sched, split, split->inputs[input_id]);
            }
        }
        if (prof) { const int64_t t = ggml_time_us(); prof_t[1][split_backend_id] += (t - prof_ta)/1000.0; prof_ta = t; }

        // fork: report the address of the host weight that the split reads at compute time
        {
            static int addr_log_left = getenv("GGML_SCHED_LOG_ADDR") ? atoi(getenv("GGML_SCHED_LOG_ADDR")) : 0;
            if (addr_log_left > 0 && split->graph.n_nodes > 0) {
                const struct ggml_tensor * n0 = split->graph.nodes[0];
                if (n0->src[0] && n0->op == GGML_OP_MUL_MAT_ID) {
                    addr_log_left--;
                    fprintf(stderr, "sched-compute: split %d/%d node %s src0 %s data %p buffer %p\n", split_id, sched->n_splits,
                            n0->name, n0->src[0]->name, (void *) n0->src[0]->data, (void *) n0->src[0]->buffer);
                }
            }
        }

        if (!sched->callback_eval) {
            // GGML_SCHED_TIME=1: host time of every non-Metal split (profiling)
            static const bool sched_time = getenv("GGML_SCHED_TIME") != nullptr;
            const int64_t t0 = sched_time ? ggml_time_us() : 0;
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
            if (sched_time && strcmp(ggml_backend_name(split_backend), "CPU") == 0) {
                const struct ggml_tensor * n0 = split->graph.n_nodes > 0 ? split->graph.nodes[0] : NULL;
                fprintf(stderr, "sched-time: split %d/%d %s nodes %d first %s(%s) src0 %s %lldx%lld %.3f ms\n", split_id, sched->n_splits,
                        ggml_backend_name(split_backend), split->graph.n_nodes, n0 ? ggml_op_name(n0->op) : "-", n0 ? n0->name : "-",
                        n0 && n0->src[0] ? ggml_type_name(n0->src[0]->type) : "-", n0 ? (long long) n0->ne[0] : 0LL, n0 ? (long long) n0->ne[1] : 0LL,
                        (ggml_time_us() - t0)/1000.0);
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                ggml_backend_synchronize(split_backend);

                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
        }

        // fork: GGML_SCHED_PROBE_COMPUTE=1 reads the destination of the host weight copies back after the
        // compute of the split has finished and compares it with the source. this tells whether the data
        // that the compute read was the data that was uploaded to it.
        {
            static int probe_left = getenv("GGML_SCHED_PROBE_COMPUTE") ? atoi(getenv("GGML_SCHED_PROBE_COMPUTE")) : 0;
            if (probe_left > 0) {
                bool any_hw = false;
                for (int input_id = 0; input_id < split->n_inputs; input_id++) {
                    if (ggml_backend_sched_is_host_weight(split->inputs[input_id])) {
                        any_hw = true;
                        break;
                    }
                }
                if (any_hw) {
                    ggml_backend_synchronize(split_backend);
                    for (int input_id = 0; input_id < split->n_inputs; input_id++) {
                        const struct ggml_tensor * src = split->inputs[input_id];
                        if (!ggml_backend_sched_is_host_weight(src)) {
                            continue;
                        }
                        struct ggml_tensor * dst = tensor_id_copy(hash_id((struct ggml_tensor *) src), split->backend_id, sched->cur_copy);
                        if (dst == NULL || dst->data == NULL) {
                            continue;
                        }
                        const size_t nbytes = ggml_nbytes(src);
                        // fork: check windows spread over the whole tensor and not only its beginning:
                        // a wrong layer or a partially overwritten destination shows up in the middle
                        const size_t win = 64*1024;
                        const int   nwin = 6;
                        size_t bad = 0;
                        size_t first_bad = 0;
                        size_t checked = 0;
                        size_t wbad[6] = {0,0,0,0,0,0};
                        std::vector<uint8_t> buf(win);
                        for (int w = 0; w < nwin; w++) {
                            const size_t off = (nbytes > win) ? (size_t) w * (nbytes - win) / (nwin - 1) : 0;
                            const size_t n   = std::min(win, nbytes - off);
                            ggml_backend_tensor_get(dst, buf.data(), off, n);
                            for (size_t i = 0; i < n; i++) {
                                if (buf[i] != ((const uint8_t *) src->data)[off + i]) {
                                    if (!bad) {
                                        first_bad = off + i;
                                    }
                                    bad++;
                                    wbad[w]++;
                                }
                            }
                            checked += n;
                        }
                        fprintf(stderr, "probe-compute: split %d/%d src %s dst %p %s bad=%zu/%zu first_bad=%zu win=%zu,%zu,%zu,%zu,%zu,%zu\n",
                                split_id, sched->n_splits, src->name, (void *) dst->data,
                                bad ? "BAD" : "ok", bad, checked, first_bad,
                                wbad[0], wbad[1], wbad[2], wbad[3], wbad[4], wbad[5]);
                    }
                    // fork: checksum of the ids of the mul_mat_id node of the split, to compare the
                    // experts that the compute selects between two runs
                    if (split->graph.n_nodes > 0) {
                        const struct ggml_tensor * n0 = split->graph.nodes[0];
                        if (n0->op == GGML_OP_MUL_MAT_ID && n0->src[2] != NULL && n0->src[2]->ne[1] > 0) {
                            const struct ggml_tensor * idt = n0->src[2];
                            const size_t nel = ggml_nelements(idt);
                            const size_t lim = std::min(nel, (size_t) (4*1024*1024));
                            std::vector<int32_t> ids(lim);
                            ggml_backend_tensor_get(idt, ids.data(), 0, lim*sizeof(int32_t));
                            uint64_t sum = 0;
                            int64_t mn = INT64_MAX, mx = INT64_MIN;
                            for (size_t i = 0; i < lim; i++) {
                                sum += (uint64_t) (uint32_t) ids[i];
                                mn = std::min(mn, (int64_t) ids[i]);
                                mx = std::max(mx, (int64_t) ids[i]);
                            }
                            fprintf(stderr, "probe-ids: split %d/%d node %s n_ids=%zu sum=%llu min=%lld max=%lld data=%p wdata=%p first=%d,%d,%d,%d,%d,%d,%d,%d\n",
                                    split_id, sched->n_splits, idt->name, lim, (unsigned long long) sum,
                                    (long long) mn, (long long) mx, (void *) idt->data, (void *) n0->src[0]->data,
                                    lim > 0 ? ids[0] : -1, lim > 1 ? ids[1] : -1, lim > 2 ? ids[2] : -1, lim > 3 ? ids[3] : -1,
                                    lim > 4 ? ids[4] : -1, lim > 5 ? ids[5] : -1, lim > 6 ? ids[6] : -1, lim > 7 ? ids[7] : -1);
                        }
                    }
                }
            }
        }

        if (prof) {
            static const bool prof_sync = getenv("GGML_SCHED_PROF_SYNC") != nullptr;
            if (prof_sync) {
                ggml_backend_synchronize(split_backend);
            }
            bool has_hw = false;
            for (int input_id = 0; input_id < split->n_inputs; input_id++) {
                has_hw = has_hw || ggml_backend_sched_is_host_weight(split->inputs[input_id]);
            }
            const int64_t t = ggml_time_us();
            prof_t[has_hw ? 6 : 2][split_backend_id] += (t - prof_ta)/1000.0; prof_ta = t;
            if (has_hw) prof_t[7][split_backend_id] += 1;
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        // fork: record the completion of this split, the upload stream waits for it before it reuses
        // the buffer that was used by this split
        if (sched->copy_upload_backend != NULL &&
            ggml_backend_get_device(split_backend) == ggml_backend_get_device(sched->copy_upload_backend)) {
            ggml_backend_event_record(sched->copy_done_events[split_id % GGML_SCHED_COPY_DONE_EVENTS], split_backend);
            // fork: the event of this split, the upload of a later split that reuses the same destination
            // buffer waits for it
            ggml_backend_event_record(sched->copy_split_events[sched->copy_split_seq % GGML_SCHED_COPY_SPLIT_EVENTS], split_backend);
            // fork: the event of the whole graph, it is re-recorded after every split, so that at the end
            // of the graph it refers to the compute of the last split
            ggml_backend_event_record(sched->copy_graph_done_event, split_backend);
            // fork: the destinations that were used by this split are free again: the upload of a later
            // split that reuses one of them must wait for the event of this split. the map is only
            // updated here, so that a destination that is used twice in the same split still sees the
            // event of the split before.
            for (size_t k = 0; k < sched->copy_split_dst.size(); k++) {
                sched->copy_dst_last_use[sched->copy_split_dst[k]] = sched->copy_split_seq;
            }
            sched->copy_split_dst.clear();
            // fork: the slot of the staging buffer that this split used is free again: the upload of a
            // later split that reuses the slot must wait for the event of this split
            if (sched->copy_stage_slot_used && sched->copy_stage_slots > 0) {
                sched->copy_slot_last_use[sched->copy_split_id % sched->copy_stage_slots] = sched->copy_split_seq;
                sched->copy_stage_slot_used = false;
            }
            // fork: the sequence only advances for the splits that record an event, so that a slot of
            // the ring of split events can never hold a stale event of a split that was skipped
            sched->copy_split_seq++;
        }

        prev_backend_id = split_backend_id;
    }

    if (prof) {
        prof_t[5][0] += (ggml_time_us() - prof_t_start)/1000.0;
        if (++prof_n % prof_every == 0) {
            fprintf(stderr, "sched-prof: %d graphs, per graph: wall %.3f ms\n", prof_every, prof_t[5][0]/prof_every);
            for (int b = 0; b < sched->n_backends; ++b) {
                if (prof_t[4][b] == 0) continue;
                fprintf(stderr, "sched-prof:   %-8s splits %5.1f  sync-before %.3f  inputs %.3f  host-weights %.3f  launch %.3f ms\n",
                        ggml_backend_name(sched->backends[b]), prof_t[4][b]/prof_every, prof_t[3][b]/prof_every, prof_t[0][b]/prof_every,
                        prof_t[1][b]/prof_every, prof_t[2][b]/prof_every);
                fprintf(stderr, "sched-prof:   %-8s   of which MoE-cache splits %5.1f: launch %.3f ms\n", ggml_backend_name(sched->backends[b]),
                        prof_t[7][b]/prof_every, prof_t[6][b]/prof_every);
            }
            memset(prof_t, 0, sizeof(prof_t));
        }
    }

    return GGML_STATUS_SUCCESS;
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    // fork: the struct contains a std::unordered_map, so it must be constructed. calloc() would leave
    // the map in a zeroed state: its bucket array pointer would stay NULL and the first lookup would
    // read from address 0x8. use value-initialization, so that the plain members are zeroed and the
    // map is constructed.
    struct ggml_backend_sched * sched = new ggml_backend_sched();

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;

    // initialize hash table
    // FIXME: needs to be size*2 to account for leafs (do it in graph_split instead)
    sched->hash_set    = ggml_hash_set_new(graph_size);
    sched->hv_tensor_backend_ids = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
    sched->hv_tensor_copies      = (ggml_tensor **) malloc(sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    sched->node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->node_backend_ids[0]));
    sched->leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->leaf_backend_ids[0]));
    sched->prev_node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_node_backend_ids[0]));
    sched->prev_leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_leaf_backend_ids[0]));

    sched->debug_graph_size = 0;
    sched->debug_prev_graph_size = 0;

    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
    }
    // fork: events of the streaming of the host weights
    ggml_backend_event_free(sched->copy_upload_event);
    ggml_backend_event_free(sched->copy_graph_done_event);
    for (int i = 0; i < GGML_SCHED_UPLOAD_EVENTS; i++) {
        ggml_backend_event_free(sched->copy_upload_events[i]);
    }
    for (int i = 0; i < GGML_SCHED_COPY_DONE_EVENTS; i++) {
        ggml_backend_event_free(sched->copy_done_events[i]);
    }
    for (int i = 0; i < GGML_SCHED_COPY_SPLIT_EVENTS; i++) {
        ggml_backend_event_free(sched->copy_split_events[i]);
    }
    // fork: the staging buffer of the host weight copies
    if (sched->copy_stage_buf != NULL) {
        g_stage_regions.erase(ggml_backend_buffer_get_base(sched->copy_stage_buf));
        ggml_backend_buffer_free(sched->copy_stage_buf);
        sched->copy_stage_buf = NULL;
    }
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    // fork: the struct is constructed with new, so it must be destroyed with delete
    delete sched;
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids, -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_copies,       0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

// fork: see ggml-backend.h. the staging ring of the host weight copies is sized by the splits of the
// graph that was reserved last, so it is released together with the compute buffers and reallocated by
// the next reservation with the slot size that its own graph needs.
void ggml_backend_sched_release_buffers(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);

    if (sched->copy_stage_buf != NULL) {
        g_stage_regions.erase(ggml_backend_buffer_get_base(sched->copy_stage_buf));
        ggml_backend_buffer_free(sched->copy_stage_buf);
        sched->copy_stage_buf   = NULL;
        sched->copy_stage_size  = 0;
        sched->copy_stage_slot  = 0;
        sched->copy_stage_slots = 0;
        sched->copy_dst_last_use.clear();
        sched->copy_slot_last_use.clear();
        sched->copy_stage_last_addr.clear();
    }

    ggml_gallocr_release_buffers(sched->galloc);

    // the tensors of the released buffers are dangling: the next graph must be reserved, not allocated
    sched->is_alloc = false;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);
    GGML_ASSERT(sizes);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);

    return true;
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= graph->n_nodes + graph->n_leafs);
    GGML_ASSERT(!sched->is_alloc);

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    ggml_backend_sched_split_graph(sched, graph);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    return ggml_backend_sched_compute_splits(sched);
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    // fork: the upload stream may still have transfers in flight
    if (sched->copy_upload_backend != NULL) {
        ggml_backend_synchronize(sched->copy_upload_backend);
    }
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

void ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_copy = callback;
    sched->callback_copy_user_data = user_data;
}

void ggml_backend_sched_set_copy_upload_backend(ggml_backend_sched_t sched, ggml_backend_t upload_backend) {
    GGML_ASSERT(sched);

    if (sched->copy_upload_backend == upload_backend) {
        return;
    }

    if (sched->copy_upload_backend != NULL) {
        ggml_backend_event_free(sched->copy_upload_event);
        sched->copy_upload_event = NULL;
        for (int i = 0; i < GGML_SCHED_UPLOAD_EVENTS; i++) {
            ggml_backend_event_free(sched->copy_upload_events[i]);
            sched->copy_upload_events[i] = NULL;
        }
        sched->copy_upload_event_idx = 0;
        ggml_backend_event_free(sched->copy_graph_done_event);
        sched->copy_graph_done_event = NULL;
        for (int i = 0; i < GGML_SCHED_COPY_DONE_EVENTS; i++) {
            ggml_backend_event_free(sched->copy_done_events[i]);
            sched->copy_done_events[i] = NULL;
        }
        for (int i = 0; i < GGML_SCHED_COPY_SPLIT_EVENTS; i++) {
            ggml_backend_event_free(sched->copy_split_events[i]);
            sched->copy_split_events[i] = NULL;
        }
        sched->copy_dst_last_use.clear();
        sched->copy_split_dst.clear();
    }

    sched->copy_upload_backend = upload_backend;

    if (upload_backend == NULL) {
        return;
    }

    // the events of the compute backends are needed to avoid a host side synchronization before every copy:
    // the copy is then ordered after the compute of the previous split on the compute stream
    for (int b = 0; b < sched->n_backends; b++) {
        if (sched->events[b][0] == NULL) {
            sched->events[b][0] = ggml_backend_event_new(sched->backends[b]->device);
        }
    }

    const ggml_backend_dev_t dev = ggml_backend_get_device(upload_backend);

    sched->copy_upload_event = ggml_backend_event_new(dev);
    for (int i = 0; i < GGML_SCHED_UPLOAD_EVENTS; i++) {
        sched->copy_upload_events[i] = ggml_backend_event_new(dev);
    }
    sched->copy_upload_event_idx = 0;
    sched->copy_graph_done_event = ggml_backend_event_new(dev);
    for (int i = 0; i < GGML_SCHED_COPY_DONE_EVENTS; i++) {
        sched->copy_done_events[i] = ggml_backend_event_new(dev);
    }
    for (int i = 0; i < GGML_SCHED_COPY_SPLIT_EVENTS; i++) {
        sched->copy_split_events[i] = ggml_backend_event_new(dev);
    }
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

// A host buffer type that is never used to wrap an existing mapping: every buffer of this type
// is privately allocated (malloc) and can therefore be page-locked in place.
// cudaHostRegister() on file backed memory creates a private shadow copy in the driver:
// the copy is charged to the system commit and is not released when the process dies,
// so page-locking is restricted to buffers of this type.
static const char * ggml_backend_cpu_buffer_private_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Private";

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_private_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_private_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}
