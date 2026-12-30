// SPDX-License-Identifier: MIT
#pragma once

#include <batchlas.hh>

#include <cstddef>
#include <memory>

// The few CUDA driver calls the bindings need for memory: SYCL's shared (managed) allocations are slow
// to create, and host code that touches them moves them page by page.
namespace batchlas::python {

// A CUDA context (CUcontext), or nullptr for a queue on another backend.
void* cuda_context(const Queue& queue);
int cuda_ordinal(void* context);
// Blocks until all work submitted to the context, by any library, has finished.
void cuda_wait(void* context);

// Memory of the GPU itself, which the host cannot read; nullptr without a context or when the GPU is
// full. Freed blocks are kept for the next call, so finish every kernel on one before letting it go.
std::shared_ptr<void> cuda_memory(void* context, std::size_t bytes);

// Blocking copies between ordinary host memory and any memory of the context. The GIL is released
// meanwhile. Throw device_error if the driver refuses.
void cuda_copy_in(void* context, void* gpu, const void* host, std::size_t bytes);
void cuda_copy_out(void* context, void* host, const void* gpu, std::size_t bytes);

}  // namespace batchlas::python
