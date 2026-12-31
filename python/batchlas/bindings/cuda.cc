// SPDX-License-Identifier: MIT
#include <python/batchlas/bindings/cuda.hh>

#include <batchlas/error.hh>

#include <pybind11/pybind11.h>

#include <dlfcn.h>

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace batchlas::python {

namespace {

using DevicePointer = std::uintptr_t;  // CUdeviceptr

// The CUDA driver, which the SYCL runtime has loaded already, so nothing links against CUDA here.
struct CudaDriver {
    int (*stream_get_ctx)(void*, void**) = nullptr;
    int (*ctx_push)(void*) = nullptr;
    int (*ctx_pop)(void**) = nullptr;
    int (*ctx_get_device)(int*) = nullptr;
    int (*ctx_synchronize)() = nullptr;
    int (*mem_alloc)(DevicePointer*, std::size_t) = nullptr;
    int (*mem_free)(DevicePointer) = nullptr;
    int (*mem_info)(std::size_t*, std::size_t*) = nullptr;
    int (*copy_in)(DevicePointer, const void*, std::size_t) = nullptr;
    int (*copy_out)(void*, DevicePointer, std::size_t) = nullptr;
    bool usable = false;

    CudaDriver() {
        void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
        usable = true;
        const auto load = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(::dlsym(lib, name));
            usable = usable && fn;
        };
        load(stream_get_ctx, "cuStreamGetCtx");
        load(ctx_push, "cuCtxPushCurrent_v2");
        load(ctx_pop, "cuCtxPopCurrent_v2");
        load(ctx_get_device, "cuCtxGetDevice");
        load(ctx_synchronize, "cuCtxSynchronize");
        load(mem_alloc, "cuMemAlloc_v2");
        load(mem_free, "cuMemFree_v2");
        load(mem_info, "cuMemGetInfo_v2");
        load(copy_in, "cuMemcpyHtoD_v2");
        load(copy_out, "cuMemcpyDtoH_v2");
    }

    template <typename F>
    int in_context(void* context, F&& f) const {
        if (const int error = ctx_push(context)) return error;
        const int error = f();
        void* popped = nullptr;
        (void)ctx_pop(&popped);
        return error;
    }
};

const CudaDriver& cuda() {
    static const CudaDriver driver;
    return driver;
}

// Freed blocks, oldest first. Allocating and freeing 32 MB costs a quarter of copying it.
class KeptBlocks {
public:
    DevicePointer take(void* context, std::size_t& bytes) {
        const std::lock_guard lock(mutex_);
        auto best = blocks_.end();
        for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
            if (it->context == context && it->bytes >= bytes && it->bytes / 2 <= bytes &&
                (best == blocks_.end() || it->bytes < best->bytes)) {
                best = it;
            }
        }
        if (best == blocks_.end()) return 0;
        const Block found = *best;
        blocks_.erase(best);
        total_ -= found.bytes;
        bytes = found.bytes;
        return found.data;
    }

    void give(void* context, DevicePointer data, std::size_t bytes) {
        const std::lock_guard lock(mutex_);
        blocks_.push_back({context, data, bytes});
        total_ += bytes;
        free_down_to(kLimit);
    }

    void clear() {
        const std::lock_guard lock(mutex_);
        free_down_to(0);
    }

    std::size_t held(void* context) {
        const std::lock_guard lock(mutex_);
        std::size_t bytes = 0;
        for (const Block& block : blocks_) bytes += block.context == context ? block.bytes : 0;
        return bytes;
    }

private:
    struct Block {
        void* context;
        DevicePointer data;
        std::size_t bytes;
    };

    static constexpr std::size_t kLimit = std::size_t{256} << 20;

    void free_down_to(std::size_t limit) {
        std::size_t count = 0;
        for (; total_ > limit; ++count) {
            const Block& block = blocks_[count];
            (void)cuda().in_context(block.context, [&] { return cuda().mem_free(block.data); });
            total_ -= block.bytes;
        }
        blocks_.erase(blocks_.begin(), blocks_.begin() + static_cast<std::ptrdiff_t>(count));
    }

    std::mutex mutex_;
    std::vector<Block> blocks_;
    std::size_t total_ = 0;
};

// Leaked, like the queues: at exit the CUDA context may be gone first.
KeptBlocks& kept_blocks() {
    static auto& blocks = *new KeptBlocks();
    return blocks;
}

template <typename F>
void copy(void* context, const char* name, F&& f) {
    const pybind11::gil_scoped_release unlocked;
    if (const int error = cuda().in_context(context, f)) {
        throw device_error(std::string(name) + ": the CUDA driver returned error " + std::to_string(error));
    }
}

}  // namespace

void* cuda_context(const Queue& queue) {
    // native_handle() is a CUDA stream only on NVIDIA devices; elsewhere it is null or another type.
    if (queue.device().get_vendor() != Vendor::NVIDIA || !cuda().usable) return nullptr;
    void* stream = queue.native_handle();
    void* context = nullptr;
    return stream && cuda().stream_get_ctx(stream, &context) == 0 ? context : nullptr;
}

int cuda_ordinal(void* context) {
    int ordinal = -1;
    (void)cuda().in_context(context, [&] { return cuda().ctx_get_device(&ordinal); });
    return ordinal;
}

void cuda_wait(void* context) { (void)cuda().in_context(context, [] { return cuda().ctx_synchronize(); }); }

std::shared_ptr<void> cuda_memory(void* context, std::size_t bytes) {
    if (!context || bytes == 0) return nullptr;
    DevicePointer data = kept_blocks().take(context, bytes);
    if (!data) {
        const auto allocate = [&] {
            return cuda().in_context(context, [&] { return cuda().mem_alloc(&data, bytes); });
        };
        if (allocate() != 0) {
            kept_blocks().clear();
            if (allocate() != 0) return nullptr;
        }
    }
    return {reinterpret_cast<void*>(data), [context, bytes](void* p) {
        kept_blocks().give(context, reinterpret_cast<DevicePointer>(p), bytes);
    }};
}

std::optional<std::size_t> cuda_free_memory(void* context, bool release) {
    if (!context) return std::nullopt;
    if (release) kept_blocks().clear();
    std::size_t free = 0, total = 0;
    if (cuda().in_context(context, [&] { return cuda().mem_info(&free, &total); }) != 0) return std::nullopt;
    return free + kept_blocks().held(context);
}

void cuda_copy_in(void* context, void* gpu, const void* host, std::size_t bytes) {
    copy(context, "copy to the GPU", [&] {
        const int error = cuda().copy_in(reinterpret_cast<DevicePointer>(gpu), host, bytes);
        // The driver may return while the last bytes are still in its own buffer; a kernel on another
        // stream would not wait for them.
        return error ? error : cuda().ctx_synchronize();
    });
}

void cuda_copy_out(void* context, void* host, const void* gpu, std::size_t bytes) {
    copy(context, "copy from the GPU",
         [&] { return cuda().copy_out(host, reinterpret_cast<DevicePointer>(gpu), bytes); });
}

}  // namespace batchlas::python
