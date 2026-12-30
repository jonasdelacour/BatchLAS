// SPDX-License-Identifier: MIT
#include <batchlas/blas/linalg.hh>

#include <python/batchlas/bindings/gpu_arrays.hh>
#include <python/batchlas/bindings/init.hh>

#include <dlfcn.h>

#include <limits>
#include <numeric>

namespace batchlas::python {

namespace {

// The unversioned DLPack structs (dlpack.h, stable since 0.2), which every library still exchanges.
struct DLDevice {
    std::int32_t type;
    std::int32_t id;
};
struct DLDataType {
    std::uint8_t code;
    std::uint8_t bits;
    std::uint16_t lanes;
};
struct DLTensor {
    void* data;
    DLDevice device;
    std::int32_t ndim;
    DLDataType dtype;
    std::int64_t* shape;
    std::int64_t* strides;
    std::uint64_t byte_offset;
};
struct DLManagedTensor {
    DLTensor tensor;
    void* manager;
    void (*deleter)(DLManagedTensor*);
};

constexpr int kCpu = 1;

// The CUDA driver, which the SYCL runtime has loaded already, so nothing links against CUDA here.
struct CudaDriver {
    int (*stream_get_ctx)(void*, void**) = nullptr;
    int (*ctx_push)(void*) = nullptr;
    int (*ctx_pop)(void**) = nullptr;
    int (*ctx_get_device)(int*) = nullptr;
    int (*ctx_synchronize)() = nullptr;

    CudaDriver() {
        void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
        const auto load = [lib](auto& fn, const char* name) {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(::dlsym(lib, name));
        };
        load(stream_get_ctx, "cuStreamGetCtx");
        load(ctx_push, "cuCtxPushCurrent_v2");
        load(ctx_pop, "cuCtxPopCurrent_v2");
        load(ctx_get_device, "cuCtxGetDevice");
        load(ctx_synchronize, "cuCtxSynchronize");
    }

    bool usable() const { return stream_get_ctx && ctx_push && ctx_pop && ctx_get_device && ctx_synchronize; }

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

DTypeCode dtype_of(const DLDataType& type) {
    if (type.lanes == 1) {
        if (type.code == 2 && type.bits == 32) return DTypeCode::Float32;
        if (type.code == 2 && type.bits == 64) return DTypeCode::Float64;
        if (type.code == 5 && type.bits == 64) return DTypeCode::Complex64;
        if (type.code == 5 && type.bits == 128) return DTypeCode::Complex128;
    }
    throw py::type_error("unsupported dtype of a GPU array; expected float32, float64, complex64 or complex128");
}

struct Axis {
    std::int64_t size;
    std::int64_t stride;
};

// Batch axes with neighbours merged where one continues the other; the last runs as one kernel.
std::vector<Axis> merged(const std::vector<Axis>& axes) {
    std::vector<Axis> out;
    for (const Axis& axis : axes) {
        if (axis.size == 1) continue;
        if (!out.empty() && out.back().stride == axis.size * axis.stride) {
            out.back() = {out.back().size * axis.size, axis.stride};
        } else {
            out.push_back(axis);
        }
    }
    if (out.empty()) out.push_back({1, 0});
    return out;
}

template <typename T>
void copy_batches(Queue& queue, const T* src, Axis row, Axis col, const std::vector<Axis>& batch, std::size_t axis,
                  std::int64_t& item, const MatrixView<T, MatrixFormat::Dense>& dst) {
    const auto [size, stride] = batch[axis];
    if (axis + 1 < batch.size()) {
        for (std::int64_t i = 0; i < size; ++i) copy_batches(queue, src + i * stride, row, col, batch, axis + 1, item, dst);
        return;
    }
    const MatrixView<T, MatrixFormat::Dense> part(dst.data_ptr() + item * dst.stride(), dst.rows(), dst.cols(), dst.ld(),
                                                  dst.stride(), static_cast<int>(size));
    (void)linalg::copy_strided_into<T>(queue, src, row.stride, col.stride, stride, part);
    item += size;
}

int checked_int(std::int64_t value) {
    if (value < 0 || value > std::numeric_limits<int>::max()) throw py::value_error("array dimension out of range");
    return static_cast<int>(value);
}

// The capsule's array with `core` matrix or vector axes. One without batch axes is repeated over
// `batch_shape`. The capsule keeps its name, so it frees the exported tensor itself afterwards.
template <typename Wrap>
auto import_array(const py::capsule& capsule, const std::string& device, int core,
                  const std::vector<std::int64_t>& batch_shape, Wrap&& wrap) {
    const DLTensor& tensor = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule.ptr(), "dltensor"))->tensor;
    if (tensor.ndim < core) throw py::value_error("array has too few dimensions");
    std::vector<Axis> axes(static_cast<std::size_t>(tensor.ndim));
    std::int64_t packed = 1;
    for (int i = tensor.ndim - 1; i >= 0; --i) {
        axes[i] = {tensor.shape[i], tensor.strides ? tensor.strides[i] : packed};
        packed *= tensor.shape[i];
    }
    std::vector<Axis> batch(axes.begin(), axes.end() - core);
    if (batch.empty()) {
        for (const std::int64_t size : batch_shape) batch.push_back({size, 0});
    }
    std::int64_t count = 1;
    for (const Axis& axis : batch) count = checked_int(count * checked_int(axis.size));
    const Axis row = axes[axes.size() - core];
    const Axis col = core == 2 ? axes.back() : Axis{1, 0};

    Queue& queue = acquire_queue(device, Backend::Auto);
    if (tensor.device.type != kCpu) cuda_wait(cuda_context(queue));  // the producer's kernels
    return visit_dtype(dtype_of(tensor.dtype), [&](auto tag) {
        using T = typename decltype(tag)::type;
        const T* src = reinterpret_cast<const T*>(static_cast<const char*>(tensor.data) + tensor.byte_offset);
        return wrap(tag, checked_int(row.size), checked_int(col.size), static_cast<int>(count), [&](const auto& dst) {
            const WaitOnUnwind guard(queue);
            std::int64_t item = 0;
            if (count > 0 && row.size > 0 && col.size > 0) copy_batches<T>(queue, src, row, col, merged(batch), 0, item, dst);
            queue.wait();  // the caller may overwrite its array once the call returns
        });
    });
}

void delete_capsule(PyObject* capsule) {
    if (!PyCapsule_IsValid(capsule, "dltensor")) return;  // a consumer took it over and renamed it
    auto* managed = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
    managed->deleter(managed);
}

struct Export {
    DLManagedTensor managed;
    DeviceArray array;
    std::vector<std::int64_t> strides;
};

py::object to_capsule(const DeviceArray& array) {
    auto exported = std::make_unique<Export>(Export{{}, array, std::vector<std::int64_t>(array.shape.size())});
    std::int64_t stride = 1;
    for (std::size_t i = array.shape.size(); i-- > 0;) {
        exported->strides[i] = stride;
        stride *= array.shape[i];
    }
    exported->managed = {{array.data, {array.device.first, array.device.second},
                          static_cast<std::int32_t>(array.shape.size()), {array.type_code, array.bits, 1},
                          exported->array.shape.data(), exported->strides.data(), 0},
                         exported.get(), [](DLManagedTensor* self) { delete static_cast<Export*>(self->manager); }};
    PyObject* capsule = PyCapsule_New(&exported->managed, "dltensor", &delete_capsule);
    if (!capsule) throw py::error_already_set();
    exported.release();
    return py::reinterpret_steal<py::object>(capsule);
}

// The `device=` spelling of the device that holds a DLPack array.
std::string device_of(int type, int id) {
    if (type == kCpu) return "cpu";
    const std::size_t gpus = Device::get_devices(DeviceType::GPU).size();
    for (std::size_t index = 0; index < gpus; ++index) {
        const std::string name = "gpu:" + std::to_string(index);
        void* context = cuda_context(acquire_queue(name, Backend::Auto));
        if (context && cuda_ordinal(context) == id) return name;
    }
    throw py::value_error("the array is on CUDA device " + std::to_string(id) + ", which BatchLAS cannot use here");
}

}  // namespace

void* cuda_context(const Queue& queue) {
    // native_handle() is a CUDA stream only on NVIDIA devices; elsewhere it is null or another type.
    if (queue.device().get_vendor() != Vendor::NVIDIA || !cuda().usable()) return nullptr;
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

void init_gpu_arrays(py::module_& module) {
    py::class_<DeviceArray>(module, "_DeviceArray")
        .def_property_readonly("shape", [](const DeviceArray& self) { return py::tuple(py::cast(self.shape)); })
        .def("reshape", [](DeviceArray self, std::vector<std::int64_t> shape) {
            const auto count = [](const auto& s) {
                return std::accumulate(s.begin(), s.end(), std::int64_t{1}, std::multiplies<>());
            };
            if (count(shape) != count(self.shape)) throw py::value_error("cannot reshape");
            self.shape = std::move(shape);
            return self;
        })
        .def("__dlpack_device__", [](const DeviceArray& self) { return self.device; })
        // Results are complete before they are returned, so a consumer's stream has nothing to wait for.
        .def("__dlpack__", [](const DeviceArray& self, const py::kwargs&) { return to_capsule(self); });

    module.def("_dlpack_device", &device_of);
    module.def("_dense_from_dlpack", [](const py::capsule& capsule, const std::string& device,
                                        const std::vector<std::int64_t>& batch_shape) {
        return import_array(capsule, device, 2, batch_shape, [](auto tag, int rows, int cols, int batch, auto&& fill) {
            DenseMatrixT<typename decltype(tag)::type> matrix(rows, cols, batch);
            fill(matrix.view());
            DenseMatrix wrapped = wrap_dense(std::move(matrix));
            wrapped.from_dlpack = true;
            return wrapped;
        });
    });
    module.def("_vector_from_dlpack", [](const py::capsule& capsule, const std::string& device,
                                         const std::vector<std::int64_t>& batch_shape) {
        return import_array(capsule, device, 1, batch_shape, [](auto tag, int size, int, int batch, auto&& fill) {
            using T = typename decltype(tag)::type;
            Vector<T> vector(size, batch);
            fill(MatrixView<T, MatrixFormat::Dense>(vector.data().data(), size, 1, size, size, batch));
            return wrap_vector(std::move(vector));
        });
    });
}

}  // namespace batchlas::python
