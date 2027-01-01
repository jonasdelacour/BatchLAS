// SPDX-License-Identifier: MIT
#include <batchlas/blas/linalg.hh>

#include <python/batchlas/bindings/gpu_arrays.hh>
#include <python/batchlas/bindings/init.hh>

#include <algorithm>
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
auto import_array(const py::capsule& capsule, Queue& queue, int core,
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

// The capsule's int32 or int64 array as a NumPy int64 array. LAPACK pivots come this way: they are
// checked on the host before a kernel swaps rows by them.
py::array_t<std::int64_t> integers_to_numpy(const py::capsule& capsule, Queue& queue) {
    const DLTensor& tensor = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule.ptr(), "dltensor"))->tensor;
    if (tensor.dtype.code != 0 || tensor.dtype.lanes != 1 || (tensor.dtype.bits != 32 && tensor.dtype.bits != 64)) {
        throw py::type_error("expected an int32 or int64 array");
    }
    const std::int64_t bytes = tensor.dtype.bits / 8;
    std::vector<py::ssize_t> shape(tensor.shape, tensor.shape + tensor.ndim), strides(shape.size());
    std::int64_t packed = 1, first = 0, last = 0;  // the range of elements the array covers
    for (std::size_t i = shape.size(); i-- > 0;) {
        const std::int64_t stride = tensor.strides ? tensor.strides[i] : packed;
        packed *= shape[i];
        (stride < 0 ? first : last) += stride * (shape[i] - 1);
        strides[i] = stride * bytes;
    }
    if (packed == 0) return py::array_t<std::int64_t>(shape);
    std::vector<char> host(static_cast<std::size_t>((last - first + 1) * bytes));
    const char* from = static_cast<const char*>(tensor.data) + tensor.byte_offset + first * bytes;
    if (tensor.device.type != kCpu) {
        void* context = cuda_context(queue);
        cuda_wait(context);  // the producer's kernels
        cuda_copy_out(context, host.data(), from, host.size());
    } else {
        std::copy_n(from, host.size(), host.data());
    }
    const char* origin = host.data() - first * bytes;
    const py::none view;  // a base, so that NumPy reads `host` in place; the conversion below copies
    const py::array read = bytes == 8
        ? py::array(py::array_t<std::int64_t>(shape, strides, reinterpret_cast<const std::int64_t*>(origin), view))
        : py::array(py::array_t<std::int32_t>(shape, strides, reinterpret_cast<const std::int32_t*>(origin), view));
    return py::array_t<std::int64_t>(read.attr("astype")("int64"));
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
    // The operands of batchlas.linalg, for a call with this `backend` and `device`.
    module.def("_linalg_from_dlpack", [](const py::capsule& capsule, const std::string& backend, const std::string& device,
                                         const std::vector<std::int64_t>& batch_shape) {
        Queue& queue = acquire_queue(device, parse_backend(backend));
        return import_array(capsule, queue, 2, batch_shape, [&](auto tag, int rows, int cols, int batch, auto&& fill) {
            using T = typename decltype(tag)::type;
            DenseMatrix matrix = make_operand<T>(queue, batch, rows, cols);
            fill(matrix.view<T>());
            matrix.from_dlpack = true;
            return matrix;
        });
    });
    module.def("_linalg_vector_from_dlpack", [](const py::capsule& capsule, const std::string& backend,
                                                const std::string& device, const std::vector<std::int64_t>& batch_shape) {
        Queue& queue = acquire_queue(device, parse_backend(backend));
        return import_array(capsule, queue, 1, batch_shape, [](auto tag, int size, int, int batch, auto&& fill) {
            using T = typename decltype(tag)::type;
            Vector<T> vector(size, batch);
            fill(MatrixView<T, MatrixFormat::Dense>(vector.data().data(), size, 1, size, size, batch));
            return wrap_vector(std::move(vector));
        });
    });
    module.def("_linalg_integers_from_dlpack", [](const py::capsule& capsule, const std::string& backend,
                                                  const std::string& device) {
        return integers_to_numpy(capsule, acquire_queue(device, parse_backend(backend)));
    });
    module.def("_linalg_from_numpy", [](const py::array& array, const std::string& backend, const py::object& device) {
        return visit_dtype(dtype_from_format(array.request().format), [&](auto tag) {
            using T = typename decltype(tag)::type;
            const py::array_t<T, py::array::forcecast> typed(array);
            Queue& queue = acquire_queue(optional_string_from_obj(device), parse_backend(backend));
            const auto [batch, rows, cols] = batch_rows_cols(typed);
            const bool large = static_cast<std::size_t>(typed.size()) * sizeof(T) >= kGpuCopyBytes;
            DenseMatrix matrix = large ? make_operand<T>(queue, batch, rows, cols)
                                       : wrap_dense(DenseMatrixT<T>(rows, cols, batch));
            if (!copy_from_numpy<T>(typed, matrix.view<T>(), &queue, !matrix.device_data)) {
                matrix = wrap_dense(DenseMatrixT<T>(rows, cols, batch));  // shared memory, which can move out of the GPU
                (void)copy_from_numpy<T>(typed, matrix.view<T>(), &queue);
            }
            return matrix;
        });
    });
}

}  // namespace batchlas::python
