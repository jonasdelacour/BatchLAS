// SPDX-License-Identifier: MIT
#pragma once

#include <python/batchlas/bindings/support.hh>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

// Arrays of other libraries (PyTorch, JAX, CuPy) in and out of batchlas.linalg through DLPack. The
// data stays on its GPU. Those libraries are row-major and BatchLAS is column-major, so a matrix is
// copied once on the device in each direction; vectors and per-item values are handed over as they are.
namespace batchlas::python {

// A CUDA context (CUcontext), or nullptr for a queue on another backend.
void* cuda_context(const Queue& queue);
int cuda_ordinal(void* context);
// Blocks until all work submitted to the context, by any library, has finished.
void cuda_wait(void* context);

// A finished, C-contiguous result that owns its memory: `_DeviceArray` in Python.
struct DeviceArray {
    std::shared_ptr<void> owner;
    void* data = nullptr;
    std::uint8_t type_code = 0;
    std::uint8_t bits = 0;
    std::vector<std::int64_t> shape;
    std::pair<int, int> device;  // DLPack (device type, index)
};

template <typename T>
constexpr std::uint8_t dlpack_type_code = std::is_integral_v<T> ? 0 : (std::is_floating_point_v<T> ? 2 : 5);

template <typename T, typename Owner>
DeviceArray make_device_array(Queue& queue, Owner&& values, T* data, std::vector<std::int64_t> shape) {
    void* context = cuda_context(queue);
    // The array's library frees it as soon as its last reference goes, with its own kernels on it still
    // queued: wait for those before the memory returns to the allocator.
    std::shared_ptr<void> owner(new Owner(std::move(values)), [context](void* p) {
        if (context) cuda_wait(context);
        delete static_cast<Owner*>(p);
    });
    return {std::move(owner), const_cast<std::remove_const_t<T>*>(data), dlpack_type_code<T>,
            static_cast<std::uint8_t>(8 * sizeof(T)), std::move(shape),
            context ? std::pair{2, cuda_ordinal(context)} : std::pair{1, 0}};
}

// How a batchlas.linalg call hands its results back: in the kind of array it was given.
class Results {
public:
    Results(Queue& queue, const DenseMatrix& input)
        : queue_(queue), device_(input.from_dlpack), batch_(input.batch_size()) {}

    template <typename T>
    py::object matrix(DenseMatrixT<T>&& c) const {
        if (!device_) return dense_matrix_to_numpy_t(c);
        DenseMatrixT<T> rows(c.cols(), c.rows(), c.batch_size());  // its columns are c's rows
        const WaitOnUnwind guard(queue_);
        (void)linalg::copy_strided_into<T>(queue_, c.view().data_ptr(), c.view().ld(), 1, c.view().stride(), rows.view());
        queue_.wait();
        T* data = rows.view().data_ptr();
        return py::cast(make_device_array(queue_, std::move(rows), data, {c.batch_size(), c.rows(), c.cols()}));
    }

    // `size` entries per item, packed.
    template <typename T>
    py::object vector(UnifiedVector<T>&& values, int size) const {
        if (device_) return packed(std::move(values), {batch_, size});
        if constexpr (std::is_same_v<T, std::int64_t>) {
            return pivots_to_numpy(values, size, batch_);
        } else {
            return dense_vector_to_python(wrap_vector_copy(values, size, batch_));
        }
    }

    template <typename T>
    py::object vector(Vector<T>&& values) const {
        if (!device_) return dense_vector_to_numpy_t(values);
        queue_.wait();
        const int size = values.size();
        if (values.inc() != 1 || values.stride() != size) throw internal_error("linalg: result vector is not packed");
        T* data = values.data().data();
        return py::cast(make_device_array(queue_, std::move(values), data, {batch_, size}));
    }

    // One entry per item.
    template <typename T>
    py::object scalars(UnifiedVector<T>&& values) const {
        if (device_) return packed(std::move(values), {batch_});
        if constexpr (std::is_same_v<T, std::int32_t>) {
            return info_to_python(values, batch_);
        } else {
            return dense_vector_to_python(wrap_vector_copy(values, batch_, 1));
        }
    }

private:
    template <typename T>
    py::object packed(UnifiedVector<T>&& values, std::vector<std::int64_t> shape) const {
        queue_.wait();
        T* data = values.data();
        return py::cast(make_device_array(queue_, std::move(values), data, std::move(shape)));
    }

    Queue& queue_;
    bool device_;
    int batch_;
};

}  // namespace batchlas::python
