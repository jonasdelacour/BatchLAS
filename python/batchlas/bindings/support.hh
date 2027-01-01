// SPDX-License-Identifier: MIT
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <batchlas.hh>
#include <batchlas/backend_config.h>
#include <batchlas/blas/extra.hh>
#include <batchlas/blas/extensions.hh>
#include <batchlas/blas/functions.hh>

#include <python/batchlas/bindings/cuda.hh>
#include <src/util/internal-api.hh>

#include <algorithm>
#include <array>
#include <cctype>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace py = pybind11;

namespace batchlas::python {

template <typename ReturnType = void>
[[noreturn]] inline ReturnType not_implemented(const char* message) {
    PyErr_SetString(PyExc_NotImplementedError, message);
    throw py::error_already_set();
}

[[noreturn]] inline void throw_not_implemented(const char* message) {
    not_implemented(message);
}

template <typename T>
struct type_tag {
    using type = T;
};

enum class DTypeCode {
    Float32,
    Float64,
    Complex64,
    Complex128,
};

template <typename Scalar>
struct dtype_code_of;

template <>
struct dtype_code_of<float> {
    static constexpr DTypeCode value = DTypeCode::Float32;
};

template <>
struct dtype_code_of<double> {
    static constexpr DTypeCode value = DTypeCode::Float64;
};

template <>
struct dtype_code_of<std::complex<float>> {
    static constexpr DTypeCode value = DTypeCode::Complex64;
};

template <>
struct dtype_code_of<std::complex<double>> {
    static constexpr DTypeCode value = DTypeCode::Complex128;
};

inline std::string lower_copy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

inline std::string dtype_name(DTypeCode dtype) {
    switch (dtype) {
        case DTypeCode::Float32:
            return "float32";
        case DTypeCode::Float64:
            return "float64";
        case DTypeCode::Complex64:
            return "complex64";
        case DTypeCode::Complex128:
            return "complex128";
    }
    throw py::value_error("unknown dtype");
}

inline DTypeCode dtype_from_format(const std::string& format) {
    if (format == py::format_descriptor<float>::format()) {
        return DTypeCode::Float32;
    }
    if (format == py::format_descriptor<double>::format()) {
        return DTypeCode::Float64;
    }
    if (format == py::format_descriptor<std::complex<float>>::format()) {
        return DTypeCode::Complex64;
    }
    if (format == py::format_descriptor<std::complex<double>>::format()) {
        return DTypeCode::Complex128;
    }
    throw py::value_error("unsupported dtype; expected float32, float64, complex64, or complex128");
}

template <typename Scalar>
using DenseMatrixT = Matrix<Scalar, MatrixFormat::Dense>;

template <typename Scalar>
using SparseMatrixT = Matrix<Scalar, MatrixFormat::CSR>;

template <typename T>
using GivensMatrixT = Matrix<std::array<T, 2>, MatrixFormat::Dense>;

using DenseMatrixVariant = std::variant<
    DenseMatrixT<float>,
    DenseMatrixT<double>,
    DenseMatrixT<std::complex<float>>,
    DenseMatrixT<std::complex<double>>>;

using DenseVectorVariant = std::variant<
    Vector<float>,
    Vector<double>,
    Vector<std::complex<float>>,
    Vector<std::complex<double>>>;

using SparseMatrixVariant = std::variant<
    SparseMatrixT<float>,
    SparseMatrixT<double>,
    SparseMatrixT<std::complex<float>>,
    SparseMatrixT<std::complex<double>>>;

using ILUKVariant = std::variant<
    ILUKPreconditioner<float>,
    ILUKPreconditioner<double>,
    ILUKPreconditioner<std::complex<float>>,
    ILUKPreconditioner<std::complex<double>>>;

template <typename T>
struct wrapped_scalar;

template <typename Scalar, MatrixFormat MF>
struct wrapped_scalar<Matrix<Scalar, MF>> {
    using type = Scalar;
};

template <typename Scalar>
struct wrapped_scalar<Vector<Scalar>> {
    using type = Scalar;
};

template <typename Scalar>
struct wrapped_scalar<ILUKPreconditioner<Scalar>> {
    using type = Scalar;
};

struct DenseMatrix {
    DenseMatrixVariant storage;
    bool from_dlpack = false;  // batchlas.linalg then returns DLPack arrays instead of NumPy ones
    // An operand of batchlas.linalg can sit, packed, in the GPU's own memory instead. `storage` is then
    // empty and only names the dtype; read such an operand through view().
    std::shared_ptr<void> device_data;
    std::array<int, 3> device_shape{};  // batch, rows, cols

    template <typename Scalar>
    MatrixView<Scalar, MatrixFormat::Dense> view() const {
        const auto& matrix = std::get<DenseMatrixT<Scalar>>(storage);
        if (!device_data) return matrix.view();
        const auto [batch, rows, cols] = device_shape;
        return {static_cast<Scalar*>(device_data.get()), rows, cols, rows, rows * cols, batch};
    }

    DTypeCode dtype() const {
        return std::visit([](const auto& matrix) {
            using scalar_type = typename wrapped_scalar<std::decay_t<decltype(matrix)>>::type;
            return dtype_code_of<scalar_type>::value;
        }, storage);
    }

    int rows() const {
        return device_data ? device_shape[1] : std::visit([](const auto& matrix) { return matrix.rows(); }, storage);
    }

    int cols() const {
        return device_data ? device_shape[2] : std::visit([](const auto& matrix) { return matrix.cols(); }, storage);
    }

    int batch_size() const {
        return device_data ? device_shape[0]
                           : std::visit([](const auto& matrix) { return matrix.batch_size(); }, storage);
    }

    bool is_heterogeneous() const {
        return std::visit([](const auto& matrix) { return matrix.is_heterogeneous(); }, storage);
    }
};

struct DenseVector {
    DenseVectorVariant storage;

    DTypeCode dtype() const {
        return std::visit([](const auto& vector) {
            using scalar_type = typename wrapped_scalar<std::decay_t<decltype(vector)>>::type;
            return dtype_code_of<scalar_type>::value;
        }, storage);
    }

    int size() const {
        return std::visit([](const auto& vector) { return vector.size(); }, storage);
    }

    int batch_size() const {
        return std::visit([](const auto& vector) { return vector.batch_size(); }, storage);
    }
};

struct SparseMatrix {
    SparseMatrixVariant storage;

    DTypeCode dtype() const {
        return std::visit([](const auto& matrix) {
            using scalar_type = typename wrapped_scalar<std::decay_t<decltype(matrix)>>::type;
            return dtype_code_of<scalar_type>::value;
        }, storage);
    }

    int rows() const {
        return std::visit([](const auto& matrix) { return matrix.rows(); }, storage);
    }

    int cols() const {
        return std::visit([](const auto& matrix) { return matrix.cols(); }, storage);
    }

    int batch_size() const {
        return std::visit([](const auto& matrix) { return matrix.batch_size(); }, storage);
    }
};

struct ILUKHandle {
    ILUKVariant storage;

    DTypeCode dtype() const {
        return std::visit([](const auto& preconditioner) {
            using scalar_type = typename wrapped_scalar<std::decay_t<decltype(preconditioner)>>::type;
            return dtype_code_of<scalar_type>::value;
        }, storage);
    }

    int n() const {
        return std::visit([](const auto& preconditioner) { return preconditioner.n; }, storage);
    }

    int batch_size() const {
        return std::visit([](const auto& preconditioner) { return preconditioner.batch_size; }, storage);
    }
};

template <typename Scalar>
inline DenseMatrix wrap_dense(DenseMatrixT<Scalar>&& matrix) {
    return DenseMatrix{DenseMatrixVariant(std::move(matrix))};
}

template <typename Scalar>
inline DenseVector wrap_vector(Vector<Scalar>&& vector) {
    return DenseVector{DenseVectorVariant(std::move(vector))};
}

template <typename Scalar>
inline SparseMatrix wrap_sparse(SparseMatrixT<Scalar>&& matrix) {
    return SparseMatrix{SparseMatrixVariant(std::move(matrix))};
}

template <typename Scalar>
inline ILUKHandle wrap_iluk(ILUKPreconditioner<Scalar>&& preconditioner) {
    return ILUKHandle{ILUKVariant(std::move(preconditioner))};
}

template <typename F>
decltype(auto) visit_dtype(DTypeCode dtype, F&& fn) {
    switch (dtype) {
        case DTypeCode::Float32:
            return fn(type_tag<float>{});
        case DTypeCode::Float64:
            return fn(type_tag<double>{});
        case DTypeCode::Complex64:
            return fn(type_tag<std::complex<float>>{});
        case DTypeCode::Complex128:
            return fn(type_tag<std::complex<double>>{});
    }
    throw py::value_error("unknown dtype");
}

template <typename F>
decltype(auto) visit_dense(DenseMatrix& matrix, F&& fn) {
    return visit_dtype(matrix.dtype(), [&](auto tag) -> decltype(auto) {
        using scalar_type = typename decltype(tag)::type;
        return fn(tag, std::get<DenseMatrixT<scalar_type>>(matrix.storage));
    });
}

template <typename F>
decltype(auto) visit_dense(const DenseMatrix& matrix, F&& fn) {
    return visit_dtype(matrix.dtype(), [&](auto tag) -> decltype(auto) {
        using scalar_type = typename decltype(tag)::type;
        return fn(tag, std::get<DenseMatrixT<scalar_type>>(matrix.storage));
    });
}

template <typename F>
decltype(auto) visit_vector(DenseVector& vector, F&& fn) {
    return visit_dtype(vector.dtype(), [&](auto tag) -> decltype(auto) {
        using scalar_type = typename decltype(tag)::type;
        return fn(tag, std::get<Vector<scalar_type>>(vector.storage));
    });
}

template <typename F>
decltype(auto) visit_vector(const DenseVector& vector, F&& fn) {
    return visit_dtype(vector.dtype(), [&](auto tag) -> decltype(auto) {
        using scalar_type = typename decltype(tag)::type;
        return fn(tag, std::get<Vector<scalar_type>>(vector.storage));
    });
}

template <typename F>
decltype(auto) visit_sparse(SparseMatrix& matrix, F&& fn) {
    return visit_dtype(matrix.dtype(), [&](auto tag) -> decltype(auto) {
        using scalar_type = typename decltype(tag)::type;
        return fn(tag, std::get<SparseMatrixT<scalar_type>>(matrix.storage));
    });
}

template <typename F>
decltype(auto) visit_sparse(const SparseMatrix& matrix, F&& fn) {
    return visit_dtype(matrix.dtype(), [&](auto tag) -> decltype(auto) {
        using scalar_type = typename decltype(tag)::type;
        return fn(tag, std::get<SparseMatrixT<scalar_type>>(matrix.storage));
    });
}

template <typename F>
decltype(auto) visit_iluk(ILUKHandle& handle, F&& fn) {
    return visit_dtype(handle.dtype(), [&](auto tag) -> decltype(auto) {
        using scalar_type = typename decltype(tag)::type;
        return fn(tag, std::get<ILUKPreconditioner<scalar_type>>(handle.storage));
    });
}

template <typename F>
decltype(auto) visit_iluk(const ILUKHandle& handle, F&& fn) {
    return visit_dtype(handle.dtype(), [&](auto tag) -> decltype(auto) {
        using scalar_type = typename decltype(tag)::type;
        return fn(tag, std::get<ILUKPreconditioner<scalar_type>>(handle.storage));
    });
}

// An op can throw after it launched kernels, and those kernels still use the binding's local buffers.
// Declare one after the buffers and before the call: an unwind then waits before it frees them.
class WaitOnUnwind {
public:
    explicit WaitOnUnwind(Queue& queue) : queue_(queue), exceptions_(std::uncaught_exceptions()) {}
    WaitOnUnwind(const WaitOnUnwind&) = delete;
    WaitOnUnwind& operator=(const WaitOnUnwind&) = delete;
    ~WaitOnUnwind() {
        if (std::uncaught_exceptions() == exceptions_) return;
        try {
            queue_.wait();
        } catch (...) {  // the exception already in flight is the one to report
        }
    }

private:
    Queue& queue_;
    int exceptions_;
};

// Turn the queue's backend into a compile-time tag.
//
// This used to be a switch over a `Backend` argument, duplicating the table in
// blas/queue-dispatch.hh. The backend is a property of the Queue now, so the
// table lives in exactly one place and this just forwards to it.
//
// It does not translate exceptions: with_backend only throws when no compiled
// backend matches, and acquire_queue has already rejected that case. Catching
// here would also swallow genuine runtime errors raised from inside `fn` and
// report them as "backend unavailable", which is far worse than the raw error.
//
// Scalar is the call's element type: in a build without device fp64 the SYCL branch is
// never instantiated for double/complex<double> (the library has no such symbols)
// and throws batchlas::unsupported at run time instead.
template <typename Scalar, typename F>
decltype(auto) visit_backend(Queue& queue, F&& fn) {
    const WaitOnUnwind guard(queue);
    return batchlas::with_backend_for<Scalar>(queue, nullptr, std::forward<F>(fn));
}

// Size a workspace and run the call with it.
//
// The bytes come from the queue's arena (util/workspace.hh) rather than a fresh
// UnifiedVector per call, so a repeated operation reuses the same allocation
// instead of malloc/free-ing device memory on every invocation. The lease is
// released when this returns; the queue is in-order and every binding waits
// before handing results back to Python, so the next borrower is safely ordered
// behind this call.
//
// The backend is resolved once, for both the size and the invoke call.
template <typename Scalar, typename SizeFn, typename InvokeFn>
void run_backend_with_workspace(Queue& queue, SizeFn&& size_fn, InvokeFn&& invoke_fn) {
    visit_backend<Scalar>(queue, [&](auto backend_tag) {
        auto lease = queue.workspace(static_cast<std::size_t>(size_fn(backend_tag)));
        invoke_fn(backend_tag, lease.span());
    });
}

inline Backend parse_backend(std::string value) {
    value = lower_copy(std::move(value));
    if (value.empty() || value == "auto") {
        return Backend::Auto;
    }
    if (value == "cuda") {
        return Backend::CUDA;
    }
    if (value == "rocm") {
        return Backend::ROCM;
    }
    if (value == "mkl") {
        return Backend::MKL;
    }
    if (value == "netlib" || value == "host" || value == "cpu") {
        return Backend::NETLIB;
    }
    if (value == "sycl") {
        return Backend::SYCL;
    }
    if (value == "magma") {
        return Backend::MAGMA;
    }
    throw py::value_error("invalid backend");
}

inline ComputePrecision parse_compute_precision(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "default") {
        return ComputePrecision::Default;
    }
    if (value == "f32" || value == "float32") {
        return ComputePrecision::F32;
    }
    if (value == "f64" || value == "float64") {
        return ComputePrecision::F64;
    }
    if (value == "f16" || value == "float16" || value == "half") {
        return ComputePrecision::F16;
    }
    if (value == "bf16" || value == "bfloat16") {
        return ComputePrecision::BF16;
    }
    if (value == "tf32") {
        return ComputePrecision::TF32;
    }
    throw py::value_error("invalid compute_precision");
}

inline Transpose parse_transpose(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "n" || value == "no_trans" || value == "notrans" || value == "no" || value == "none") {
        return Transpose::NoTrans;
    }
    if (value == "t" || value == "trans" || value == "transpose") {
        return Transpose::Trans;
    }
    if (value == "c" || value == "ct" || value == "conj_trans" || value == "conjtrans" || value == "hermitian") {
        return Transpose::ConjTrans;
    }
    throw py::value_error("invalid transpose");
}

inline Side parse_side(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "left" || value == "l") {
        return Side::Left;
    }
    if (value == "right" || value == "r") {
        return Side::Right;
    }
    throw py::value_error("invalid side");
}

inline Uplo parse_uplo(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "upper" || value == "u") {
        return Uplo::Upper;
    }
    if (value == "lower" || value == "l") {
        return Uplo::Lower;
    }
    throw py::value_error("invalid uplo");
}

inline Diag parse_diag(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "non_unit" || value == "nonunit" || value == "n") {
        return Diag::NonUnit;
    }
    if (value == "unit" || value == "u") {
        return Diag::Unit;
    }
    throw py::value_error("invalid diag");
}

inline JobType parse_job_type(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "vectors" || value == "eigenvectors" || value == "vector" || value == "v") {
        return JobType::EigenVectors;
    }
    if (value == "values" || value == "novectors" || value == "no_vectors" || value == "n") {
        return JobType::NoEigenVectors;
    }
    throw py::value_error("invalid job type");
}

inline SortOrder parse_sort_order(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "ascending" || value == "asc") {
        return SortOrder::Ascending;
    }
    if (value == "descending" || value == "desc") {
        return SortOrder::Descending;
    }
    throw py::value_error("invalid sort_order");
}

// LAPACK ?syevx's RANGE argument, spelled the way SyevxOptions.select spells it.
// Deliberately NOT parse_eigen_range_type: EigenRangeType is the tridiagonal
// layer's vocabulary and its `All` member has no SyevxSelect counterpart (syevx's
// default is "the neigs extremal ones", not "all of them").
inline SyevxSelect parse_syevx_select(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "extremal") {
        return SyevxSelect::Extremal;
    }
    if (value == "index" || value == "i") {
        return SyevxSelect::Index;
    }
    if (value == "value" || value == "v") {
        return SyevxSelect::Value;
    }
    throw py::value_error("invalid syevx select: expected 'extremal', 'index' or 'value'");
}

inline OrthoAlgorithm parse_ortho_algorithm(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "chol2") {
        return OrthoAlgorithm::Chol2;
    }
    if (value == "cholesky") {
        return OrthoAlgorithm::Cholesky;
    }
    if (value == "shiftchol3" || value == "shift_chol3") {
        return OrthoAlgorithm::ShiftChol3;
    }
    if (value == "householder") {
        return OrthoAlgorithm::Householder;
    }
    if (value == "cgs2") {
        return OrthoAlgorithm::CGS2;
    }
    if (value == "svqb") {
        return OrthoAlgorithm::SVQB;
    }
    if (value == "svqb2") {
        return OrthoAlgorithm::SVQB2;
    }
    throw py::value_error("invalid orthogonalization algorithm");
}

inline NormType parse_norm_type(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "fro" || value == "frobenius") {
        return NormType::Frobenius;
    }
    if (value == "one" || value == "1") {
        return NormType::One;
    }
    if (value == "inf" || value == "infinity") {
        return NormType::Inf;
    }
    if (value == "max") {
        return NormType::Max;
    }
    if (value == "spectral" || value == "2") {
        return NormType::Spectral;
    }
    throw py::value_error("invalid norm type");
}

inline SvdVectors parse_svd_vectors(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "none" || value == "n") {
        return SvdVectors::None;
    }
    if (value == "all" || value == "a") {
        return SvdVectors::All;
    }
    if (value == "thin" || value == "s") {
        return SvdVectors::Thin;
    }
    throw py::value_error("invalid svd vector policy: expected 'all', 'thin' or 'none'");
}

inline SteqrShiftStrategy parse_steqr_shift_strategy(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "lapack") {
        return SteqrShiftStrategy::Lapack;
    }
    if (value == "wilkinson") {
        return SteqrShiftStrategy::Wilkinson;
    }
    throw py::value_error("invalid steqr shift strategy");
}

inline StedcMergeVariant parse_stedc_merge_variant(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "auto") {
        return StedcMergeVariant::Auto;
    }
    if (value == "baseline") {
        return StedcMergeVariant::Baseline;
    }
    if (value == "fused") {
        return StedcMergeVariant::Fused;
    }
    if (value == "fused_cta" || value == "fusedcta") {
        return StedcMergeVariant::FusedCta;
    }
    throw py::value_error("invalid stedc merge_variant");
}

inline StedcAlgorithm parse_stedc_algorithm(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "auto") {
        return StedcAlgorithm::Auto;
    }
    if (value == "levels") {
        return StedcAlgorithm::Levels;
    }
    if (value == "recursive") {
        return StedcAlgorithm::Recursive;
    }
    throw py::value_error("invalid stedc algorithm: expected 'auto', 'levels' or 'recursive'");
}

inline SyevxAlgorithm parse_syevx_method(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "auto") {
        return SyevxAlgorithm::Auto;
    }
    if (value == "direct") {
        return SyevxAlgorithm::Direct;
    }
    if (value == "direct_subset" || value == "directsubset") {
        return SyevxAlgorithm::DirectSubset;
    }
    if (value == "filtered") {
        return SyevxAlgorithm::Filtered;
    }
    if (value == "lobpcg") {
        return SyevxAlgorithm::LOBPCG;
    }
    throw py::value_error(
        "invalid syevx method: expected 'auto', 'direct', 'direct_subset', 'filtered' or 'lobpcg'");
}

inline SyevxPreconditioner parse_syevx_preconditioner(std::string value) {
    value = lower_copy(std::move(value));
    if (value == "auto") {
        return SyevxPreconditioner::Auto;
    }
    if (value == "none") {
        return SyevxPreconditioner::None;
    }
    if (value == "jacobi") {
        return SyevxPreconditioner::Jacobi;
    }
    if (value == "jacobi_shifted" || value == "jacobishifted") {
        return SyevxPreconditioner::JacobiShifted;
    }
    if (value == "iluk") {
        return SyevxPreconditioner::ILUK;
    }
    throw py::value_error(
        "invalid syevx preconditioner_type: expected 'auto', 'none', 'jacobi', 'jacobi_shifted' or 'iluk'");
}

inline Device resolve_device(const std::optional<std::string>& device_name) {
    if (!device_name.has_value()) {
        return Device::default_device();
    }

    const std::string value = lower_copy(*device_name);
    if (value.empty() || value == "default") {
        return Device::default_device();
    }
    if (value == "cpu" || value == "gpu" || value == "accelerator") {
        return Device(value);
    }
    // "gpu:N", from the array a call was given (gpu_arrays.cc) or from equal_gpus(); not a documented spelling.
    const std::vector<Device> gpus = Device::get_devices(DeviceType::GPU);
    for (std::size_t index = 0; index < gpus.size(); ++index) {
        if (value == "gpu:" + std::to_string(index)) return gpus[index];
    }
    throw py::value_error("device must be one of: default, cpu, gpu, accelerator");
}

// The `device=` spellings of the first GPU and of every GPU like it. The compute capability tells a
// CUDA device from the same card listed again by another backend.
inline std::vector<std::string> equal_gpus() {
    std::vector<std::string> names;
    const std::vector<Device> gpus = Device::get_devices(DeviceType::GPU);
    for (std::size_t index = 0; index < gpus.size(); ++index) {
        if (gpus[index].get_name() == gpus[0].get_name() &&
            gpus[index].cuda_compute_capability() == gpus[0].cuda_compute_capability()) {
            names.push_back("gpu:" + std::to_string(index));
        }
    }
    return names;
}

inline std::string device_cache_key(const std::optional<std::string>& device_name) {
    if (!device_name.has_value()) {
        return "default";
    }
    const std::string value = lower_copy(*device_name);
    return value.empty() ? "default" : value;
}

// The queue of this thread's last call. Arrays converted without naming a device are most likely for
// it, or from it, and are copied there; a wrong guess only costs time.
inline Queue*& last_queue() {
    static thread_local Queue* queue = nullptr;
    return queue;
}

// One Queue per (device, backend, thread), created on first use and reused thereafter.
//
// This is a cache rather than a fresh Queue per call for three reasons:
//
//   * The Queue owns the workspace arena. A Queue that lives for one call gives
//     an arena that lives for one call, so every call re-allocates the workspace
//     it needs and frees it again -- the arena can only amortise across calls if
//     the queue outlives them. This is the change that makes P2 pay off here.
//   * Constructing a SYCL queue is not free, and the bindings were doing it on
//     every single operation.
//   * The backend is a property of the Queue, so it belongs in the cache key
//     rather than being re-selected at each call site.
//
// Deliberately never destroyed. ~QueueImpl waits on the queue and frees the
// arena against the SYCL context; at static-destruction time that context may
// already be gone, so running these destructors at exit risks a hang or crash
// for no benefit -- the process is ending regardless. The map is heap-allocated
// and leaked so neither it nor the Queues it owns are destroyed.
//
// Thread safety: a Queue belongs to the thread that made it, so each thread has its own, and the
// batchlas.linalg calls release the GIL while they compute. The cache itself is only touched with
// the GIL held. A new thread often gets a finished one's id, and with it that thread's queues.
inline Queue& acquire_queue(const std::optional<std::string>& device_name, Backend backend) {
    const Device device = resolve_device(device_name);  // validates the name

    // Checked here rather than inside with_backend so the error stays a Python
    // NotImplementedError, which is what callers have always seen.
    if (backend != Backend::Auto && !Queue::backend_available(backend)) {
        throw_not_implemented("requested backend is not available in this build");
    }

    using Key = std::tuple<std::string, Backend, std::thread::id>;
    static auto& cache = *new std::map<Key, std::unique_ptr<Queue>>();

    const Key key{device_cache_key(device_name), backend, std::this_thread::get_id()};
    auto it = cache.find(key);
    if (it == cache.end()) {
        // Backend::Auto is passed through rather than resolved here: the Queue
        // resolves it from the device vendor on first use. That is a behaviour
        // change -- the old code picked the first *compiled* backend, so
        // backend='auto' with device='cpu' selected CUDA on a CUDA build.
        it = cache.emplace(key, std::make_unique<Queue>(device, backend)).first;
    }
    last_queue() = it->second.get();
    batchlas::detail::allocate_shared_on(device);  // operands and results of the call
    return *it->second;
}

// Runs `f`, which must not touch Python, without the GIL: calls from several threads then overlap,
// each on its own thread's queue (acquire_queue).
template <typename F>
auto unlocked(F&& f) {
    const py::gil_scoped_release release;
    return f();
}

// One side of a host copy: element (i, j) of item b is at data + b * item + i * row + j * col bytes.
template <typename Byte>
struct HostSide {
    Byte* data;
    std::ptrdiff_t item, row, col;
};

template <typename Scalar>
void copy_on_host(HostSide<const char> from, HostSide<char> to, int batch, int rows, int cols) {
    // The step along a row is a constant on the row-major side, which speeds the loop up.
    const auto run = [&](std::ptrdiff_t b, int i0, int i1, int j0, int j1, auto from_col, auto to_col) {
        for (std::ptrdiff_t i = i0; i < i1; ++i) {
            const char* in = from.data + b * from.item + i * from.row;
            char* out = to.data + b * to.item + i * to.row;
            for (std::ptrdiff_t j = j0; j < j1; ++j) {
                *reinterpret_cast<Scalar*>(out + j * to_col) = *reinterpret_cast<const Scalar*>(in + j * from_col);
            }
        }
    };
    const auto items = [&](auto from_col, auto to_col) {
        constexpr int kBlock = 32;  // both sides of a large matrix stay in cache
        const bool small = std::min(rows, cols) <= 2 * kBlock;
        for (std::ptrdiff_t b = 0; b < batch; ++b) {
            if (small) {
                run(b, 0, rows, 0, cols, from_col, to_col);
                continue;
            }
            for (int i = 0; i < rows; i += kBlock) {
                for (int j = 0; j < cols; j += kBlock) {
                    run(b, i, std::min(i + kBlock, rows), j, std::min(j + kBlock, cols), from_col, to_col);
                }
            }
        }
    };
    constexpr std::integral_constant<std::ptrdiff_t, sizeof(Scalar)> packed;
    if (from.col == packed) {
        items(packed, to.col);
    } else if (to.col == packed) {
        items(from.col, packed);
    } else {
        items(from.col, to.col);
    }
}

template <typename Scalar, typename Byte, typename View>
HostSide<Byte> host_side(const View& matrix) {
    constexpr std::ptrdiff_t size = sizeof(Scalar);
    return {reinterpret_cast<Byte*>(matrix.data_ptr()), matrix.stride() * size, size, matrix.ld() * size};
}

// Below this size the host loops are faster than a driver call and a kernel.
inline constexpr std::size_t kGpuCopyBytes = std::size_t{32} << 10;

// The queue and context that copy `bytes` for `queue`'s device, or no context when the host does it.
struct GpuCopy {
    Queue* queue = nullptr;
    void* context = nullptr;

    GpuCopy(Queue* on, std::size_t bytes) {
        if (bytes < kGpuCopyBytes) return;
        queue = on ? on : last_queue();
        if (!queue) queue = &acquire_queue(std::nullopt, Backend::Auto);
        context = cuda_context(*queue);
    }
};

// Whether the array's elements fill one block of memory, in any axis order; a repeated axis counts once.
inline bool is_one_block(const py::array& array, py::ssize_t item_size, std::size_t& bytes) {
    std::vector<std::pair<py::ssize_t, py::ssize_t>> axes;  // stride, size
    for (py::ssize_t i = 0; i < array.ndim(); ++i) {
        if (array.shape(i) != 1 && array.strides(i) != 0) axes.emplace_back(array.strides(i), array.shape(i));
    }
    std::sort(axes.begin(), axes.end());
    py::ssize_t span = item_size;
    for (const auto& [stride, size] : axes) {
        if (stride != span) return false;
        span *= size;
    }
    bytes = static_cast<std::size_t>(span);
    return true;
}

// `array`, of shape (rows, cols) or (batch, rows, cols), into a matrix of that shape. False, with nothing
// copied, when `out` is not `host_readable` and the GPU has no room left for the copy's buffer.
template <typename Scalar>
bool copy_from_numpy(py::array array, const MatrixView<Scalar, MatrixFormat::Dense>& out, Queue* queue = nullptr,
                     bool host_readable = true) {
    if (array.size() == 0) return true;
    const auto side = [&] {
        const py::ssize_t n = array.ndim();
        return HostSide<const char>{static_cast<const char*>(array.data()), n == 3 ? array.strides(0) : 0,
                                    array.strides(n - 2), array.strides(n - 1)};
    };
    const GpuCopy gpu(queue, static_cast<std::size_t>(array.size()) * sizeof(Scalar));
    if (gpu.context) {
        std::size_t bytes = 0;
        if (!is_one_block(array, sizeof(Scalar), bytes)) {
            array = py::array_t<Scalar, py::array::c_style | py::array::forcecast>(array);
            bytes = static_cast<std::size_t>(array.size()) * sizeof(Scalar);
        }
        if (const auto staged = cuda_memory(gpu.context, bytes)) {
            constexpr std::ptrdiff_t size = sizeof(Scalar);
            const HostSide<const char> from = side();
            cuda_copy_in(gpu.context, staged.get(), from.data, bytes);
            unlocked([&] {
                const WaitOnUnwind guard(*gpu.queue);
                (void)linalg::copy_strided_into<Scalar>(*gpu.queue, static_cast<const Scalar*>(staged.get()),
                                                        from.row / size, from.col / size, from.item / size, out);
                gpu.queue->wait();
            });
            return true;
        }
    }
    if (!host_readable) return false;
    const HostSide<const char> from = side();
    unlocked([&] {
        copy_on_host<Scalar>(from, host_side<Scalar, char>(out), out.batch_size(), out.rows(), out.cols());
    });
    return true;
}

// Matrix::clone() copies on the host, which would fetch the pages back from the GPU.
template <typename Scalar>
DenseMatrixT<Scalar> clone_matrix(const DenseMatrixT<Scalar>& matrix) {
    const std::size_t count = static_cast<std::size_t>(matrix.rows()) * matrix.cols() * matrix.batch_size();
    const GpuCopy gpu(nullptr, count * sizeof(Scalar));
    if (!gpu.context || matrix.is_heterogeneous()) return matrix.clone();
    DenseMatrixT<Scalar> out(matrix.rows(), matrix.cols(), matrix.batch_size());
    const WaitOnUnwind guard(*gpu.queue);
    (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(*gpu.queue, out.view(), matrix.view());
    gpu.queue->wait();
    return out;
}

template <typename Scalar>
std::array<int, 3> batch_rows_cols(const py::array_t<Scalar, py::array::forcecast>& array) {
    if (array.ndim() != 2 && array.ndim() != 3) {
        throw py::value_error("dense arrays must have shape (m, n) or (batch, m, n)");
    }
    return {array.ndim() == 2 ? 1 : static_cast<int>(array.shape(0)), static_cast<int>(array.shape(array.ndim() - 2)),
            static_cast<int>(array.shape(array.ndim() - 1))};
}

template <typename Scalar>
DenseMatrixT<Scalar> dense_matrix_from_array_t(const py::array_t<Scalar, py::array::forcecast>& array) {
    const auto [batch, rows, cols] = batch_rows_cols(array);
    DenseMatrixT<Scalar> matrix(rows, cols, batch);
    copy_from_numpy<Scalar>(array, matrix.view());
    return matrix;
}

template <typename Scalar>
Vector<Scalar> dense_vector_from_array_t(const py::array_t<Scalar, py::array::forcecast>& array) {
    const py::buffer_info info = array.request();
    if (info.ndim != 1 && info.ndim != 2) {
        throw py::value_error("vector arrays must have shape (n) or (batch, n)");
    }

    const int batch_size = info.ndim == 1 ? 1 : static_cast<int>(info.shape[0]);
    const int size = static_cast<int>(info.shape[info.ndim - 1]);
    Vector<Scalar> vector(size, batch_size);

    if (info.ndim == 1) {
        auto view = array.template unchecked<1>();
        for (int index = 0; index < size; ++index) {
            vector(index, 0) = view(index);
        }
    } else {
        auto view = array.template unchecked<2>();
        for (int batch = 0; batch < batch_size; ++batch) {
            for (int index = 0; index < size; ++index) {
                vector(index, batch) = view(batch, index);
            }
        }
    }

    return vector;
}

template <typename Scalar>
DenseMatrixT<Scalar> heterogeneous_dense_matrix_from_sequence_t(const py::sequence& items) {
    const py::ssize_t batch_size = py::len(items);
    if (batch_size <= 0) {
        throw py::value_error("heterogeneous batches must not be empty");
    }

    int max_rows = 0;
    int max_cols = 0;
    std::vector<py::array_t<Scalar, py::array::forcecast>> arrays;
    arrays.reserve(static_cast<std::size_t>(batch_size));
    std::vector<int> active_rows(static_cast<std::size_t>(batch_size));
    std::vector<int> active_cols(static_cast<std::size_t>(batch_size));

    for (py::ssize_t batch = 0; batch < batch_size; ++batch) {
        py::array_t<Scalar, py::array::forcecast> array(items[batch]);
        const py::buffer_info info = array.request();
        if (info.ndim != 2) {
            throw py::value_error("heterogeneous dense batches require 2D arrays");
        }

        const int rows = static_cast<int>(info.shape[0]);
        const int cols = static_cast<int>(info.shape[1]);
        max_rows = std::max(max_rows, rows);
        max_cols = std::max(max_cols, cols);
        active_rows[static_cast<std::size_t>(batch)] = rows;
        active_cols[static_cast<std::size_t>(batch)] = cols;
        arrays.push_back(std::move(array));
    }

    DenseMatrixT<Scalar> matrix(max_rows, max_cols, static_cast<int>(batch_size));
    matrix.fill(Scalar(0));

    for (py::ssize_t batch = 0; batch < batch_size; ++batch) {
        auto view = arrays[static_cast<std::size_t>(batch)].template unchecked<2>();
        const int rows = active_rows[static_cast<std::size_t>(batch)];
        const int cols = active_cols[static_cast<std::size_t>(batch)];
        for (int row = 0; row < rows; ++row) {
            for (int col = 0; col < cols; ++col) {
                matrix(row, col, static_cast<int>(batch)) = view(row, col);
            }
        }
    }

    UnifiedVector<int> rows_meta(static_cast<std::size_t>(batch_size));
    UnifiedVector<int> cols_meta(static_cast<std::size_t>(batch_size));
    for (py::ssize_t batch = 0; batch < batch_size; ++batch) {
        rows_meta[static_cast<std::size_t>(batch)] = active_rows[static_cast<std::size_t>(batch)];
        cols_meta[static_cast<std::size_t>(batch)] = active_cols[static_cast<std::size_t>(batch)];
    }
    matrix.set_active_dims(rows_meta.to_span(), cols_meta.to_span());
    return matrix;
}

// SciPy does not check a matrix whose arrays were edited in place, and the kernels index with these.
inline void validate_csr(const py::array_t<int, py::array::forcecast>& indptr,
                         const py::array_t<int, py::array::forcecast>& indices,
                         py::ssize_t values, int rows, int cols) {
    if (indptr.ndim() != 1 || indices.ndim() != 1 || indptr.shape(0) != static_cast<py::ssize_t>(rows) + 1) {
        throw py::value_error("sparse matrix: indptr must have rows + 1 entries");
    }
    const auto offsets = indptr.unchecked<1>();
    const auto columns = indices.unchecked<1>();
    if (offsets(0) != 0) throw py::value_error("sparse matrix: indptr must start at 0");
    for (py::ssize_t row = 0; row < rows; ++row) {
        if (offsets(row + 1) < offsets(row)) throw py::value_error("sparse matrix: indptr must not decrease");
    }
    if (offsets(rows) > values || values != indices.shape(0)) {
        throw py::value_error("sparse matrix: indptr, indices and data disagree on the number of entries");
    }
    for (py::ssize_t entry = 0; entry < offsets(rows); ++entry) {
        if (columns(entry) < 0 || columns(entry) >= cols) {
            throw py::value_error("sparse matrix: column index out of range");
        }
    }
}

template <typename Scalar>
SparseMatrixT<Scalar> sparse_matrix_from_csr_objects_t(const std::vector<py::object>& items) {
    if (items.empty()) {
        throw py::value_error("sparse batches must not be empty");
    }

    int rows = -1;
    int cols = -1;
    int max_nnz = 0;
    struct csr_payload {
        py::array_t<Scalar, py::array::forcecast> data;
        py::array_t<int, py::array::forcecast> indices;
        py::array_t<int, py::array::forcecast> indptr;
    };
    std::vector<csr_payload> payloads;
    payloads.reserve(items.size());

    for (const py::object& item : items) {
        py::tuple shape = item.attr("shape");
        const int item_rows = shape[0].cast<int>();
        const int item_cols = shape[1].cast<int>();
        if (rows < 0) {
            rows = item_rows;
            cols = item_cols;
        } else if (rows != item_rows || cols != item_cols) {
            throw py::value_error("all sparse matrices in a batch must have the same shape");
        }

        csr_payload payload{
            py::array_t<Scalar, py::array::forcecast>(item.attr("data")),
            py::array_t<int, py::array::forcecast>(item.attr("indices")),
            py::array_t<int, py::array::forcecast>(item.attr("indptr")),
        };
        if (payload.data.ndim() != 1) throw py::value_error("sparse matrix: data must be one-dimensional");
        validate_csr(payload.indptr, payload.indices, payload.data.shape(0), item_rows, item_cols);
        max_nnz = std::max(max_nnz, static_cast<int>(payload.data.shape(0)));
        payloads.push_back(std::move(payload));
    }

    SparseMatrixT<Scalar> matrix(rows, cols, NonZeros{max_nnz}, static_cast<int>(items.size()));
    std::fill(matrix.data().begin(), matrix.data().end(), Scalar(0));
    std::fill(matrix.col_indices().begin(), matrix.col_indices().end(), 0);
    std::fill(matrix.row_offsets().begin(), matrix.row_offsets().end(), 0);

    for (std::size_t batch = 0; batch < payloads.size(); ++batch) {
        const auto data = payloads[batch].data.template unchecked<1>();
        const auto indices = payloads[batch].indices.template unchecked<1>();
        const auto indptr = payloads[batch].indptr.template unchecked<1>();
        const int batch_offset = static_cast<int>(batch) * matrix.matrix_stride();
        const int row_offset = static_cast<int>(batch) * matrix.offset_stride();
        for (ssize_t index = 0; index < data.shape(0); ++index) {
            matrix.data()[static_cast<std::size_t>(batch_offset + static_cast<int>(index))] = data(index);
            matrix.col_indices()[static_cast<std::size_t>(batch_offset + static_cast<int>(index))] = indices(index);
        }
        for (ssize_t index = 0; index < indptr.shape(0); ++index) {
            matrix.row_offsets()[static_cast<std::size_t>(row_offset + static_cast<int>(index))] = indptr(index);
        }
    }

    return matrix;
}

inline DenseMatrix dense_matrix_from_numpy(const py::array& array) {
    const DTypeCode dtype = dtype_from_format(array.request().format);
    return visit_dtype(dtype, [&](auto tag) {
        using scalar_type = typename decltype(tag)::type;
        return wrap_dense(dense_matrix_from_array_t<scalar_type>(py::array_t<scalar_type, py::array::forcecast>(array)));
    });
}

inline DenseVector dense_vector_from_numpy(const py::array& array) {
    const DTypeCode dtype = dtype_from_format(array.request().format);
    return visit_dtype(dtype, [&](auto tag) {
        using scalar_type = typename decltype(tag)::type;
        return wrap_vector(dense_vector_from_array_t<scalar_type>(py::array_t<scalar_type, py::array::forcecast>(array)));
    });
}

inline DenseMatrix heterogeneous_dense_matrix_from_sequence(const py::sequence& items) {
    if (py::len(items) == 0) {
        throw py::value_error("heterogeneous batches must not be empty");
    }
    py::array first = py::array::ensure(items[0]);
    if (!first) {
        throw py::value_error("heterogeneous batches must contain numpy arrays");
    }
    const DTypeCode dtype = dtype_from_format(first.request().format);
    return visit_dtype(dtype, [&](auto tag) {
        using scalar_type = typename decltype(tag)::type;
        return wrap_dense(heterogeneous_dense_matrix_from_sequence_t<scalar_type>(items));
    });
}

inline SparseMatrix sparse_matrix_from_python(const py::object& object) {
    py::object csr = object;
    if (py::hasattr(object, "tocsr")) {
        csr = object.attr("tocsr")();
    }
    py::array data = py::array::ensure(csr.attr("data"));
    if (!data) {
        throw py::value_error("expected a SciPy CSR-like object");
    }
    const DTypeCode dtype = dtype_from_format(data.request().format);
    return visit_dtype(dtype, [&](auto tag) {
        using scalar_type = typename decltype(tag)::type;
        std::vector<py::object> items{csr};
        return wrap_sparse(sparse_matrix_from_csr_objects_t<scalar_type>(items));
    });
}

inline SparseMatrix sparse_matrix_batch_from_sequence(const py::sequence& items) {
    if (py::len(items) == 0) {
        throw py::value_error("sparse batches must not be empty");
    }
    py::object first = items[0];
    py::object first_csr = py::hasattr(first, "tocsr") ? first.attr("tocsr")() : first;
    py::array data = py::array::ensure(first_csr.attr("data"));
    if (!data) {
        throw py::value_error("expected SciPy CSR-like objects");
    }
    const DTypeCode dtype = dtype_from_format(data.request().format);
    return visit_dtype(dtype, [&](auto tag) {
        using scalar_type = typename decltype(tag)::type;
        std::vector<py::object> converted;
        converted.reserve(static_cast<std::size_t>(py::len(items)));
        for (py::handle item : items) {
            py::object matrix = py::reinterpret_borrow<py::object>(item);
            converted.push_back(py::hasattr(matrix, "tocsr") ? matrix.attr("tocsr")() : matrix);
        }
        return wrap_sparse(sparse_matrix_from_csr_objects_t<scalar_type>(converted));
    });
}

// What makes this thread's result arrays, called as maker(element count, dtype), or null for new ones. A
// call split over several GPUs (linalg.py) has each part write into its slice of one array this way.
inline PyObject*& result_maker() {
    static thread_local PyObject* maker = nullptr;
    return maker;
}

// An unfilled, C-contiguous array of `core` shape for each item, without the batch axis when there is one item.
template <typename Scalar>
py::array_t<Scalar> new_result(int batch, std::vector<py::ssize_t> core) {
    if (batch != 1) core.insert(core.begin(), batch);
    if (PyObject* maker = result_maker()) {
        const auto count = std::accumulate(core.begin(), core.end(), py::ssize_t{1}, std::multiplies<>());
        return py::array_t<Scalar>(py::handle(maker)(count, py::dtype::of<Scalar>()).attr("reshape")(core));
    }
    return py::array_t<Scalar>(core);
}

// A finished matrix as (rows, cols), or (batch, rows, cols) when it holds more than one item.
template <typename Scalar>
py::array_t<Scalar> dense_matrix_to_numpy_t(const DenseMatrixT<Scalar>& matrix, Queue* queue = nullptr) {
    const int batch = matrix.batch_size(), rows = matrix.rows(), cols = matrix.cols();
    py::array_t<Scalar> out = new_result<Scalar>(batch, {rows, cols});
    if (out.size() == 0) return out;
    const std::size_t bytes = static_cast<std::size_t>(out.size()) * sizeof(Scalar);
    const GpuCopy gpu(queue, bytes);
    if (const auto staged = cuda_memory(gpu.context, bytes)) {
        // Column-major with rows and columns swapped is the row-major result.
        const MatrixView<Scalar, MatrixFormat::Dense> swapped(static_cast<Scalar*>(staged.get()), cols, rows, cols,
                                                              rows * cols, batch);
        const auto from = matrix.view();
        unlocked([&] {
            const WaitOnUnwind guard(*gpu.queue);
            (void)linalg::copy_strided_into<Scalar>(*gpu.queue, from.data_ptr(), from.ld(), 1, from.stride(), swapped);
            gpu.queue->wait();
        });
        cuda_copy_out(gpu.context, out.mutable_data(), staged.get(), bytes);
        return out;
    }
    constexpr std::ptrdiff_t size = sizeof(Scalar);
    const HostSide<char> to{reinterpret_cast<char*>(out.mutable_data()), rows * (cols * size), cols * size, size};
    unlocked([&] { copy_on_host<Scalar>(host_side<Scalar, const char>(matrix.view()), to, batch, rows, cols); });
    return out;
}

// Finished, packed values: `size` for each item, without the batch axis when there is one item.
template <typename Scalar>
py::array_t<Scalar> packed_to_numpy(const Scalar* values, int size, int batch, Queue* queue = nullptr) {
    py::array_t<Scalar> out = new_result<Scalar>(batch, {size});
    const auto count = static_cast<std::size_t>(out.size());
    if (const GpuCopy gpu(queue, count * sizeof(Scalar)); gpu.context) {
        cuda_copy_out(gpu.context, out.mutable_data(), values, count * sizeof(Scalar));
    } else {
        std::copy_n(values, count, out.mutable_data());
    }
    return out;
}

template <typename Scalar>
py::object heterogeneous_dense_matrix_to_python_t(const DenseMatrixT<Scalar>& matrix) {
    if (!matrix.is_heterogeneous()) {
        return dense_matrix_to_numpy_t(matrix);
    }

    py::list result;
    for (int batch = 0; batch < matrix.batch_size(); ++batch) {
        py::array_t<Scalar> item({matrix.rows(batch), matrix.cols(batch)});
        auto view = item.template mutable_unchecked<2>();
        for (int row = 0; row < matrix.rows(batch); ++row) {
            for (int col = 0; col < matrix.cols(batch); ++col) {
                view(row, col) = matrix(row, col, batch);
            }
        }
        result.append(std::move(item));
    }
    return std::move(result);
}

inline py::object dense_matrix_to_python(const DenseMatrix& matrix) {
    return visit_dense(matrix, [&](auto, const auto& typed_matrix) -> py::object {
        return heterogeneous_dense_matrix_to_python_t(typed_matrix);
    });
}

// TRAP: every array is built from a shape container, never `array_t<Scalar>(n)` or `out({n})`. The
// count constructor takes its strides from dtype.itemsize(), which pybind11 < 2.12 misreads under
// NumPy 2 (0), so every 1-D result had stride 0 and showed its last element n times.
template <typename Scalar>
py::array_t<Scalar> dense_vector_to_numpy_t(const Vector<Scalar>& vector, Queue* queue = nullptr) {
    const int size = vector.size(), batch = vector.batch_size();
    const auto data = vector.data();
    if (vector.inc() == 1 && (batch == 1 || vector.stride() == size)) {
        return packed_to_numpy<Scalar>(data.data(), size, batch, queue);
    }
    py::array_t<Scalar> out = new_result<Scalar>(batch, {size});
    Scalar* to = out.mutable_data();
    for (int item = 0; item < batch; ++item) {
        for (int index = 0; index < size; ++index) {
            *to++ = data[static_cast<std::size_t>(item * vector.stride() + index * vector.inc())];
        }
    }
    return out;
}

inline py::object dense_vector_to_python(const DenseVector& vector) {
    return visit_vector(vector, [&](auto, const auto& typed_vector) -> py::object {
        return dense_vector_to_numpy_t(typed_vector);
    });
}

// Explicit strides on purpose: pybind11 < 2.12 reads a NumPy 2 descriptor's item
// size from the wrong offset, and for int32 it reads 0, so a default-strided
// array has stride 0 and every entry aliases the last one written.
inline py::array_t<std::int32_t> int32_array(int size) {
    return py::array_t<std::int32_t>(std::vector<py::ssize_t>{size},
                                     std::vector<py::ssize_t>{static_cast<py::ssize_t>(sizeof(std::int32_t))});
}

template <typename Scalar>
py::object sparse_matrix_to_python_t(const SparseMatrixT<Scalar>& matrix) {
    py::module_ scipy_sparse = py::module_::import("scipy.sparse");
    auto make_one = [&](int batch) -> py::object {
        // Not matrix.nnz(): that is the per-item capacity, sized by the batch maximum,
        // and this batch is heterogeneous by construction. nnz(batch) is the same row
        // offset read this line used to spell by hand.
        const int nnz = matrix.nnz(batch);
        py::array_t<Scalar> data(std::vector<py::ssize_t>{nnz});
        py::array_t<int> indices = int32_array(nnz);
        py::array_t<int> indptr = int32_array(matrix.rows() + 1);
        auto data_view = data.template mutable_unchecked<1>();
        auto index_view = indices.template mutable_unchecked<1>();
        auto indptr_view = indptr.template mutable_unchecked<1>();
        const int data_offset = batch * matrix.matrix_stride();
        const int row_offset = batch * matrix.offset_stride();
        for (int index = 0; index < nnz; ++index) {
            data_view(index) = matrix.data()[static_cast<std::size_t>(data_offset + index)];
            index_view(index) = matrix.col_indices()[static_cast<std::size_t>(data_offset + index)];
        }
        for (int index = 0; index <= matrix.rows(); ++index) {
            indptr_view(index) = matrix.row_offsets()[static_cast<std::size_t>(row_offset + index)];
        }
        return scipy_sparse.attr("csr_matrix")(py::make_tuple(data, indices, indptr),
                                               py::make_tuple(matrix.rows(), matrix.cols()));
    };

    if (matrix.batch_size() == 1) {
        return make_one(0);
    }

    py::list result;
    for (int batch = 0; batch < matrix.batch_size(); ++batch) {
        result.append(make_one(batch));
    }
    return std::move(result);
}

inline py::object sparse_matrix_to_python(const SparseMatrix& matrix) {
    return visit_sparse(matrix, [&](auto, const auto& typed_matrix) -> py::object {
        return sparse_matrix_to_python_t(typed_matrix);
    });
}

template <typename Scalar>
py::dict iluk_metadata_t(const ILUKPreconditioner<Scalar>& preconditioner) {
    py::dict result;
    result["n"] = preconditioner.n;
    result["batch_size"] = preconditioner.batch_size;
    result["levels_of_fill"] = preconditioner.levels_of_fill;
    result["dtype"] = dtype_name(dtype_code_of<Scalar>::value);
    return result;
}

inline py::dict iluk_metadata(const ILUKHandle& handle) {
    return visit_iluk(handle, [&](auto, const auto& typed_handle) {
        return iluk_metadata_t(typed_handle);
    });
}

template <typename T>
py::dict device_to_dict(const Device& device, const std::string& type_name) {
    py::dict result;
    result["name"] = device.get_name();
    result["vendor"] = static_cast<int>(device.get_vendor());
    result["type"] = type_name;
    result["index"] = device.idx;
    return result;
}

inline py::list available_devices() {
    py::list devices;
    for (const Device& device : Device::get_devices(DeviceType::CPU)) {
        devices.append(device_to_dict<float>(device, "cpu"));
    }
    for (const Device& device : Device::get_devices(DeviceType::GPU)) {
        devices.append(device_to_dict<float>(device, "gpu"));
    }
    for (const Device& device : Device::get_devices(DeviceType::ACCELERATOR)) {
        devices.append(device_to_dict<float>(device, "accelerator"));
    }
    return devices;
}

// Every spelling parse_backend accepts, in the order the Queue prefers them; a
// name is listed exactly when acquire_queue would accept it.
inline py::list available_backends() {
    static constexpr std::pair<const char*, Backend> candidates[] = {
        {"cuda", Backend::CUDA}, {"rocm", Backend::ROCM}, {"mkl", Backend::MKL},
        {"sycl", Backend::SYCL}, {"magma", Backend::MAGMA}, {"netlib", Backend::NETLIB}};
    py::list backends;
    backends.append("auto");
    for (const auto& [name, backend] : candidates) {
        if (Queue::backend_available(backend)) backends.append(name);
    }
    return backends;
}

inline py::list vendor_libraries() {
    static constexpr std::pair<const char*, bool> libraries[] = {
        {"cublas", BATCHLAS_HAS_CUBLAS},       {"cusolver", BATCHLAS_HAS_CUSOLVER},
        {"cusparse", BATCHLAS_HAS_CUSPARSE},   {"rocblas", BATCHLAS_HAS_ROCBLAS},
        {"rocsolver", BATCHLAS_HAS_ROCSOLVER}, {"rocsparse", BATCHLAS_HAS_ROCSPARSE},
        {"lapacke", BATCHLAS_HAS_LAPACKE},     {"cblas", BATCHLAS_HAS_CBLAS}};
    py::list present;
    for (const auto& [name, available] : libraries) {
        if (available) present.append(name);
    }
    return present;
}

inline py::dict compiled_features() {
    py::dict features;
    features["has_host_backend"] = static_cast<bool>(BATCHLAS_HAS_HOST_BACKEND);
    features["has_cuda_backend"] = static_cast<bool>(BATCHLAS_HAS_CUDA_BACKEND);
    features["has_rocm_backend"] = static_cast<bool>(BATCHLAS_HAS_ROCM_BACKEND);
    features["has_sycl_backend"] = static_cast<bool>(BATCHLAS_HAS_SYCL_BACKEND);
    features["has_cpu_target"] = static_cast<bool>(BATCHLAS_HAS_CPU_TARGET);
    features["has_gpu_backend"] = static_cast<bool>(BATCHLAS_HAS_GPU_BACKEND);
    features["backends"] = available_backends();
    const py::list libraries = vendor_libraries();
    features["vendor_libraries"] = libraries;
    features["vendor_free"] = py::len(libraries) == 0;
    features["sycl_implementation"] = BATCHLAS_SYCL_IMPL_ACPP ? "acpp" : "dpcpp";
    return features;
}

template <typename T>
T cast_scalar(const py::object& value) {
    return value.cast<T>();
}

template <typename Scalar>
Scalar scalar_from_object(const py::object& value) {
    return value.cast<Scalar>();
}

template <typename T>
T py_scalar_or_default(const py::dict& options, const char* key, T default_value) {
    if (!options.contains(py::str(key))) {
        return default_value;
    }
    return options[py::str(key)].cast<T>();
}

inline std::optional<std::string> optional_string_from_obj(const py::object& object) {
    if (object.is_none()) {
        return std::nullopt;
    }
    return object.cast<std::string>();
}

inline py::dict ensure_options_dict(const py::object& object) {
    if (object.is_none()) {
        return py::dict();
    }
    return object.cast<py::dict>();
}

template <typename Left, typename Right>
inline void ensure_same_dtype(const Left& lhs, const Right& rhs, std::string_view message) {
    if (lhs.dtype() != rhs.dtype()) {
        throw py::value_error(std::string(message));
    }
}

inline void ensure_dense_dtype(const DenseMatrix& matrix, DTypeCode dtype, std::string_view message) {
    if (matrix.dtype() != dtype) {
        throw py::value_error(std::string(message));
    }
}

inline void ensure_vector_dtype(const DenseVector& vector, DTypeCode dtype, std::string_view message) {
    if (vector.dtype() != dtype) {
        throw py::value_error(std::string(message));
    }
}

template <typename Scalar>
inline DenseVector make_real_vector(int size, int batch_size) {
    using real_type = typename base_type<Scalar>::type;
    return wrap_vector(Vector<real_type>(size, batch_size));
}

template <typename Scalar>
inline DenseVector make_vector(int size, int batch_size) {
    return wrap_vector(Vector<Scalar>(size, batch_size));
}

// Per-item status (`info`) as a NumPy int32 array.
//
// Not a DenseVector: DenseVectorVariant holds the four floating scalar types
// only, and `info` is int32 for every one of them -- 0 for an item that
// converged, a positive LAPACK-like value for one that did not. It is
// batch_size entries long, so copying it out costs nothing next to the solve
// that produced it.
//
// Empty in, None out: an empty UnifiedVector is how the bindings spell "status
// was not requested", and that is exactly the empty span the C++ layer treats as
// not-requested. Returning None rather than a zero-length array keeps a caller
// from mistaking "nothing asked" for "nothing failed".
inline py::object info_to_python(const UnifiedVector<std::int32_t>& info, int batch_size, Queue* queue = nullptr) {
    if (info.size() == 0 || batch_size <= 0) return py::none();
    return packed_to_numpy(info.data(), batch_size, 1, queue);
}

// getrf's pivots are 1-based int64 on every backend (include/batchlas/blas/functions/getrf.hh), so
// Python sees the span as it is, one row of pivots per item.
inline UnifiedVector<int64_t> pivots_from_numpy(const py::array_t<int64_t, py::array::forcecast>& pivots_array,
                                                int pivots_per_batch, int batch_size) {
    const py::buffer_info info = pivots_array.request();
    if ((info.ndim == 1 && batch_size != 1) ||
        (info.ndim == 1 && static_cast<int>(info.shape[0]) != pivots_per_batch) ||
        (info.ndim == 2 && (static_cast<int>(info.shape[0]) != batch_size ||
                            static_cast<int>(info.shape[1]) != pivots_per_batch)) ||
        (info.ndim != 1 && info.ndim != 2)) {
        throw py::value_error("pivots shape does not match LU factors");
    }

    UnifiedVector<int64_t> pivots(static_cast<std::size_t>(pivots_per_batch * batch_size), int64_t(0));
    auto write = [&](std::size_t index, int64_t value) {
        // The solve swaps rows by these, so one out of range writes outside the matrix.
        if (value < 1 || value > pivots_per_batch) {
            throw py::value_error("pivots must be 1-based row indices between 1 and " +
                                  std::to_string(pivots_per_batch) + ", got " + std::to_string(value));
        }
        pivots[index] = value;
    };
    if (info.ndim == 1) {
        auto view = pivots_array.unchecked<1>();
        for (int index = 0; index < pivots_per_batch; ++index) {
            write(static_cast<std::size_t>(index), view(index));
        }
    } else {
        auto view = pivots_array.unchecked<2>();
        for (int batch = 0; batch < batch_size; ++batch) {
            for (int index = 0; index < pivots_per_batch; ++index) {
                write(static_cast<std::size_t>(batch * pivots_per_batch + index), view(batch, index));
            }
        }
    }
    return pivots;
}

inline py::array_t<int64_t> pivots_to_numpy(const UnifiedVector<int64_t>& pivots, int pivots_per_batch,
                                            int batch_size) {
    return packed_to_numpy(pivots.data(), pivots_per_batch, batch_size);
}

template <typename Scalar>
inline DenseVector wrap_vector_copy(const UnifiedVector<Scalar>& values, int size, int batch_size) {
    Vector<Scalar> vector(size, batch_size);
    for (std::size_t index = 0; index < values.size(); ++index) {
        vector[index] = values[index];
    }
    return wrap_vector(std::move(vector));
}

template <typename Scalar>
SyevxParams<Scalar> parse_syevx_params(const py::dict& options,
                                       const ILUKPreconditioner<Scalar>* preconditioner = nullptr,
                                       SyevxInstrumentation<Scalar>* instrumentation = nullptr) {
    SyevxParams<Scalar> params;
    if (options.contains("method")) {
        params.method = parse_syevx_method(py::cast<std::string>(options["method"]));
    }
    if (options.contains("preconditioner_type")) {
        params.preconditioner_type =
            parse_syevx_preconditioner(py::cast<std::string>(options["preconditioner_type"]));
    }
    params.filter_degree = py_scalar_or_default<std::size_t>(options, "filter_degree", params.filter_degree);
    params.init_power_iterations =
        py_scalar_or_default<int>(options, "init_power_iterations", params.init_power_iterations);
    if (options.contains("algorithm")) {
        params.algorithm = parse_ortho_algorithm(py::cast<std::string>(options["algorithm"]));
    }
    params.ortho_iterations = py_scalar_or_default<std::size_t>(options, "ortho_iterations", params.ortho_iterations);
    params.iterations = py_scalar_or_default<std::size_t>(options, "iterations", params.iterations);
    params.extra_directions = py_scalar_or_default<std::size_t>(options, "extra_directions", params.extra_directions);
    params.find_largest = py_scalar_or_default<bool>(options, "find_largest", params.find_largest);
    params.absolute_tolerance = py_scalar_or_default<Scalar>(options, "absolute_tolerance", params.absolute_tolerance);
    params.relative_tolerance = py_scalar_or_default<Scalar>(options, "relative_tolerance", params.relative_tolerance);
    params.preconditioner = preconditioner;
    // Opt-in in-solver ILU(k): syevx forms the factor from its own workspace, so
    // an end-to-end timing from Python covers formation as well as application.
    params.build_preconditioner =
        py_scalar_or_default<bool>(options, "build_preconditioner", params.build_preconditioner);
    params.iluk_params.levels_of_fill =
        py_scalar_or_default<int>(options, "iluk_levels_of_fill", params.iluk_params.levels_of_fill);
    params.iluk_params.drop_tolerance = py_scalar_or_default<typename base_type<Scalar>::type>(
        options, "iluk_drop_tolerance", params.iluk_params.drop_tolerance);
    params.iluk_params.fill_factor = py_scalar_or_default<typename base_type<Scalar>::type>(
        options, "iluk_fill_factor", params.iluk_params.fill_factor);
    // Range selection. vl/vu/abstol are base_type<Scalar>, not Scalar: the eigenvalues of a
    // Hermitian matrix are real, so a complex caller must not have to spell
    // complex(vl) for a real quantity. See SyevxParams's comment on the same point.
    if (options.contains(py::str("select"))) {
        params.select = parse_syevx_select(py::cast<std::string>(options["select"]));
    }
    params.il = py_scalar_or_default<std::int64_t>(options, "il", params.il);
    params.iu = py_scalar_or_default<std::int64_t>(options, "iu", params.iu);
    params.vl = py_scalar_or_default<typename base_type<Scalar>::type>(options, "vl", params.vl);
    params.vu = py_scalar_or_default<typename base_type<Scalar>::type>(options, "vu", params.vu);
    params.abstol = py_scalar_or_default<typename base_type<Scalar>::type>(options, "abstol", params.abstol);
    if (options.contains(py::str("order"))) {
        params.order = parse_sort_order(py::cast<std::string>(options["order"]));
    }
    params.instrumentation = instrumentation;
    return params;
}

template <typename Scalar>
LanczosParams<Scalar> parse_lanczos_params(const py::dict& options) {
    LanczosParams<Scalar> params;
    if (options.contains("ortho_algorithm")) {
        params.ortho_algorithm = parse_ortho_algorithm(py::cast<std::string>(options["ortho_algorithm"]));
    }
    params.ortho_iterations = py_scalar_or_default<std::size_t>(options, "ortho_iterations", params.ortho_iterations);
    params.reorthogonalization_iterations =
        py_scalar_or_default<std::size_t>(options, "reorthogonalization_iterations", params.reorthogonalization_iterations);
    params.sort_enabled = py_scalar_or_default<bool>(options, "sort_enabled", params.sort_enabled);
    if (options.contains("sort_order")) {
        params.sort_order = parse_sort_order(py::cast<std::string>(options["sort_order"]));
    }
    return params;
}

template <typename Scalar>
SteqrParams<Scalar> parse_steqr_params(const py::dict& options) {
    SteqrParams<Scalar> params;
    params.block_size = py_scalar_or_default<std::size_t>(options, "block_size", params.block_size);
    params.max_sweeps = py_scalar_or_default<std::size_t>(options, "max_sweeps", params.max_sweeps);
    params.back_transform = py_scalar_or_default<bool>(options, "back_transform", params.back_transform);
    params.block_rotations = py_scalar_or_default<bool>(options, "block_rotations", params.block_rotations);
    params.sort = py_scalar_or_default<bool>(options, "sort", params.sort);
    params.transpose_working_vectors =
        py_scalar_or_default<bool>(options, "transpose_working_vectors", params.transpose_working_vectors);
    params.cta_wg_size_multiplier =
        py_scalar_or_default<std::size_t>(options, "cta_wg_size_multiplier", params.cta_wg_size_multiplier);
    if (options.contains("sort_order")) {
        params.sort_order = parse_sort_order(py::cast<std::string>(options["sort_order"]));
    }
    if (options.contains("cta_shift_strategy")) {
        params.cta_shift_strategy =
            parse_steqr_shift_strategy(py::cast<std::string>(options["cta_shift_strategy"]));
    }
    return params;
}

template <typename Real>
StedcParams<Real> parse_stedc_params(const py::dict& options) {
    StedcParams<Real> params;
    params.recursion_threshold =
        py_scalar_or_default<std::int64_t>(options, "recursion_threshold", params.recursion_threshold);
    params.merge_threads = py_scalar_or_default<int>(options, "merge_threads", params.merge_threads);
    params.max_sec_iter = py_scalar_or_default<int>(options, "max_sec_iter", params.max_sec_iter);
    params.enable_rescale = py_scalar_or_default<bool>(options, "enable_rescale", params.enable_rescale);
    params.secular_threads_per_root =
        py_scalar_or_default<int>(options, "secular_threads_per_root", params.secular_threads_per_root);
    params.secular_cta_wg_size_multiplier =
        py_scalar_or_default<int>(options, "secular_cta_wg_size_multiplier", params.secular_cta_wg_size_multiplier);
    if (options.contains("algorithm")) {
        params.algorithm = parse_stedc_algorithm(py::cast<std::string>(options["algorithm"]));
    }
    if (options.contains("merge_variant")) {
        params.merge_variant = parse_stedc_merge_variant(py::cast<std::string>(options["merge_variant"]));
    }
    if (options.contains("leaf_steqr_params")) {
        params.leaf_steqr_params = parse_steqr_params<Real>(options["leaf_steqr_params"].cast<py::dict>());
    }
    return params;
}

template <typename Scalar>
ILUKParams<Scalar> parse_iluk_params(const py::dict& options) {
    ILUKParams<Scalar> params;
    params.levels_of_fill = py_scalar_or_default<int>(options, "levels_of_fill", params.levels_of_fill);
    params.diagonal_shift = py_scalar_or_default<Scalar>(options, "diagonal_shift", params.diagonal_shift);
    params.drop_tolerance = py_scalar_or_default<typename base_type<Scalar>::type>(
        options, "drop_tolerance", params.drop_tolerance);
    params.fill_factor = py_scalar_or_default<typename base_type<Scalar>::type>(
        options, "fill_factor", params.fill_factor);
    params.diag_pivot_threshold = py_scalar_or_default<typename base_type<Scalar>::type>(
        options, "diag_pivot_threshold", params.diag_pivot_threshold);
    params.modified_ilu = py_scalar_or_default<bool>(options, "modified_ilu", params.modified_ilu);
    params.validate_batch_sparsity =
        py_scalar_or_default<bool>(options, "validate_batch_sparsity", params.validate_batch_sparsity);
    return params;
}

inline SytrdBandReductionParams parse_sytrd_band_reduction_params(const py::dict& options) {
    SytrdBandReductionParams params;
    if (options.contains("d_seq")) {
        params.d_seq = options["d_seq"].cast<std::vector<int32_t>>();
    }
    if (options.contains("block_size_seq")) {
        params.block_size_seq = options["block_size_seq"].cast<std::vector<int32_t>>();
    }
    params.max_sweeps = py_scalar_or_default<int32_t>(options, "max_sweeps", params.max_sweeps);
    params.max_steps = py_scalar_or_default<int32_t>(options, "max_steps", params.max_steps);
    params.kd_work = py_scalar_or_default<int32_t>(options, "kd_work", params.kd_work);
    return params;
}

template <typename Scalar>
JacobiParams<Scalar> parse_jacobi_params(const py::dict& options) {
    using real_type = typename base_type<Scalar>::type;
    JacobiParams<Scalar> params;
    params.tol_multiplier = py_scalar_or_default<real_type>(options, "tol_multiplier", params.tol_multiplier);
    params.max_sweeps = py_scalar_or_default<std::size_t>(options, "max_sweeps", params.max_sweeps);
    params.sort = py_scalar_or_default<bool>(options, "sort", params.sort);
    params.cta_wg_size_multiplier =
        py_scalar_or_default<std::size_t>(options, "cta_wg_size_multiplier", params.cta_wg_size_multiplier);
    if (options.contains("sort_order")) {
        params.sort_order = parse_sort_order(py::cast<std::string>(options["sort_order"]));
    }
    return params;
}

}  // namespace batchlas::python
