// SPDX-License-Identifier: MIT
#include <batchlas/blas/linalg-ops.hh>
#include <batchlas/blas/queue-dispatch.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/kernel-heuristics.hh>
#include <batchlas/util/sycl-device-queue.hh>

#include <algorithm>
#include <complex>
#include <stdexcept>

#include <batchlas/device.hh>
#include <src/queue.hh>
#include <src/util/batch_mask.hh>
#include <src/util/template-instantiations.hh>

namespace batchlas::linalg {

namespace {

template <typename Scalar, BinaryOp Op>
struct ElementwiseBinaryKernel {};

template <typename Scalar>
struct AxpbyKernel {};

template <typename Scalar, Uplo U>
struct TriangularMaskKernel {};

template <typename Scalar>
struct CopyStridedKernel {};

template <typename Scalar>
struct FlagBrokenKernel {};

template <typename Scalar, BinaryOp Op>
inline Scalar apply(const Scalar& a, const Scalar& b) {
    if constexpr (Op == BinaryOp::Add) return a + b;
    else if constexpr (Op == BinaryOp::Subtract) return a - b;
    else if constexpr (Op == BinaryOp::Multiply) return a * b;
    else return a / b;
}

template <typename Scalar>
void check_same_shape(const MatrixView<Scalar, MatrixFormat::Dense>& A,
                      const MatrixView<Scalar, MatrixFormat::Dense>& B,
                      const char* where) {
    if (A.rows() != B.rows() || A.cols() != B.cols() || A.batch_size() != B.batch_size()) {
        throw batchlas::invalid_argument(std::string(where) + ": operands must have the same shape");
    }
}

// One batched 2-D launch over a rows x cols shape (no flat index, no % or /); f(ex, b) runs
// for every active item b. Views are indexed per item, so submatrices (ld > rows) work, and
// operands may alias: each item touches one element of each. Not device::batched2d: that takes a
// sycl::queue&, which would bypass Queue's event recording.
template <typename Name, typename F>
Event launch_2d(Queue& ctx, int rows, int cols, int batch, const std::uint8_t* mask, F f) {
    if (rows == 0 || cols == 0 || batch == 0) return ctx.get_event();
    ctx->parallel_for<Name>(device::batched2d_range(batch, rows, cols, device::batched2d_shape(rows, cols)),
                            [=](sycl::nd_item<3> it) {
                                const device::Grid2D<> ex{it};
                                ex.for_each_batch(batch, [&](int b) {
                                    if (mask && !mask[b]) return;
                                    f(ex, b);
                                });
                            });
    return ctx.get_event();
}

}  // namespace

template <typename Scalar, BinaryOp Op>
Event elementwise_into(Queue& ctx,
                       const MatrixView<Scalar, MatrixFormat::Dense>& A,
                       const MatrixView<Scalar, MatrixFormat::Dense>& B,
                       const MatrixView<Scalar, MatrixFormat::Dense>& C) {
    ::batchlas::detail::require_device_fp64<Scalar>(ctx, "linalg::elementwise");
    check_same_shape(A, B, "linalg::elementwise_into");
    check_same_shape(A, C, "linalg::elementwise_into");
    const std::uint8_t* mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("linalg::elementwise_into", A, B, C));

    const int m = A.rows(), n = A.cols();
    auto Av = A.kernel_view();
    auto Bv = B.kernel_view();
    auto Cv = C.kernel_view();
    return launch_2d<ElementwiseBinaryKernel<Scalar, Op>>(ctx, m, n, A.batch_size(), mask, [=](const auto& ex, int b) {
        device::map2d(ex, device::item(Cv, b, m, n), [](Scalar a, Scalar bb) { return apply<Scalar, Op>(a, bb); }, device::item(Av, b, m, n),
                        device::item(Bv, b, m, n));
    });
}

template <typename Scalar>
Event axpby_into(Queue& ctx,
                 Scalar alpha,
                 const MatrixView<Scalar, MatrixFormat::Dense>& A,
                 Scalar beta,
                 const MatrixView<Scalar, MatrixFormat::Dense>& B,
                 const MatrixView<Scalar, MatrixFormat::Dense>& C) {
    ::batchlas::detail::require_device_fp64<Scalar>(ctx, "linalg::axpby");
    check_same_shape(A, B, "linalg::axpby_into");
    check_same_shape(A, C, "linalg::axpby_into");
    const std::uint8_t* mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("linalg::axpby_into", A, B, C));

    const int m = A.rows(), n = A.cols();
    auto Av = A.kernel_view();
    auto Bv = B.kernel_view();
    auto Cv = C.kernel_view();
    return launch_2d<AxpbyKernel<Scalar>>(ctx, m, n, A.batch_size(), mask, [=](const auto& ex, int b) {
        device::geam(ex, alpha, device::item(Av, b, m, n), beta, device::item(Bv, b, m, n), device::item(Cv, b, m, n));
    });
}

template <typename Scalar>
Event triangular_mask_into(Queue& ctx,
                           const MatrixView<Scalar, MatrixFormat::Dense>& A,
                           const MatrixView<Scalar, MatrixFormat::Dense>& C,
                           Uplo uplo,
                           int64_t k) {
    ::batchlas::detail::require_device_fp64<Scalar>(ctx, "linalg::triangular_mask");
    check_same_shape(A, C, "linalg::triangular_mask_into");
    const std::uint8_t* mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("linalg::triangular_mask_into", A, C));

    const int m = A.rows(), n = A.cols();
    // Signed and clamped: below the main diagonal the offset is negative, and any |k| past the
    // shape keeps or drops everything, so int32 holds every distinct case.
    const int kc = static_cast<int>(std::clamp<int64_t>(k, -static_cast<int64_t>(m), n));
    auto Av = A.kernel_view();
    auto Cv = C.kernel_view();
    const auto run = [&](auto uplo_tag) {
        return launch_2d<TriangularMaskKernel<Scalar, decltype(uplo_tag)::value>>(ctx, m, n, A.batch_size(), mask,
                                                                                  [=](const auto& ex, int b) {
                  device::trimask(ex, device::tri(uplo_tag, kc), device::item(Av, b, m, n), device::item(Cv, b, m, n));
              });
    };
    return uplo == Uplo::Upper ? run(device::UpperC{}) : run(device::LowerC{});
}

template <typename Scalar>
Event scale(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Scalar alpha) {
    // beta = 0 with B = A, so the second term contributes nothing and A is
    // read and written in place by the same work-item.
    return axpby_into<Scalar>(ctx, alpha, A, Scalar(0), A, A);
}

template <typename Scalar>
Event copy_strided_into(Queue& ctx,
                        const Scalar* src,
                        int64_t row_stride,
                        int64_t col_stride,
                        int64_t batch_stride,
                        const MatrixView<Scalar, MatrixFormat::Dense>& C) {
    ::batchlas::detail::require_device_fp64<Scalar>(ctx, "linalg::copy_strided_into");
    const int m = C.rows(), n = C.cols();
    auto Cv = C.kernel_view();
    return launch_2d<CopyStridedKernel<Scalar>>(ctx, m, n, C.batch_size(), nullptr, [=](const auto& ex, int b) {
        const Scalar* a = src + b * batch_stride;
        const auto c = device::item(Cv, b, m, n);
        device::for_each_owned_2d(ex, m, n, [&](int i, int j) { c(i, j) = a[i * row_stride + j * col_stride]; });
    });
}

template <typename Scalar>
Event flag_broken(Queue& ctx,
                  const MatrixView<Scalar, MatrixFormat::Dense>& A,
                  Span<int32_t> info,
                  BrokenBy by,
                  std::optional<Uplo> uplo) {
    ::batchlas::detail::require_device_fp64<Scalar>(ctx, "linalg::flag_broken");
    if (info.size() < static_cast<std::size_t>(A.batch_size())) {
        throw batchlas::invalid_argument("linalg::flag_broken: info is shorter than the batch");
    }
    const std::uint8_t* mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("linalg::flag_broken", A));
    const int m = A.rows(), n = A.cols();
    const bool skip_upper = uplo == Uplo::Lower, skip_lower = uplo == Uplo::Upper;
    const bool infinite_too = by == BrokenBy::NonFinite;
    const auto Av = A.kernel_view();
    int32_t* const flags = info.data();
    return launch_2d<FlagBrokenKernel<Scalar>>(ctx, m, n, A.batch_size(), mask, [=](const auto& ex, int b) {
        const auto a = device::item(Av, b, m, n);
        const auto broken = [&](auto x) { return infinite_too ? !sycl::isfinite(x) : bool(sycl::isnan(x)); };
        bool found = false;
        device::for_each_owned_2d(ex, m, n, [&](int i, int j) {
            if ((skip_upper && i < j) || (skip_lower && i > j)) return;
            const Scalar x = a(i, j);
            if constexpr (RealScalar<Scalar>) {
                found |= broken(x);
            } else {
                found |= broken(x.real()) || broken(x.imag());
            }
        });
        if (found) {
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(flags[b]).store(-1);
        }
    });
}

#define ELEMENTWISE_INSTANTIATE(fp)                                                        \
    BATCHLAS_INSTANTIATE(sig::elementwise_into<BATCHLAS_UNPAREN fp BATCHLAS_COMMA           \
                                              BinaryOp::Add>,                              \
                         elementwise_into, BATCHLAS_UNPAREN fp, BinaryOp::Add)             \
    BATCHLAS_INSTANTIATE(sig::elementwise_into<BATCHLAS_UNPAREN fp BATCHLAS_COMMA           \
                                              BinaryOp::Subtract>,                         \
                         elementwise_into, BATCHLAS_UNPAREN fp, BinaryOp::Subtract)        \
    BATCHLAS_INSTANTIATE(sig::elementwise_into<BATCHLAS_UNPAREN fp BATCHLAS_COMMA           \
                                              BinaryOp::Multiply>,                         \
                         elementwise_into, BATCHLAS_UNPAREN fp, BinaryOp::Multiply)        \
    BATCHLAS_INSTANTIATE(sig::elementwise_into<BATCHLAS_UNPAREN fp BATCHLAS_COMMA           \
                                              BinaryOp::Divide>,                           \
                         elementwise_into, BATCHLAS_UNPAREN fp, BinaryOp::Divide)          \
    BATCHLAS_INSTANTIATE(sig::axpby_into<BATCHLAS_UNPAREN fp>, axpby_into,                 \
                         BATCHLAS_UNPAREN fp)                                              \
    BATCHLAS_INSTANTIATE(sig::scale<BATCHLAS_UNPAREN fp>, scale, BATCHLAS_UNPAREN fp)         \
    BATCHLAS_INSTANTIATE(sig::triangular_mask_into<BATCHLAS_UNPAREN fp>,                      \
                         triangular_mask_into, BATCHLAS_UNPAREN fp)                           \
    BATCHLAS_INSTANTIATE(sig::copy_strided_into<BATCHLAS_UNPAREN fp>,                         \
                         copy_strided_into, BATCHLAS_UNPAREN fp)                              \
    BATCHLAS_INSTANTIATE(sig::flag_broken<BATCHLAS_UNPAREN fp>, flag_broken, BATCHLAS_UNPAREN fp)

BATCHLAS_FOR_EACH_SCALAR_TYPE(ELEMENTWISE_INSTANTIATE)

#undef ELEMENTWISE_INSTANTIATE

}  // namespace batchlas::linalg
