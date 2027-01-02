// SPDX-License-Identifier: MIT
#pragma once

#include <batchlas/config.hh>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <batchlas/blas/enums.hh>
#include <batchlas/error.hh>
// Needed here: the qualified ids in the forwards below bind at definition context.
#include <batchlas/blas/extensions.hh>
#include <batchlas/blas/extra.hh>
// Every entry point a wrapper below calls; never rely on them transitively.
#include <batchlas/blas/functions/gemm.hh>
#include <batchlas/blas/functions/gemv.hh>
#include <batchlas/blas/functions/gesv.hh>
#include <batchlas/blas/functions/gesvd.hh>
#include <batchlas/blas/functions/getrf.hh>
#include <batchlas/blas/functions/getri.hh>
#include <batchlas/blas/functions/getrs.hh>
#include <batchlas/blas/functions/herk.hh>
#include <batchlas/blas/functions/posv.hh>
#include <batchlas/blas/functions/potrf.hh>
#include <batchlas/blas/functions/syev.hh>
#include <batchlas/blas/functions/syfn.hh>
#include <batchlas/blas/functions/sygvd.hh>
#include <batchlas/blas/functions/syrk.hh>
#include <batchlas/blas/functions/sysv.hh>
#include <batchlas/blas/functions/trsm.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/blas/options.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>
#include <batchlas/util/sycl-vector.hh>

/// @file
/// @brief The batchlas::linalg convenience layer: elementwise operations and value-returning wrappers.
/// @ingroup api_linalg

/**
 * @addtogroup api_linalg
 * @details
 * Free functions only, no operator overloads. Membership rule: value-returning,
 * backend from the Queue, workspace from the Queue's arena => `linalg::`;
 * out-parameter, workspace yours => `batchlas::`.
 *
 * Every function here **enqueues and returns without waiting**, including the
 * value-returning ones: a returned matrix is readable only after `ctx.wait()`.
 * The exceptions are norm(), cond(), svd(), solve(), solve_spd(), solve_symmetric(),
 * solve_banded(), inv(), qr(), slogdet(), lstsq(), eigvals(), the full eigvalsh() and the generalized eigh() and
 * eigvalsh(), which wait because they free local scratch on return. A
 * wrapper with more than one launch orders them itself, so an out-of-order Queue
 * is safe. Factorisations and solves return a per-item `info`, which is -1 for an item whose
 * matrix holds a NaN or an infinity. Inputs are never
 * modified, except by the `_into` forms (which write their last matrix argument)
 * and scale(). A value-returning call allocates its result, so prefer the `_into`
 * forms in an inner loop. A batch mask on an operand applies to the whole call: an
 * inactive item is not computed, and its slots in a returned matrix, vector or `info`
 * are zero. Operands that carry a mask must carry the same one, and it must stay valid
 * as long as they do. A vendor library cannot skip an item, so a masked call with no
 * native kernel throws batchlas::NoRouteError. User guide: @ref md_docs_2cpp-api (the `linalg` section);
 * design notes: @ref design_api_conventions.
 */

namespace batchlas::linalg {

/// @addtogroup api_linalg
/// @{

// ---- elementwise -----------------------------------------------------------

/// @brief Elementwise operation selected by elementwise_into().
// BATCHLAS_API is load-bearing: an enum used as a template argument must be
// exported or every instantiation over it is hidden (see blas/enums.hh).
// evidence: docs/design/symbol-visibility.md#symbol-visibility-binaryop-is-a-template-argument-enum-too
enum class BATCHLAS_API BinaryOp { Add, Subtract, Multiply, Divide };

// Signature aliases for explicit instantiation; see BATCHLAS_INSTANTIATE in
// src/util/template-instantiations.hh. Keep in sync with the declarations below.
namespace sig {
template <typename Scalar, BinaryOp Op>
using elementwise_into = Event(Queue&,
                               const MatrixView<Scalar, MatrixFormat::Dense>&,
                               const MatrixView<Scalar, MatrixFormat::Dense>&,
                               const MatrixView<Scalar, MatrixFormat::Dense>&);

template <typename Scalar>
using axpby_into = Event(Queue&,
                         Scalar,
                         const MatrixView<Scalar, MatrixFormat::Dense>&,
                         Scalar,
                         const MatrixView<Scalar, MatrixFormat::Dense>&,
                         const MatrixView<Scalar, MatrixFormat::Dense>&);

template <typename Scalar>
using scale = Event(Queue&, const MatrixView<Scalar, MatrixFormat::Dense>&, Scalar);

template <typename Scalar>
using triangular_mask_into = Event(Queue&,
                                   const MatrixView<Scalar, MatrixFormat::Dense>&,
                                   const MatrixView<Scalar, MatrixFormat::Dense>&,
                                   Uplo,
                                   int64_t);

template <typename Scalar>
using copy_strided_into = Event(Queue&,
                                const Scalar*,
                                int64_t,
                                int64_t,
                                int64_t,
                                const MatrixView<Scalar, MatrixFormat::Dense>&);

template <typename Scalar>
using flag_broken = Event(Queue&,
                          const MatrixView<Scalar, MatrixFormat::Dense>&,
                          Span<int32_t>,
                          std::optional<Uplo>);
}  // namespace sig

/// @brief Elementwise \f$C := A \circ B\f$ for \f$\circ\f$ = Op, per batch item.
/// @tparam Scalar   scalar type
/// @tparam Op  Add, Subtract, Multiply (Hadamard) or Divide
/// @param[in]  ctx  queue the kernel is enqueued on
/// @param[in]  A    first operand, a batch of \f$m \times n\f$ matrices
/// @param[in]  B    second operand, same shape and batch size as `A`
/// @param[out] C    result, same shape and batch size; may alias `A` or `B`
/// @return          event of the enqueued kernel
template <typename Scalar, BinaryOp Op>
BATCHLAS_API Event elementwise_into(Queue& ctx,
                                    const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                    const MatrixView<Scalar, MatrixFormat::Dense>& B,
                                    const MatrixView<Scalar, MatrixFormat::Dense>& C);

/// @brief \f$C := \alpha A + \beta B\f$, elementwise, per batch item.
/// @param[in]  ctx    queue the kernel is enqueued on
/// @param[in]  alpha  scale \f$\alpha\f$ of `A`
/// @param[in]  A      first operand, a batch of \f$m \times n\f$ matrices
/// @param[in]  beta   scale \f$\beta\f$ of `B`
/// @param[in]  B      second operand, same shape and batch size as `A`
/// @param[out] C      result, same shape and batch size; may alias `A` or `B`
/// @return            event of the enqueued kernel
template <typename Scalar>
BATCHLAS_API Event axpby_into(Queue& ctx,
                              Scalar alpha,
                              const MatrixView<Scalar, MatrixFormat::Dense>& A,
                              Scalar beta,
                              const MatrixView<Scalar, MatrixFormat::Dense>& B,
                              const MatrixView<Scalar, MatrixFormat::Dense>& C);

/// @brief In-place scaling \f$A := \alpha A\f$.
/// @param[in]     ctx    queue the kernel is enqueued on
/// @param[in,out] A      batch of \f$m \times n\f$ matrices, overwritten with \f$\alpha A\f$
/// @param[in]     alpha  scale factor \f$\alpha\f$
/// @return               event of the enqueued kernel
template <typename Scalar>
BATCHLAS_API Event scale(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Scalar alpha);

/// @brief \f$C := A\f$ with everything outside the requested triangle zeroed.
/// @param[in]  ctx   queue the kernel is enqueued on
/// @param[in]  A     input, a batch of \f$m \times n\f$ matrices
/// @param[out] C     result, same shape and batch size; may alias `A`
/// @param[in]  uplo  Upper keeps the part on and above diagonal `k`, Lower on and below
/// @param[in]  k     diagonal offset, as NumPy `triu`/`tril`: \f$k = 0\f$ is the main diagonal,
///                   \f$k > 0\f$ toward the upper right, \f$k < 0\f$ toward the lower left
/// @return           event of the enqueued kernel
template <typename Scalar>
BATCHLAS_API Event triangular_mask_into(Queue& ctx,
                                        const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                        const MatrixView<Scalar, MatrixFormat::Dense>& C,
                                        Uplo uplo,
                                        int64_t k = 0);

/// @brief \f$C := A\f$ for an `A` of any memory layout, such as another library's row-major array.
///
/// Element \f$(i, j)\f$ of item `b` is `src[b * batch_stride + i * row_stride + j * col_stride]`.
/// Strides count elements and may be negative; `batch_stride` 0 repeats one matrix over the batch.
/// @param[in]  ctx           queue the kernel is enqueued on
/// @param[in]  src           element (0, 0) of the first item, in memory the queue's device can read
/// @param[in]  row_stride    distance from one row to the next
/// @param[in]  col_stride    distance from one column to the next
/// @param[in]  batch_stride  distance from one item to the next
/// @param[out] C             result, whose shape and batch size are copied; must not alias `src`
/// @return                   event of the enqueued kernel
template <typename Scalar>
BATCHLAS_API Event copy_strided_into(Queue& ctx,
                                     const Scalar* src,
                                     int64_t row_stride,
                                     int64_t col_stride,
                                     int64_t batch_stride,
                                     const MatrixView<Scalar, MatrixFormat::Dense>& C);

/// @brief Sets `info[b] = -1` for every item of A that holds a NaN or an infinity; leaves the others.
///
/// Launch it after the solver: several kernels report success for such an item and return ordinary-looking
/// numbers. An item that A's batch mask switches off is not looked at.
/// @param[in]     ctx   in-order queue the kernel is enqueued on
/// @param[in]     A     the caller's matrices
/// @param[in,out] info  per-item status, one entry per item of A
/// @param[in]     uplo  the only triangle to look at, or empty for the whole matrix
/// @return              event of the enqueued kernel
template <typename Scalar>
BATCHLAS_API Event flag_broken(Queue& ctx,
                               const MatrixView<Scalar, MatrixFormat::Dense>& A,
                               Span<int32_t> info,
                               std::optional<Uplo> uplo = std::nullopt);

/// @brief \f$C := A + B\f$ elementwise; see elementwise_into().
/// @param[in]  ctx  queue the kernel is enqueued on
/// @param[in]  A    first operand, a batch of \f$m \times n\f$ matrices
/// @param[in]  B    second operand, same shape and batch size as `A`
/// @param[out] C    result, same shape and batch size; may alias `A` or `B`
/// @return          event of the enqueued kernel
template <typename Scalar>
inline Event add_into(Queue& ctx,
                      const MatrixView<Scalar, MatrixFormat::Dense>& A,
                      const MatrixView<Scalar, MatrixFormat::Dense>& B,
                      const MatrixView<Scalar, MatrixFormat::Dense>& C) {
    return elementwise_into<Scalar, BinaryOp::Add>(ctx, A, B, C);
}

/// @brief \f$C := A - B\f$ elementwise; see elementwise_into().
/// @param[in]  ctx  queue the kernel is enqueued on
/// @param[in]  A    minuend, a batch of \f$m \times n\f$ matrices
/// @param[in]  B    subtrahend, same shape and batch size as `A`
/// @param[out] C    result, same shape and batch size; may alias `A` or `B`
/// @return          event of the enqueued kernel
template <typename Scalar>
inline Event subtract_into(Queue& ctx,
                           const MatrixView<Scalar, MatrixFormat::Dense>& A,
                           const MatrixView<Scalar, MatrixFormat::Dense>& B,
                           const MatrixView<Scalar, MatrixFormat::Dense>& C) {
    return elementwise_into<Scalar, BinaryOp::Subtract>(ctx, A, B, C);
}

/// @brief \f$C := A \odot B\f$ elementwise (Hadamard), not the matrix product; see matmul().
/// @param[in]  ctx  queue the kernel is enqueued on
/// @param[in]  A    first factor, a batch of \f$m \times n\f$ matrices
/// @param[in]  B    second factor, same shape and batch size as `A`
/// @param[out] C    result, same shape and batch size; may alias `A` or `B`
/// @return          event of the enqueued kernel
template <typename Scalar>
inline Event multiply_into(Queue& ctx,
                           const MatrixView<Scalar, MatrixFormat::Dense>& A,
                           const MatrixView<Scalar, MatrixFormat::Dense>& B,
                           const MatrixView<Scalar, MatrixFormat::Dense>& C) {
    return elementwise_into<Scalar, BinaryOp::Multiply>(ctx, A, B, C);
}

/// @brief \f$C := A \oslash B\f$ elementwise; see elementwise_into().
/// @param[in]  ctx  queue the kernel is enqueued on
/// @param[in]  A    dividend, a batch of \f$m \times n\f$ matrices
/// @param[in]  B    divisor, same shape and batch size as `A`
/// @param[out] C    result, same shape and batch size; may alias `A` or `B`
/// @return          event of the enqueued kernel
template <typename Scalar>
inline Event divide_into(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& A,
                         const MatrixView<Scalar, MatrixFormat::Dense>& B,
                         const MatrixView<Scalar, MatrixFormat::Dense>& C) {
    return elementwise_into<Scalar, BinaryOp::Divide>(ctx, A, B, C);
}

/// @}

namespace detail {
/// @brief The one batch mask the operands of a call share, for its work copies and results.
/// @param[in] who  wrapper name, appended to `linalg::` in the error message
/// @param[in] v    the operand views to check; an unmasked operand adopts the shared mask
/// @return the shared mask, or an empty span when no operand has one
/// @throws batchlas::invalid_argument if two operands carry different masks
template <typename... V>
inline Span<const std::uint8_t> shared_mask(const char* who, const V&... v) {
    Span<const std::uint8_t> out;
    const auto merge = [&](Span<const std::uint8_t> m) {
        if (m.empty()) return;
        if (!out.empty() && (out.data() != m.data() || out.size() != m.size()))
            throw ::batchlas::invalid_argument(std::string("linalg::") + who +
                                               ": operands carry different batch masks");
        out = m;
    };
    (merge(v.batch_mask()), ...);
    return out;
}

/// @brief The view a wrapper writes a fresh result through: zeroed first when the call is masked.
/// @param[in] ctx   in-order queue the zero fill is enqueued on
/// @param[in] M     freshly allocated result
/// @param[in] mask  the call's mask, or empty
/// @return M's view carrying @p mask
template <typename Scalar>
inline MatrixView<Scalar, MatrixFormat::Dense> result(Queue& ctx, const Matrix<Scalar, MatrixFormat::Dense>& M,
                                                      Span<const std::uint8_t> mask) {
    const auto view = M.view();
    if (!mask.empty()) (void)view.fill_zeros(ctx);
    return view.with_batch_mask(mask);
}

/// @brief Allocates a per-item result (info, eigenvalues, pivots): zeroed when the call is masked.
/// @param[in] size  number of elements
/// @param[in] mask  the call's mask, or empty
/// @return the vector; uninitialised when @p mask is empty
template <typename T>
inline UnifiedVector<T> per_item(size_t size, Span<const std::uint8_t> mask) {
    return mask.empty() ? UnifiedVector<T>(size) : UnifiedVector<T>(size, T(0));
}

/// @brief Allocates a matrix with the shape and batch size of a view.
/// @param[in] A  the view whose rows, columns and batch size are copied; its data is not read
/// @return a new uninitialized batch of `A.rows()` \f$\times\f$ `A.cols()` matrices
template <typename Scalar>
inline Matrix<Scalar, MatrixFormat::Dense> like(const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    return Matrix<Scalar, MatrixFormat::Dense>(A.rows(), A.cols(), A.batch_size());
}

/// @brief Overwrites the values of every item that failed with NaN; for calls that return no info.
/// @param[in,out] values  `values.size() / info.size()` entries per item, readable on the host
/// @param[in]     info    per-item status; non-zero marks a failed item
template <typename Real>
inline void nan_where_failed(UnifiedVector<Real>& values, const UnifiedVector<int32_t>& info) {
    const size_t per_item = info.size() == 0 ? 0 : values.size() / info.size();
    for (size_t b = 0; b < info.size(); ++b) {
        if (info[b] != 0) {
            std::fill_n(values.data() + b * per_item, per_item, std::numeric_limits<Real>::quiet_NaN());
        }
    }
}

/// @brief Runs a wrapper body through on_in_order_queue, draining its queue if the body throws.
// A throw (a routed op's NoRouteError) leaves the body's earlier launches running on locals and on
// an in-order Queue that unwinding destroys: linalg::qr's copy of A ran on after geqrf threw and
// crashed the OpenCL CPU (linalg_layer_tests SIGSEGV in CopyKernel3D).
template <typename F>
inline auto ordered(Queue& ctx, F&& body) {
    return ::batchlas::detail::on_in_order_queue(ctx, [&](Queue& q) {
        try {
            return body(q);
        } catch (...) {
            try {
                q.wait();
            } catch (...) {  // the body's error is the one to report
            }
            throw;
        }
    });
}
}  // namespace detail

/// @addtogroup api_linalg
/// @{

/// @brief Returns a new matrix \f$A + B\f$ (elementwise).
/// @param[in] ctx  queue the kernel is enqueued on
/// @param[in] A    first operand, a batch of \f$m \times n\f$ matrices
/// @param[in] B    second operand, same shape and batch size as `A`
/// @return         new batch of \f$m \times n\f$ matrices, readable after `ctx.wait()`
template <typename Scalar>
inline Matrix<Scalar, MatrixFormat::Dense> add(Queue& ctx,
                                               const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                               const MatrixView<Scalar, MatrixFormat::Dense>& B) {
    const auto mask = detail::shared_mask("add", A, B);
    auto C = detail::like(A);
    (void)detail::ordered(ctx, [&](Queue& q) { return add_into<Scalar>(q, A, B, detail::result(q, C, mask)); });
    return C;
}

/// @brief Returns a new matrix \f$A - B\f$ (elementwise).
/// @param[in] ctx  queue the kernel is enqueued on
/// @param[in] A    minuend, a batch of \f$m \times n\f$ matrices
/// @param[in] B    subtrahend, same shape and batch size as `A`
/// @return         new batch of \f$m \times n\f$ matrices, readable after `ctx.wait()`
template <typename Scalar>
inline Matrix<Scalar, MatrixFormat::Dense> subtract(Queue& ctx,
                                                    const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                    const MatrixView<Scalar, MatrixFormat::Dense>& B) {
    const auto mask = detail::shared_mask("subtract", A, B);
    auto C = detail::like(A);
    (void)detail::ordered(ctx, [&](Queue& q) { return subtract_into<Scalar>(q, A, B, detail::result(q, C, mask)); });
    return C;
}

/// @brief Returns a new matrix \f$A \odot B\f$ (Hadamard, not matmul()).
/// @param[in] ctx  queue the kernel is enqueued on
/// @param[in] A    first factor, a batch of \f$m \times n\f$ matrices
/// @param[in] B    second factor, same shape and batch size as `A`
/// @return         new batch of \f$m \times n\f$ matrices, readable after `ctx.wait()`
template <typename Scalar>
inline Matrix<Scalar, MatrixFormat::Dense> multiply(Queue& ctx,
                                                    const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                    const MatrixView<Scalar, MatrixFormat::Dense>& B) {
    const auto mask = detail::shared_mask("multiply", A, B);
    auto C = detail::like(A);
    (void)detail::ordered(ctx, [&](Queue& q) { return multiply_into<Scalar>(q, A, B, detail::result(q, C, mask)); });
    return C;
}

/// @brief Returns a new matrix \f$A \oslash B\f$ (elementwise).
/// @param[in] ctx  queue the kernel is enqueued on
/// @param[in] A    dividend, a batch of \f$m \times n\f$ matrices
/// @param[in] B    divisor, same shape and batch size as `A`
/// @return         new batch of \f$m \times n\f$ matrices, readable after `ctx.wait()`
template <typename Scalar>
inline Matrix<Scalar, MatrixFormat::Dense> divide(Queue& ctx,
                                                  const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                  const MatrixView<Scalar, MatrixFormat::Dense>& B) {
    const auto mask = detail::shared_mask("divide", A, B);
    auto C = detail::like(A);
    (void)detail::ordered(ctx, [&](Queue& q) { return divide_into<Scalar>(q, A, B, detail::result(q, C, mask)); });
    return C;
}

/// @brief Returns a new matrix \f$\alpha A\f$; `A` is not modified (scale() works in place).
/// @param[in] ctx    queue the kernel is enqueued on
/// @param[in] A      batch of \f$m \times n\f$ matrices
/// @param[in] alpha  scale factor \f$\alpha\f$
/// @return           new batch of \f$m \times n\f$ matrices, readable after `ctx.wait()`
template <typename Scalar>
inline Matrix<Scalar, MatrixFormat::Dense> scaled(Queue& ctx,
                                                  const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                  Scalar alpha) {
    auto C = detail::like(A);
    (void)detail::ordered(ctx, [&](Queue& q) {
        return axpby_into<Scalar>(q, alpha, A, Scalar(0), A, detail::result(q, C, A.batch_mask()));
    });
    return C;
}

// ---- value-returning wrappers ---------------------------------------------
// A wrapper that submits more than once runs its body through detail::ordered (on_in_order_queue,
// drained on a throw): on an out-of-order Queue the copy of A would otherwise race the
// factorisation that reads it.
// The Hermitian wrappers mirror the named triangle on their copy: some drivers read the
// other one (defect 14).
// evidence: docs/design/api-conventions.md#api-conventions-linalg-wrappers-order-their-own-launches

/// @brief Default triangle of the linalg wrappers that read one.
inline constexpr Uplo kDefaultUplo = Uplo::Lower;

/// @brief Options for matmul(). Deliberately has no `beta`: C is freshly allocated.
template <typename Scalar>
struct MatmulOptions {
    Scalar alpha = Scalar(1);                                          ///< scale of the product
    Transpose transA = Transpose::NoTrans;                   ///< \f$\mathrm{op}(A)\f$
    Transpose transB = Transpose::NoTrans;                   ///< \f$\mathrm{op}(B)\f$
    ComputePrecision precision = ComputePrecision::Default;  ///< internal compute type
};

/// @brief Returns a new matrix \f$C = \alpha\,\mathrm{op}(A)\,\mathrm{op}(B)\f$.
/// @param[in] ctx   queue; supplies the backend
/// @param[in] A     batch of matrices with \f$\mathrm{op}(A)\f$ of size \f$m \times k\f$
/// @param[in] B     batch with \f$\mathrm{op}(B)\f$ of size \f$k \times n\f$, same batch size
/// @param[in] opts  alpha, transA, transB, precision
/// @return          new batch of \f$m \times n\f$ matrices, fully written once the queue is waited on
template <typename Scalar>
inline Matrix<Scalar, MatrixFormat::Dense> matmul(Queue& ctx,
                                                  const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                  const MatrixView<Scalar, MatrixFormat::Dense>& B,
                                                  const MatmulOptions<Scalar>& opts = {}) {
    const auto mask = detail::shared_mask("matmul", A, B);
    const bool ta = opts.transA != Transpose::NoTrans;
    const bool tb = opts.transB != Transpose::NoTrans;
    const auto m = ta ? A.cols() : A.rows();
    const auto n = tb ? B.rows() : B.cols();
    Matrix<Scalar, MatrixFormat::Dense> C(m, n, A.batch_size());
    (void)detail::ordered(ctx, [&](Queue& q) {
        return gemm(q, A, B, detail::result(q, C, mask),
                    GemmOptions<Scalar>{.alpha = opts.alpha,
                                        .beta = Scalar(0),  // C is fresh
                                        .transA = opts.transA,
                                        .transB = opts.transB,
                                        .precision = opts.precision});
    });
    return C;
}

/// @brief Returns a new vector \f$y = \mathrm{op}(A)\,x\f$ per item (NumPy `matvec`).
/// @param[in] ctx    queue; supplies the backend
/// @param[in] A      batch of matrices with \f$\mathrm{op}(A)\f$ of size \f$m \times n\f$
/// @param[in] x      vector of length \f$n\f$ per item, same batch size
/// @param[in] trans  selects \f$\mathrm{op}(A)\f$: NoTrans (\f$A\f$), Trans (\f$A^T\f$) or ConjTrans (\f$A^H\f$)
/// @return           vector of length \f$m\f$ per item (stride \f$m\f$), valid after the queue is waited on
template <typename Scalar>
inline Vector<Scalar> matvec(Queue& ctx,
                             const MatrixView<Scalar, MatrixFormat::Dense>& A,
                             const VectorView<Scalar>& x,
                             Transpose trans = Transpose::NoTrans) {
    const auto mask = detail::shared_mask("matvec", A, x);
    const int m = trans == Transpose::NoTrans ? A.rows() : A.cols();
    auto y = mask.empty() ? Vector<Scalar>(m, A.batch_size()) : Vector<Scalar>::zeros(m, A.batch_size());
    (void)gemv(ctx, A, x, y.with_batch_mask(mask), GemvOptions<Scalar>{.transA = trans});
    return y;
}

/// @brief Returns the Hermitian Gram matrix \f$A^HA\f$ (default) or \f$AA^H\f$, both triangles filled.
///
/// Real `Scalar` runs syrk(); complex `Scalar` runs herk(), which has no native kernel, so a
/// complex call in a build without the vendor BLAS throws batchlas::NoRouteError.
/// @param[in] ctx    queue; supplies the backend
/// @param[in] A      batch of \f$m \times n\f$ matrices
/// @param[in] trans  NoTrans gives \f$AA^H\f$ (\f$m \times m\f$); Trans or ConjTrans gives
///                   \f$A^HA\f$ (\f$n \times n\f$)
/// @return           new batch of \f$n \times n\f$ matrices (Trans, ConjTrans; default) or
///                   \f$m \times m\f$ (NoTrans), valid after the queue is waited on
template <typename Scalar>
inline Matrix<Scalar, MatrixFormat::Dense> gram(Queue& ctx,
                                                const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                Transpose trans = Transpose::ConjTrans) {
    const bool inner = trans != Transpose::NoTrans;
    const int n = inner ? A.cols() : A.rows();
    Matrix<Scalar, MatrixFormat::Dense> C(n, n, A.batch_size());
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto Cv = detail::result(q, C, A.batch_mask());
        if constexpr (RealScalar<Scalar>) {
            (void)syrk(q, A, Cv,
                       SyrkOptions<Scalar>{.uplo = kDefaultUplo,
                                      .trans = inner ? Transpose::Trans : Transpose::NoTrans});
            return Cv.symmetrize(q, kDefaultUplo);
        } else {
            (void)herk(q, A, Cv,
                       HerkOptions<Scalar>{.uplo = kDefaultUplo,
                                      .trans = inner ? Transpose::ConjTrans : Transpose::NoTrans});
            return Cv.hermitize(q, kDefaultUplo);
        }
    });
    return C;
}

/// @brief Returns X with \f$\mathrm{op}(A)X = \alpha B\f$ (Left) or \f$X\,\mathrm{op}(A) = \alpha B\f$
///        (Right), A triangular (SciPy `solve_triangular`); neither A nor B is modified.
///
/// No status is reported: a zero diagonal entry gives infinities in that item.
/// @param[in] ctx   queue; supplies the backend
/// @param[in] A     triangular, \f$m \times m\f$ (Left) or \f$n \times n\f$ (Right) per item;
///                  only the `uplo` triangle is read
/// @param[in] B     right-hand sides, \f$m \times n\f$ per item, same batch size
/// @param[in] opts  alpha, side, uplo (default Lower), trans, diag (Unit: SciPy `unit_diagonal`)
/// @return          new batch of \f$m \times n\f$ matrices, valid after the queue is waited on
template <typename Scalar>
inline Matrix<Scalar, MatrixFormat::Dense> solve_triangular(Queue& ctx,
                                                            const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                            const MatrixView<Scalar, MatrixFormat::Dense>& B,
                                                            const TrsmOptions<Scalar>& opts = {}) {
    const auto mask = detail::shared_mask("solve_triangular", A, B);
    Matrix<Scalar, MatrixFormat::Dense> X(B.rows(), B.cols(), B.batch_size());
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto Xv = detail::result(q, X, mask);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, Xv, B);
        return trsm(q, A, Xv, opts);
    });
    return X;
}

/// @brief Result of cholesky().
template <typename Scalar>
struct Cholesky {
    Matrix<Scalar, MatrixFormat::Dense> factor;  ///< the factor in the `uplo` triangle, zeros in the other
    /// Per-item status, as potrf(): 0 factorised, \f$i > 0\f$ the leading minor of order \f$i\f$
    /// is not positive definite (that item's factor is incomplete). Always filled; check it.
    UnifiedVector<int32_t> info;
};

/// @brief Cholesky factor of a Hermitian positive-definite A; A is not modified.
/// @param[in] ctx   queue; supplies the backend and the arena
/// @param[in] A     batch of \f$n \times n\f$ matrices; the `uplo` triangle is read
/// @param[in] uplo  Lower gives \f$L\f$ with \f$A = LL^H\f$, Upper gives \f$U\f$ with \f$A = U^HU\f$
/// @return          factor and per-item info, valid after the queue is waited on
/// @throws batchlas::invalid_argument if `A` is not square
template <typename Scalar>
inline Cholesky<Scalar> cholesky(Queue& ctx,
                                 const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                 Uplo uplo = kDefaultUplo) {
    ::batchlas::detail::require_square("cholesky", "A", A);
    const auto mask = A.batch_mask();
    auto F = detail::like(A);
    auto info = detail::per_item<int32_t>(static_cast<size_t>(A.batch_size()), mask);
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto Fv = detail::result(q, F, mask);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, Fv, A);
        (void)potrf(q, Fv, PotrfOptions{.uplo = uplo, .info = info.to_span()});
        (void)flag_broken(q, A, info.to_span(), uplo);
        // Vendor Upper potrf overwrites the other triangle; zero it for a clean factor.
        return triangular_mask_into<Scalar>(q, Fv, Fv, uplo, 0);
    });
    return Cholesky<Scalar>{std::move(F), std::move(info)};
}

/// @brief Returns the eigenvalues of a symmetric/Hermitian A, ascending per item; A is not modified.
///
/// **Blocks** before returning (its internal copy of A must outlive the kernels).
/// @param[in] ctx   queue; supplies the backend and the arena
/// @param[in] A     batch of \f$n \times n\f$ matrices; the `uplo` triangle is read
/// @param[in] uplo  triangle of A that is read
/// @return          real vector of `n * batch_size` values, item \f$b\f$ at offset `b * n`; NaN for an
///                  item that syev() reports as failed
template <typename Scalar>
inline UnifiedVector<typename base_type<Scalar>::type> eigvalsh(Queue& ctx,
                                                                const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                                Uplo uplo = kDefaultUplo) {
    const auto mask = A.batch_mask();
    auto W = detail::per_item<typename base_type<Scalar>::type>(
        static_cast<size_t>(A.rows()) * static_cast<size_t>(A.batch_size()), mask);
    auto info = detail::per_item<int32_t>(static_cast<size_t>(A.batch_size()), mask);
    auto work = detail::like(A);
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto work_v = work.view().with_batch_mask(mask);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, work_v, A);
        (void)work_v.hermitize(q, uplo);
        (void)syev(q, work_v, W.to_span(), {.jobz = JobType::NoEigenVectors, .uplo = uplo, .info = info.to_span()});
        (void)flag_broken(q, A, info.to_span(), uplo);
        q.wait();  // ~Matrix frees `work` without waiting
        return q.get_event();
    });
    detail::nan_where_failed(W, info);
    return W;
}

/// @brief Returns the eigenvalues of a general (non-symmetric) A, in no particular order; A is not modified.
///
/// **Blocks** before returning (its internal copy of A must outlive the kernels). Eigenvalues that the
/// iteration did not find are NaN, as are all those of an item with a NaN or an infinity in it.
/// @param[in] ctx  queue; supplies the backend and the arena
/// @param[in] A    batch of \f$n \times n\f$ matrices
/// @return         complex vector of `n * batch_size` values, item \f$b\f$ at offset `b * n`
/// @throws batchlas::invalid_argument if `A` is not square
template <typename Scalar>
inline UnifiedVector<std::complex<typename base_type<Scalar>::type>> eigvals(
        Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    ::batchlas::detail::require_square("eigvals", "A", A);
    const auto mask = A.batch_mask();
    auto W = detail::per_item<std::complex<typename base_type<Scalar>::type>>(
        static_cast<size_t>(A.rows()) * static_cast<size_t>(A.batch_size()), mask);
    auto work = detail::like(A);
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto work_v = work.view().with_batch_mask(mask);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, work_v, A);
        (void)geev(q, work_v, W.to_span());
        q.wait();  // ~Matrix frees `work` without waiting
        return q.get_event();
    });
    return W;
}

/// @brief Result of eigh().
template <typename Scalar>
struct Eigh {
    UnifiedVector<typename base_type<Scalar>::type> values;  ///< ascending, `n` per batch item
    Matrix<Scalar, MatrixFormat::Dense> vectors;             ///< eigenvectors as columns, \f$n \times n\f$ per item
    /// Per-item convergence status: 0 converged, \f$> 0\f$ LAPACK-like. Always filled;
    /// check it, since a non-converged item otherwise looks like a converged one.
    UnifiedVector<int32_t> info;
};

/// @brief Eigenvalues and eigenvectors of a symmetric/Hermitian A; A is not modified.
/// @param[in] ctx   queue; supplies the backend and the arena
/// @param[in] A     batch of \f$n \times n\f$ matrices; the `uplo` triangle is read
/// @param[in] uplo  triangle of A that is read
/// @return          values, vectors and per-item info, valid after the queue is waited on
/// @throws batchlas::invalid_argument if `A` is not square
template <typename Scalar>
inline Eigh<Scalar> eigh(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& A,
                         Uplo uplo = kDefaultUplo) {
    const auto mask = A.batch_mask();
    auto W = detail::per_item<typename base_type<Scalar>::type>(
        static_cast<size_t>(A.rows()) * static_cast<size_t>(A.batch_size()), mask);
    auto info = detail::per_item<int32_t>(static_cast<size_t>(A.batch_size()), mask);
    // The positional syev below does not check squareness. Qualified: `detail::`
    // here would find batchlas::linalg::detail.
    ::batchlas::detail::require_square("eigh", "A", A);
    auto V = detail::like(A);
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto Vv = detail::result(q, V, mask);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, Vv, A);
        (void)Vv.hermitize(q, uplo);
        auto lease = q.workspace(
            syev_buffer_size(q, Vv, W.to_span(), JobType::EigenVectors, uplo));
        (void)syev(q, Vv, W.to_span(), JobType::EigenVectors, uplo, lease.span(), info.to_span());
        return flag_broken(q, A, info.to_span(), uplo);
    });
    return Eigh<Scalar>{std::move(W), std::move(V), std::move(info)};
}

namespace detail {
/// @brief Shared body of the generalized forms of eigh() and eigvalsh(): runs sygvd() on copies.
/// @param[in]     ctx    queue; supplies the backend and the arena
/// @param[in]     A      batch of \f$n \times n\f$ matrices; not modified
/// @param[in]     B      batch of \f$n \times n\f$ positive-definite matrices; not modified
/// @param[in,out] V      batch shaped like A: holds the eigenvectors, or scratch without them
/// @param[in]     info   per-item status, or empty
/// @param[in]     jobz   JobType::EigenVectors to fill @p V
/// @param[in]     uplo   triangle of A and B that is read
/// @param[in]     itype  problem type, 1 to 3
/// @param[in]     mask   the call's mask, or empty
/// @return the eigenvalues
template <typename Scalar>
inline UnifiedVector<typename base_type<Scalar>::type> eigh_generalized(
        Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, const MatrixView<Scalar, MatrixFormat::Dense>& B,
        Matrix<Scalar, MatrixFormat::Dense>& V, Span<int32_t> info, JobType jobz, Uplo uplo, int itype,
        Span<const std::uint8_t> mask) {
    auto W = per_item<typename base_type<Scalar>::type>(
        static_cast<size_t>(A.rows()) * static_cast<size_t>(A.batch_size()), mask);
    auto factor = like(B);
    (void)ordered(ctx, [&](Queue& q) {
        const auto Vv = result(q, V, mask);
        const auto Fv = factor.view().with_batch_mask(mask);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, Vv, A);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, Fv, B);
        (void)sygvd(q, Vv, Fv, W.to_span(), {.itype = itype, .jobz = jobz, .uplo = uplo, .info = info});
        if (!info.empty()) {
            (void)flag_broken(q, A.with_batch_mask(mask), info, uplo);
            (void)flag_broken(q, B.with_batch_mask(mask), info, uplo);
        }
        q.wait();  // ~Matrix frees `factor` without waiting
        return q.get_event();
    });
    return W;
}
}  // namespace detail

/// @brief Eigenpairs of the generalized problem \f$Ax = \lambda Bx\f$ for Hermitian A and Hermitian
///        positive-definite B (SciPy `eigh(a, b)`); runs sygvd(). Neither A nor B is modified.
///
/// **Blocks** before returning (its internal copy of B must outlive the kernels).
/// @param[in] ctx    queue; supplies the backend and the arena
/// @param[in] A      batch of \f$n \times n\f$ matrices; the `uplo` triangle is read
/// @param[in] B      batch of \f$n \times n\f$ positive-definite matrices, same batch size; the `uplo`
///                   triangle is read
/// @param[in] uplo   triangle of A and B that is read
/// @param[in] itype  1: \f$Ax = \lambda Bx\f$; 2: \f$ABx = \lambda x\f$; 3: \f$BAx = \lambda x\f$
/// @return           ascending values, vectors normalised as sygvd() documents (\f$X^HBX = I\f$ for
///                   types 1 and 2) and per-item info (\f$i > n\f$: B is not positive definite)
/// @throws batchlas::invalid_argument if the shapes disagree or `itype` is not 1, 2 or 3
template <typename Scalar>
inline Eigh<Scalar> eigh(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& A,
                         const MatrixView<Scalar, MatrixFormat::Dense>& B,
                         Uplo uplo = kDefaultUplo,
                         int itype = 1) {
    const auto mask = detail::shared_mask("eigh", A, B);
    auto V = detail::like(A);
    auto info = detail::per_item<int32_t>(static_cast<size_t>(A.batch_size()), mask);
    auto W = detail::eigh_generalized(ctx, A, B, V, info.to_span(), JobType::EigenVectors, uplo, itype, mask);
    return Eigh<Scalar>{std::move(W), std::move(V), std::move(info)};
}

/// @brief Eigenvalues only of the generalized problem, ascending per item (SciPy `eigvalsh(a, b)`).
///
/// **Blocks** before returning. Reports no status: an item that fails, such as one whose B is not
/// positive definite, has NaN values.
/// @param[in] ctx    queue; supplies the backend and the arena
/// @param[in] A      batch of \f$n \times n\f$ matrices; the `uplo` triangle is read
/// @param[in] B      batch of \f$n \times n\f$ positive-definite matrices, same batch size; the `uplo`
///                   triangle is read
/// @param[in] uplo   triangle of A and B that is read
/// @param[in] itype  problem type, as for the generalized eigh()
/// @return           real vector of `n * batch_size` values, item \f$b\f$ at offset `b * n`
template <typename Scalar>
inline UnifiedVector<typename base_type<Scalar>::type> eigvalsh(Queue& ctx,
                                                                const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                                const MatrixView<Scalar, MatrixFormat::Dense>& B,
                                                                Uplo uplo = kDefaultUplo,
                                                                int itype = 1) {
    const auto mask = detail::shared_mask("eigvalsh", A, B);
    auto work = detail::like(A);
    auto info = detail::per_item<int32_t>(static_cast<size_t>(A.batch_size()), mask);
    auto W = detail::eigh_generalized(ctx, A, B, work, info.to_span(), JobType::NoEigenVectors, uplo, itype, mask);
    detail::nan_where_failed(W, info);
    return W;
}

/// @brief Result of matrix_function().
template <typename Scalar>
struct MatrixFunction {
    Matrix<Scalar, MatrixFormat::Dense> value;  ///< \f$f(A)\f$, \f$n \times n\f$ per item, both triangles filled
    /// Per-item status, as syfn(): 0 success; 1 to \f$n\f$ the number of eigenvalues outside the
    /// function's domain, which contribute nothing; above \f$n\f$ the eigensolver did not converge.
    /// Always filled; check it.
    UnifiedVector<int32_t> info;
};

/// @brief Matrix function \f$f(A) = Vf(\Lambda)V^H\f$ of a Hermitian A (syfn()); A is not modified.
/// @code
/// auto s = linalg::matrix_function(ctx, S, SyfnFunction<double>::inv_sqrt());  // s.value = S^{-1/2}
/// @endcode
/// @param[in] ctx   queue; supplies the backend and the arena
/// @param[in] A     batch of \f$n \times n\f$ matrices; the `uplo` triangle is read
/// @param[in] fn    `inv_sqrt()`, `sqrt()`, `inverse()`, `exp()`, or `with_weights()` for one
///                  caller-supplied value per eigenpair
/// @param[in] uplo  triangle of A that is read
/// @return          the function's value and per-item info, valid after the queue is waited on
/// @throws batchlas::invalid_argument if `A` is not square or the weights are too short
template <typename Scalar>
inline MatrixFunction<Scalar> matrix_function(Queue& ctx,
                                              const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                              const SyfnFunction<typename base_type<Scalar>::type>& fn,
                                              Uplo uplo = kDefaultUplo) {
    const auto mask = A.batch_mask();
    auto F = detail::like(A);
    auto info = detail::per_item<int32_t>(static_cast<size_t>(A.batch_size()), mask);
    (void)detail::ordered(ctx, [&](Queue& q) {
        (void)syfn(q, A, detail::result(q, F, mask), fn, {.uplo = uplo, .info = info.to_span()});
        return flag_broken(q, A, info.to_span(), uplo);
    });
    return MatrixFunction<Scalar>{std::move(F), std::move(info)};
}

/// @brief Result of the subset forms of eigh() and eigvalsh().
template <typename Scalar>
struct EighSubset {
    /// \f$k\f$ slots per batch item (item \f$b\f$ at offset `b * k`; \f$k = i_u - i_l + 1\f$ for
    /// an index range, \f$k = n\f$ for a value range); the first `count[b]` are written, ascending
    /// unless SyevxParams::order says otherwise. Slots past `count[b]` are not written.
    UnifiedVector<typename base_type<Scalar>::type> values;
    /// \f$n \times k\f$ per item, the eigenvectors as columns; columns past `count[b]` are zero.
    /// Empty (\f$0 \times 0\f$) from eigvalsh().
    Matrix<Scalar, MatrixFormat::Dense> vectors;
    UnifiedVector<int32_t> count;  ///< eigenpairs found per item: `k` for an index range
    UnifiedVector<int32_t> info;   ///< per-item convergence status, as Eigh::info
};

namespace detail {
/// @brief Shared body of the subset forms of eigh() and eigvalsh(): allocates the result and runs syevx().
/// @param[in] ctx     queue; supplies the backend and the arena
/// @param[in] A       batch of \f$n \times n\f$ matrices; not modified
/// @param[in] subset  `SyevxSelect::Index` or `SyevxSelect::Value` range and syevx() options
/// @param[in] jobz    JobType::EigenVectors to also fill `vectors`, JobType::NoEigenVectors for values only
/// @return            values, vectors (empty for values only), per-item counts and info, valid after the
///                    queue is waited on
/// @throws batchlas::invalid_argument for `SyevxSelect::Extremal` or a non-square `A`
template <typename Scalar>
inline EighSubset<Scalar> eigh_subset(Queue& ctx,
                                      const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                      const SyevxParams<Scalar>& subset,
                                      JobType jobz) {
    ::batchlas::detail::require_square("eigh", "A", A);
    const int64_t n = A.rows();
    int64_t k = n;
    if (subset.select == SyevxSelect::Index) {
        k = std::max<int64_t>(0, (subset.iu < 0 ? n - 1 : subset.iu) - subset.il + 1);
    } else if (subset.select != SyevxSelect::Value) {
        throw batchlas::invalid_argument(
            "linalg::eigh: a subset needs select = Index or Value; Extremal has no count here");
    }
    const int batch = A.batch_size();
    const auto mask = A.batch_mask();
    const bool vectors = jobz == JobType::EigenVectors;
    EighSubset<Scalar> r{
        per_item<typename base_type<Scalar>::type>(static_cast<size_t>(k) * static_cast<size_t>(batch), mask),
        Matrix<Scalar, MatrixFormat::Dense>(vectors ? static_cast<int>(n) : 0,
                                            vectors ? static_cast<int>(k) : 0, vectors ? batch : 1),
        per_item<int32_t>(static_cast<size_t>(batch), mask),
        per_item<int32_t>(static_cast<size_t>(batch), mask)};
    (void)detail::ordered(ctx, [&](Queue& q) {
        const MatrixView<Scalar, MatrixFormat::Dense> V =
            vectors ? result(q, r.vectors, mask) : MatrixView<Scalar, MatrixFormat::Dense>();
        auto lease = q.workspace(syevx_buffer_size(q, A, r.values.to_span(), r.count.to_span(),
                                                   static_cast<size_t>(k), jobz, V, subset));
        (void)syevx(q, A, r.values.to_span(), r.count.to_span(), static_cast<size_t>(k),
                    lease.span(), jobz, V, subset, r.info.to_span());
        return flag_broken(q, A, r.info.to_span(), Uplo::Lower);
    });
    return r;
}
}  // namespace detail

/// @brief Eigenpairs of a symmetric/Hermitian A by index or value range (SciPy `eigh` with
///        `subset_by_index` / `subset_by_value`); runs syevx(). A is not modified.
/// @param[in] ctx     queue; supplies the backend and the arena
/// @param[in] A       batch of \f$n \times n\f$ matrices; the lower triangle is read
/// @param[in] subset  `select = SyevxSelect::Index` with `il`, `iu` (0-based, inclusive, ascending
///                    spectrum; `iu < 0` means \f$n - 1\f$), or `SyevxSelect::Value` with the
///                    interval \f$(v_l, v_u]\f$; `order`, `abstol` and `method` are honoured
/// @return            values, vectors, per-item counts and info, valid after the queue is waited on
/// @throws batchlas::invalid_argument for `SyevxSelect::Extremal`, a non-square `A`, or a range
///         syevx() rejects (an index block outside \f$[0, n)\f$, `vl >= vu`)
template <typename Scalar>
inline EighSubset<Scalar> eigh(Queue& ctx,
                               const MatrixView<Scalar, MatrixFormat::Dense>& A,
                               const SyevxParams<Scalar>& subset) {
    return detail::eigh_subset(ctx, A, subset, JobType::EigenVectors);
}

/// @brief eigh() with a subset, eigenvalues only; `vectors` is empty. Does not wait.
/// @param[in] ctx     queue; supplies the backend and the arena
/// @param[in] A       batch of \f$n \times n\f$ matrices; the lower triangle is read
/// @param[in] subset  index or value range, as for the subset form of eigh()
/// @return            values, per-item counts and info (empty `vectors`), valid after the queue
///                    is waited on
template <typename Scalar>
inline EighSubset<Scalar> eigvalsh(Queue& ctx,
                                   const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                   const SyevxParams<Scalar>& subset) {
    return detail::eigh_subset(ctx, A, subset, JobType::NoEigenVectors);
}

/// @brief Result of solve(), solve_spd(), solve_symmetric() and solve_banded().
template <typename Scalar>
struct Solve {
    Matrix<Scalar, MatrixFormat::Dense> x;  ///< the solution, \f$n \times n_{rhs}\f$ per item
    /// Per-item status of the factorisation: getrf's for solve() and solve_banded() (\f$i > 0\f$: \f$U_{ii}\f$ is
    /// exactly zero), potrf's for solve_spd() (\f$i > 0\f$: not positive definite), sytrf's for
    /// solve_symmetric() (\f$i > 0\f$: \f$D_{ii}\f$ is exactly zero). That item's `x` is not meaningful. Always filled; a near-singular item still reports 0.
    UnifiedVector<int32_t> info;
};

/// @brief Solves \f$\mathrm{op}(A_i)X_i = B_i\f$ by LU with partial pivoting.
///
/// Neither A nor B is modified; pivots and workspace come from the arena.
/// **Blocks** before returning (its internal copy of A must outlive the kernels).
/// @param[in] ctx    queue; supplies the backend and the arena
/// @param[in] A      batch of \f$n \times n\f$ matrices
/// @param[in] B      right-hand sides, \f$n \times n_{rhs}\f$ per item, same batch size
/// @param[in] trans  selects \f$\mathrm{op}(A)\f$: NoTrans (\f$A\f$), Trans (\f$A^T\f$) or ConjTrans (\f$A^H\f$)
/// @return           the solution and per-item info
template <typename Scalar>
inline Solve<Scalar> solve(Queue& ctx,
                           const MatrixView<Scalar, MatrixFormat::Dense>& A,
                           const MatrixView<Scalar, MatrixFormat::Dense>& B,
                           Transpose trans = Transpose::NoTrans) {
    const auto mask = detail::shared_mask("solve", A, B);
    auto LU = detail::like(A);
    Matrix<Scalar, MatrixFormat::Dense> X(B.rows(), B.cols(), B.batch_size());
    auto info = detail::per_item<int32_t>(static_cast<size_t>(A.batch_size()), mask);
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto LUv = LU.view().with_batch_mask(mask);
        const auto Xv = detail::result(q, X, mask);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, LUv, A);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, Xv, B);
        const size_t n_pivots = static_cast<size_t>(A.rows()) * static_cast<size_t>(A.batch_size());
        auto pivot_bytes = q.workspace(n_pivots * sizeof(int64_t));
        Span<int64_t> pivots(reinterpret_cast<int64_t*>(pivot_bytes.data()), n_pivots);
        // Not stylistic, do not flatten: gesv has no Transpose parameter. No shape gate
        // here either; gesv selects its own kernel.
        // evidence: docs/design/api-conventions.md#api-conventions-linalgsolve-keeps-its-transpose-branch
        if (trans == Transpose::NoTrans) {
            // Released before the pivot lease (reverse order): the arena reuses it at once.
            auto lease = q.workspace(gesv_buffer_size(q, LUv, Xv));
            (void)gesv(q, LUv, Xv, pivots, lease.span(), info.to_span());
        } else {
            (void)::batchlas::getrf(q, LUv, pivots, info.to_span());
            (void)getrs(q, LUv, Xv, pivots, {.trans = trans});
        }
        (void)flag_broken(q, A.with_batch_mask(mask), info.to_span());
        q.wait();  // ~Matrix frees `LU` without waiting
        return q.get_event();
    });
    return Solve<Scalar>{std::move(X), std::move(info)};
}

/// @brief Solves \f$A_iX_i = B_i\f$ for Hermitian positive-definite A by Cholesky.
///
/// About half the arithmetic of solve(), which stays the safe default: the SPD
/// claim is the caller's, and `info` reports the items where it is false.
/// Neither A nor B is modified; the workspace comes from the arena.
/// **Blocks** before returning (its internal copy of A must outlive the kernels).
/// @param[in] ctx   queue; supplies the backend and the arena
/// @param[in] A     batch of \f$n \times n\f$ matrices; the `uplo` triangle is read
/// @param[in] B     right-hand sides, \f$n \times n_{rhs}\f$ per item, same batch size
/// @param[in] uplo  triangle of A that is read
/// @return          the solution and per-item info
template <typename Scalar>
inline Solve<Scalar> solve_spd(Queue& ctx,
                               const MatrixView<Scalar, MatrixFormat::Dense>& A,
                               const MatrixView<Scalar, MatrixFormat::Dense>& B,
                               Uplo uplo = kDefaultUplo) {
    const auto mask = detail::shared_mask("solve_spd", A, B);
    auto F = detail::like(A);
    Matrix<Scalar, MatrixFormat::Dense> X(B.rows(), B.cols(), B.batch_size());
    auto info = detail::per_item<int32_t>(static_cast<size_t>(A.batch_size()), mask);
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto Fv = F.view().with_batch_mask(mask);
        const auto Xv = detail::result(q, X, mask);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, Fv, A);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, Xv, B);
        auto lease = q.workspace(posv_buffer_size(q, Fv, Xv, uplo));
        (void)posv(q, Fv, Xv, uplo, lease.span(), info.to_span());
        (void)flag_broken(q, A.with_batch_mask(mask), info.to_span(), uplo);
        q.wait();  // ~Matrix frees `F` without waiting
        return q.get_event();
    });
    return Solve<Scalar>{std::move(X), std::move(info)};
}

/// @brief Solves \f$A_iX_i = B_i\f$ for symmetric indefinite A by \f$LDL^T\f$ with diagonal pivoting (sysv()).
///
/// A complex A is symmetric (\f$A = A^T\f$), not Hermitian. Neither A nor B is modified; pivots and
/// workspace come from the arena.
/// **Blocks** before returning (its internal copy of A must outlive the kernels).
/// @param[in] ctx   queue; supplies the backend and the arena
/// @param[in] A     batch of \f$n \times n\f$ matrices; the `uplo` triangle is read
/// @param[in] B     right-hand sides, \f$n \times n_{rhs}\f$ per item, same batch size
/// @param[in] uplo  triangle of A that is read
/// @return          the solution and per-item info
template <typename Scalar>
inline Solve<Scalar> solve_symmetric(Queue& ctx,
                                     const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                     const MatrixView<Scalar, MatrixFormat::Dense>& B,
                                     Uplo uplo = kDefaultUplo) {
    const auto mask = detail::shared_mask("solve_symmetric", A, B);
    auto F = detail::like(A);
    Matrix<Scalar, MatrixFormat::Dense> X(B.rows(), B.cols(), B.batch_size());
    auto info = detail::per_item<int32_t>(static_cast<size_t>(A.batch_size()), mask);
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto Fv = F.view().with_batch_mask(mask);
        const auto Xv = detail::result(q, X, mask);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, Fv, A);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, Xv, B);
        const size_t n_pivots = static_cast<size_t>(A.rows()) * static_cast<size_t>(A.batch_size());
        auto pivot_bytes = q.workspace(n_pivots * sizeof(int64_t));
        Span<int64_t> pivots(reinterpret_cast<int64_t*>(pivot_bytes.data()), n_pivots);
        (void)sysv(q, Fv, Xv, pivots, {.uplo = uplo, .info = info.to_span()});
        (void)flag_broken(q, A.with_batch_mask(mask), info.to_span(), uplo);
        q.wait();  // ~Matrix frees `F` without waiting
        return q.get_event();
    });
    return Solve<Scalar>{std::move(X), std::move(info)};
}

/// @brief Returns a copy of A with everything below diagonal `k` zeroed (NumPy `triu`).
/// @param[in] ctx  queue the kernel is enqueued on
/// @param[in] A    batch of \f$m \times n\f$ matrices
/// @param[in] k    diagonal offset: \f$k = 0\f$ is the main diagonal, \f$k > 0\f$ toward the
///                 upper right, \f$k < 0\f$ toward the lower left
/// @return         new batch of \f$m \times n\f$ matrices, valid after the queue is waited on
template <typename Scalar>
inline Matrix<Scalar, MatrixFormat::Dense> triu(Queue& ctx,
                                                const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                int64_t k = 0) {
    auto C = detail::like(A);
    (void)detail::ordered(ctx, [&](Queue& q) {
        return triangular_mask_into<Scalar>(q, A, detail::result(q, C, A.batch_mask()), Uplo::Upper, k);
    });
    return C;
}

/// @brief Returns a copy of A with everything above diagonal `k` zeroed (NumPy `tril`).
/// @param[in] ctx  queue the kernel is enqueued on
/// @param[in] A    batch of \f$m \times n\f$ matrices
/// @param[in] k    diagonal offset: \f$k = 0\f$ is the main diagonal, \f$k > 0\f$ toward the
///                 upper right, \f$k < 0\f$ toward the lower left
/// @return         new batch of \f$m \times n\f$ matrices, valid after the queue is waited on
template <typename Scalar>
inline Matrix<Scalar, MatrixFormat::Dense> tril(Queue& ctx,
                                                const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                                int64_t k = 0) {
    auto C = detail::like(A);
    (void)detail::ordered(ctx, [&](Queue& q) {
        return triangular_mask_into<Scalar>(q, A, detail::result(q, C, A.batch_mask()), Uplo::Lower, k);
    });
    return C;
}

/// @brief Result of inv().
template <typename Scalar>
struct Inv {
    Matrix<Scalar, MatrixFormat::Dense> inverse;  ///< \f$A^{-1}\f$, \f$n \times n\f$ per item
    UnifiedVector<int32_t> info;             ///< per-item status as Solve::info (getrf's)
};

/// @brief Inverse of A by LU with partial pivoting (getrf + getri); A is not modified.
///
/// **Blocks** before returning (its internal copy of A must outlive the kernels).
/// @param[in] ctx  queue; supplies the backend and the arena
/// @param[in] A    batch of \f$n \times n\f$ matrices
/// @return         the inverse and per-item info
/// @throws batchlas::invalid_argument if `A` is not square
template <typename Scalar>
inline Inv<Scalar> inv(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    const auto mask = A.batch_mask();
    ::batchlas::detail::require_square("inv", "A", A);
    auto LU = detail::like(A);
    auto Ainv = detail::like(A);
    auto info = detail::per_item<int32_t>(static_cast<size_t>(A.batch_size()), mask);
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto LUv = LU.view().with_batch_mask(mask);
        const auto Av = detail::result(q, Ainv, mask);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, LUv, A);
        const size_t n_pivots = static_cast<size_t>(A.rows()) * static_cast<size_t>(A.batch_size());
        auto pivot_bytes = q.workspace(n_pivots * sizeof(int64_t));
        Span<int64_t> pivots(reinterpret_cast<int64_t*>(pivot_bytes.data()), n_pivots);
        (void)::batchlas::getrf(q, LUv, pivots, info.to_span());
        (void)getri(q, LUv, Av, pivots);
        (void)flag_broken(q, A, info.to_span());
        q.wait();  // ~Matrix frees `LU` without waiting
        return q.get_event();
    });
    return Inv<Scalar>{std::move(Ainv), std::move(info)};
}

// ---- forwarding aliases ----------------------------------------------------
// Every call below must stay qualified with ::batchlas::: linalg is nested inside
// batchlas, so `return transpose(ctx, A);` here is infinite recursion.

/// @brief Returns \f$A^T\f$ as a new matrix. Real types only.
///
/// Plain transpose; a complex call is a compile error because nothing conjugates.
/// @param[in] ctx  queue the copy is enqueued on
/// @param[in] A    batch of \f$m \times n\f$ matrices
/// @return         new batch of \f$n \times m\f$ matrices
template <typename Real>
    requires RealScalar<Real>
inline Matrix<Real, MatrixFormat::Dense> transpose(Queue& ctx,
                                                   const MatrixView<Real, MatrixFormat::Dense>& A) {
    return ::batchlas::transpose<Real, MatrixFormat::Dense>(ctx, A);
}

namespace detail {
/// f(H) for H = A with `uplo` mirrored onto the other triangle. f waits, because H dies here.
template <typename Scalar, typename F>
auto on_hermitian(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Uplo uplo, const char* op, F f) {
    ::batchlas::detail::require_square(op, "A", A);
    auto work = like(A);
    const auto H = work.view().with_batch_mask(A.batch_mask());
    (void)ordered(ctx, [&](Queue& q) {
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, H, A);
        (void)H.hermitize(q, uplo);
        q.wait();
        return q.get_event();
    });
    return f(H);
}
}  // namespace detail

/// @brief Returns one norm per batch item. **Blocks** until the result is ready.
/// @see batchlas::norm for the asynchronous out-parameter form
/// @param[in] ctx        queue the reduction runs on
/// @param[in] A          batch of \f$m \times n\f$ matrices
/// @param[in] norm_type  which norm to compute (default Frobenius)
/// @param[in] hermitian_uplo  treat square `A` as symmetric/Hermitian and read only this triangle
/// @return               one real norm \f$\lVert A_i\rVert\f$ per batch item, ready on return
template <typename Scalar>
inline UnifiedVector<typename base_type<Scalar>::type> norm(
        Queue& ctx,
        const MatrixView<Scalar, MatrixFormat::Dense>& A,
        NormType norm_type = NormType::Frobenius,
        std::optional<Uplo> hermitian_uplo = std::nullopt) {
    if (hermitian_uplo)
        return detail::on_hermitian(ctx, A, *hermitian_uplo, "norm", [&](const auto& H) { return norm(ctx, H, norm_type); });
    return ::batchlas::norm<Scalar, MatrixFormat::Dense>(ctx, A, norm_type);
}

/// @brief Returns \f$\lVert A_i\rVert\,\lVert A_i^{-1}\rVert\f$ per item (ratio of the
///        extreme singular values for Spectral).
///
/// **Blocks** until the result is ready. Real types only.
/// @param[in] ctx        queue the computation runs on
/// @param[in] A          batch of \f$n \times n\f$ nonsingular matrices
/// @param[in] norm_type  norm used for \f$\lVert\cdot\rVert\f$ (default Frobenius)
/// @param[in] hermitian_uplo  treat `A` as symmetric and read only this triangle
/// @return               one condition number per batch item, ready on return
template <typename Real>
    requires RealScalar<Real>
inline UnifiedVector<Real> cond(Queue& ctx,
                                const MatrixView<Real, MatrixFormat::Dense>& A,
                                NormType norm_type = NormType::Frobenius,
                                std::optional<Uplo> hermitian_uplo = std::nullopt) {
    if (hermitian_uplo)
        return detail::on_hermitian(ctx, A, *hermitian_uplo, "cond", [&](const auto& H) { return cond(ctx, H, norm_type); });
    return ::batchlas::cond(ctx, A, norm_type);
}

// ---- composites ------------------------------------------------------------

/// @brief Result of svd().
template <typename Scalar>
struct Svd {
    Matrix<Scalar, MatrixFormat::Dense> U;                   ///< \f$m \times m\f$ (All), \f$m \times k\f$ (Thin) or \f$m \times 0\f$ (None)
    UnifiedVector<typename base_type<Scalar>::type> values;  ///< \f$k = \min(m, n)\f$ per batch item, descending
    Matrix<Scalar, MatrixFormat::Dense> Vh;                  ///< \f$n \times n\f$ (All), \f$k \times n\f$ (Thin) or \f$0 \times n\f$ (None)
    /// Per-item convergence status, as Eigh::info. Always filled.
    UnifiedVector<int32_t> info;
};

/// @brief Singular value decomposition \f$A_i = U_i\Sigma_iV_i^H\f$; A is not modified.
///
/// **Blocks** before returning (its internal copy of A must outlive the kernels).
/// @param[in] ctx   queue; supplies the backend and the arena
/// @param[in] A     batch of \f$m \times n\f$ matrices (square when `hermitian_uplo` is engaged)
/// @param[in] opts  jobu and jobvh (All, Thin or None; they may differ: Thin is NumPy
///                  `full_matrices=False`), and `hermitian_uplo` for Hermitian input
/// @return          U, singular values, Vh and per-item info
/// @throws batchlas::invalid_argument if both jobs are None (call batchlas::gesvd for
///         values only), or `A` is not square with `hermitian_uplo` engaged
/// @note Complex input the one-sided Jacobi kernel cannot take (beyond its size
///       limit, or on a device without sub-group 32) needs the vendor library: no
///       other native gesvd kernel takes complex general input,
///       so a build without it throws batchlas::NoRouteError.
template <typename Scalar>
inline Svd<Scalar> svd(Queue& ctx,
                       const MatrixView<Scalar, MatrixFormat::Dense>& A,
                       const GesvdOptions& opts) {
    if (opts.jobu == SvdVectors::None && opts.jobvh == SvdVectors::None) {
        throw batchlas::invalid_argument(
            "linalg::svd: SvdVectors::None for both U and Vh leaves them empty; use "
            "::batchlas::gesvd directly for a values-only decomposition");
    }
    if (opts.hermitian_uplo) ::batchlas::detail::require_square("svd", "A", A);
    const int64_t m = A.rows();
    const int64_t n = A.cols();
    const int64_t k = std::min(m, n);
    const int batch = A.batch_size();

    auto work = detail::like(A);
    Matrix<Scalar, MatrixFormat::Dense> U(static_cast<int>(m),
                                          static_cast<int>(svd_u_cols(opts.jobu, m, k)), batch);
    Matrix<Scalar, MatrixFormat::Dense> Vh(static_cast<int>(svd_vh_rows(opts.jobvh, n, k)),
                                           static_cast<int>(n), batch);
    const auto mask = A.batch_mask();
    auto S = detail::per_item<typename base_type<Scalar>::type>(
        static_cast<size_t>(k) * static_cast<size_t>(batch), mask);
    auto info = detail::per_item<int32_t>(static_cast<size_t>(batch), mask);
    // A None side is passed as an empty view: gesvd's spelling of "not computed".
    using MV = MatrixView<Scalar, MatrixFormat::Dense>;
    (void)detail::ordered(ctx, [&](Queue& q) {
        const MV Uv = opts.jobu == SvdVectors::None ? MV() : detail::result(q, U, mask);
        const MV Vhv = opts.jobvh == SvdVectors::None ? MV() : detail::result(q, Vh, mask);
        const MV work_v = work.view().with_batch_mask(mask);
        (void)MV::copy(q, work_v, A);
        if (opts.hermitian_uplo) (void)work_v.hermitize(q, *opts.hermitian_uplo);
        // Positional because GesvdOptions has no `info` field; size and call take one branch.
        if (opts.hermitian_uplo) {
            auto lease = q.workspace(::batchlas::gesvd_buffer_size(
                q, work_v, S.to_span(), Uv, Vhv, opts.jobu, opts.jobvh, *opts.hermitian_uplo));
            (void)::batchlas::gesvd(q, work_v, S.to_span(), Uv, Vhv, opts.jobu, opts.jobvh,
                                    *opts.hermitian_uplo, lease.span(), info.to_span());
        } else {
            auto lease = q.workspace(::batchlas::gesvd_buffer_size(
                q, work_v, S.to_span(), Uv, Vhv, opts.jobu, opts.jobvh));
            (void)::batchlas::gesvd(q, work_v, S.to_span(), Uv, Vhv, opts.jobu, opts.jobvh,
                                    lease.span(), info.to_span());
        }
        (void)flag_broken(q, A, info.to_span(), opts.hermitian_uplo);
        q.wait();  // ~Matrix frees `work` without waiting
        return q.get_event();
    });
    return Svd<Scalar>{std::move(U), std::move(S), std::move(Vh), std::move(info)};
}

/// @brief svd() with one job for both U and Vh (All or Thin).
/// @param[in] ctx      queue; supplies the backend and the arena
/// @param[in] A        batch of \f$m \times n\f$ matrices
/// @param[in] vectors  job for both U and Vh: All or Thin (None throws)
/// @return             U, singular values, Vh and per-item info
template <typename Scalar>
inline Svd<Scalar> svd(Queue& ctx,
                       const MatrixView<Scalar, MatrixFormat::Dense>& A,
                       SvdVectors vectors = SvdVectors::All) {
    return svd(ctx, A, GesvdOptions{.jobu = vectors, .jobvh = vectors});
}

/// @brief Result of lu().
template <typename Scalar>
struct Lu {
    Matrix<Scalar, MatrixFormat::Dense> factors;  ///< L and U packed; L's unit diagonal is implicit
    UnifiedVector<int64_t> pivots;           ///< `rows * batch_size` entries, in getrf()'s pivot format
    UnifiedVector<int32_t> info;             ///< per-item status as getrf(): \f$i > 0\f$ if \f$U_{ii}\f$ is exactly zero
};

/// @brief LU factorisation with partial pivoting, \f$A_i = P_iL_iU_i\f$; A is not modified.
/// @param[in] ctx  queue; supplies the backend
/// @param[in] A    batch of \f$n \times n\f$ matrices
/// @return         packed factors, pivots and per-item info, valid after the queue is waited on
/// @throws batchlas::invalid_argument if `A` is not square
// Pivots are a UnifiedVector, not an arena lease as in solve(): they outlive the call.
template <typename Scalar>
inline Lu<Scalar> lu(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    const auto mask = A.batch_mask();
    ::batchlas::detail::require_square("lu", "A", A);
    auto LU = detail::like(A);
    auto pivots = detail::per_item<int64_t>(
        static_cast<size_t>(A.rows()) * static_cast<size_t>(A.batch_size()), mask);
    auto info = detail::per_item<int32_t>(static_cast<size_t>(A.batch_size()), mask);
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto LUv = detail::result(q, LU, mask);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, LUv, A);
        (void)::batchlas::getrf(q, LUv, pivots.to_span(), info.to_span());
        return flag_broken(q, A, info.to_span());
    });
    return Lu<Scalar>{std::move(LU), std::move(pivots), std::move(info)};
}

/// @brief Result of slogdet(), one entry per item: \f$\det A = \mathrm{sign} \cdot e^{\mathrm{logabsdet}}\f$.
template <typename Scalar>
struct Slogdet {
    UnifiedVector<Scalar> sign;  ///< \f$\pm 1\f$, a complex number of modulus 1, or 0 for a singular item
    UnifiedVector<typename base_type<Scalar>::type> logabsdet;  ///< \f$\log|\det A|\f$; \f$-\infty\f$ if singular
};

/// @brief Sign and logarithm of the determinant, which itself overflows easily; A is not modified.
///
/// Uses lu(). **Blocks** before returning (the factors must outlive the kernels).
/// @param[in] ctx  queue; supplies the backend
/// @param[in] A    batch of \f$n \times n\f$ matrices; an empty matrix has determinant 1
/// @return         sign and logarithm per item, ready on return
/// @throws batchlas::invalid_argument if `A` is not square
template <typename Scalar>
BATCHLAS_API Slogdet<Scalar> slogdet(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A);

/// @brief Result of qr().
template <typename Scalar>
struct Qr {
    Matrix<Scalar, MatrixFormat::Dense> q;  ///< \f$m \times n\f$ per item, orthonormal columns
    Matrix<Scalar, MatrixFormat::Dense> r;  ///< \f$n \times n\f$ per item, upper triangular, zeros below
};

/// @brief Reduced QR factorisation \f$A = QR\f$ of a tall or square A; A is not modified.
///
/// **Blocks** before returning (its Householder scalars must outlive the kernels).
/// @param[in] ctx  queue; supplies the backend and the arena
/// @param[in] A    batch of \f$m \times n\f$ matrices with \f$m \ge n\f$
/// @return         Q and R, valid after the queue is waited on
/// @throws batchlas::invalid_argument if `A` has more columns than rows
template <typename Scalar>
inline Qr<Scalar> qr(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    const int m = A.rows(), n = A.cols(), batch = A.batch_size();
    if (n > m)
        throw batchlas::invalid_argument("linalg::qr: A is " + std::to_string(m) + " x " + std::to_string(n) +
                                         "; the reduced QR needs rows >= cols");
    auto Q = detail::like(A);
    Matrix<Scalar, MatrixFormat::Dense> R(n, n, batch);
    UnifiedVector<Scalar> tau(static_cast<size_t>(n) * static_cast<size_t>(batch));
    (void)detail::ordered(ctx, [&](Queue& q) {
        const auto Qv = detail::result(q, Q, A.batch_mask());
        const auto Rv = detail::result(q, R, A.batch_mask());
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(q, Qv, A);
        (void)geqrf(q, Qv, tau.to_span());
        if (n > 0) (void)triangular_mask_into<Scalar>(q, Qv(Slice(0, n), Slice()), Rv, Uplo::Upper);
        (void)orgqr(q, Qv, tau.to_span());
        q.wait();  // ~UnifiedVector frees `tau` without waiting
        return q.get_event();
    });
    return Qr<Scalar>{std::move(Q), std::move(R)};
}

/// @brief Result of lstsq().
template <typename Scalar>
struct Lstsq {
    Matrix<Scalar, MatrixFormat::Dense> x;  ///< the solution, \f$n \times n_{rhs}\f$ per item
    /// \f$\|b_j - A x_j\|_2^2\f$, \f$n_{rhs}\f$ per item, item after item; 0 when \f$m \le n\f$.
    UnifiedVector<typename base_type<Scalar>::type> residuals;
    /// 0, or \f$i > 0\f$: column i of A (row i when \f$m < n\f$) depends on the ones before it to working
    /// precision; -1 when A holds a NaN or an infinity. Such an item's `x` and `residuals` are not meaningful.
    UnifiedVector<int32_t> info;
};

/// @brief Least squares: the x that minimises \f$\|b - Ax\|_2\f$ for A of full rank, by QR.
///
/// With more columns than rows, the shortest x with \f$Ax = b\f$. Neither A nor B is modified.
/// **Blocks** before returning (its factors must outlive the kernels).
/// @param[in] ctx  queue; supplies the backend and the arena
/// @param[in] A    batch of \f$m \times n\f$ matrices
/// @param[in] B    right-hand sides, \f$m \times n_{rhs}\f$ per item, same batch size
/// @return         solution, squared residuals and per-item info, ready on return
/// @throws batchlas::invalid_argument if the rows or batch sizes of `A` and `B` differ
template <typename Scalar>
BATCHLAS_API Lstsq<Scalar> lstsq(Queue& ctx,
                                 const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                 const MatrixView<Scalar, MatrixFormat::Dense>& B);

/// @brief Solves \f$A_iX_i = B_i\f$ for general band matrices by LU with partial pivoting: gtsv() for
///        \f$k_l = k_u = 1\f$, otherwise gbtrf() and gbtrs().
///
/// @p AB holds one diagonal per row, as SciPy's `solve_banded`: \f$A_{ij}\f$ is entry \f$(k_u + i - j, j)\f$
/// (0-based). That is LAPACK's band storage without the \f$k_l\f$ extra rows gbtrf() needs. Entries outside
/// the matrix are not read. Neither AB nor B is modified.
/// **Blocks** before returning (its factors must outlive the kernels).
/// @param[in] ctx  queue; supplies the backend
/// @param[in] AB   band storage, \f$k_l + k_u + 1\f$ rows and \f$n\f$ columns per item
/// @param[in] kl   number of subdiagonals, \f$k_l \ge 0\f$
/// @param[in] ku   number of superdiagonals, \f$k_u \ge 0\f$
/// @param[in] B    right-hand sides, \f$n \times n_{rhs}\f$ per item, same batch size
/// @return         solution and per-item info, ready on return
/// @throws batchlas::invalid_argument if the shapes, the bandwidths or the batch sizes do not fit together
template <typename Scalar>
BATCHLAS_API Solve<Scalar> solve_banded(Queue& ctx,
                                        const MatrixView<Scalar, MatrixFormat::Dense>& AB,
                                        int kl,
                                        int ku,
                                        const MatrixView<Scalar, MatrixFormat::Dense>& B);

/// @}

}  // namespace batchlas::linalg
