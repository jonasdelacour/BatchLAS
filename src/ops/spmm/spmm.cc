// SPDX-License-Identifier: MIT
// spmm (flat-kernel-selection.md §4.3, R1; docs/design/flat-kernel-selection.md#phase-5-spmm): select::run
// takes the first entry of the nearest tuned/spmm.<device>.txt row that can_run() admits. Direct
// is the native batched CSR driver (gather for transA == N, scale + atomic scatter otherwise); Vendor is
// cuSPARSE / rocSPARSE / netlib.
//
// Nothing on the selection path may read device memory: row_offsets(), col_indices() and the per-item nnz
// can be device-only, and spmm_buffer_size runs this same choose().

#include <batchlas/backend_config.h>

#include <batchlas/blas/functions/spmm.hh>

#include <src/ops/spmm/choice.hh>
#include <src/select/select.hh>
#include <src/util/batch_mask.hh>
#include <src/ops/spmm/spmm_native.hh>
#include <src/util/template-instantiations.hh>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <variant>

namespace batchlas {
namespace ops::spmm {

using select::overloaded;

template <typename Scalar>
using Dense = MatrixView<Scalar, MatrixFormat::Dense>;

// ConjTrans folds to T on both operands: the bodies differ from Trans only by a conjugation.
template <typename Scalar, MatrixFormat MF>
select::Key key_of(const MatrixView<Scalar, MF>& A, const Dense<Scalar>& C, Transpose transA, Transpose transB) {
    return {{"transA", transA == Transpose::NoTrans ? "N" : "T"},
            {"transB", transB == Transpose::NoTrans ? "N" : "T"},
            {"m", A.rows()}, {"nrhs", C.cols()}, {"batch", A.batch_size()}};
}

// The views must describe one C = alpha op(A) op(B) + beta C on every route: no vendor checks them, and a
// call that got through read or wrote past an operand. Extents of 0 are legal. The offset stride must hold
// one item's m + 1 offsets (the bodies read ro[i + 1]).
template <typename Scalar, MatrixFormat MF>
void validate(const MatrixView<Scalar, MF>& A, const Dense<Scalar>& Bm, const Dense<Scalar>& C, Transpose transA,
              Transpose transB) {
    const bool an = transA == Transpose::NoTrans, bn = transB == Transpose::NoTrans;
    const std::int64_t opa_rows = an ? A.rows() : A.cols(), opa_cols = an ? A.cols() : A.rows();
    const std::int64_t opb_rows = bn ? Bm.rows() : Bm.cols(), opb_cols = bn ? Bm.cols() : Bm.rows();
    const bool conform = opa_rows >= 0 && opa_cols >= 0 && opb_cols >= 0 && opa_cols == opb_rows &&
                         C.rows() == opa_rows && C.cols() == opb_cols && Bm.batch_size() == A.batch_size() &&
                         C.batch_size() == A.batch_size();
    if (!conform) {
        auto dims = [](std::int64_t rows, std::int64_t cols, std::int64_t batch) {
            return std::to_string(rows) + " x " + std::to_string(cols) + " (batch " + std::to_string(batch) + ")";
        };
        throw batchlas::invalid_argument("spmm: incompatible dimensions: op(A) is " +
                                         dims(opa_rows, opa_cols, A.batch_size()) + ", op(B) is " +
                                         dims(opb_rows, opb_cols, Bm.batch_size()) + " and C is " +
                                         dims(C.rows(), C.cols(), C.batch_size()));
    }
    if constexpr (MF == MatrixFormat::CSR) {
        if (A.offset_stride() < A.rows() + 1 || A.matrix_stride() < 0)
            throw batchlas::invalid_argument("spmm: A needs an offset stride of at least rows + 1 = " +
                                             std::to_string(A.rows() + 1) + " and a nonnegative matrix stride, got " +
                                             std::to_string(A.offset_stride()) + " and " +
                                             std::to_string(A.matrix_stride()));
    }
}

// Correctness only (R3); validate() has already checked the shapes. Direct has no GPU gate on purpose: its
// bodies use no local memory or group collective, and the NETLIB (native_cpu) queue relies on it. One
// launch covers the batch with one (ld, stride) per dense operand, so neither may be heterogeneous; a CSR
// view varies per item only through nnz(b), which the bodies bound by row_offsets. m, k or nrhs 0 is a
// legal call (the driver quick-returns on the host); an empty batch returns before selection. One cuSPARSE
// term: a conjugated single-row B is an error status the vendor arm never checks (C unwritten, a silent
// wrong answer). complex<double> N/N with one column ran clean once defect 13's aligned scalars landed, so
// it is no longer refused (known-defects #17). netlib's spmm throws `unsupported` per item for any
// transpose (netlib_lapack.cc), so Auto there falls to Direct. No vendor reads per-item dense extents: no
// heterogeneous B or C.
template <Backend B, typename Scalar, MatrixFormat MF>
bool can_run(const SpmmChoice& c, const select::Device& d, const MatrixView<Scalar, MF>& A, const Dense<Scalar>& Bm,
             const Dense<Scalar>& C, Transpose transA, Transpose transB) {
    // Direct honours a batch mask; no vendor call can skip an item.
    const bool masked = batchlas::detail::any_batch_mask(A, Bm, C);
    return std::visit(overloaded{
        [&](Direct) {
            if constexpr (MF != MatrixFormat::CSR) {
                return false;
            } else {
                return !Bm.is_heterogeneous() && !C.is_heterogeneous();
            }
        },
        [&](Vendor) {
            constexpr bool cx = !std::is_same_v<Scalar, typename base_type<Scalar>::type>;
            const bool nn = transA == Transpose::NoTrans && transB == Transpose::NoTrans;
            return d.has_vendor && !masked && !Bm.is_heterogeneous() && !C.is_heterogeneous() &&
                   !(B == Backend::NETLIB && !nn) &&
                   !(B == Backend::CUDA && cx && transB == Transpose::ConjTrans && Bm.rows() == 1);
        },
    }, c);
}

template <Backend B, typename Scalar, MatrixFormat MF>
Event launch(Queue& q, const SpmmChoice& c, const MatrixView<Scalar, MF>& A, const Dense<Scalar>& Bm,
             const Dense<Scalar>& C,
             Scalar alpha, Scalar beta, Transpose transA, Transpose transB, Span<std::byte> ws) {
    return std::visit(overloaded{
        [&](Direct) -> Event {
            if constexpr (MF == MatrixFormat::CSR)
                return ops::spmm::spmm_native_csr<Scalar>(q, A, Bm, C, alpha, beta, transA, transB);
            else
                throw batchlas::internal_error("spmm: direct chosen for a non-CSR view");  // can_run refuses
        },
        [&](Vendor) -> Event {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::spmm_vendor<B, Scalar, MF>(q, A, Bm, C, alpha, beta, transA, transB, ws);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

// Exactly the chosen family's need (R5). Direct takes none. A Direct-routed call never asks the
// vendor sizer: it builds a plan that walks the CSR row offsets from the host.
template <Backend B, typename Scalar, MatrixFormat MF>
std::size_t workspace(Queue& q, const SpmmChoice& c, const MatrixView<Scalar, MF>& A, const Dense<Scalar>& Bm,
                      const Dense<Scalar>& C, Scalar alpha, Scalar beta, Transpose transA, Transpose transB) {
    return std::visit(overloaded{
        [&](Direct) -> std::size_t { return 0; },
        [&](Vendor) -> std::size_t {
            if constexpr (select::has_library<B>(spec.vendor))
                return backend::spmm_vendor_buffer_size<B, Scalar, MF>(q, A, Bm, C, alpha, beta, transA, transB);
            else select::no_vendor<B, Scalar>(spec);
        },
    }, c);
}

}  // namespace ops::spmm

template <Backend Back, typename Scalar, MatrixFormat MFormat>
Event spmm(Queue& ctx, const MatrixView<Scalar, MFormat>& A, const MatrixView<Scalar, MatrixFormat::Dense>& B_mat,
           const MatrixView<Scalar, MatrixFormat::Dense>& C, Scalar alpha, Scalar beta, Transpose transA,
           Transpose transB,
           Span<std::byte> workspace) {
    (void)batchlas::detail::call_mask("spmm", A, B_mat, C);
    // An empty batch is a no-op under any pin, as gemm's is: it never reaches selection.
    if (A.batch_size() == 0) return ctx.create_event_after_external_work();
    ops::spmm::validate<Scalar, MFormat>(A, B_mat, C, transA, transB);
    // The coverage row's key: m, k = A as stored, n = nrhs.
    const coverage::Shape shape{.m = A.rows(), .n = C.cols(), .k = A.cols(), .batch = A.batch_size(),
                                .transA = transA, .transB = transB};
    const select::Key key = ops::spmm::key_of<Scalar, MFormat>(A, C, transA, transB);
    auto fits = select::fits_in<ops::spmm::SpmmChoice>(workspace.size(), [&](const auto& c) {
        return ops::spmm::workspace<Back, Scalar, MFormat>(ctx, c, A, B_mat, C, alpha, beta, transA, transB);
    });
    return select::run<Back, Scalar>(
        ops::spmm::spec, ctx, key, ops::spmm::candidates<Scalar>(),
        [&](const auto& c, const auto& d) {
            return ops::spmm::can_run<Back, Scalar, MFormat>(c, d, A, B_mat, C, transA, transB);
        },
        shape, key, [&](const auto& c) {
            return ops::spmm::launch<Back, Scalar, MFormat>(ctx, c, A, B_mat, C, alpha, beta, transA, transB,
                                                            workspace);
        },
        fits);
}

template <Backend Back, typename Scalar, MatrixFormat MFormat>
size_t spmm_buffer_size(Queue& ctx, const MatrixView<Scalar, MFormat>& A, const MatrixView<Scalar,
                        MatrixFormat::Dense>& B_mat,
                        const MatrixView<Scalar, MatrixFormat::Dense>& C, Scalar alpha, Scalar beta, Transpose transA,
                        Transpose transB) {
    (void)batchlas::detail::call_mask("spmm", A, B_mat, C);
    if (A.batch_size() == 0) return 0;
    ops::spmm::validate<Scalar, MFormat>(A, B_mat, C, transA, transB);
    return select::workspace_of<Back, Scalar>(
        ops::spmm::spec, ctx, ops::spmm::key_of<Scalar, MFormat>(A, C, transA, transB), ops::spmm::candidates<Scalar>(),
        [&](const auto& k, const auto& d) {
            return ops::spmm::can_run<Back, Scalar, MFormat>(k, d, A, B_mat, C, transA, transB);
        },
        [&](const auto& c) {
            return ops::spmm::workspace<Back, Scalar, MFormat>(ctx, c, A, B_mat, C, alpha, beta, transA, transB);
        });
}

#define SPMM_INSTANTIATE(B_, fp)                                    \
    BATCHLAS_INSTANTIATE_FORMAT_OP(B_, fp, MatrixFormat::CSR, spmm) \
    BATCHLAS_INSTANTIATE_FORMAT_OP(B_, fp, MatrixFormat::CSR, spmm_buffer_size)
BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(SPMM_INSTANTIATE)
#undef SPMM_INSTANTIATE

}  // namespace batchlas
