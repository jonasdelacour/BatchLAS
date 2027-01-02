// SPDX-License-Identifier: MIT
#pragma once

// The gesvd drivers' own shape ceilings, mask predicate and shape check, read by gesvd's can_run
// and the drivers.

#include <batchlas/blas/matrix.hh>
#include <batchlas/error.hh>
#include <batchlas/settings.hh>

#include <src/ops/ormqr/wy_spelling.hh>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

namespace batchlas::ops::gesvd {

// gesvdj_cta's smallest work-group at tile capacity C: 32 / P problems (P = min(C, 32)) plus
// the pivot-pair table, as gesvdj_cta.cc allocates. evidence: docs/design/gesvd.md#gesvdj_cta-local-memory-budget-formula
template <typename Scalar>
constexpr std::size_t gesvdj_slm_bytes(std::size_t C, bool want_vectors) {
    using Real = std::conditional_t<std::is_same_v<Scalar, std::complex<float>>, float,
                                    std::conditional_t<std::is_same_v<Scalar, std::complex<double>>, double, Scalar>>;
    constexpr bool kComplex = !std::is_same_v<Scalar, Real>;
    const std::size_t P = C < 32 ? C : 32;
    const std::size_t rot = C / 2 > 0 ? C / 2 : 1;
    const std::size_t tile = (C + 1) * C;
    const std::size_t per_prob = (want_vectors ? 2 : 1) * tile * sizeof(Scalar) + C * sizeof(Real) +
                                 2 * rot * sizeof(Real) + (kComplex ? rot * sizeof(Scalar) : 0) + C * sizeof(std::int16_t);
    return (32 / P) * per_prob + (C - 1) * rot * sizeof(std::int16_t);
}

// Largest max(m, n) gesvdj_cta accepts: the widest C whose smallest work-group fits the budget.
template <typename Scalar>
constexpr std::int64_t gesvd_jacobi_max_dim(bool want_vectors, std::size_t slm_budget_bytes) {
    for (std::size_t C = 64; C >= 4; C /= 2)
        if (gesvdj_slm_bytes<Scalar>(C, want_vectors) <= slm_budget_bytes) return static_cast<std::int64_t>(C);
    return 0;
}

// Largest max(m, n) of gesvd_cta (one sub-group per matrix) and of cuSOLVER's gesvdjBatched.
inline constexpr std::int64_t kGesvdCtaMaxDim = 32;
inline constexpr std::int64_t kGesvdVendorCudaMaxDim = 32;

// The Blocked path's bidiagonal solver, BATCHLAS_GESVD_BIDIAG = bdsdc (default) | normal | bdsqr.
// evidence: docs/perf/gesvd.md#gesvd-tier-3-bdsdc-as-the-bidiagonal-solver
enum class GesvdBidiagSolver { NormalEquations, Bdsdc, Bdsqr };

inline GesvdBidiagSolver gesvd_bidiag_solver() {
    const char* v = batchlas::settings().selection.gesvd_bidiag.get();
    if (v == nullptr) return GesvdBidiagSolver::Bdsdc;
    const std::string s(v);
    if (s == "bdsqr") return GesvdBidiagSolver::Bdsqr;
    if (s == "normal") return GesvdBidiagSolver::NormalEquations;
    return GesvdBidiagSolver::Bdsdc;
}

// gesvd_blocked's general path honours a mask wherever every child it reaches does: each bidiagonal
// solver does, NETLIB's host gemm does not. Canonical jobs.
template <Backend B, typename Scalar>
bool gesvd_blocked_honours_mask(std::int64_t, std::int64_t, bool, bool) {
    return select::native_gpu_backend<B>;
}

// gesvd_blocked's and gesvdj_cta's shape check; every message opens with `where`, the entry point.
template <typename Scalar>
void validate_gesvd_dims(const MatrixView<Scalar, MatrixFormat::Dense>& a,
                         Span<typename base_type<Scalar>::type> singular_values,
                         const MatrixView<Scalar, MatrixFormat::Dense>& u,
                         const MatrixView<Scalar, MatrixFormat::Dense>& vh,
                         SvdVectors jobu,
                         SvdVectors jobvh,
                         const char* where) {
    if (a.batch_size() < 1 || a.rows() < 1 || a.cols() < 1) {
        throw batchlas::invalid_argument(std::string(where) + ": invalid matrix dimensions or batch size");
    }

    const int64_t m = a.rows();
    const int64_t n = a.cols();
    const int64_t k = std::min(m, n);
    const int64_t batch = a.batch_size();
    const std::size_t need_s = static_cast<std::size_t>(k) * static_cast<std::size_t>(batch);
    if (singular_values.size() < need_s) {
        throw batchlas::invalid_argument(std::string(where) + ": singular_values span too small");
    }

    // Guard on "computed at all" and take the expected extent from the job, so
    // Thin is validated against m x k / k x n. Testing `== All` would let a
    // Thin request through unvalidated with a wrongly-sized output view.
    jobu = canonical_jobu(jobu, m, k);
    jobvh = canonical_jobvh(jobvh, n, k);
    if (jobu != SvdVectors::None) {
        const int64_t want_cols = svd_u_cols(jobu, m, k);
        if (u.rows() != m || u.cols() != want_cols || u.batch_size() != batch) {
            throw batchlas::invalid_argument(std::string(where) + ": U must be (" +
                                        std::to_string(m) + " x " + std::to_string(want_cols) +
                                        ") with matching batch size");
        }
    }
    if (jobvh != SvdVectors::None) {
        const int64_t want_rows = svd_vh_rows(jobvh, n, k);
        if (vh.rows() != want_rows || vh.cols() != n || vh.batch_size() != batch) {
            throw batchlas::invalid_argument(std::string(where) + ": Vh must be (" +
                                        std::to_string(want_rows) + " x " + std::to_string(n) +
                                        ") with matching batch size");
        }
    }
}

}  // namespace batchlas::ops::gesvd
