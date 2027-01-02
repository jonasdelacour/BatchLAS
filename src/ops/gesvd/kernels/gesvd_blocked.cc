// SPDX-License-Identifier: MIT
#include <batchlas/blas/extensions.hh>
#include <batchlas/blas/extra.hh>
#include <batchlas/blas/functions.hh>
#include <batchlas/blas/linalg.hh>
#include <batchlas/backend_config.h>
#include <batchlas/tuning_params.hh>
#include <batchlas/util/mempool.hh>

#include <src/math-helpers.hh>
#include <src/kernels/common/info_target.hh>
#include <src/util/template-instantiations.hh>
#include <src/ops/gesvd/gesvd_native.hh>
#include <batchlas/device.hh>
#include <batchlas/device/lapack/gesvd.hh>
#include <src/kernels/common/info_span.hh>
#include <src/kernels/common/larft_wy.hh>
#include <src/ops/syev/stedc/stedc_internal.hh>
#include <src/select/grid_chunk.hh>
#include <src/util/batch_mask.hh>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <batchlas/util/env.hh>
#include <batchlas/settings.hh>

namespace batchlas {

namespace {

enum class GesvdNativeMode {
    Blocked,
    CTA,
};

// Smallest n for which the Blocked path uses the blocked gebrd. 1 is a floor,
// not a tuned constant: blocked wins at every n, square and tall (tall n <= 32
// fails both CTA predicates and lands here).
// evidence: docs/perf/gesvd.md#gesvd-the-unblocked-gebrd-cliff
// Bare atoi is load-bearing: an unparseable BATCHLAS_GESVD_BLOCKED_GEBRD_MIN
// yields 0, which widens the blocked path; env_int_or would change that.
inline bool gesvd_use_blocked_gebrd(int32_t n, GesvdNativeMode mode) {
    const char* v = batchlas::settings().geometry.gesvd_blocked_gebrd_min.get();
    const int32_t threshold = (v != nullptr) ? std::atoi(v) : 1;
    return mode == GesvdNativeMode::Blocked && n >= threshold;
}

using ops::gesvd::GesvdBidiagSolver;
using ops::gesvd::gesvd_bidiag_solver;

// True when the bidiagonal problem is solved DIRECTLY (bdsdc or bdsqr) rather
// than through the tridiagonal of B^T B, in both modes: the normal equations form
// u_i = B v_i / sigma_i, so U's orthogonality error grows as eps * kappa^2
// (defect 18), and CTA mode keeps only its gebrd_cta / ormqx_cta ends. Both direct
// solvers write the bidiagonal singular vectors themselves, so the eigenvector
// scratch and the tridiagonal solver workspace are not allocated on those paths.
// BATCHLAS_GESVD_BIDIAG=normal still selects the normal equations.
inline bool gesvd_direct_bidiag() {
    return gesvd_bidiag_solver() != GesvdBidiagSolver::NormalEquations;
}

// A thin tall U forces a direct bidiagonal solve in either mode, deliberately
// overriding BATCHLAS_GESVD_BIDIAG=normal: the normal-equations path allocates
// m x m scratch and patch_zero_left_vectors writes m columns of U, overrunning a
// k-column U. CTA's entries also refuse a thin job. The override reads only the
// argument, so buffer_size and the run path cannot disagree about which path runs.
inline bool gesvd_direct_bidiag(bool thin_tall_u) {
    return gesvd_direct_bidiag() || thin_tall_u;
}

inline bool gesvd_stage_profile_enabled() {
    return batchlas::settings().diagnostics.gesvd_profile;
}

struct GesvdStageProfiler {
    Queue& ctx;
    const char* where;
    int32_t n;
    int32_t batch;
    bool enabled;

    template <typename Fn>
    void run(const char* stage, Fn&& fn) const {
        if (!enabled) {
            BATCHLAS_KERNEL_TRACE_SCOPE(stage);
            std::forward<Fn>(fn)();
            return;
        }

        const auto t0 = std::chrono::steady_clock::now();
        {
            BATCHLAS_KERNEL_TRACE_SCOPE(stage);
            std::forward<Fn>(fn)();
        }
        ctx.wait_and_throw();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::fprintf(stderr,
                     "BATCHLAS_GESVD_STAGE,%s,n=%d,batch=%d,stage=%s,ms=%.6f\n",
                     where,
                     static_cast<int>(n),
                     static_cast<int>(batch),
                     stage,
                     ms);
    }
};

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

template <typename Real>
SteqrParams<Real> gesvd_cta_steqr_params() {
    SteqrParams<Real> params{};
    params.max_sweeps = 400;
    params.cta_shift_strategy = SteqrShiftStrategy::Wilkinson;
    params.sort = true;
    params.sort_order = SortOrder::Ascending;
    return params;
}

template <typename Real>
StedcParams<Real> gesvd_blocked_stedc_params() {
    StedcParams<Real> params{};
    params.leaf_steqr_params.sort = true;
    params.leaf_steqr_params.sort_order = SortOrder::Ascending;
    params.leaf_steqr_params.back_transform = false;
    return params;
}

template <Backend B, typename Real>
size_t gesvd_solver_workspace_size(Queue& ctx,
                                   int32_t n,
                                   int32_t batch,
                                   JobType jobz,
                                   GesvdNativeMode mode) {
    VectorView<Real> diag_dummy(nullptr, n, batch, 1, n);
    VectorView<Real> offdiag_dummy(nullptr, std::max<int32_t>(0, n - 1), batch, 1, std::max<int32_t>(1, n - 1));
    VectorView<Real> evals_dummy(nullptr, n, batch, 1, n);

    if (mode == GesvdNativeMode::CTA) {
        return steqr_cta_buffer_size<Real>(ctx, diag_dummy, offdiag_dummy, evals_dummy, jobz,
                                           gesvd_cta_steqr_params<Real>());
    }
    return stedc_buffer_size<B, Real>(ctx,
                                      static_cast<size_t>(n),
                                      static_cast<size_t>(batch),
                                      JobType::EigenVectors,
                                      gesvd_blocked_stedc_params<Real>());
}

template <Backend B, typename Real>
Event solve_tridiagonal(Queue& ctx,
                        const VectorView<Real>& diag,
                        const VectorView<Real>& offdiag,
                        const VectorView<Real>& evals,
                        const MatrixView<Real, MatrixFormat::Dense>& dense_out,
                        const VectorView<Real>& sign_view,
                        JobType jobz,
                        GesvdNativeMode mode,
                        const Span<std::byte>& ws,
                        Span<int32_t> info) {
    if (mode == GesvdNativeMode::CTA) {
        BATCHLAS_KERNEL_TRACE_SCOPE("gesvd.solve_tridiag.steqr_cta");
        return steqr_cta<B, Real>(ctx, diag, offdiag, evals, ws, jobz, gesvd_cta_steqr_params<Real>(), dense_out, info);
    }

    {
        BATCHLAS_KERNEL_TRACE_SCOPE("gesvd.solve_tridiag.stedc_prepare_signs");
        ctx->submit([&](sycl::handler& h) {
            auto E = offdiag;
            auto S = sign_view;
            const int32_t n = static_cast<int32_t>(diag.size());
            const int32_t batch = static_cast<int32_t>(diag.batch_size());
            batchlas::impl::parallel_for(h, sycl::range<1>(static_cast<size_t>(batch)), [=](sycl::id<1> tid) {
                const int32_t b = static_cast<int32_t>(tid[0]);
                device::detail::tridiag_abs_offdiag(device::Thread{}, device::item(E, b, n - 1), device::item(S, b, n));
            });
        });
    }
    {
        BATCHLAS_KERNEL_TRACE_SCOPE("gesvd.solve_tridiag.stedc");
    }
    // (void) on an Event: deliberate. This Queue is in-order, so the next submission
    // is already ordered after this one and the Event carries nothing the caller needs.
    // stedc_dispatch, NOT stedc: gesvd_native_impl calls this function twice over
    // the SAME batch items (the right tridiagonal, then the left one when U is
    // wanted and the matrix is tall or rank-deficient), and `stedc` clears the span
    // it is handed. The one clear is in gesvd_native_impl. steqr_cta above does not
    // clear either. See src/ops/syev/stedc/stedc_internal.hh.
    (void)stedc_dispatch<B, Real>(ctx,
                diag,
                offdiag,
                evals,
                ws,
                JobType::EigenVectors,
                gesvd_blocked_stedc_params<Real>(),
                dense_out,
                info);

    if (jobz == JobType::EigenVectors) {
        BATCHLAS_KERNEL_TRACE_SCOPE("gesvd.solve_tridiag.restore_signs");
        ctx->submit([&](sycl::handler& h) {
            auto Z = dense_out.kernel_view();
            auto S = sign_view;
            const int32_t n = static_cast<int32_t>(dense_out.rows());
            const int32_t batch = static_cast<int32_t>(dense_out.batch_size());
            const int64_t total = static_cast<int64_t>(batch) * n * n;
            batchlas::impl::parallel_for(h, sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> tid) {
                const int64_t idx = static_cast<int64_t>(tid[0]);
                const int32_t b = static_cast<int32_t>(idx / (static_cast<int64_t>(n) * n));
                const int64_t rem = idx - static_cast<int64_t>(b) * n * n;
                const int32_t row = static_cast<int32_t>(rem % n);
                const int32_t col = static_cast<int32_t>(rem / n);
                device::dgmm<Side::Left>(device::ElemAt<true>{row, col}, device::item(S, b, n), device::item(Z, b, n, n));
            });
        });
    }

    return ctx.get_event();
}

template <typename Real>
void form_right_tridiagonal(Queue& ctx,
                            const VectorView<Real>& bidiag_d,
                            const VectorView<Real>& bidiag_e,
                            const VectorView<Real>& tri_d,
                            const VectorView<Real>& tri_e) {
    const int32_t n = static_cast<int32_t>(bidiag_d.size());
    const int32_t batch = static_cast<int32_t>(bidiag_d.batch_size());

    ctx->submit([&](sycl::handler& h) {
        auto D = bidiag_d;
        auto E = bidiag_e;
        auto TD = tri_d;
        auto TE = tri_e;

        batchlas::impl::parallel_for(h, sycl::range<1>(static_cast<size_t>(std::max<int32_t>(1, n) * batch)), [=](sycl::id<1> tid) {
            const int32_t linear = static_cast<int32_t>(tid[0]);
            const int32_t b = linear / n;
            const int32_t i = linear - b * n;
            device::detail::bdgram<Side::Right>(device::Grid1D<true>{i}, device::item(D, b, n), device::item(E, b, n - 1),
                                      device::item(TD, b, n), device::item(TE, b, n - 1));
        });
    });
}

template <typename Real>
void form_left_tridiagonal(Queue& ctx,
                           const VectorView<Real>& bidiag_d,
                           const VectorView<Real>& bidiag_e,
                           int32_t left_order,
                           const VectorView<Real>& tri_d,
                           const VectorView<Real>& tri_e) {
    const int32_t k = static_cast<int32_t>(bidiag_d.size());
    const int32_t batch = static_cast<int32_t>(bidiag_d.batch_size());

    ctx->submit([&](sycl::handler& h) {
        auto D = bidiag_d;
        auto E = bidiag_e;
        auto TD = tri_d;
        auto TE = tri_e;

        batchlas::impl::parallel_for(h, sycl::range<1>(static_cast<size_t>(std::max<int32_t>(1, left_order) * batch)), [=](sycl::id<1> tid) {
            const int32_t linear = static_cast<int32_t>(tid[0]);
            const int32_t b = linear / left_order;
            const int32_t i = linear - b * left_order;
            device::detail::bdgram<Side::Left>(device::Grid1D<true>{i}, device::item(D, b, k), device::item(E, b, k - 1),
                                     device::item(TD, b, left_order), device::item(TE, b, left_order - 1));
        });
    });
}

template <typename Real>
void finalize_values_only(Queue& ctx,
                          const VectorView<Real>& evals,
                          Span<Real> singular_values) {
    const int32_t n = static_cast<int32_t>(evals.size());
    const int32_t batch = static_cast<int32_t>(evals.batch_size());
    const std::uint8_t* const mask = batchlas::detail::mask_ptr(evals.batch_mask());

    ctx->submit([&](sycl::handler& h) {
        auto Evals = evals;
        Real* s_out = singular_values.data();

        batchlas::impl::parallel_for(h, sycl::range<1>(static_cast<size_t>(n * batch)), [=](sycl::id<1> tid) {
            const int32_t linear = static_cast<int32_t>(tid[0]);
            const int32_t b = linear / n;
            const int32_t tgt = linear - b * n;
            if (mask != nullptr && mask[b] == 0) return;  // I3: s of an inactive item is untouched
            device::map(device::Grid1D<true>{tgt}, device::vec(s_out + static_cast<size_t>(b) * static_cast<size_t>(n), n),
                    [](Real lambda) { return sycl::sqrt(sycl::fmax(lambda, Real(0))); },
                    device::flip(device::item(Evals, b, n)));
        });
    });
}

// Relative to sigma_max, never max(1, sigma_max): an absolute floor calls every value of a
// uniformly tiny matrix zero (the form gesvdj_cta rejected). sigma_max == 0 gives 0, and the
// callers' `<=` / `>` still classify exact zeros.
template <typename Real>
inline Real gesvd_zero_sigma_tol(Real sigma_max) {
    return std::numeric_limits<Real>::epsilon() * sigma_max;
}

template <typename Real>
void build_hermitian_svd_permutation(Queue& ctx,
                                     const VectorView<Real>& eigenvalues,
                                     const VectorView<int32_t>& permutation) {
    const int32_t n = static_cast<int32_t>(eigenvalues.size());
    const int32_t batch = static_cast<int32_t>(eigenvalues.batch_size());

    ctx->submit([&](sycl::handler& h) {
        auto Evals = eigenvalues;
        auto Perm = permutation;
        batchlas::impl::parallel_for(h, sycl::range<1>(static_cast<size_t>(batch)), [=](sycl::id<1> tid) {
            const int32_t b = static_cast<int32_t>(tid[0]);
            for (int32_t i = 0; i < n; ++i) {
                Perm(i, b) = i;
            }

            for (int32_t i = 0; i < n; ++i) {
                int32_t best = i;
                int32_t best_idx = Perm(i, b);
                Real best_abs = sycl::fabs(Evals(best_idx, b));
                Real best_val = Evals(best_idx, b);
                for (int32_t j = i + 1; j < n; ++j) {
                    const int32_t cand_idx = Perm(j, b);
                    const Real cand_val = Evals(cand_idx, b);
                    const Real cand_abs = sycl::fabs(cand_val);
                    if (cand_abs > best_abs || (cand_abs == best_abs && cand_val > best_val)) {
                        best = j;
                        best_idx = cand_idx;
                        best_abs = cand_abs;
                        best_val = cand_val;
                    }
                }
                const int32_t tmp = Perm(i, b);
                Perm(i, b) = Perm(best, b);
                Perm(best, b) = tmp;
            }
        });
    });
}

template <typename Real>
void finalize_hermitian_values(Queue& ctx,
                               const VectorView<Real>& eigenvalues,
                               const VectorView<int32_t>& permutation,
                               Span<Real> singular_values) {
    const int32_t n = static_cast<int32_t>(eigenvalues.size());
    const int32_t batch = static_cast<int32_t>(eigenvalues.batch_size());
    const std::uint8_t* const mask = batchlas::detail::mask_ptr(eigenvalues.batch_mask());

    ctx->submit([&](sycl::handler& h) {
        auto Evals = eigenvalues;
        auto Perm = permutation;
        Real* s_out = singular_values.data();
        batchlas::impl::parallel_for(h, sycl::range<1>(static_cast<size_t>(n * batch)), [=](sycl::id<1> tid) {
            const int32_t linear = static_cast<int32_t>(tid[0]);
            const int32_t b = linear / n;
            const int32_t i = linear - b * n;
            if (mask != nullptr && mask[b] == 0) return;  // I3
            device::map(device::Grid1D<true>{i}, device::vec(s_out + static_cast<size_t>(b) * static_cast<size_t>(n), n),
                    [](Real lambda) { return sycl::fabs(lambda); },
                    device::mapped(device::item(Perm, b, n), [ev = device::item(Evals, b, n)](int src) { return ev(src); }));
        });
    });
}

template <typename Scalar>
void build_hermitian_vectors(Queue& ctx,
                             const MatrixView<Scalar, MatrixFormat::Dense>& eigenvectors,
                             const VectorView<typename base_type<Scalar>::type>& eigenvalues,
                             const VectorView<int32_t>& permutation,
                             const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                             const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                             bool want_u,
                             bool want_vh) {
    using Real = typename base_type<Scalar>::type;

    const int32_t n = static_cast<int32_t>(eigenvectors.rows());
    const int32_t batch = static_cast<int32_t>(eigenvectors.batch_size());
    const std::uint8_t* const mask = batchlas::detail::mask_ptr(eigenvectors.batch_mask());
    auto& u_mut = const_cast<MatrixView<Scalar, MatrixFormat::Dense>&>(u_out);
    auto& vh_mut = const_cast<MatrixView<Scalar, MatrixFormat::Dense>&>(vh_out);

    ctx->submit([&](sycl::handler& h) {
        auto Q = eigenvectors.kernel_view();
        auto Evals = eigenvalues;
        auto Perm = permutation;
        auto U = u_mut.kernel_view();
        auto Vh = vh_mut.kernel_view();
        batchlas::impl::parallel_for(h, sycl::range<1>(static_cast<size_t>(n * batch)), [=](sycl::id<1> tid) {
            const int32_t linear = static_cast<int32_t>(tid[0]);
            const int32_t b = linear / n;
            const int32_t tgt = linear - b * n;
            if (mask != nullptr && mask[b] == 0) return;  // I3
            const int32_t src = Perm(tgt, b);
            const Real lambda = Evals(src, b);
            const Scalar sign = (lambda < Real(0)) ? Scalar(-1) : Scalar(1);
            const auto q = device::col(device::item(Q, b, n, n), src);
            if (want_u) device::copy(device::Thread{}, q, device::col(device::item(U, b, n, n), tgt));
            if (want_vh) {
                device::map(device::Thread{}, device::row(device::item(Vh, b, n, n), tgt),
                        [=](Scalar x) { return sign * device::Arith<Scalar>::conj(x); }, q);
            }
        });
    });
}

// Seed a square matrix with the identity. bdsqr accumulates its Givens
// rotations into whatever it is handed (u <- u*Q, vh <- P^T*vh), so starting
// from I is what makes it return Q and P^T themselves.
template <typename Scalar>
void set_identity(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& m_out) {
    auto& mut = const_cast<MatrixView<Scalar, MatrixFormat::Dense>&>(m_out);
    const int32_t rows = static_cast<int32_t>(m_out.rows());
    const int32_t cols = static_cast<int32_t>(m_out.cols());
    const int32_t batch = static_cast<int32_t>(m_out.batch_size());
    const std::uint8_t* const mask = batchlas::detail::mask_ptr(m_out.batch_mask());
    ctx->submit([&](sycl::handler& h) {
        auto M = mut.kernel_view();
        batchlas::impl::parallel_for(h, sycl::range<2>(static_cast<size_t>(batch),
                                      static_cast<size_t>(rows) * static_cast<size_t>(cols)),
                       [=](sycl::id<2> id) {
            const int32_t b = static_cast<int32_t>(id[0]);
            const int32_t lin = static_cast<int32_t>(id[1]);
            const int32_t c = lin / rows;
            const int32_t r = lin - c * rows;
            if (mask != nullptr && mask[b] == 0) return;  // I3
            // One tag per call: laset(Zero, One) selects between two complex<double> lvalues,
            // which NVPTX copies through the stack (STACK 32).
            const device::ElemAt<true> ex{r, c};
            if (r == c) device::laset(ex, device::One{}, device::One{}, device::item(M, b, rows, cols));
            else device::laset(ex, device::Zero{}, device::Zero{}, device::item(M, b, rows, cols));
        });
    });
}

// dst's leading rows(src) x cols(src) block := src, widened to Scalar; the rest of dst is untouched.
template <typename Scalar>
void expand_real_block(Queue& ctx, const MatrixView<typename base_type<Scalar>::type, MatrixFormat::Dense>& src,
                       const MatrixView<Scalar, MatrixFormat::Dense>& dst) {
    auto& dst_mut = const_cast<MatrixView<Scalar, MatrixFormat::Dense>&>(dst);
    const int32_t rows = static_cast<int32_t>(src.rows());
    const int32_t cols = static_cast<int32_t>(src.cols());
    const std::uint8_t* const mask = batchlas::detail::mask_ptr(dst.batch_mask());
    ctx->submit([&](sycl::handler& h) {
        auto S = src.kernel_view();
        auto D = dst_mut.kernel_view();
        batchlas::impl::parallel_for(h, sycl::range<2>(static_cast<size_t>(src.batch_size()), static_cast<size_t>(rows) * cols),
                       [=](sycl::id<2> id) {
            const int32_t b = static_cast<int32_t>(id[0]);
            if (mask != nullptr && mask[b] == 0) return;  // I3
            const int32_t lin = static_cast<int32_t>(id[1]);
            const int32_t c = lin / rows;
            const int32_t r = lin - c * rows;
            device::lacpy(device::ElemAt<true>{r, c}, device::item(S, b, rows, cols), device::item(D, b, rows, cols));
        });
    });
}

// A := its lower triangle mirrored into the upper (conjugated), in place: syev_blocked's small-n
// sytrd reads both triangles, and the Upper input is already mirrored the other way inside it.
template <typename Scalar>
void mirror_lower_to_upper(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& a) {
    auto& a_mut = const_cast<MatrixView<Scalar, MatrixFormat::Dense>&>(a);
    const int32_t n = static_cast<int32_t>(a.rows());
    const std::uint8_t* const mask = batchlas::detail::mask_ptr(a.batch_mask());
    ctx->submit([&](sycl::handler& h) {
        auto A = a_mut.kernel_view();
        batchlas::impl::parallel_for(h, sycl::range<2>(static_cast<size_t>(a.batch_size()), static_cast<size_t>(n) * n),
                       [=](sycl::id<2> id) {
            const int32_t b = static_cast<int32_t>(id[0]);
            const int32_t lin = static_cast<int32_t>(id[1]);
            const int32_t c = lin / n;
            const int32_t r = lin - c * n;
            if (mask != nullptr && mask[b] == 0) return;  // I3
            // A(c, r) := conj(A(r, c)) for r > c: the item owns the mirrored element (c, r). Herm
            // also zeroes Im(A(r, r)), which the Hermitian syev never reads.
            device::mirror<Uplo::Lower, Transpose::ConjTrans>(device::ElemAt<true>{c, r}, device::item(A, b, n, n));
        });
    });
}

// dst := src^H (src^T for real Scalar, which keeps the existing transpose kernel).
template <typename Scalar>
void adjoint_into(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& src, const MatrixView<Scalar, MatrixFormat::Dense>& dst) {
    if constexpr (!detail::is_complex<Scalar>::value) {
        (void)transpose(ctx, src, dst);
    } else {
        auto& dst_mut = const_cast<MatrixView<Scalar, MatrixFormat::Dense>&>(dst);
        const int32_t rows = static_cast<int32_t>(src.rows());
        const int32_t cols = static_cast<int32_t>(src.cols());
        const std::uint8_t* const mask = batchlas::detail::mask_ptr(dst.batch_mask());
        ctx->submit([&](sycl::handler& h) {
            auto S = src.kernel_view();
            auto D = dst_mut.kernel_view();
            batchlas::impl::parallel_for(h, sycl::range<2>(static_cast<size_t>(src.batch_size()), static_cast<size_t>(rows) * cols),
                           [=](sycl::id<2> id) {
                const int32_t b = static_cast<int32_t>(id[0]);
                const int32_t lin = static_cast<int32_t>(id[1]);
                const int32_t c = lin / rows;
                const int32_t r = lin - c * rows;
                if (mask != nullptr && mask[b] == 0) return;  // I3
                // D(c, r) := conj(S(r, c)): the item owns D's element (c, r).
                device::lacpy<device::Part::Full, Transpose::ConjTrans>(device::ElemAt<true>{c, r}, device::item(S, b, rows, cols),
                                                                device::item(D, b, cols, rows));
            });
        });
    }
}

template <typename Real>
void build_bidiag_vectors(Queue& ctx,
                          const VectorView<Real>& bidiag_d,
                          const VectorView<Real>& bidiag_e,
                          const VectorView<Real>& evals,
                          const MatrixView<Real, MatrixFormat::Dense>& right_vecs,
                          Span<Real> singular_values,
                          const MatrixView<Real, MatrixFormat::Dense>& u_out,
                          const MatrixView<Real, MatrixFormat::Dense>& vh_out,
                          bool want_u,
                          bool want_vh) {
    const int32_t k = static_cast<int32_t>(bidiag_d.size());
    const int32_t batch = static_cast<int32_t>(bidiag_d.batch_size());
    const std::uint8_t* const mask = batchlas::detail::mask_ptr(bidiag_d.batch_mask());
    auto& u_mut = const_cast<MatrixView<Real, MatrixFormat::Dense>&>(u_out);
    auto& vh_mut = const_cast<MatrixView<Real, MatrixFormat::Dense>&>(vh_out);

    if (want_vh) {
        ctx->submit([&](sycl::handler& h) {
            auto V = right_vecs.kernel_view();
            auto Vh = vh_mut.kernel_view();
            batchlas::impl::parallel_for(h, sycl::range<1>(static_cast<size_t>(k * batch)), [=](sycl::id<1> tid) {
                const int32_t linear = static_cast<int32_t>(tid[0]);
                const int32_t b = linear / k;
                const int32_t tgt = linear - b * k;
                if (mask != nullptr && mask[b] == 0) return;  // I3
                const int32_t src = (k - 1) - tgt;
                device::copy(device::Thread{}, device::col(device::item(V, b, k, k), src),
                         device::row(device::item(Vh, b, k, k), tgt));
            });
        });
    }

    if (want_u) {
        const int32_t m = static_cast<int32_t>(u_out.rows());
        const int32_t u_cols = static_cast<int32_t>(u_out.cols());
        ctx->submit([&](sycl::handler& h) {
            auto D = bidiag_d;
            auto E = bidiag_e;
            auto Evals = evals;
            auto V = right_vecs.kernel_view();
            auto U = u_mut.kernel_view();
            (void)singular_values;

            batchlas::impl::parallel_for(h, sycl::range<1>(static_cast<size_t>(u_cols * batch)), [=](sycl::id<1> tid) {
                const int32_t linear = static_cast<int32_t>(tid[0]);
                const int32_t b = linear / u_cols;
                const int32_t tgt = linear - b * u_cols;
                if (mask != nullptr && mask[b] == 0) return;  // I3
                const Real sigma_max = sycl::sqrt(sycl::fmax(Evals(k - 1, b), Real(0)));
                const Real tol_zero = gesvd_zero_sigma_tol(sigma_max);
                const auto ub = device::item(U, b, m, u_cols);
                if (tgt >= k) {
                    device::laset(device::Thread{}, device::Zero{}, device::Zero{}, device::window(ub, 0, tgt, m, 1));
                    return;
                }
                // u_tgt = B v_src / sigma (zero rows past k), or 0 for a sigma at or below tol_zero.
                const int32_t src = (k - 1) - tgt;
                const Real sigma = sycl::sqrt(sycl::fmax(Evals(src, b), Real(0)));
                device::detail::bdmv_div(device::Thread{}, device::item(D, b, k), device::item(E, b, k - 1),
                               device::col(device::item(V, b, k, k), src), sigma, tol_zero, device::col(ub, tgt));
            });
        });
    }
}

// The cross-item host decision: true when any item has a singular value at or below its tolerance.
// A device kernel writes one flag per item, the neutral 0 for an inactive one, so the host fold reads
// no inactive item's singular values (docs/design/masked-batches.md#masked-batches-refusal-policy).
template <typename Real>
bool has_tiny_singular_values(Queue& ctx,
                              int32_t k,
                              int32_t batch,
                              Span<Real> singular_values,
                              Span<int32_t> flags,
                              const std::uint8_t* mask) {
    ctx->submit([&](sycl::handler& h) {
        const Real* s_in = singular_values.data();
        int32_t* f = flags.data();
        batchlas::impl::parallel_for(h, sycl::range<1>(static_cast<size_t>(batch)), [=](sycl::id<1> tid) {
            const int32_t b = static_cast<int32_t>(tid[0]);
            int32_t tiny = 0;
            if (mask == nullptr || mask[b] != 0) {
                const Real* sb = s_in + static_cast<size_t>(b) * static_cast<size_t>(k);
                const Real tol_zero = gesvd_zero_sigma_tol(sb[0]);
                tiny = device::find_first(device::Thread{}, device::vec(sb, k), [&](Real si) { return si <= tol_zero; }) >= 0 ? 1 : 0;
            }
            f[b] = tiny;
        });
    });
    ctx.wait_and_throw();
    return detail::any_nonzero(flags.data(), batch);
}

template <typename Real>
void patch_zero_left_vectors(Queue& ctx,
                             Span<Real> singular_values,
                             int32_t sigma_count,
                             const MatrixView<Real, MatrixFormat::Dense>& left_vecs,
                             const MatrixView<Real, MatrixFormat::Dense>& u_out) {
    const int32_t m = static_cast<int32_t>(left_vecs.rows());
    const int32_t batch = static_cast<int32_t>(left_vecs.batch_size());
    const std::uint8_t* const mask = batchlas::detail::mask_ptr(left_vecs.batch_mask());
    auto& u_mut = const_cast<MatrixView<Real, MatrixFormat::Dense>&>(u_out);

    ctx->submit([&](sycl::handler& h) {
        auto UZero = left_vecs.kernel_view();
        auto U = u_mut.kernel_view();
        const Real* s_in = singular_values.data();

        batchlas::impl::parallel_for(h, sycl::range<1>(static_cast<size_t>(m * batch)), [=](sycl::id<1> tid) {
            const int32_t linear = static_cast<int32_t>(tid[0]);
            const int32_t b = linear / m;
            const int32_t tgt = linear - b * m;
            const int32_t src = (m - 1) - tgt;
            if (mask != nullptr && mask[b] == 0) return;  // I3
            const Real* sb = s_in + static_cast<size_t>(b) * static_cast<size_t>(sigma_count);
            const Real tol_zero = gesvd_zero_sigma_tol(sb[0]);
            if (tgt < sigma_count && sb[tgt] > tol_zero) {
                return;
            }
            device::copy(device::Thread{}, device::col(device::item(UZero, b, m, m), src),
                     device::col(device::item(U, b, m, m), tgt));
        });
    });
}

template <Backend B, typename Scalar>
Event apply_left_backtransform(Queue& ctx,
                               const MatrixView<Scalar, MatrixFormat::Dense>& a,
                               const VectorView<Scalar>& tauq,
                               const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                               GesvdNativeMode mode,
                               const Span<std::byte>& ws) {
    if (mode == GesvdNativeMode::CTA && a.rows() == a.cols() && u_out.rows() == u_out.cols() && u_out.rows() == a.rows()) {
        return ormqx_cta<B, Scalar>(ctx,
                                    a,
                                    tauq,
                                    u_out,
                                    Uplo::Upper,
                                    Side::Left,
                                    Transpose::NoTrans,
                                    static_cast<int32_t>(a.rows()),
                                    ws);
    }

    return ormbr<B, Scalar>(ctx,
                            a,
                            tauq,
                            u_out,
                            'Q',
                            Side::Left,
                            Transpose::NoTrans,
                            ws,
                            tuning::ormqr_block_size_for_n(static_cast<int32_t>(a.rows())));
}

template <Backend B, typename Scalar>
size_t left_backtransform_workspace_size(Queue& ctx,
                                         const MatrixView<Scalar, MatrixFormat::Dense>& a,
                                         const VectorView<Scalar>& tauq,
                                         const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                                         GesvdNativeMode mode) {
    if (mode == GesvdNativeMode::CTA && a.rows() == a.cols() && u_out.rows() == u_out.cols() && u_out.rows() == a.rows()) {
        return 0;
    }

    return ormbr_buffer_size<B, Scalar>(ctx,
                                        a,
                                        tauq,
                                        u_out,
                                        'Q',
                                        Side::Left,
                                        Transpose::NoTrans,
                                        tuning::ormqr_block_size_for_n(static_cast<int32_t>(a.rows())));
}

template <Backend B, typename Scalar>
size_t gesvd_native_buffer_size(Queue& ctx,
                                const MatrixView<Scalar, MatrixFormat::Dense>& a,
                                Span<typename base_type<Scalar>::type> singular_values,
                                const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                                const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                                SvdVectors jobu,
                                SvdVectors jobvh,
                                GesvdNativeMode mode,
                                const char* where);

template <Backend B, typename Scalar>
Event gesvd_native_impl(Queue& ctx,
                        const MatrixView<Scalar, MatrixFormat::Dense>& a_in,
                        Span<typename base_type<Scalar>::type> singular_values,
                        const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                        const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                        SvdVectors jobu,
                        SvdVectors jobvh,
                        const Span<std::byte>& ws,
                        GesvdNativeMode mode,
                        const char* where,
                        Span<int32_t> info) {
    validate_gesvd_dims(a_in, singular_values, u_out, vh_out, jobu, jobvh, where);

    if (!ctx.in_order()) {
        throw batchlas::invalid_argument(std::string(where) + ": requires an in-order Queue");
    }

    // Complex: gebrd reduces to a REAL bidiagonal, so the real bdsdc/bdsqr solve it into real
    // scratch that expand_real_block widens; the normal-equations branch is real-only.
    using Real = typename base_type<Scalar>::type;
    constexpr bool kComplex = detail::is_complex<Scalar>::value;
    {
        const int32_t m = static_cast<int32_t>(a_in.rows());
        const int32_t n = static_cast<int32_t>(a_in.cols());
        const int32_t k = std::min(m, n);
        const int32_t batch = static_cast<int32_t>(a_in.batch_size());
        // A carries the call's mask (the entry adopts it); every view rebuilt from a raw
        // pointer below re-attaches it, so each child and glue kernel skips an inactive item.
        const Span<const std::uint8_t> mask = a_in.batch_mask();
        // The factor on A's longer side always has reflectors to apply, the other one from k = 2 on.
        const bool long_side = (m < n ? jobvh : jobu) != SvdVectors::None;
        const bool short_side = (m < n ? jobu : jobvh) != SvdVectors::None;
        if (mode == GesvdNativeMode::Blocked && (long_side || (short_side && k > 1)))
            wy::require_sub_groups(ctx, where, "gesvd");
        // The one clear for this call. gebrd and both back-transforms are direct,
        // so everything that can fail to converge sits under solve_tridiagonal /
        // bdsdc / bdsqr below, and all of those only raise. See info_span.hh.
        detail::info_clear(ctx, info, batch, mask);
        jobu = canonical_jobu(jobu, m, k);
        jobvh = canonical_jobvh(jobvh, n, k);
        // `!= None`, not `== All`. Keeping the old idiom here is the silent
        // degrade: a Thin request would compute nothing and hand back an
        // untouched U without raising anything.
        const bool want_u = jobu != SvdVectors::None;
        const bool want_vh = jobvh != SvdVectors::None;
        const int32_t u_cols = static_cast<int32_t>(svd_u_cols(jobu, m, k));
        const int32_t vh_rows = static_cast<int32_t>(svd_vh_rows(jobvh, n, k));
        const GesvdStageProfiler profiler{ctx, where, std::max(m, n), batch, gesvd_stage_profile_enabled()};

        if (m < n) {
            Span<std::byte> ws_mut(const_cast<std::byte*>(ws.data()), ws.size());
            BumpAllocator pool(ws_mut);

            auto at_span = pool.allocate<Scalar>(ctx, static_cast<size_t>(n) * static_cast<size_t>(m) * static_cast<size_t>(batch));
            const auto at_view = MatrixView<Scalar, MatrixFormat::Dense>(at_span.data(), n, m, n,
                                                                         static_cast<int64_t>(n) * m, batch)
                                     .with_batch_mask(mask);

            MatrixView<Scalar, MatrixFormat::Dense> ut_view;
            MatrixView<Scalar, MatrixFormat::Dense> vht_view;

            // With m < n we have k == m, so U is never the thin side here --
            // jobu has already canonicalised to All. V^H is: n x n for All,
            // m x n for Thin. Its transposed counterpart ut_view is therefore
            // n x n or n x m, and sizing it n x n unconditionally would
            // reintroduce, in the workspace, exactly the allocation Thin exists
            // to avoid.
            const SvdVectors trans_jobu = jobvh;   // U of A^T <-> V^H of A
            const SvdVectors trans_jobvh = jobu;   // V^H of A^T <-> U of A
            const int32_t ut_cols = static_cast<int32_t>(svd_u_cols(trans_jobu, n, m));

            if (want_vh) {
                auto ut_span = pool.allocate<Scalar>(ctx, static_cast<size_t>(n) * static_cast<size_t>(ut_cols) * static_cast<size_t>(batch));
                ut_view = MatrixView<Scalar, MatrixFormat::Dense>(ut_span.data(), n, ut_cols, n,
                                                                  static_cast<int64_t>(n) * ut_cols, batch)
                              .with_batch_mask(mask);
            } else {
                auto ut_dummy = pool.allocate<Scalar>(ctx, static_cast<size_t>(batch));
                ut_view = MatrixView<Scalar, MatrixFormat::Dense>(ut_dummy.data(), 1, 1, 1, 1, batch);
            }

            if (want_u) {
                auto vht_span = pool.allocate<Scalar>(ctx, static_cast<size_t>(m) * static_cast<size_t>(m) * static_cast<size_t>(batch));
                vht_view = MatrixView<Scalar, MatrixFormat::Dense>(vht_span.data(), m, m, m,
                                                                   static_cast<int64_t>(m) * m, batch)
                               .with_batch_mask(mask);
            } else {
                auto vht_dummy = pool.allocate<Scalar>(ctx, static_cast<size_t>(batch));
                vht_view = MatrixView<Scalar, MatrixFormat::Dense>(vht_dummy.data(), 1, 1, 1, 1, batch);
            }

            // Complex: A^H = U' S V'^H gives A = V' S U'^H, so every transpose here is an adjoint.
            profiler.run("gesvd.transpose_input", [&] {
                adjoint_into<Scalar>(ctx, a_in, at_view);
            });

            // trans_jobu / trans_jobvh are computed above, next to ut_view's
            // extent, so the view and the job it is sized for cannot drift.
            // They propagate the job VALUE rather than collapsing it to
            // All/None, which is what carries Thin into the inner solve.
            const size_t inner_ws_bytes = gesvd_native_buffer_size<B, Scalar>(ctx,
                                                                              at_view,
                                                                              singular_values,
                                                                              ut_view,
                                                                              vht_view,
                                                                              trans_jobu,
                                                                              trans_jobvh,
                                                                              mode,
                                                                              where);
            auto inner_ws = pool.allocate<std::byte>(ctx, inner_ws_bytes);

            profiler.run("gesvd.transpose_solve", [&] {
                (void)gesvd_native_impl<B, Scalar>(ctx,
                                        at_view,
                                        singular_values,
                                        ut_view,
                                        vht_view,
                                        trans_jobu,
                                        trans_jobvh,
                                        inner_ws,
                                        mode,
                                        where,
                                        info);
            });

            if (want_u) {
                profiler.run("gesvd.transpose_u", [&] {
                    adjoint_into<Scalar>(ctx, vht_view, u_out);
                });
            }
            if (want_vh) {
                profiler.run("gesvd.transpose_vh", [&] {
                    adjoint_into<Scalar>(ctx, ut_view, vh_out);
                });
            }

            return ctx.get_event();
        }

        const bool need_vecs = want_u || want_vh;
        const bool tridiag_returns_vectors = (mode == GesvdNativeMode::Blocked) || need_vecs;
        const bool use_blocked_gebrd = gesvd_use_blocked_gebrd(k, mode);
        const int32_t gebrd_block_size = tuning::gebrd_block_size_for_n(k);
        const bool thin_tall_u = want_u && u_cols < m;
        const bool direct_bidiag = kComplex || gesvd_direct_bidiag(thin_tall_u);
        // Only a FULL U needs order-m tridiagonal buffers; a thin U cannot reach
        // the normal-equations branch, so they shrink to k (else the m x m cost
        // of a 10000 x 32 problem just moves into the workspace).
        const int32_t max_order = (want_u && u_cols == m) ? std::max(m, k) : k;

        auto& a = const_cast<MatrixView<Scalar, MatrixFormat::Dense>&>(a_in);
        Span<std::byte> ws_mut(const_cast<std::byte*>(ws.data()), ws.size());
        BumpAllocator pool(ws_mut);

        auto d_span = pool.allocate<Real>(ctx, static_cast<size_t>(k) * static_cast<size_t>(batch));
        auto e_span = pool.allocate<Real>(ctx, static_cast<size_t>(std::max(0, k - 1)) * static_cast<size_t>(batch));
        auto tauq_span = pool.allocate<Scalar>(ctx, static_cast<size_t>(k) * static_cast<size_t>(batch));
        auto taup_span = pool.allocate<Scalar>(ctx, static_cast<size_t>(k) * static_cast<size_t>(batch));
        auto tri_d_span = pool.allocate<Scalar>(ctx, static_cast<size_t>(max_order) * static_cast<size_t>(batch));
        auto tri_e_span = pool.allocate<Scalar>(ctx, static_cast<size_t>(std::max(0, max_order - 1)) * static_cast<size_t>(batch));
        auto evals_span = pool.allocate<Scalar>(ctx, static_cast<size_t>(max_order) * static_cast<size_t>(batch));
        auto sign_span = pool.allocate<Scalar>(ctx, static_cast<size_t>(max_order) * static_cast<size_t>(batch));

        const auto d_view = VectorView<Real>(d_span, k, batch, 1, k).with_batch_mask(mask);
        const auto e_view = VectorView<Real>(e_span, std::max(0, k - 1), batch, 1, std::max(1, k - 1)).with_batch_mask(mask);
        const auto tauq_view = VectorView<Scalar>(tauq_span, k, batch, 1, k).with_batch_mask(mask);
        const auto taup_view = VectorView<Scalar>(taup_span, k, batch, 1, k).with_batch_mask(mask);
        const auto tri_d_right = VectorView<Scalar>(tri_d_span, k, batch, 1, max_order).with_batch_mask(mask);
        const auto tri_e_right =
            VectorView<Scalar>(tri_e_span, std::max(0, k - 1), batch, 1,
                               std::max(1, max_order - 1)).with_batch_mask(mask);
        const auto evals_right = VectorView<Scalar>(evals_span, k, batch, 1, max_order).with_batch_mask(mask);
        const auto sign_right = VectorView<Scalar>(sign_span, k, batch, 1, max_order).with_batch_mask(mask);

        MatrixView<Scalar, MatrixFormat::Dense> vecs_view;
        // Not needed on a direct bidiagonal solve (bdsdc/bdsqr): those write
        // straight into u_out / vh_out, with no intermediate k x k matrix.
        if (tridiag_returns_vectors && !direct_bidiag) {
            auto vecs_span = pool.allocate<Scalar>(ctx, static_cast<size_t>(k) * static_cast<size_t>(k) * static_cast<size_t>(batch));
            vecs_view = MatrixView<Scalar, MatrixFormat::Dense>(vecs_span.data(), k, k, k, static_cast<int64_t>(k) * k, batch)
                            .with_batch_mask(mask);
        }

        const JobType tridiag_job = tridiag_returns_vectors ? JobType::EigenVectors : JobType::NoEigenVectors;
        // A direct bidiagonal solve touches neither the tridiagonal eigensolver
        // nor its buffers (at n=512 the largest allocation here), so skip them.
        // The sizing function is an upper bound covering both shapes.
        Span<std::byte> solver_ws;
        if constexpr (!kComplex) if (!direct_bidiag) {
            size_t solver_ws_bytes = gesvd_solver_workspace_size<B, Scalar>(ctx, k, batch, tridiag_job, mode);
            if (want_u) {
                solver_ws_bytes = std::max(solver_ws_bytes,
                                           gesvd_solver_workspace_size<B, Scalar>(ctx, m, batch, JobType::EigenVectors, mode));
            }
            solver_ws = pool.allocate<std::byte>(ctx, solver_ws_bytes);
        }
        Span<std::byte> gebrd_ws;
        if (use_blocked_gebrd) {
            const size_t gebrd_ws_bytes = gebrd_blocked_buffer_size<B, Scalar>(ctx, a, d_view, e_view, tauq_view, taup_view, gebrd_block_size);
            gebrd_ws = pool.allocate<std::byte>(ctx, gebrd_ws_bytes);
        }

        profiler.run("gesvd.gebrd", [&] {
            if constexpr (B == Backend::NETLIB) {
                (void)gebrd_unblocked<B, Scalar>(ctx, a, d_view, e_view, tauq_view, taup_view);
            } else if (mode == GesvdNativeMode::CTA && m == n) {
                (void)gebrd_cta<B, Scalar>(ctx, a, d_view, e_view, tauq_view, taup_view);
            } else if (use_blocked_gebrd) {
                (void)gebrd_blocked<B, Scalar>(ctx, a, d_view, e_view, tauq_view, taup_view, gebrd_ws,
                                               gebrd_block_size);
            } else {
                (void)gebrd_unblocked<B, Scalar>(ctx, a, d_view, e_view, tauq_view, taup_view);
            }
        });

        // ---- Bidiagonal SVD ----
        // Direct solve on B itself; the else branch (BATCHLAS_GESVD_BIDIAG=normal)
        // forms B^T B and squares kappa.
        // evidence: docs/perf/gesvd.md#gesvd-defect-a-the-normal-equations-square-kappa
        // Direct solvers write only the leading k x k of U and V^H; U's columns
        // k..m-1 are seeded to I and completed by the back-transform, since
        // A = (Q_B Q) S (P^T P_B^H) is exactly ormbr 'Q' left and 'P' right.
        if (direct_bidiag) {
            const bool use_bdsdc = gesvd_bidiag_solver() == GesvdBidiagSolver::Bdsdc;
            const size_t bidiag_ws_bytes =
                use_bdsdc ? bdsdc_buffer_size<B, Real>(ctx, d_view, e_view, singular_values, need_vecs)
                          : bdsqr_buffer_size<Real>(ctx, d_view, e_view, singular_values);
            auto bidiag_ws = pool.allocate<std::byte>(ctx, bidiag_ws_bytes);

            if (!need_vecs) {
                profiler.run("gesvd.bidiag_values", [&] {
                    if (use_bdsdc) {
                        (void)bdsdc<B, Real>(ctx, d_view, e_view, singular_values, bidiag_ws, /*sort_desc=*/true, info);
                    } else {
                        (void)bdsqr<B, Real>(ctx, d_view, e_view, singular_values, bidiag_ws, /*sort_desc=*/true, info);
                    }
                });
                return ctx.get_event();
            }

            if (want_u) {
                profiler.run("gesvd.bidiag.seed_u", [&] { set_identity<Scalar>(ctx, u_out); });
            }
            if (want_vh) {
                profiler.run("gesvd.bidiag.seed_vh", [&] { set_identity<Scalar>(ctx, vh_out); });
            }

            using RMV = MatrixView<Real, MatrixFormat::Dense>;
            RMV u_sub = RMV(nullptr, 0, 0, 1, 1, batch).with_batch_mask(mask);
            RMV vh_sub = RMV(nullptr, 0, 0, 1, 1, batch).with_batch_mask(mask);
            if constexpr (kComplex) {
                const auto kk = static_cast<int64_t>(k) * k;
                if (want_u) {
                    u_sub = RMV(pool.allocate<Real>(ctx, static_cast<size_t>(kk) * batch).data(), k, k, k, kk, batch)
                                .with_batch_mask(mask);
                    set_identity<Real>(ctx, u_sub);
                }
                if (want_vh) {
                    vh_sub = RMV(pool.allocate<Real>(ctx, static_cast<size_t>(kk) * batch).data(), k, k, k, kk, batch)
                                 .with_batch_mask(mask);
                    set_identity<Real>(ctx, vh_sub);
                }
            } else {
                if (want_u) u_sub = RMV(u_out.data_ptr(), m, k, u_out.ld(), u_out.stride(), batch).with_batch_mask(mask);
                if (want_vh) vh_sub = RMV(vh_out.data_ptr(), k, n, vh_out.ld(), vh_out.stride(), batch).with_batch_mask(mask);
            }

            profiler.run("gesvd.bidiag_vectors", [&] {
                if (use_bdsdc) {
                    (void)bdsdc<B, Real>(ctx, d_view, e_view, singular_values, bidiag_ws, u_sub, vh_sub, /*sort_desc=*/true, info);
                } else {
                    (void)bdsqr<B, Real>(ctx, d_view, e_view, singular_values, bidiag_ws, u_sub, vh_sub, /*sort_desc=*/true, info);
                }
            });
            if constexpr (kComplex) {
                if (want_u) expand_real_block<Scalar>(ctx, u_sub, u_out);
                if (want_vh) expand_real_block<Scalar>(ctx, vh_sub, vh_out);
            }
        } else if constexpr (!kComplex) {

        profiler.run("gesvd.form_right_tridiag", [&] {
            form_right_tridiagonal(ctx, d_view, e_view, tri_d_right, tri_e_right);
        });
        profiler.run("gesvd.solve_right_tridiag", [&] {
            (void)solve_tridiagonal<B, Scalar>(ctx,
                                    tri_d_right,
                                    tri_e_right,
                                    evals_right,
                                    vecs_view,
                                    sign_right,
                                    tridiag_job,
                                    mode,
                                    solver_ws,
                                    info);
        });

        if (!need_vecs) {
            profiler.run("gesvd.finalize_values", [&] {
                finalize_values_only(ctx, evals_right, singular_values);
            });
            return ctx.get_event();
        }

        profiler.run("gesvd.finalize_values", [&] {
            finalize_values_only(ctx, evals_right, singular_values);
        });
        profiler.run("gesvd.build_bidiag_vectors", [&] {
            build_bidiag_vectors(ctx, d_view, e_view, evals_right, vecs_view, singular_values, u_out, vh_out, want_u, want_vh);
        });

        const auto tiny_flags = want_u ? pool.allocate<int32_t>(ctx, static_cast<size_t>(batch)) : Span<int32_t>{};
        if (want_u && (m > k || has_tiny_singular_values(ctx, k, batch, singular_values, tiny_flags,
                                                         batchlas::detail::mask_ptr(mask)))) {
            const auto tri_d_left = VectorView<Scalar>(tri_d_span, m, batch, 1, max_order).with_batch_mask(mask);
            const auto tri_e_left =
                VectorView<Scalar>(tri_e_span, std::max(0, m - 1), batch, 1, std::max(1, max_order - 1)).with_batch_mask(mask);
            const auto evals_left = VectorView<Scalar>(evals_span, m, batch, 1, max_order).with_batch_mask(mask);
            const auto sign_left = VectorView<Scalar>(sign_span, m, batch, 1, max_order).with_batch_mask(mask);
            auto left_vecs_span = pool.allocate<Scalar>(ctx, static_cast<size_t>(m) * static_cast<size_t>(m) * static_cast<size_t>(batch));
            const auto left_vecs = MatrixView<Scalar, MatrixFormat::Dense>(left_vecs_span.data(), m, m, m,
                                                                           static_cast<int64_t>(m) * m, batch)
                                       .with_batch_mask(mask);

            profiler.run("gesvd.form_left_tridiag", [&] {
                form_left_tridiagonal(ctx, d_view, e_view, m, tri_d_left, tri_e_left);
            });
            profiler.run("gesvd.solve_left_tridiag", [&] {
                // Same items as the right solve above, hence stedc_dispatch inside
                // rather than stedc: this second call must accumulate, not clear.
                (void)solve_tridiagonal<B, Scalar>(ctx,
                                        tri_d_left,
                                        tri_e_left,
                                        evals_left,
                                        left_vecs,
                                        sign_left,
                                        JobType::EigenVectors,
                                        mode,
                                        solver_ws,
                                        info);
            });
            profiler.run("gesvd.patch_zero_left_vectors", [&] {
                patch_zero_left_vectors(ctx, singular_values, k, left_vecs, u_out);
            });
        }

        }

        if (want_u) {
            const size_t left_ws_bytes = left_backtransform_workspace_size<B, Scalar>(ctx, a, tauq_view, u_out, mode);
            auto left_ws = pool.allocate<std::byte>(ctx, left_ws_bytes);
            profiler.run("gesvd.apply_left_backtransform", [&] {
                (void)apply_left_backtransform<B, Scalar>(ctx, a, tauq_view, u_out, mode, left_ws);
            });
        }

        if (want_vh) {
            const int32_t p_block_size = tuning::ormqr_block_size_for_n(n);
            const size_t p_ws_bytes = ormbr_buffer_size<B, Scalar>(ctx,
                                                                   a,
                                                                   taup_view,
                                                                   vh_out,
                                                                   'P',
                                                                   Side::Right,
                                                                   Transpose::ConjTrans,
                                        p_block_size);
            auto p_ws = pool.allocate<std::byte>(ctx, p_ws_bytes);
            profiler.run("gesvd.apply_right_backtransform", [&] {
                (void)ormbr<B, Scalar>(ctx, a, taup_view, vh_out, 'P', Side::Right, Transpose::ConjTrans, p_ws, p_block_size);
            });
        }

        return ctx.get_event();
    }
}

template <Backend B, typename Scalar>
Event gesvd_native_hermitian_impl(Queue& ctx,
                                  const MatrixView<Scalar, MatrixFormat::Dense>& a_in,
                                  Span<typename base_type<Scalar>::type> singular_values,
                                  const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                                  const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                                  SvdVectors jobu,
                                  SvdVectors jobvh,
                                  const Span<std::byte>& ws,
                                  GesvdNativeMode mode,
                                  Uplo hermitian_uplo,
                                  const char* where,
                                  Span<int32_t> info) {
    using Real = typename base_type<Scalar>::type;

    if (a_in.rows() != a_in.cols()) {
        throw batchlas::invalid_argument(std::string(where) + ": Hermitian path requires square matrices");
    }
    validate_gesvd_dims(a_in, singular_values, u_out, vh_out, jobu, jobvh, where);

    if (!ctx.in_order()) {
        throw batchlas::invalid_argument(std::string(where) + ": requires an in-order Queue");
    }
    if (hermitian_uplo != Uplo::Lower && hermitian_uplo != Uplo::Upper) {
        throw batchlas::invalid_argument(std::string(where) + ": invalid Hermitian triangle selector");
    }

    const int32_t n = static_cast<int32_t>(a_in.rows());
    const int32_t batch = static_cast<int32_t>(a_in.batch_size());
    const bool want_u = jobu == SvdVectors::All;
    const bool want_vh = jobvh == SvdVectors::All;
    const bool need_vecs = want_u || want_vh;
    const GesvdStageProfiler profiler{ctx, where, n, batch, gesvd_stage_profile_enabled()};
    if (mode == GesvdNativeMode::Blocked && need_vecs && n > 1) wy::require_sub_groups(ctx, where, "gesvd");

    auto& a = const_cast<MatrixView<Scalar, MatrixFormat::Dense>&>(a_in);
    Span<std::byte> ws_mut(const_cast<std::byte*>(ws.data()), ws.size());
    BumpAllocator pool(ws_mut);

    auto eigvals_span = pool.allocate<Real>(ctx, static_cast<size_t>(n) * static_cast<size_t>(batch));
    auto perm_span = pool.allocate<int32_t>(ctx, static_cast<size_t>(n) * static_cast<size_t>(batch));
    // A carries the call's mask (the entry adopts it); the scratch views re-attach it.
    const auto eigvals_view = VectorView<Real>(eigvals_span, n, batch, 1, n).with_batch_mask(a_in.batch_mask());
    const auto perm_view = VectorView<int32_t>(perm_span, n, batch, 1, n).with_batch_mask(a_in.batch_mask());

    const JobType jobz = need_vecs ? JobType::EigenVectors : JobType::NoEigenVectors;
    const size_t syev_ws_bytes = (mode == GesvdNativeMode::CTA)
        ? syev_cta_buffer_size<B, Scalar>(ctx, a, jobz)
        : syev_blocked_buffer_size<B, Scalar>(ctx, a, jobz, hermitian_uplo);
    auto syev_ws = pool.allocate<std::byte>(ctx, syev_ws_bytes);

    profiler.run("gesvd.hermitian.syev", [&] {
        // The Hermitian path is one eigen-decomposition plus a sort and a sign
        // fix-up, so its whole convergence story is this single call; both arms
        // clear `info` themselves (via steqr / stedc).
        if (mode == GesvdNativeMode::CTA) {
            (void)syev_cta<B, Scalar>(ctx, a, eigvals_span, jobz, hermitian_uplo, syev_ws,
                                      SteqrParams<Scalar>(), /*cta_wg_size_multiplier=*/1, info);
        } else {
            if (hermitian_uplo == Uplo::Lower) mirror_lower_to_upper<Scalar>(ctx, a);
            (void)syev_blocked<B, Scalar>(ctx, a, eigvals_span, jobz, hermitian_uplo, syev_ws,
                                          StedcParams<Real>(), info);
        }
    });
    profiler.run("gesvd.hermitian.sort", [&] {
        build_hermitian_svd_permutation(ctx, eigvals_view, perm_view);
    });
    profiler.run("gesvd.hermitian.values", [&] {
        finalize_hermitian_values(ctx, eigvals_view, perm_view, singular_values);
    });

    if (need_vecs) {
        profiler.run("gesvd.hermitian.vectors", [&] {
            build_hermitian_vectors(ctx, a, eigvals_view, perm_view, u_out, vh_out, want_u, want_vh);
        });
    }

    return ctx.get_event();
}

template <Backend B, typename Scalar>
size_t gesvd_native_buffer_size(Queue& ctx,
                                const MatrixView<Scalar, MatrixFormat::Dense>& a,
                                Span<typename base_type<Scalar>::type> singular_values,
                                const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                                const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                                SvdVectors jobu,
                                SvdVectors jobvh,
                                GesvdNativeMode mode,
                                const char* where) {
    validate_gesvd_dims(a, singular_values, u_out, vh_out, jobu, jobvh, where);

    using Real = typename base_type<Scalar>::type;
    constexpr bool kComplex = detail::is_complex<Scalar>::value;
    {
        const size_t m = static_cast<size_t>(a.rows());
        const size_t n = static_cast<size_t>(a.cols());
        const size_t k = std::min(m, n);
        const size_t batch = static_cast<size_t>(a.batch_size());
        // Every line below must mirror gesvd_native_impl exactly. The two are
        // separate functions over the same decisions, and a divergence is a
        // silent workspace overrun rather than a compile error.
        jobu = canonical_jobu(jobu, static_cast<int64_t>(m), static_cast<int64_t>(k));
        jobvh = canonical_jobvh(jobvh, static_cast<int64_t>(n), static_cast<int64_t>(k));
        const bool want_u = jobu != SvdVectors::None;
        const bool want_vh = jobvh != SvdVectors::None;
        const size_t u_cols = static_cast<size_t>(svd_u_cols(jobu, static_cast<int64_t>(m), static_cast<int64_t>(k)));
        if (m < n) {
            const SvdVectors trans_jobu = jobvh;
            const SvdVectors trans_jobvh = jobu;
            const size_t ut_cols = static_cast<size_t>(
                svd_u_cols(trans_jobu, static_cast<int64_t>(n), static_cast<int64_t>(m)));

            MatrixView<Scalar, MatrixFormat::Dense> ut_view(nullptr,
                                                            static_cast<int64_t>(n),
                                                            want_vh ? static_cast<int64_t>(ut_cols) : 1,
                                                            static_cast<int64_t>(n),
                                                            static_cast<int64_t>(n) * static_cast<int64_t>(std::max<size_t>(1, ut_cols)),
                                                            static_cast<int64_t>(batch));
            // m < n means k == m, so the transposed problem's V^H (which is A's
            // U) is m x m either way -- Thin never shrinks it.
            MatrixView<Scalar, MatrixFormat::Dense> vht_view(nullptr,
                                                             trans_jobvh != SvdVectors::None ? static_cast<int64_t>(m) : 1,
                                                             trans_jobvh != SvdVectors::None ? static_cast<int64_t>(m) : 1,
                                                             trans_jobvh != SvdVectors::None ? static_cast<int64_t>(m) : 1,
                                                             static_cast<int64_t>(std::max<size_t>(1, m)) * static_cast<int64_t>(std::max<size_t>(1, m)),
                                                             static_cast<int64_t>(batch));

            size_t bytes = 0;
            bytes += BumpAllocator::allocation_size<Scalar>(ctx, n * m * batch);
            if (want_vh) {
                bytes += BumpAllocator::allocation_size<Scalar>(ctx, n * ut_cols * batch);
            } else {
                bytes += BumpAllocator::allocation_size<Scalar>(ctx, batch);
            }
            if (want_u) {
                bytes += BumpAllocator::allocation_size<Scalar>(ctx, m * m * batch);
            } else {
                bytes += BumpAllocator::allocation_size<Scalar>(ctx, batch);
            }
            bytes += BumpAllocator::allocation_size<std::byte>(ctx,
                gesvd_native_buffer_size<B, Scalar>(ctx,
                                                    MatrixView<Scalar, MatrixFormat::Dense>(nullptr,
                                                                                            static_cast<int64_t>(n),
                                                                                            static_cast<int64_t>(m),
                                                                                            static_cast<int64_t>(n),
                                                                                            static_cast<int64_t>(n) * static_cast<int64_t>(m),
                                                                                            static_cast<int64_t>(batch)),
                                                    singular_values,
                                                    ut_view,
                                                    vht_view,
                                                    trans_jobu,
                                                    trans_jobvh,
                                                    mode,
                                                    where));
            return bytes;
        }

        const bool need_vecs = want_u || want_vh;
        const bool tridiag_returns_vectors = (mode == GesvdNativeMode::Blocked) || need_vecs;

        size_t bytes = 0;
        // Mirrors gesvd_native_impl: thin tall U forces the direct bidiagonal
        // solve, which makes the order-m buffers unreachable.
        const bool thin_tall_u = want_u && u_cols < m;
        const bool direct_bidiag = kComplex || gesvd_direct_bidiag(thin_tall_u);
        const size_t max_order = (want_u && u_cols == m) ? std::max(m, k) : k;
        bytes += BumpAllocator::allocation_size<Real>(ctx, k * batch);                             // d
        bytes += BumpAllocator::allocation_size<Real>(ctx, (k > 0 ? k - 1 : 0) * batch);          // e
        bytes += BumpAllocator::allocation_size<Scalar>(ctx, k * batch);                                // tauq
        bytes += BumpAllocator::allocation_size<Scalar>(ctx, k * batch);                                // taup
        bytes += BumpAllocator::allocation_size<Scalar>(ctx, max_order * batch);                        // tri_d
        bytes += BumpAllocator::allocation_size<Scalar>(ctx, (max_order > 0 ? max_order - 1 : 0) * batch); // tri_e
        bytes += BumpAllocator::allocation_size<Scalar>(ctx, max_order * batch);                        // evals
        bytes += BumpAllocator::allocation_size<Scalar>(ctx, max_order * batch);                        // sign_view
        const int32_t k_i32 = static_cast<int32_t>(k);
        const int32_t m_i32 = static_cast<int32_t>(m);
        const bool use_blocked_gebrd = gesvd_use_blocked_gebrd(k_i32, mode);
        const int32_t gebrd_block_size = tuning::gebrd_block_size_for_n(k_i32);

        // Mirror the run path's branch exactly. A direct solve needs the
        // bidiagonal solver's own workspace instead; for bdsdc (2k x 2k vectors
        // plus stedc at order 2k) it dominates, and only this branch keeps
        // buffer_size an upper bound.
        if (direct_bidiag) {
            VectorView<Real> d_dummy(nullptr, k_i32, static_cast<int32_t>(batch), 1, k_i32);
            const int32_t e_size = static_cast<int32_t>(k > 0 ? k - 1 : 0);
            VectorView<Real> e_dummy(nullptr, e_size, static_cast<int32_t>(batch), 1, std::max<int32_t>(1, e_size));
            const size_t bidiag_bytes =
                (gesvd_bidiag_solver() == GesvdBidiagSolver::Bdsdc)
                    ? bdsdc_buffer_size<B, Real>(ctx, d_dummy, e_dummy, singular_values, need_vecs)
                    : bdsqr_buffer_size<Real>(ctx, d_dummy, e_dummy, singular_values);
            bytes += BumpAllocator::allocation_size<std::byte>(ctx, bidiag_bytes);
            if constexpr (kComplex) {  // the real k x k U_B / V_B^T scratch
                if (want_u) bytes += BumpAllocator::allocation_size<Real>(ctx, k * k * batch);
                if (want_vh) bytes += BumpAllocator::allocation_size<Real>(ctx, k * k * batch);
            }
        } else if constexpr (!kComplex) {
            if (tridiag_returns_vectors) {
                bytes += BumpAllocator::allocation_size<Scalar>(ctx, k * k * batch);          // right singular vectors
            }
            size_t solver_bytes = gesvd_solver_workspace_size<B, Scalar>(ctx,
                                                                         k_i32,
                                                                         static_cast<int32_t>(batch),
                                                                         tridiag_returns_vectors ? JobType::EigenVectors : JobType::NoEigenVectors,
                                                                         mode);
            if (want_u) {
                solver_bytes = std::max(solver_bytes,
                                        gesvd_solver_workspace_size<B, Scalar>(ctx,
                                                                               m_i32,
                                                                               static_cast<int32_t>(batch),
                                                                               JobType::EigenVectors,
                                                                               mode));
                bytes += BumpAllocator::allocation_size<int32_t>(ctx, batch);            // tiny-value flags
                bytes += BumpAllocator::allocation_size<Scalar>(ctx, m * m * batch);          // left nullspace vectors
            }
            bytes += BumpAllocator::allocation_size<std::byte>(ctx, solver_bytes);
        }
        if (use_blocked_gebrd) {
            VectorView<Real> d_dummy(nullptr, static_cast<int32_t>(k), static_cast<int32_t>(batch), 1, static_cast<int32_t>(k));
            const int32_t e_size = static_cast<int32_t>(k > 0 ? k - 1 : 0);
            const int32_t e_stride = std::max<int32_t>(1, e_size);
            VectorView<Real> e_dummy(nullptr, e_size, static_cast<int32_t>(batch), 1, e_stride);
            VectorView<Scalar> tauq_dummy(nullptr, static_cast<int32_t>(k), static_cast<int32_t>(batch), 1, static_cast<int32_t>(k));
            VectorView<Scalar> taup_dummy(nullptr, static_cast<int32_t>(k), static_cast<int32_t>(batch), 1, static_cast<int32_t>(k));
            bytes += BumpAllocator::allocation_size<std::byte>(ctx,
                gebrd_blocked_buffer_size<B, Scalar>(ctx, a, d_dummy, e_dummy, tauq_dummy, taup_dummy, gebrd_block_size));
        }

        if (want_u) {
            VectorView<Scalar> tauq_dummy(nullptr, static_cast<int32_t>(k), static_cast<int32_t>(batch), 1, static_cast<int32_t>(k));
            bytes += BumpAllocator::allocation_size<std::byte>(ctx,
                left_backtransform_workspace_size<B, Scalar>(ctx, a, tauq_dummy, u_out, mode));
        }

        if (want_vh) {
            VectorView<Scalar> taup_dummy(nullptr, static_cast<int32_t>(k), static_cast<int32_t>(batch), 1, static_cast<int32_t>(k));
            bytes += BumpAllocator::allocation_size<std::byte>(ctx,
                ormbr_buffer_size<B, Scalar>(ctx,
                                             a,
                                             taup_dummy,
                                             vh_out,
                                             'P',
                                             Side::Right,
                                             Transpose::ConjTrans,
                                             tuning::ormqr_block_size_for_n(static_cast<int32_t>(n))));
        }

        return bytes;
    }
}

template <Backend B, typename Scalar>
size_t gesvd_native_hermitian_buffer_size(Queue& ctx,
                                          const MatrixView<Scalar, MatrixFormat::Dense>& a,
                                          Span<typename base_type<Scalar>::type> singular_values,
                                          const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                                          const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                                          SvdVectors jobu,
                                          SvdVectors jobvh,
                                          GesvdNativeMode mode,
                                          Uplo hermitian_uplo,
                                          const char* where) {
    if (a.rows() != a.cols()) {
        throw batchlas::invalid_argument(std::string(where) + ": Hermitian path requires square matrices");
    }
    validate_gesvd_dims(a, singular_values, u_out, vh_out, jobu, jobvh, where);
    if (hermitian_uplo != Uplo::Lower && hermitian_uplo != Uplo::Upper) {
        throw batchlas::invalid_argument(std::string(where) + ": invalid Hermitian triangle selector");
    }

    const size_t n = static_cast<size_t>(a.rows());
    const size_t batch = static_cast<size_t>(a.batch_size());
    const bool need_vecs = jobu == SvdVectors::All || jobvh == SvdVectors::All;
    const JobType jobz = need_vecs ? JobType::EigenVectors : JobType::NoEigenVectors;

    size_t bytes = 0;
    bytes += BumpAllocator::allocation_size<typename base_type<Scalar>::type>(ctx, n * batch);
    bytes += BumpAllocator::allocation_size<int32_t>(ctx, n * batch);
    bytes += BumpAllocator::allocation_size<std::byte>(ctx,
        mode == GesvdNativeMode::CTA
            ? syev_cta_buffer_size<B, Scalar>(ctx, a, jobz)
            : syev_blocked_buffer_size<B, Scalar>(ctx, a, jobz, hermitian_uplo));
    return bytes;
}

// v with the call's mask, when it is a wanted factor: an unwanted one is never read and may have any batch.
template <typename Scalar>
MatrixView<Scalar, MatrixFormat::Dense> with_call_mask(const MatrixView<Scalar, MatrixFormat::Dense>& v,
                                                       Span<const std::uint8_t> mask, bool wanted) {
    return mask.empty() || !wanted ? v : v.with_batch_mask(mask);
}

// Items per pass of the general blocked path: gebrd, bdsdc and both ormbr hand A, U and V^H
// between kernels through L2, and the children size and route at this batch. An item is A
// plus the factors it asks for. The query and the call must agree, so both use it.
// evidence: docs/perf/gesvd.md#gesvd-l2-batch-chunking
template <typename Scalar>
int gesvd_blocked_chunk(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& a, SvdVectors jobu,
                        SvdVectors jobvh) {
    const int batch = static_cast<int>(a.batch_size());
    const auto dev = ctx.device();
    // Every type and device: ormbr's pack kernels put the batch in grid z.
    if constexpr (detail::is_complex<Scalar>::value) return select::grid_capped_chunk(ctx, batch, batch);
    if (dev.type != DeviceType::GPU) return select::grid_capped_chunk(ctx, batch, batch);
    const int64_t m = a.rows(), n = a.cols(), k = std::min(m, n);
    jobu = canonical_jobu(jobu, m, k);
    jobvh = canonical_jobvh(jobvh, n, k);
    const int64_t elems = m * n + (jobu != SvdVectors::None ? m * svd_u_cols(jobu, m, k) : 0) +
                          (jobvh != SvdVectors::None ? svd_vh_rows(jobvh, n, k) * n : 0);
    return select::grid_capped_chunk(ctx, static_cast<int>(tuning::blocked_chunk_items(
        batch, elems * static_cast<int64_t>(sizeof(Scalar)),
        static_cast<int64_t>(dev.get_property(DeviceProperty::GLOBAL_MEM_CACHE_SIZE)),
        static_cast<int64_t>(dev.get_property(DeviceProperty::MAX_COMPUTE_UNITS)),
        tuning::GESVD_BLOCKED_L2_CHUNK_PERCENT)), batch);
}

}  // namespace

template <Backend B, typename Scalar>
Event gesvd_blocked(Queue& ctx,
                    const MatrixView<Scalar, MatrixFormat::Dense>& a_in,
                    Span<typename base_type<Scalar>::type> singular_values,
                    const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                    const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                    SvdVectors jobu,
                    SvdVectors jobvh,
                    const Span<std::byte>& ws,
                    Span<int32_t> info) {
    const int64_t k = std::min(a_in.rows(), a_in.cols());
    const bool want_u = canonical_jobu(jobu, a_in.rows(), k) != SvdVectors::None;
    const bool want_vh = canonical_jobvh(jobvh, a_in.cols(), k) != SvdVectors::None;
    if (!ops::gesvd::gesvd_blocked_honours_mask<B, Scalar>(a_in.rows(), a_in.cols(), want_u, want_vh))
        ::batchlas::detail::refuse_batch_mask<Scalar>(Op::gesvd, "gesvd_blocked", B, a_in, u_out, vh_out);
    validate_gesvd_dims(a_in, singular_values, u_out, vh_out, jobu, jobvh, "gesvd_blocked");
    // A and every wanted factor carry the call's mask whichever brought it; batch_range slices it.
    const auto mask = ::batchlas::detail::call_mask("gesvd_blocked", a_in, u_out, vh_out);
    const auto a = with_call_mask(a_in, mask, true), u = with_call_mask(u_out, mask, want_u),
               vh = with_call_mask(vh_out, mask, want_vh);
    const int batch = static_cast<int>(a_in.batch_size());
    const int chunk = gesvd_blocked_chunk<Scalar>(ctx, a_in, jobu, jobvh);
    if (chunk >= batch) {
        return gesvd_native_impl<B, Scalar>(ctx, a, singular_values, u, vh, jobu, jobvh, ws,
                                            GesvdNativeMode::Blocked, "gesvd_blocked", info);
    }
    // Each part is a complete SVD of its items on the one in-order queue (gesvd_native_impl
    // refuses any other), so parts reuse one part's workspace. An unwanted factor's view is
    // never read and may have any batch, so only wanted ones are sliced.
    const bool info_requested = info.size() >= static_cast<std::size_t>(batch);
    const select::race::Parts one_winner(chunk < batch);
    for (int b0 = 0, cb = 0; b0 < batch; b0 += cb) {
        cb = batch - b0 < 2 * chunk ? batch - b0 : chunk;   // the last part takes the remainder
        (void)gesvd_native_impl<B, Scalar>(
            ctx, a.batch_range(b0, cb),
            singular_values.subspan(static_cast<std::size_t>(b0 * k), static_cast<std::size_t>(cb * k)),
            want_u ? u.batch_range(b0, cb) : u, want_vh ? vh.batch_range(b0, cb) : vh, jobu, jobvh,
            ws, GesvdNativeMode::Blocked, "gesvd_blocked",
            info_requested ? info.subspan(static_cast<std::size_t>(b0), static_cast<std::size_t>(cb))
                           : Span<int32_t>{});
    }
    return ctx.get_event();
}

template <Backend B, typename Scalar>
Event gesvd_blocked(Queue& ctx,
                    const MatrixView<Scalar, MatrixFormat::Dense>& a_in,
                    Span<typename base_type<Scalar>::type> singular_values,
                    const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                    const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                    SvdVectors jobu,
                    SvdVectors jobvh,
                    Uplo hermitian_uplo,
                    const Span<std::byte>& ws,
                    Span<int32_t> info) {
    const auto a = with_call_mask(a_in, ::batchlas::detail::call_mask("gesvd_blocked", a_in, u_out, vh_out), true);
    return gesvd_native_hermitian_impl<B, Scalar>(ctx,
                                                  a,
                                                  singular_values,
                                                  u_out,
                                                  vh_out,
                                                  jobu,
                                                  jobvh,
                                                  ws,
                                                  GesvdNativeMode::Blocked,
                                                  hermitian_uplo,
                                                  "gesvd_blocked",
                                                  info);
}

template <Backend B, typename Scalar>
size_t gesvd_blocked_buffer_size(Queue& ctx,
                                 const MatrixView<Scalar, MatrixFormat::Dense>& a,
                                 Span<typename base_type<Scalar>::type> singular_values,
                                 const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                                 const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                                 SvdVectors jobu,
                                 SvdVectors jobvh) {
    validate_gesvd_dims(a, singular_values, u_out, vh_out, jobu, jobvh, "gesvd_blocked_buffer_size");
    // One part's workspace, the largest part (chunk + batch % chunk), as gesvd_blocked runs it.
    const int batch = static_cast<int>(a.batch_size());
    const int chunk = gesvd_blocked_chunk<Scalar>(ctx, a, jobu, jobvh);
    const int part = chunk >= batch ? batch : chunk + batch % chunk;
    const int64_t k = std::min(a.rows(), a.cols());
    const bool want_u = canonical_jobu(jobu, a.rows(), k) != SvdVectors::None;
    const bool want_vh = canonical_jobvh(jobvh, a.cols(), k) != SvdVectors::None;
    return gesvd_native_buffer_size<B, Scalar>(ctx,
                                               a.batch_range(0, part),
                                               singular_values,
                                               want_u ? u_out.batch_range(0, part) : u_out,
                                               want_vh ? vh_out.batch_range(0, part) : vh_out,
                                               jobu,
                                               jobvh,
                                               GesvdNativeMode::Blocked,
                                               "gesvd_blocked_buffer_size");
}

template <Backend B, typename Scalar>
size_t gesvd_blocked_buffer_size(Queue& ctx,
                                 const MatrixView<Scalar, MatrixFormat::Dense>& a,
                                 Span<typename base_type<Scalar>::type> singular_values,
                                 const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                                 const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                                 SvdVectors jobu,
                                 SvdVectors jobvh,
                                 Uplo hermitian_uplo) {
    return gesvd_native_hermitian_buffer_size<B, Scalar>(ctx,
                                                         a,
                                                         singular_values,
                                                         u_out,
                                                         vh_out,
                                                         jobu,
                                                         jobvh,
                                                         GesvdNativeMode::Blocked,
                                                         hermitian_uplo,
                                                         "gesvd_blocked_buffer_size");
}

template <Backend B, typename Scalar>
Event gesvd_cta(Queue& ctx,
                const MatrixView<Scalar, MatrixFormat::Dense>& a_in,
                Span<typename base_type<Scalar>::type> singular_values,
                const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                SvdVectors jobu,
                SvdVectors jobvh,
                const Span<std::byte>& ws,
                Span<int32_t> info) {
    validate_gesvd_dims(a_in, singular_values, u_out, vh_out, jobu, jobvh, "gesvd_cta");
    // Its normal-equations branch is real-only; complex general is the blocked family's.
    if constexpr (detail::is_complex<Scalar>::value) throw batchlas::unsupported("gesvd_cta: complex general input");
    if (std::max(a_in.rows(), a_in.cols()) > ops::gesvd::kGesvdCtaMaxDim) {
        throw batchlas::invalid_argument("gesvd_cta: currently supports max(m, n) <= 32");
    }
    // A genuinely thin request is refused. Were it let through, a thin tall U
    // would still be solved directly under BATCHLAS_GESVD_BIDIAG=normal
    // (gesvd_direct_bidiag(thin_tall_u)), never by patch_zero_left_vectors.
    // can_run (src/ops/gesvd/gesvd.cc) refuses canonical Thin, so Auto never
    // gets here and a `cta` pin throws;
    // this guards DIRECT callers.
    {
        const int64_t k = std::min<int64_t>(a_in.rows(), a_in.cols());
        if (canonical_jobu(jobu, a_in.rows(), k) == SvdVectors::Thin ||
            canonical_jobvh(jobvh, a_in.cols(), k) == SvdVectors::Thin) {
            throw batchlas::invalid_argument(
                "gesvd_cta: thin singular vectors are not supported (use gesvd_blocked or gesvdj_cta)");
        }
    }
    const auto mask = ::batchlas::detail::call_mask("gesvd_cta", a_in, u_out, vh_out);
    return gesvd_native_impl<B, Scalar>(ctx,
                                        with_call_mask(a_in, mask, true),
                                        singular_values,
                                        with_call_mask(u_out, mask, jobu != SvdVectors::None),
                                        with_call_mask(vh_out, mask, jobvh != SvdVectors::None),
                                        jobu,
                                        jobvh,
                                        ws,
                                        GesvdNativeMode::CTA,
                                        "gesvd_cta",
                                        info);
}

template <Backend B, typename Scalar>
Event gesvd_cta(Queue& ctx,
                const MatrixView<Scalar, MatrixFormat::Dense>& a_in,
                Span<typename base_type<Scalar>::type> singular_values,
                const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                SvdVectors jobu,
                SvdVectors jobvh,
                Uplo hermitian_uplo,
                const Span<std::byte>& ws,
                Span<int32_t> info) {
    validate_gesvd_dims(a_in, singular_values, u_out, vh_out, jobu, jobvh, "gesvd_cta");
    if (a_in.rows() != a_in.cols()) {
        throw batchlas::invalid_argument("gesvd_cta: Hermitian path requires square matrices");
    }
    if (std::max(a_in.rows(), a_in.cols()) > ops::gesvd::kGesvdCtaMaxDim) {
        throw batchlas::invalid_argument("gesvd_cta: currently supports max(m, n) <= 32");
    }
    // A genuinely thin request is refused. Were it let through, a thin tall U
    // would still be solved directly under BATCHLAS_GESVD_BIDIAG=normal
    // (gesvd_direct_bidiag(thin_tall_u)), never by patch_zero_left_vectors.
    // can_run (src/ops/gesvd/gesvd.cc) refuses canonical Thin, so Auto never
    // gets here and a `cta` pin throws;
    // this guards DIRECT callers.
    {
        const int64_t k = std::min<int64_t>(a_in.rows(), a_in.cols());
        if (canonical_jobu(jobu, a_in.rows(), k) == SvdVectors::Thin ||
            canonical_jobvh(jobvh, a_in.cols(), k) == SvdVectors::Thin) {
            throw batchlas::invalid_argument(
                "gesvd_cta: thin singular vectors are not supported (use gesvd_blocked or gesvdj_cta)");
        }
    }
    const auto mask = ::batchlas::detail::call_mask("gesvd_cta", a_in, u_out, vh_out);
    return gesvd_native_hermitian_impl<B, Scalar>(ctx,
                                                  with_call_mask(a_in, mask, true),
                                                  singular_values,
                                                  u_out,
                                                  vh_out,
                                                  jobu,
                                                  jobvh,
                                                  ws,
                                                  GesvdNativeMode::CTA,
                                                  hermitian_uplo,
                                                  "gesvd_cta",
                                                  info);
}

template <Backend B, typename Scalar>
size_t gesvd_cta_buffer_size(Queue& ctx,
                             const MatrixView<Scalar, MatrixFormat::Dense>& a,
                             Span<typename base_type<Scalar>::type> singular_values,
                             const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                             const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                             SvdVectors jobu,
                             SvdVectors jobvh) {
    validate_gesvd_dims(a, singular_values, u_out, vh_out, jobu, jobvh, "gesvd_cta_buffer_size");
    if constexpr (detail::is_complex<Scalar>::value) throw batchlas::unsupported("gesvd_cta: complex general input");
    if (std::max(a.rows(), a.cols()) > ops::gesvd::kGesvdCtaMaxDim) {
        throw batchlas::invalid_argument("gesvd_cta_buffer_size: currently supports max(m, n) <= 32");
    }
    {
        const int64_t k = std::min<int64_t>(a.rows(), a.cols());
        if (canonical_jobu(jobu, a.rows(), k) == SvdVectors::Thin ||
            canonical_jobvh(jobvh, a.cols(), k) == SvdVectors::Thin) {
            throw batchlas::invalid_argument(
                "gesvd_cta_buffer_size: thin singular vectors are not supported");
        }
    }
    return gesvd_native_buffer_size<B, Scalar>(ctx,
                                               a,
                                               singular_values,
                                               u_out,
                                               vh_out,
                                               jobu,
                                               jobvh,
                                               GesvdNativeMode::CTA,
                                               "gesvd_cta_buffer_size");
}

template <Backend B, typename Scalar>
size_t gesvd_cta_buffer_size(Queue& ctx,
                             const MatrixView<Scalar, MatrixFormat::Dense>& a,
                             Span<typename base_type<Scalar>::type> singular_values,
                             const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                             const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                             SvdVectors jobu,
                             SvdVectors jobvh,
                             Uplo hermitian_uplo) {
    validate_gesvd_dims(a, singular_values, u_out, vh_out, jobu, jobvh, "gesvd_cta_buffer_size");
    if (a.rows() != a.cols()) {
        throw batchlas::invalid_argument("gesvd_cta_buffer_size: Hermitian path requires square matrices");
    }
    if (std::max(a.rows(), a.cols()) > ops::gesvd::kGesvdCtaMaxDim) {
        throw batchlas::invalid_argument("gesvd_cta_buffer_size: currently supports max(m, n) <= 32");
    }
    {
        const int64_t k = std::min<int64_t>(a.rows(), a.cols());
        if (canonical_jobu(jobu, a.rows(), k) == SvdVectors::Thin ||
            canonical_jobvh(jobvh, a.cols(), k) == SvdVectors::Thin) {
            throw batchlas::invalid_argument(
                "gesvd_cta_buffer_size: thin singular vectors are not supported");
        }
    }
    return gesvd_native_hermitian_buffer_size<B, Scalar>(ctx,
                                                         a,
                                                         singular_values,
                                                         u_out,
                                                         vh_out,
                                                         jobu,
                                                         jobvh,
                                                         GesvdNativeMode::CTA,
                                                         hermitian_uplo,
                                                         "gesvd_cta_buffer_size");
}

#define GESVD_BLOCKED_INSTANTIATE(back, fp) \
    template Event gesvd_blocked<back, BATCHLAS_UNPAREN fp>( \
        Queue&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        Span<typename base_type<BATCHLAS_UNPAREN fp>::type>, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        SvdVectors, \
        SvdVectors, \
        const Span<std::byte>&, \
        Span<int32_t>); \
    template Event gesvd_blocked<back, BATCHLAS_UNPAREN fp>( \
        Queue&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        Span<typename base_type<BATCHLAS_UNPAREN fp>::type>, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        SvdVectors, \
        SvdVectors, \
        Uplo, \
        const Span<std::byte>&, \
        Span<int32_t>); \
    template size_t gesvd_blocked_buffer_size<back, BATCHLAS_UNPAREN fp>( \
        Queue&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        Span<typename base_type<BATCHLAS_UNPAREN fp>::type>, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        SvdVectors, \
        SvdVectors); \
    template size_t gesvd_blocked_buffer_size<back, BATCHLAS_UNPAREN fp>( \
        Queue&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        Span<typename base_type<BATCHLAS_UNPAREN fp>::type>, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        SvdVectors, \
        SvdVectors, \
        Uplo); \
    template Event gesvd_cta<back, BATCHLAS_UNPAREN fp>( \
        Queue&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        Span<typename base_type<BATCHLAS_UNPAREN fp>::type>, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        SvdVectors, \
        SvdVectors, \
        const Span<std::byte>&, \
        Span<int32_t>); \
    template Event gesvd_cta<back, BATCHLAS_UNPAREN fp>( \
        Queue&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        Span<typename base_type<BATCHLAS_UNPAREN fp>::type>, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        SvdVectors, \
        SvdVectors, \
        Uplo, \
        const Span<std::byte>&, \
        Span<int32_t>); \
    template size_t gesvd_cta_buffer_size<back, BATCHLAS_UNPAREN fp>( \
        Queue&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        Span<typename base_type<BATCHLAS_UNPAREN fp>::type>, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        SvdVectors, \
        SvdVectors); \
    template size_t gesvd_cta_buffer_size<back, BATCHLAS_UNPAREN fp>( \
        Queue&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        Span<typename base_type<BATCHLAS_UNPAREN fp>::type>, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        SvdVectors, \
        SvdVectors, \
        Uplo);

BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(GESVD_BLOCKED_INSTANTIATE)

#undef GESVD_BLOCKED_INSTANTIATE

}  // namespace batchlas
