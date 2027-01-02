// SPDX-License-Identifier: MIT
#include <batchlas/blas/linalg.hh>
#include <src/linalg-impl.hh>
#include <src/backends/level3_shape.hh>
#include <batchlas/util/sycl-vector.hh>
#include <batchlas/util/sycl-span.hh>
#include <src/queue.hh>
#include <sycl/sycl.hpp>
#include <batchlas/backend_config.h>
#include <complex>
#include <utility>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <lapack.h>
#include <batchlas/blas/linalg.hh>
#include <batchlas/util/mempool.hh>

#include <batchlas/blas/functions/ormqr.hh>
#include <batchlas/blas/functions/syev.hh>
#include <batchlas/blas/functions/potri.hh>
#include <batchlas/blas/functions/geev.hh>
#include <batchlas/blas/functions/sytrf.hh>
#include <batchlas/blas/functions/sygvd.hh>

#include <src/backends/gemm_heterogeneous.hh>
#include <src/backends/host_batch.hh>
#include <src/backends/host_blas_health.hh>
#include <src/util/template-instantiations.hh>
#include <src/util/batch_mask.hh>
#include <src/backends/pivot_width.hh>
#include <batchlas/settings.hh>

namespace batchlas{

namespace detail {

// Host BLAS dgemm health check, re-run at first double use (the configure-time answer is stale
// on another machine). Deliberately NO setenv(): OpenBLAS already read OPENBLAS_CORETYPE.
// evidence: docs/design/runtime-internals.md#runtime-internals-the-host-blas-dgemm-health-check

// off | warn (default) | error; `off` is refused by the unsafe gate, `error` is let through.
inline batchlas::UnsafeSettings::BlasHealth host_blas_health_mode() {
    return batchlas::settings().unsafe.blas_health;
}

inline HostBlasDoubleHealth probe_host_dgemm() {
    return probe_dgemm([](int n, double* a, double* b, double* c) {
        call_backend_nh<double, BackendLibrary::CBLAS>(
            cblas_sgemm, cblas_dgemm, cblas_cgemm, cblas_zgemm,
            Layout::ColMajor, Transpose::NoTrans, Transpose::NoTrans,
            n, n, n, 1.0, a, n, b, n, 0.0, c, n);
    });
}

inline const HostBlasDoubleHealth& host_blas_double_health() {
    static const HostBlasDoubleHealth health = [] {
        if (host_blas_health_mode() == batchlas::UnsafeSettings::BlasHealth::Off) {
            return HostBlasDoubleHealth{};
        }
        return probe_host_dgemm();
    }();
    return health;
}

inline void check_host_blas_double_health() {
    const HostBlasDoubleHealth& health = host_blas_double_health();
    if (health.ok) return;

    const std::string msg = host_blas_double_health_message(health);
    if (host_blas_health_mode() == batchlas::UnsafeSettings::BlasHealth::Error) {
        throw batchlas::device_error(msg);
    }
    // Warn once, loudly.
    static const bool warned = [&] {
        std::fputs("\n============================================================\n", stderr);
        std::fputs(msg.c_str(), stderr);
        std::fputs("============================================================\n\n", stderr);
        std::fflush(stderr);
        return true;
    }();
    static_cast<void>(warned);
}

// Double precision only: a broken dgemm does not make single precision wrong.
template <typename Scalar>
inline void host_blas_double_guard() {
    if constexpr (std::is_same_v<Scalar, double> || std::is_same_v<Scalar, std::complex<double>>) {
        check_host_blas_double_health();
    }
}

// Scalar is the element type of the operation, used only for the double-precision
// health check above; it defaults to void (check skipped) so untyped callers
// keep compiling.
template <typename Scalar = void, typename F>
Event submit_host_task(Queue& ctx, const char* /*label*/, F&& f) {
    if constexpr (!std::is_void_v<Scalar>) {
        host_blas_double_guard<Scalar>();
    }
    ctx.wait();
    f();
    try {
        sycl::event e = impl::submit_barrier(*ctx);
        return Event(EventImpl(std::move(e)));
    } catch (const sycl::exception&) {
    }
    EventImpl ev = ctx->submit([&](sycl::handler& h) {
        h.single_task([]() {});
    });
    return Event(std::move(ev));
}
}  // namespace detail

namespace backend {

template <Backend Back, typename Scalar, MatrixFormat MFormat>
Event spmm_vendor(Queue& ctx,
           const MatrixView<Scalar, MFormat>& A,
           const MatrixView<Scalar, MatrixFormat::Dense>& B,
           const MatrixView<Scalar, MatrixFormat::Dense>& C,
           Scalar alpha,
           Scalar beta,
           Transpose transA,
           Transpose transB,
           Span<std::byte> workspace) {
    ::batchlas::detail::refuse_batch_mask<Scalar>(Op::spmm, "spmm_vendor", Back, A, B, C);
    static_cast<void>(workspace); // no workspace needed for CPU implementation
    auto A_view = A;
    auto B_view = B;
    auto C_view = C;
    // No double-precision guard here: the CSR path below is hand-written and
    // never calls into the host BLAS, so a broken dgemm cannot affect it.
    return ::batchlas::detail::submit_host_task(ctx, "netlib.spmm", [=] {
        if constexpr (MFormat == MatrixFormat::CSR) {
            int batch = A_view.batch_size();
            // alpha == 0 means A is NOT READ -- not its values, not its
            // column indices, and not its row offsets. Callers hand spmm an
            // A-adjacent BumpAllocator allocation that is not zeroed
            // (mempool.hh), and 0 * NaN is NaN, so multiplying an unread A
            // by a zero alpha poisons the result instead of dropping it.
            // The native bodies in src/ops/spmm/kernels/spmm_native.cc make the same
            // guarantee (gather skips the nonzero loop, scatter skips the
            // launch outright); this is the host arm agreeing. Note this is
            // a skip of the alpha TERM only: C is still written below, so
            // alpha == 0 && beta == 0 zeroes C rather than leaving it alone.
            const bool alpha_zero = (alpha == Scalar(0));
            const auto work = ::batchlas::detail::HostWork{0, true};
            ::batchlas::detail::for_each_host_item(batch, work, [&](int b) {
                auto A_b = A_view[b];
                auto B_b = B_view[b];
                auto C_b = C_view[b];

                int m = A_b.rows();
                int k = A_b.cols();
                int n = B_b.cols();

                // Only handle no transpose cases for now
                if (transA != Transpose::NoTrans || transB != Transpose::NoTrans) {
                    throw batchlas::unsupported("NETLIB spmm only supports NoTrans for now");
                }

                for (int row = 0; row < m; ++row) {
                    for (int col = 0; col < n; ++col) {
                        // beta == 0 means C is NOT READ. Every in-library
                        // caller passes beta = 0 into a BumpAllocator
                        // allocation, which is not zeroed (mempool.hh), so
                        // reading C here propagates whatever was in that
                        // memory -- NaN included -- into the result. The
                        // native bodies in src/ops/spmm/kernels/spmm_native.cc make the
                        // same guarantee; this is the host arm agreeing.
                        Scalar sum = (beta == Scalar(0)) ? Scalar(0)
                                               : beta * C_b.at(row, col);
                        if (!alpha_zero) {
                            for (int idx = A_b.row_offsets()[row]; idx < A_b.row_offsets()[row + 1]; ++idx) {
                                int a_col = A_b.col_indices()[idx];
                                // B is only ever touched from inside this
                                // loop, so guarding the loop is also what
                                // keeps B unread at alpha == 0.
                                sum += alpha * A_b.data()[idx] * B_b.at(a_col, col);
                            }
                        }
                        C_b.at(row, col) = sum;
                    }
                }
            });
        } else {
            throw batchlas::unsupported("Unsupported sparse format for NETLIB spmm");
        }
    });
}

}  // namespace backend

namespace backend {

template <Backend Back, typename Scalar, MatrixFormat MFormat>
size_t spmm_vendor_buffer_size(Queue& ctx,
                        const MatrixView<Scalar, MFormat>& A,
                        const MatrixView<Scalar, MatrixFormat::Dense>& B,
                        const MatrixView<Scalar, MatrixFormat::Dense>& C,
                        Scalar alpha,
                        Scalar beta,
                        Transpose transA,
                        Transpose transB) {
    static_cast<void>(ctx);
    static_cast<void>(A);
    static_cast<void>(B);
    static_cast<void>(C);
    static_cast<void>(alpha);
    static_cast<void>(beta);
    static_cast<void>(transA);
    static_cast<void>(transB);
    return 0;
}

}  // namespace backend

// The netlib gemm IS the vendor implementation (the CBLAS call), hence gemm_vendor here.
namespace backend {

template <Backend B, typename Scalar>
Event gemm_vendor(Queue& ctx,
               const MatrixView<Scalar, MatrixFormat::Dense>& descrA,
               const MatrixView<Scalar, MatrixFormat::Dense>& descrB,
               const MatrixView<Scalar, MatrixFormat::Dense>& descrC,
               Scalar alpha,
               Scalar beta,
               Transpose transA,
               Transpose transB,
               ComputePrecision precision) {
    ::batchlas::detail::refuse_batch_mask<Scalar>(Op::gemm, "gemm_vendor", B, descrA, descrB, descrC);
    static_cast<void>(precision);
    auto A_view = descrA;
    auto B_view = descrB;
    auto C_view = descrC;
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.gemm", [=] {
        if (!backend::gemm_batch_dimensions_compatible(A_view, B_view, C_view, transA, transB)) {
            throw batchlas::invalid_argument("gemm: incompatible matrix dimensions");
        }

        if (A_view.batch_size() == 1) {
            auto [m, k] = get_effective_dims(A_view, transA);
            auto [kB, n] = get_effective_dims(B_view, transB);
            static_cast<void>(kB);
            call_backend_nh<Scalar, BackendLibrary::CBLAS>(
                cblas_sgemm, cblas_dgemm, cblas_cgemm, cblas_zgemm,
                Layout::ColMajor, transA, transB,
                m, n, k,
                alpha,
                A_view.data_ptr(), A_view.ld(),
                B_view.data_ptr(), B_view.ld(),
                beta,
                C_view.data_ptr(), C_view.ld());
        } else {
            const auto work = ::batchlas::detail::host_product<Scalar>(
                C_view.rows(), C_view.cols(), get_effective_dims(A_view, transA).second);
            ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int i) {
                auto A_i = A_view[i];
                auto B_i = B_view[i];
                auto C_i = C_view[i];
                auto [m, k] = get_effective_dims(A_i, transA);
                auto [kB, n] = get_effective_dims(B_i, transB);
                static_cast<void>(kB);
                if (m == 0 || n == 0) {
                    return;
                }
                if (k == 0) {
                    for (int col = 0; col < n; ++col) {
                        for (int row = 0; row < m; ++row) {
                            C_i.at(row, col) = beta == Scalar(0) ? Scalar(0) : C_i.at(row, col) * beta;
                        }
                    }
                    return;
                }
                call_backend_nh<Scalar, BackendLibrary::CBLAS>(
                    cblas_sgemm, cblas_dgemm, cblas_cgemm, cblas_zgemm,
                    Layout::ColMajor, transA, transB,
                    m, n, k,
                    alpha,
                    A_i.data_ptr(), A_i.ld(),
                    B_i.data_ptr(), B_i.ld(),
                    beta,
                    C_i.data_ptr(), C_i.ld());
            });
        }
    });
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
Event gemv_vendor(Queue& ctx,
           const MatrixView<Scalar, MatrixFormat::Dense>& A,
           const VectorView<Scalar>& X,
           const VectorView<Scalar>& Y,
           Scalar alpha,
           Scalar beta,
           Transpose transA) {
    ::batchlas::detail::refuse_batch_mask<Scalar>(Op::gemv, "gemv_vendor", B, A, X, Y);
    auto A_view = A;
    auto X_view = X;
    auto Y_view = Y;
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.gemv", [=] {
        const int m = A_view.rows();
        const int n = A_view.cols();
        if (A_view.batch_size() > 1) {
            const auto work = ::batchlas::detail::host_product<Scalar>(m, n, 1);
            ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int i) {
                auto Xi = X_view.batch_item(i);
                auto Yi = Y_view.batch_item(i);
                call_backend_nh<Scalar, BackendLibrary::CBLAS>(
                    cblas_sgemv, cblas_dgemv, cblas_cgemv, cblas_zgemv,
                    Layout::ColMajor,
                    transA,
                    m,
                    n,
                    alpha,
                    A_view[i].data_ptr(),
                    A_view[i].ld(),
                    Xi.data_ptr(),
                    Xi.inc(),
                    beta,
                    Yi.data_ptr(),
                    Yi.inc());
            });
        } else {
            call_backend_nh<Scalar, BackendLibrary::CBLAS>(
                cblas_sgemv, cblas_dgemv, cblas_cgemv, cblas_zgemv,
                Layout::ColMajor,
                transA,
                m,
                n,
                alpha,
                A_view.data_ptr(),
                A_view.ld(),
                X_view.data_ptr(),
                X_view.inc(),
                beta,
                Y_view.data_ptr(),
                Y_view.inc());
        }
    });
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
Event trsm_vendor(Queue& ctx,
    const MatrixView<Scalar, MatrixFormat::Dense>& descrA,
    const MatrixView<Scalar, MatrixFormat::Dense>& descrB,
    Side side,
    Uplo uplo,
    Transpose transA,
    Diag diag,
    Scalar alpha) {
    ::batchlas::detail::refuse_batch_mask<Scalar>(Op::trsm, "trsm_vendor", B, descrA, descrB);
    // Parameter order matches backend::trsm_vendor as cuBLAS defines it:
    // alpha LAST, unlike the public trsm, which takes it third. The two
    // orders coexisted for as long as each TU declared its own public trsm;
    // now that one declaration serves every backend, they have to agree.

    auto A_view = descrA;
    auto B_view = descrB;
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.trsm", [=] {
        const int batch = A_view.batch_size();
        const auto work = ::batchlas::detail::host_product<Scalar>(
            B_view.rows(), B_view.cols(), A_view.rows() / 2.0);
        ::batchlas::detail::for_each_host_item(batch, work, [&](int b) {
            auto Ab = A_view.batch_item(b);
            auto Bb = B_view.batch_item(b);
            if (Bb.rows() == 0 || Bb.cols() == 0) return;
            // BLAS: alpha == 0 sets B := 0 without reading A or B.
            if (alpha == Scalar(0)) {
                for (int j = 0; j < Bb.cols(); ++j) std::fill_n(Bb.data_ptr() + std::ptrdiff_t(j) * Bb.ld(), Bb.rows(), Scalar(0));
                return;
            }
            call_backend_nh<Scalar, BackendLibrary::CBLAS>(
                cblas_strsm, cblas_dtrsm, cblas_ctrsm, cblas_ztrsm,
                Layout::ColMajor, side, uplo, transA, diag,
                Bb.rows(), Bb.cols(), alpha,
                Ab.data_ptr(), Ab.ld(),
                Bb.data_ptr(), Bb.ld());
        });
    });
}

}  // namespace backend

namespace backend {

template <Backend B, FloatingOrComplexScalar T>
Event symm_vendor(Queue& ctx,
           const MatrixView<T, MatrixFormat::Dense>& A,
           const MatrixView<T, MatrixFormat::Dense>& Bmat,
           const MatrixView<T, MatrixFormat::Dense>& Cmat,
           T alpha,
           T beta,
           Side side,
           Uplo uplo) {
    ::batchlas::detail::refuse_batch_mask<T>(Op::symm, "symm_vendor", B, A, Bmat, Cmat);
    auto A_view = A;
    auto B_view = Bmat;
    auto C_view = Cmat;
    return ::batchlas::detail::submit_host_task<T>(ctx, "netlib.symm", [=] {
        const auto [m, n, k] = backend::shape::validate_product<batchlas::internal_error>("symm", A_view, B_view, C_view, side);
        static_cast<void>(k);  // cblas_?symm takes A's order from side, not as an argument

        // The complex slots are the complex-symmetric ?symm (hemm is the Hermitian one).
        auto launch_single = [&](const MatrixView<T, MatrixFormat::Dense>& A_i,
                                 const MatrixView<T, MatrixFormat::Dense>& B_i,
                                 const MatrixView<T, MatrixFormat::Dense>& C_i) {
            call_backend_nh<T, BackendLibrary::CBLAS>(
                cblas_ssymm, cblas_dsymm, cblas_csymm, cblas_zsymm,
                Layout::ColMajor,
                side,
                uplo,
                m,
                n,
                alpha,
                A_i.data_ptr(),
                A_i.ld(),
                B_i.data_ptr(),
                B_i.ld(),
                beta,
                C_i.data_ptr(),
                C_i.ld());
        };

        const auto work = ::batchlas::detail::host_product<T>(m, n, A_view.rows());
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int batch) {
            launch_single(A_view[batch], B_view[batch], C_view[batch]);
        });
    });
}

}  // namespace backend

namespace backend {

template <Backend B, ComplexScalar T>
Event hemm_vendor(Queue& ctx,
           const MatrixView<T, MatrixFormat::Dense>& A,
           const MatrixView<T, MatrixFormat::Dense>& Bmat,
           const MatrixView<T, MatrixFormat::Dense>& Cmat,
           T alpha,
           T beta,
           Side side,
           Uplo uplo) {
    ::batchlas::detail::refuse_batch_mask<T>(Op::hemm, "hemm_vendor", B, A, Bmat, Cmat);
    auto A_view = A;
    auto B_view = Bmat;
    auto C_view = Cmat;
    return ::batchlas::detail::submit_host_task<T>(ctx, "netlib.hemm", [=] {
        const auto [m, n, k] = backend::shape::validate_product<batchlas::internal_error>("hemm", A_view, B_view, C_view, side);
        static_cast<void>(k);  // cblas_?hemm takes A's order from side, not as an argument

        // The two real slots have no callee because BLAS has no real ?hemm;
        // T is constrained to complex, so they are never selected.
        auto launch_single = [&](const MatrixView<T, MatrixFormat::Dense>& A_i,
                                 const MatrixView<T, MatrixFormat::Dense>& B_i,
                                 const MatrixView<T, MatrixFormat::Dense>& C_i) {
            call_backend_nh<T, BackendLibrary::CBLAS>(
                nullptr, nullptr, cblas_chemm, cblas_zhemm,
                Layout::ColMajor,
                side,
                uplo,
                m,
                n,
                alpha,
                A_i.data_ptr(),
                A_i.ld(),
                B_i.data_ptr(),
                B_i.ld(),
                beta,
                C_i.data_ptr(),
                C_i.ld());
        };

        const auto work = ::batchlas::detail::host_product<T>(m, n, A_view.rows());
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int batch) {
            launch_single(A_view[batch], B_view[batch], C_view[batch]);
        });
    });
}

}  // namespace backend

namespace backend {

template <Backend B, ComplexScalar T>
Event herk_vendor(Queue& ctx,
           const MatrixView<T, MatrixFormat::Dense>& A,
           const MatrixView<T, MatrixFormat::Dense>& Cmat,
           float_t<T> alpha,
           float_t<T> beta,
           Uplo uplo,
           Transpose transA) {
    ::batchlas::detail::refuse_batch_mask<T>(Op::herk, "herk_vendor", B, A, Cmat);
    auto A_view = A;
    auto C_view = Cmat;
    return ::batchlas::detail::submit_host_task<T>(ctx, "netlib.herk", [=] {
        const auto [n, k] = backend::shape::validate_rank_k<batchlas::internal_error>("herk", A_view, C_view, transA, /*hermitian=*/true);

        // The two real slots have no callee because BLAS has no real
        // ?herk -- that is syrk; T is constrained to complex, so they are
        // never selected.
        auto launch_single = [&](const MatrixView<T, MatrixFormat::Dense>& A_i,
                                 const MatrixView<T, MatrixFormat::Dense>& C_i) {
            call_backend_nh<T, BackendLibrary::CBLAS>(
                nullptr, nullptr, cblas_cherk, cblas_zherk,
                Layout::ColMajor,
                uplo,
                transA,
                n,
                k,
                alpha,
                A_i.data_ptr(),
                A_i.ld(),
                beta,
                C_i.data_ptr(),
                C_i.ld());
        };

        const auto work = ::batchlas::detail::host_product<T>(n, n, k / 2.0);
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int batch) {
            launch_single(A_view[batch], C_view[batch]);
        });
    });
}

}  // namespace backend

namespace backend {

template <Backend B, ComplexScalar T>
Event her2k_vendor(Queue& ctx,
            const MatrixView<T, MatrixFormat::Dense>& A,
            const MatrixView<T, MatrixFormat::Dense>& Bmat,
            const MatrixView<T, MatrixFormat::Dense>& Cmat,
            T alpha,
            float_t<T> beta,
            Uplo uplo,
            Transpose transA) {
    ::batchlas::detail::refuse_batch_mask<T>(Op::her2k, "her2k_vendor", B, A, Bmat, Cmat);
    auto A_view = A;
    auto B_view = Bmat;
    auto C_view = Cmat;
    return ::batchlas::detail::submit_host_task<T>(ctx, "netlib.her2k", [=] {
        const auto [n, k] = backend::shape::validate_rank_2k<batchlas::internal_error>("her2k", A_view, B_view, C_view, transA, /*hermitian=*/true);

        auto launch_single = [&](const MatrixView<T, MatrixFormat::Dense>& A_i,
                                 const MatrixView<T, MatrixFormat::Dense>& B_i,
                                 const MatrixView<T, MatrixFormat::Dense>& C_i) {
            call_backend_nh<T, BackendLibrary::CBLAS>(
                nullptr, nullptr, cblas_cher2k, cblas_zher2k,
                Layout::ColMajor,
                uplo,
                transA,
                n,
                k,
                alpha,
                A_i.data_ptr(),
                A_i.ld(),
                B_i.data_ptr(),
                B_i.ld(),
                beta,
                C_i.data_ptr(),
                C_i.ld());
        };

        const auto work = ::batchlas::detail::host_product<T>(n, n, k);
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int batch) {
            launch_single(A_view[batch], B_view[batch], C_view[batch]);
        });
    });
}

}  // namespace backend

namespace backend {

template <Backend B, FloatingOrComplexScalar T>
Event syrk_vendor(Queue& ctx,
           const MatrixView<T, MatrixFormat::Dense>& A,
           const MatrixView<T, MatrixFormat::Dense>& Cmat,
           T alpha,
           T beta,
           Uplo uplo,
           Transpose transA) {
    ::batchlas::detail::refuse_batch_mask<T>(Op::syrk, "syrk_vendor", B, A, Cmat);
    auto A_view = A;
    auto C_view = Cmat;
    return ::batchlas::detail::submit_host_task<T>(ctx, "netlib.syrk", [=] {
        const auto [n, k] = backend::shape::validate_rank_k<batchlas::internal_error>("syrk", A_view, C_view, transA, /*hermitian=*/false);

        // The complex slots are the complex-symmetric ?syrk (herk is the Hermitian one).
        auto launch_single = [&](const MatrixView<T, MatrixFormat::Dense>& A_i,
                                 const MatrixView<T, MatrixFormat::Dense>& C_i) {
            call_backend_nh<T, BackendLibrary::CBLAS>(
                cblas_ssyrk, cblas_dsyrk, cblas_csyrk, cblas_zsyrk,
                Layout::ColMajor,
                uplo,
                transA,
                n,
                k,
                alpha,
                A_i.data_ptr(),
                A_i.ld(),
                beta,
                C_i.data_ptr(),
                C_i.ld());
        };

        const auto work = ::batchlas::detail::host_product<T>(n, n, k / 2.0);
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int batch) {
            launch_single(A_view[batch], C_view[batch]);
        });
    });
}

}  // namespace backend

namespace backend {

template <Backend B, FloatingOrComplexScalar T>
Event syr2k_vendor(Queue& ctx,
            const MatrixView<T, MatrixFormat::Dense>& A,
            const MatrixView<T, MatrixFormat::Dense>& Bmat,
            const MatrixView<T, MatrixFormat::Dense>& Cmat,
            T alpha,
            T beta,
            Uplo uplo,
            Transpose transA) {
    ::batchlas::detail::refuse_batch_mask<T>(Op::syr2k, "syr2k_vendor", B, A, Bmat, Cmat);
    auto A_view = A;
    auto B_view = Bmat;
    auto C_view = Cmat;
    return ::batchlas::detail::submit_host_task<T>(ctx, "netlib.syr2k", [=] {
        const auto [n, k] = backend::shape::validate_rank_2k<batchlas::internal_error>("syr2k", A_view, B_view, C_view, transA, /*hermitian=*/false);

        // The complex slots are the complex-symmetric ?syr2k (her2k is the Hermitian one).
        auto launch_single = [&](const MatrixView<T, MatrixFormat::Dense>& A_i,
                                 const MatrixView<T, MatrixFormat::Dense>& B_i,
                                 const MatrixView<T, MatrixFormat::Dense>& C_i) {
            call_backend_nh<T, BackendLibrary::CBLAS>(
                cblas_ssyr2k, cblas_dsyr2k, cblas_csyr2k, cblas_zsyr2k,
                Layout::ColMajor,
                uplo,
                transA,
                n,
                k,
                alpha,
                A_i.data_ptr(),
                A_i.ld(),
                B_i.data_ptr(),
                B_i.ld(),
                beta,
                C_i.data_ptr(),
                C_i.ld());
        };

        const auto work = ::batchlas::detail::host_product<T>(n, n, k);
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int batch) {
            launch_single(A_view[batch], B_view[batch], C_view[batch]);
        });
    });
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
Event trmm_vendor(Queue& ctx,
           const MatrixView<Scalar, MatrixFormat::Dense>& A,
           const MatrixView<Scalar, MatrixFormat::Dense>& Bmat,
           const MatrixView<Scalar, MatrixFormat::Dense>& Cmat,
           Scalar alpha,
           Side side,
           Uplo uplo,
           Transpose transA,
           Diag diag) {
    ::batchlas::detail::refuse_batch_mask<Scalar>(Op::trmm, "trmm_vendor", B, A, Bmat, Cmat);
    auto A_view = A;
    auto B_view = Bmat;
    auto C_view = Cmat;
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.trmm", [=] {
        const auto [m, n, k] = backend::shape::validate_product<batchlas::internal_error>("trmm", A_view, B_view, C_view, side);
        static_cast<void>(k);  // cblas_?trmm takes A's order from side, not as an argument

        // CBLAS ?trmm works in place, so the operand has to arrive in C.
        // Going through cblas_?gemm instead would be a plain dense product
        // against A's whole storage, which reads the triangle TRMM is
        // forbidden to touch and ignores Diag::Unit outright.
        auto launch_single = [&](const MatrixView<Scalar, MatrixFormat::Dense>& A_i,
                                 const MatrixView<Scalar, MatrixFormat::Dense>& B_i,
                                 const MatrixView<Scalar, MatrixFormat::Dense>& C_i) {
            for (int col = 0; col < n; ++col) {
                std::copy_n(B_i.data_ptr() + static_cast<std::size_t>(col) * B_i.ld(),
                            m,
                            C_i.data_ptr() + static_cast<std::size_t>(col) * C_i.ld());
            }

            call_backend_nh<Scalar, BackendLibrary::CBLAS>(
                cblas_strmm, cblas_dtrmm, cblas_ctrmm, cblas_ztrmm,
                Layout::ColMajor,
                side,
                uplo,
                transA,
                diag,
                m,
                n,
                alpha,
                A_i.data_ptr(),
                A_i.ld(),
                C_i.data_ptr(),
                C_i.ld());
        };

        const auto work = ::batchlas::detail::host_product<Scalar>(m, n, A_view.rows() / 2.0);
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int batch) {
            launch_single(A_view[batch], B_view[batch], C_view[batch]);
        });
    });
}

}  // namespace backend

namespace backend {

// LAPACKE ?sytrf / ?sytrs per item, through one item's int32 list on the host (lapack_int is int32
// in this build; a mismatch fails to compile), widened into or narrowed from the int64 span the
// native kernels use. A batch mask is read inside the host task (idiom I4): an inactive item's A,
// ipiv and info are never touched. evidence: docs/perf/sytrf.md
template <typename Scalar>
bool all_finite(const MatrixView<Scalar, MatrixFormat::Dense>& a) {
    for (int j = 0; j < a.cols(); ++j) {
        const Scalar* column = a.data_ptr() + static_cast<std::size_t>(j) * static_cast<std::size_t>(a.ld());
        for (int i = 0; i < a.rows(); ++i) {
            if (!std::isfinite(std::real(column[i])) || !std::isfinite(std::imag(column[i]))) return false;
        }
    }
    return true;
}

template <typename Scalar>
void fill_nan(const MatrixView<Scalar, MatrixFormat::Dense>& a) {
    for (int j = 0; j < a.cols(); ++j) {
        std::fill_n(a.data_ptr() + static_cast<std::size_t>(j) * static_cast<std::size_t>(a.ld()), a.rows(),
                    Scalar(std::numeric_limits<typename base_type<Scalar>::type>::quiet_NaN()));
    }
}

// LAPACKE returns before doing anything when an operand holds a NaN. `call(b, cols)` runs a routine that works
// column by column on b, and returns its status; where it refused, the columns it refuses alone become NaN.
template <typename Scalar, typename Call>
void columns_or_nan(const MatrixView<Scalar, MatrixFormat::Dense>& b, const Call& call) {
    if (call(b.data_ptr(), b.cols()) >= 0) return;
    for (int j = 0; j < b.cols(); ++j) {
        Scalar* column = b.data_ptr() + static_cast<std::size_t>(j) * static_cast<std::size_t>(b.ld());
        if (call(column, 1) < 0) {
            std::fill_n(column, b.rows(), Scalar(std::numeric_limits<typename base_type<Scalar>::type>::quiet_NaN()));
        }
    }
}

template <Backend B, typename Scalar>
Event sytrf_vendor(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Uplo uplo, Span<int64_t> pivots,
                   Span<std::byte> /*workspace*/, Span<int32_t> info_out) {
    const std::uint8_t* const mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("sytrf_vendor", A));
    auto A_view = A;
    auto piv = pivots;
    auto info = info_out;
    const bool want_info = info.size() >= static_cast<size_t>(A.batch_size());
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.sytrf", [=] {
        const int n = A_view.rows();
        const auto work = ::batchlas::detail::host_factorization<Scalar>(n, n, n / 6.0);
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int i) {
            if (mask != nullptr && mask[i] == 0) return;
            std::vector<int> p32(static_cast<size_t>(n));
            auto st = call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                LAPACKE_ssytrf, LAPACKE_dsytrf, LAPACKE_csytrf, LAPACKE_zsytrf, Layout::ColMajor, uplo, n,
                A_view[i].data_ptr(), A_view.ld(), p32.data());
            std::copy(p32.begin(), p32.end(), piv.data() + static_cast<size_t>(i) * n);
            if (want_info) info[i] = static_cast<int32_t>(st);
        });
    });
}

template <Backend B, typename Scalar>
size_t sytrf_vendor_buffer_size(Queue& /*ctx*/, const MatrixView<Scalar, MatrixFormat::Dense>& /*A*/, Uplo /*uplo*/) {
    return 0;
}

template <Backend B, typename Scalar>
Event sytrs_vendor(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                   const MatrixView<Scalar, MatrixFormat::Dense>& Bm, Uplo uplo, Span<int64_t> pivots,
                   const int32_t* skip_info) {
    const std::uint8_t* const mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("sytrs_vendor", A, Bm));
    auto A_view = A;
    auto B_view = Bm;
    auto piv = pivots;
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.sytrs", [=] {
        const int n = A_view.rows();
        const auto work = ::batchlas::detail::host_product<Scalar>(n, n, B_view.cols());
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int i) {
            if (mask != nullptr && mask[i] == 0) return;
            if (skip_info != nullptr && skip_info[i] != 0) return;
            const int64_t* const pi = piv.data() + static_cast<size_t>(i) * n;
            std::vector<int> p32(static_cast<size_t>(n));
            for (int k = 0; k < n; ++k) p32[static_cast<size_t>(k)] = static_cast<int>(pi[k]);
            columns_or_nan(B_view.batch_item(i), [&](Scalar* b, int cols) {
                return call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                    LAPACKE_ssytrs, LAPACKE_dsytrs, LAPACKE_csytrs, LAPACKE_zsytrs, Layout::ColMajor, uplo, n,
                    cols, A_view[i].data_ptr(), A_view.ld(), p32.data(), b, B_view.ld());
            });
        });
    });
}

#define NETLIB_SYTRF_OPS(B, fp) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, sytrf_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, sytrf_vendor_buffer_size) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, sytrs_vendor)
BATCHLAS_FOR_EACH_SCALAR_TYPE_1(NETLIB_SYTRF_OPS, Backend::NETLIB)
#undef NETLIB_SYTRF_OPS

// LAPACKE ?geev without vectors, per item. LAPACK does not promise to stop on a NaN or an infinity, so
// such an item is not passed on; as in the native kernel it reports n, and what is not found is NaN.
template <Backend B, typename Scalar>
Event geev_vendor(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                  Span<std::complex<typename base_type<Scalar>::type>> eigenvalues, Span<std::byte> /*workspace*/,
                  Span<int32_t> info_out) {
    using Real = typename base_type<Scalar>::type;
    const std::uint8_t* const mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("geev_vendor", A));
    const auto A_view = A;
    const auto info = info_out;
    std::complex<Real>* const values = eigenvalues.data();
    const bool want_info = info.size() >= static_cast<size_t>(A.batch_size());
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.geev", [=] {
        const int n = A_view.rows(), ld = A_view.ld();
        std::vector<Real> re(static_cast<size_t>(n)), im(static_cast<size_t>(n));
        for (int i = 0; i < A_view.batch_size(); ++i) {
            if (mask != nullptr && mask[i] == 0) continue;
            Scalar* const a = A_view[i].data_ptr();
            std::complex<Real>* const w = values + static_cast<size_t>(i) * n;
            bool finite = true;
            for (int c = 0; c < n; ++c)
                for (int r = 0; r < n; ++r) {
                    const Scalar x = a[r + static_cast<size_t>(c) * ld];
                    finite = finite && std::isfinite(std::real(x)) && std::isfinite(std::imag(x));
                }
            int st = n;
            if (finite) {
                if constexpr (std::is_same_v<Scalar, float>)
                    st = LAPACKE_sgeev(LAPACK_COL_MAJOR, 'N', 'N', n, a, ld, re.data(), im.data(), nullptr, 1, nullptr, 1);
                else if constexpr (std::is_same_v<Scalar, double>)
                    st = LAPACKE_dgeev(LAPACK_COL_MAJOR, 'N', 'N', n, a, ld, re.data(), im.data(), nullptr, 1, nullptr, 1);
                else if constexpr (std::is_same_v<Scalar, std::complex<float>>)
                    st = LAPACKE_cgeev(LAPACK_COL_MAJOR, 'N', 'N', n, reinterpret_cast<lapack_complex_float*>(a), ld,
                                       reinterpret_cast<lapack_complex_float*>(w), nullptr, 1, nullptr, 1);
                else
                    st = LAPACKE_zgeev(LAPACK_COL_MAJOR, 'N', 'N', n, reinterpret_cast<lapack_complex_double*>(a), ld,
                                       reinterpret_cast<lapack_complex_double*>(w), nullptr, 1, nullptr, 1);
                if constexpr (std::is_same_v<Scalar, Real>)
                    for (int k = 0; k < n; ++k) w[k] = {re[static_cast<size_t>(k)], im[static_cast<size_t>(k)]};
            }
            if (st < 0) st = n;  // LAPACKE could not allocate its workspace
            constexpr Real nan = std::numeric_limits<Real>::quiet_NaN();
            for (int k = 0; k < st; ++k) w[k] = {nan, nan};
            if (want_info) info[i] = static_cast<int32_t>(st);
        }
    });
}

template <Backend B, typename Scalar>
size_t geev_vendor_buffer_size(Queue& /*ctx*/, const MatrixView<Scalar, MatrixFormat::Dense>& /*A*/) {
    return 0;
}

#define NETLIB_GEEV_OPS(B, fp) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, geev_vendor) BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, geev_vendor_buffer_size)
BATCHLAS_FOR_EACH_SCALAR_TYPE_1(NETLIB_GEEV_OPS, Backend::NETLIB)
#undef NETLIB_GEEV_OPS

// LAPACKE ?potri per item: potri's vendor family on the host. evidence: docs/perf/potri.md#potri-selection
template <Backend B, typename Scalar>
Event potri_vendor(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A, Uplo uplo, bool full,
                   Span<std::byte> /*workspace*/, Span<int32_t> info_out) {
    // I4: the mask is read inside the host task, after its producer on the in-order queue.
    const std::uint8_t* mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("potri_vendor", A));
    auto a = A;
    auto info = info_out;
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.potri", [=] {
        const int n = a.rows(), ld = a.ld();
        const auto work = ::batchlas::detail::host_factorization<Scalar>(n, n, n / 3.0);
        ::batchlas::detail::for_each_host_item(a.batch_size(), work, [&](int i) {
            if (mask != nullptr && mask[i] == 0) return;
            Scalar* const x = a[i].data_ptr();
            const auto st = call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                LAPACKE_spotri, LAPACKE_dpotri, LAPACKE_cpotri, LAPACKE_zpotri, Layout::ColMajor, uplo, n, x, ld);
            if (!info.empty()) info[i] = static_cast<int32_t>(st);
            if (st > 0) return;  // a zero on the factor's diagonal: the item stays as it was
            for (int c = 0; c < n; ++c) {
                if constexpr (is_std_complex_v<Scalar>) x[c * ld + c] = std::real(x[c * ld + c]);
                // st < 0: LAPACKE met a NaN and did nothing.
                for (int r = uplo == Uplo::Lower ? c : 0; st < 0 && r < (uplo == Uplo::Lower ? n : c + 1); ++r)
                    x[c * ld + r] = std::numeric_limits<typename base_type<Scalar>::type>::quiet_NaN();
            }
            for (int c = 0; full && c < n; ++c)
                for (int r = c + 1; r < n; ++r) {
                    Scalar &lo = x[c * ld + r], &up = x[r * ld + c];
                    Scalar &from = uplo == Uplo::Lower ? lo : up, &to = uplo == Uplo::Lower ? up : lo;
                    if constexpr (is_std_complex_v<Scalar>) to = std::conj(from);
                    else to = from;
                }
        });
    });
}

#define NETLIB_POTRI_OPS(B, fp) BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, potri_vendor)
BATCHLAS_FOR_EACH_SCALAR_TYPE_1(NETLIB_POTRI_OPS, Backend::NETLIB)
#undef NETLIB_POTRI_OPS

// LAPACKE ?sygst/?hegst and ?sygvd/?hegvd per item: sygst's and sygvd's vendor families on the host.
// evidence: docs/perf/sygvd.md#sygvd-routes
template <Backend B, typename Scalar>
Event sygst_vendor(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                   const MatrixView<Scalar, MatrixFormat::Dense>& Bm, int itype, Uplo uplo,
                   Span<std::byte> /*workspace*/) {
    // I4: the mask is read inside the host task, after its producer on the in-order queue.
    const std::uint8_t* mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("sygst_vendor", A, Bm));
    auto a = A;
    auto b = Bm;
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.sygst", [=] {
        const auto work = ::batchlas::detail::host_factorization<Scalar>(a.rows(), a.rows(), a.rows());
        ::batchlas::detail::for_each_host_item(a.batch_size(), work, [&](int i) {
            if (mask != nullptr && mask[i] == 0) return;
            (void)call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                LAPACKE_ssygst, LAPACKE_dsygst, LAPACKE_chegst, LAPACKE_zhegst, Layout::ColMajor, itype, uplo,
                a.rows(), a[i].data_ptr(), a.ld(), b[i].data_ptr(), b.ld());
        });
    });
}

template <Backend B, typename Scalar>
Event sygvd_vendor(Queue& ctx, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                   const MatrixView<Scalar, MatrixFormat::Dense>& Bm, Span<typename base_type<Scalar>::type> w,
                   int itype,
                   JobType jobz, Uplo uplo, Span<std::byte> /*workspace*/, Span<int32_t> info_out) {
    const std::uint8_t* mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("sygvd_vendor", A, Bm));
    auto a = A;
    auto b = Bm;
    auto eig = w;
    auto info = info_out;
    const bool want_info = info.size() >= static_cast<size_t>(A.batch_size());
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.sygvd", [=] {
        const int n = a.rows();
        const auto work = ::batchlas::detail::host_factorization<Scalar>(
            n, n, (jobz == JobType::EigenVectors ? 10.0 : 3.0) * n);
        ::batchlas::detail::for_each_host_item(a.batch_size(), work, [&](int i) {
            if (mask != nullptr && mask[i] == 0) return;  // I4
            auto st = call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                LAPACKE_ssygvd, LAPACKE_dsygvd, LAPACKE_chegvd, LAPACKE_zhegvd, Layout::ColMajor, itype, jobz,
                uplo, n, a[i].data_ptr(), a.ld(), b[i].data_ptr(), b.ld(),
                base_float_ptr_convert(eig.subspan(static_cast<size_t>(i) * n).data()));
            if (want_info) info[i] = static_cast<int32_t>(st);
        });
    });
}

template <Backend B, typename Scalar>
size_t sygvd_vendor_buffer_size(Queue& /*ctx*/, const MatrixView<Scalar, MatrixFormat::Dense>& /*A*/,
                                const MatrixView<Scalar, MatrixFormat::Dense>& /*Bm*/,
                                Span<typename base_type<Scalar>::type> /*w*/, int /*itype*/, JobType /*jobz*/,
                                Uplo /*uplo*/) {
    return 0;
}

#define NETLIB_SYGVD_OPS(B, fp) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, sygst_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, sygvd_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, sygvd_vendor_buffer_size)
BATCHLAS_FOR_EACH_SCALAR_TYPE_1(NETLIB_SYGVD_OPS, Backend::NETLIB)
#undef NETLIB_SYGVD_OPS

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
Event potrf_vendor(Queue& ctx,
                const MatrixView<Scalar, MatrixFormat::Dense>& descrA,
                Uplo uplo,
                Span<std::byte> workspace,
                Span<int32_t> info_out) {
    ::batchlas::detail::refuse_batch_mask<Scalar>(Op::potrf, "potrf_vendor", B, descrA);
    static_cast<void>(workspace);
    auto A_view = descrA;
    // LAPACKE reports failure only through its return value, and this loop
    // used to drop it on the floor (issue #73): an indefinite item came back
    // looking exactly like a factorised one. There is no pool fallback to
    // pick here -- unlike the vendor backends netlib needs no status array of
    // its own -- so an empty span simply means "do not record".
    auto info = info_out;
    const bool want_info = info.size() >= static_cast<size_t>(descrA.batch_size());
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.potrf", [=] {
        if (A_view.batch_size() == 1) {
            auto st = call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                LAPACKE_spotrf, LAPACKE_dpotrf, LAPACKE_cpotrf, LAPACKE_zpotrf,
                Layout::ColMajor, uplo,
                A_view.rows(), A_view.data_ptr(), A_view.ld());
            if (want_info) info[0] = static_cast<int32_t>(st);
        } else {
            const auto work = ::batchlas::detail::host_factorization<Scalar>(
                A_view.rows(), A_view.rows(), A_view.rows() / 6.0);
            ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int i) {
                auto st = call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                    LAPACKE_spotrf, LAPACKE_dpotrf, LAPACKE_cpotrf, LAPACKE_zpotrf,
                    Layout::ColMajor, uplo,
                    A_view[i].rows(), A_view[i].data_ptr(), A_view[i].ld());
                if (want_info) info[i] = static_cast<int32_t>(st);
            });
        }
    });
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
Event syev_vendor(Queue& ctx,
                  const MatrixView<Scalar, MatrixFormat::Dense>& descrA,
                  Span<typename base_type<Scalar>::type> eigenvalues,
                  JobType jobtype,
                  Uplo uplo,
                  Span<std::byte> /*workspace*/,
                  Span<int32_t> info_out) {
    // I4: the mask is read inside the host task, after its producer on the in-order queue.
    const std::uint8_t* mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("syev_vendor", descrA));
    auto A_view = descrA;
    auto eig = eigenvalues;
    // call_backend_nh_r, not call_backend_nh: `_nh` DISCARDS the return value,
    // and LAPACKE_?syev's return value IS the LAPACK info -- > 0 means that many
    // off-diagonal elements failed to converge, which is exactly the contract
    // `info` documents. It was one macro away from potrf's working pattern in
    // this same file (see potrf_vendor above) and was being dropped for free.
    //
    // No pool fallback and no workspace: this arm takes none, so
    // syev_vendor_buffer_size still returns 0 whether or not status is asked for.
    auto info = info_out;
    const bool want_info = info.size() >= static_cast<size_t>(descrA.batch_size());
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "lapacke.syev", [=] {
        if (A_view.batch_size() == 1) {
            if (mask != nullptr && mask[0] == 0) return;
            auto st = call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                LAPACKE_ssyev, LAPACKE_dsyev, LAPACKE_cheev, LAPACKE_zheev,
                Layout::ColMajor, jobtype, uplo,
                A_view.rows(), A_view.data_ptr(), A_view.ld(),
                base_float_ptr_convert(eig.data()));
            if (want_info) info[0] = static_cast<int32_t>(st);
        } else {
            const auto work = ::batchlas::detail::host_factorization<Scalar>(
                A_view.rows(), A_view.rows(), (jobtype == JobType::EigenVectors ? 9.0 : 2.0) * A_view.rows());
            ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int i) {
                if (mask != nullptr && mask[i] == 0) return;
                auto st = call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                    LAPACKE_ssyev, LAPACKE_dsyev, LAPACKE_cheev, LAPACKE_zheev,
                    Layout::ColMajor, jobtype, uplo,
                    A_view[i].rows(),
                    A_view[i].data_ptr(),
                    A_view[i].ld(),
                    base_float_ptr_convert(eig.subspan(i * A_view.rows()).data()));
                if (want_info) info[i] = static_cast<int32_t>(st);
            });
        }
    });
}

template <Backend B, typename Scalar>
size_t syev_vendor_buffer_size(Queue& /*ctx*/,
                               const MatrixView<Scalar, MatrixFormat::Dense>& /*descrA*/,
                               Span<typename base_type<Scalar>::type> /*eigenvalues*/,
                               JobType /*jobtype*/,
                               Uplo /*uplo*/) {
    // LAPACKE path uses no user-provided workspace.
    return static_cast<size_t>(0);
}

// Synchronous ctx.wait() is deliberate: LAPACKE ?gesvd needs A on the host; this is the reference path.
template <Backend B, typename Scalar>
Event gesvd_vendor(Queue& ctx,
                   const MatrixView<Scalar, MatrixFormat::Dense>& A,
                   Span<typename base_type<Scalar>::type> singular_values,
                   const MatrixView<Scalar, MatrixFormat::Dense>& U,
                   const MatrixView<Scalar, MatrixFormat::Dense>& Vh,
                   SvdVectors jobu,
                   SvdVectors jobvh,
                   Span<std::byte> workspace,
                   Span<int32_t> info_out) {
    // I4: the host loop below runs after ctx.wait(), so it reads the (possibly device-only,
    // host-addressable here) mask itself; an inactive item's A, s, U, Vh and info are untouched.
    const std::uint8_t* const mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("gesvd_vendor", A, U, Vh));
    static_cast<void>(workspace);

    // This path calls LAPACKE directly rather than going through
    // submit_host_task, so it has to run the double-precision health check
    // itself; otherwise a broken host dgemm is silent here.
    ::batchlas::detail::host_blas_double_guard<Scalar>();

    if (A.batch_size() < 1 || A.rows() < 1 || A.cols() < 1) {
        throw batchlas::invalid_argument("gesvd_vendor (NETLIB): invalid matrix shape or batch size");
    }

    const int m = static_cast<int>(A.rows());
    const int n = static_cast<int>(A.cols());
    const int k = std::min(m, n);
    const int batch = static_cast<int>(A.batch_size());
    const std::size_t need_s = static_cast<std::size_t>(k) * static_cast<std::size_t>(batch);
    if (singular_values.size() < need_s) {
        throw batchlas::invalid_argument("gesvd_vendor (NETLIB): singular_values span too small");
    }

    // NETLIB implements Thin rather than refusing it. On this backend can_run
    // (src/ops/gesvd/gesvd.cc) admits only Vendor, so refusing would leave the
    // whole CPU backend unable to serve Thin -- and this is the reference
    // the GPU thin results are checked against.
    jobu = canonical_jobu(jobu, m, k);
    jobvh = canonical_jobvh(jobvh, n, k);

    const auto lapack_job = [](SvdVectors j) -> char {
        switch (j) {
            case SvdVectors::All:  return 'A';
            case SvdVectors::Thin: return 'S';
            default:               return 'N';
        }
    };
    const char lapack_jobu = lapack_job(jobu);
    const char lapack_jobvt = lapack_job(jobvh);

    if (jobu != SvdVectors::None) {
        const int want_cols = static_cast<int>(svd_u_cols(jobu, m, k));
        if (U.rows() != m || U.cols() != want_cols || U.batch_size() != batch) {
            throw batchlas::invalid_argument("gesvd_vendor (NETLIB): U must be (m x " +
                                        std::to_string(want_cols) + ") with matching batch");
        }
    }
    if (jobvh != SvdVectors::None) {
        const int want_rows = static_cast<int>(svd_vh_rows(jobvh, n, k));
        if (Vh.rows() != want_rows || Vh.cols() != n || Vh.batch_size() != batch) {
            throw batchlas::invalid_argument("gesvd_vendor (NETLIB): Vh must be (" +
                                        std::to_string(want_rows) + " x n) with matching batch");
        }
    }

    ctx.wait();

    auto& A_mut = const_cast<MatrixView<Scalar, MatrixFormat::Dense>&>(A);
    const auto work = ::batchlas::detail::host_factorization<Scalar>(
        m, n, (jobu == SvdVectors::None && jobvh == SvdVectors::None ? 3.0 : 9.0) * k);
    ::batchlas::detail::for_each_host_item(batch, work, [&](int b) {
        if (mask != nullptr && mask[b] == 0) return;
        auto Ab = A_mut.batch_item(b);
        // A None side may be an empty view with batch size 1: never index it.
        using DenseView = MatrixView<Scalar, MatrixFormat::Dense>;
        const DenseView Ub = jobu != SvdVectors::None ? U.batch_item(b) : DenseView();
        const DenseView Vhb = jobvh != SvdVectors::None ? Vh.batch_item(b) : DenseView();
        typename base_type<Scalar>::type* sb = singular_values.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(k);

        std::vector<typename base_type<Scalar>::type> superb(static_cast<std::size_t>(std::max(0, k - 1)));
        lapack_int info = 0;
        // LAPACK's ?bdsqr never returns when A holds an infinity.
        if (!all_finite(Ab)) {
            std::fill_n(sb, k, std::numeric_limits<typename base_type<Scalar>::type>::quiet_NaN());
            if (jobu != SvdVectors::None) fill_nan(Ub);
            if (jobvh != SvdVectors::None) fill_nan(Vhb);
            info = 1;
        } else if constexpr (std::is_same_v<Scalar, float>) {
            info = LAPACKE_sgesvd(LAPACK_COL_MAJOR, lapack_jobu, lapack_jobvt, m, n,
                                  Ab.data_ptr(), Ab.ld(), sb,
                                  (jobu != SvdVectors::None) ? Ub.data_ptr() : nullptr,
                                  (jobu != SvdVectors::None) ? Ub.ld() : 1,
                                  (jobvh != SvdVectors::None) ? Vhb.data_ptr() : nullptr,
                                  (jobvh != SvdVectors::None) ? Vhb.ld() : 1,
                                  superb.data());
        } else if constexpr (std::is_same_v<Scalar, double>) {
            info = LAPACKE_dgesvd(LAPACK_COL_MAJOR, lapack_jobu, lapack_jobvt, m, n,
                                  Ab.data_ptr(), Ab.ld(), sb,
                                  (jobu != SvdVectors::None) ? Ub.data_ptr() : nullptr,
                                  (jobu != SvdVectors::None) ? Ub.ld() : 1,
                                  (jobvh != SvdVectors::None) ? Vhb.data_ptr() : nullptr,
                                  (jobvh != SvdVectors::None) ? Vhb.ld() : 1,
                                  superb.data());
        } else if constexpr (std::is_same_v<Scalar, std::complex<float>>) {
            info = LAPACKE_cgesvd(LAPACK_COL_MAJOR, lapack_jobu, lapack_jobvt, m, n,
                                  reinterpret_cast<lapack_complex_float*>(Ab.data_ptr()), Ab.ld(), sb,
                                  (jobu != SvdVectors::None) ? reinterpret_cast<lapack_complex_float*>(Ub.data_ptr()) : nullptr,
                                  (jobu != SvdVectors::None) ? Ub.ld() : 1,
                                  (jobvh != SvdVectors::None) ? reinterpret_cast<lapack_complex_float*>(Vhb.data_ptr()) : nullptr,
                                  (jobvh != SvdVectors::None) ? Vhb.ld() : 1,
                                  superb.data());
        } else if constexpr (std::is_same_v<Scalar, std::complex<double>>) {
            info = LAPACKE_zgesvd(LAPACK_COL_MAJOR, lapack_jobu, lapack_jobvt, m, n,
                                  reinterpret_cast<lapack_complex_double*>(Ab.data_ptr()), Ab.ld(), sb,
                                  (jobu != SvdVectors::None) ? reinterpret_cast<lapack_complex_double*>(Ub.data_ptr()) : nullptr,
                                  (jobu != SvdVectors::None) ? Ub.ld() : 1,
                                  (jobvh != SvdVectors::None) ? reinterpret_cast<lapack_complex_double*>(Vhb.data_ptr()) : nullptr,
                                  (jobvh != SvdVectors::None) ? Vhb.ld() : 1,
                                  superb.data());
        } else {
            throw batchlas::unsupported("gesvd_vendor (NETLIB): unsupported scalar type");
        }

        // The per-item status existed inside this loop and the throw destroyed
        // it: a batch-wide exception says nothing about WHICH item failed.
        // Record it first, and when the caller asked for status let the call
        // return normally so it can read every item rather than just the first
        // failure.
        if (info_out.size() >= static_cast<size_t>(batch)) {
            info_out[static_cast<size_t>(b)] = static_cast<int32_t>(info);
        } else if (info != 0) {
            throw batchlas::convergence_error("gesvd_vendor (NETLIB): LAPACKE gesvd failed");
        }
    });

    return ctx.create_event_after_external_work();
}

template <Backend B, typename Scalar>
size_t gesvd_vendor_buffer_size(Queue& /*ctx*/,
                                const MatrixView<Scalar, MatrixFormat::Dense>& /*A*/,
                                Span<typename base_type<Scalar>::type> /*singular_values*/,
                                const MatrixView<Scalar, MatrixFormat::Dense>& /*U*/,
                                const MatrixView<Scalar, MatrixFormat::Dense>& /*Vh*/,
                                SvdVectors /*jobu*/,
                                SvdVectors /*jobvh*/) {
    // LAPACKE path uses no user-provided workspace.
    return static_cast<size_t>(0);
}

}  // namespace backend

namespace backend {

template <Backend Back, typename Scalar>
Event getrs_vendor(Queue& ctx,
            const MatrixView<Scalar, MatrixFormat::Dense>& A,
            const MatrixView<Scalar, MatrixFormat::Dense>& B,
            Transpose transA,
            Span<int64_t> pivots,
            Span<std::byte> workspace) {
    // I4: the host loop reads the (possibly device-only, host-addressable here) mask itself.
    const std::uint8_t* const mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("getrs_vendor", A, B));
    BumpAllocator pool(workspace);
    auto A_view = A;
    auto B_view = B;
    auto piv = pivots;
    const int n = A_view.rows();
    const int batch = A_view.batch_size();
    auto piv_i32 = ::batchlas::detail::pivot_scratch(ctx, pool, n, batch);
    ::batchlas::detail::narrow_pivots(ctx, piv, piv_i32, n, batch, mask);
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.getrs", [=] {
        const auto work = ::batchlas::detail::host_product<Scalar>(n, n, B_view.cols());
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int i) {
            if (mask != nullptr && mask[i] == 0) return;
            columns_or_nan(B_view.batch_item(i), [&](Scalar* b, int cols) {
                return call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                    LAPACKE_sgetrs, LAPACKE_dgetrs, LAPACKE_cgetrs, LAPACKE_zgetrs,
                    Layout::ColMajor,
                    transA,
                    n,
                    cols,
                    A_view[i].data_ptr(),
                    A_view.ld(),
                    piv_i32.data() + i * n,
                    b,
                    B_view.ld());
            });
        });
    });
}

}  // namespace backend

namespace backend {

template <Backend Back, typename Scalar>
size_t getrs_vendor_buffer_size(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& A,
                         const MatrixView<Scalar, MatrixFormat::Dense>& B,
                         Transpose transA) {
    static_cast<void>(B);
    static_cast<void>(transA);
    return workspace_bytes([&](BumpAllocator& p) { return ::batchlas::detail::pivot_scratch(ctx, p, A.rows(), A.batch_size()); });
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
Event getrf_vendor(Queue& ctx,
            const MatrixView<Scalar, MatrixFormat::Dense>& A,
            Span<int64_t> pivots,
            Span<std::byte> workspace,
            Span<int32_t> info_out) {
    // I4: the host loop and the pivot copy skip an inactive item (matrix, pivots, info untouched).
    const std::uint8_t* const mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("getrf_vendor", A));
    BumpAllocator pool(workspace);
    auto A_view = A;
    auto piv = pivots;
    // An m x n item (B6): LAPACKE factors the whole matrix, min(m, n) pivots per item at stride min(m, n).
    const int m = A_view.rows(), n = A_view.cols(), mn = std::min(m, n);
    const int batch = A_view.batch_size();
    auto piv_i32 = ::batchlas::detail::pivot_scratch(ctx, pool, mn, batch);
    // See potrf above: the LAPACKE return was discarded, so a singular item
    // was indistinguishable from a factorised one (issue #73).
    auto info = info_out;
    const bool want_info = info.size() >= static_cast<size_t>(batch);

    (void)::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.getrf", [=] {
        const auto work = ::batchlas::detail::host_factorization<Scalar>(m, n, mn / 3.0);
        ::batchlas::detail::for_each_host_item(batch, work, [&](int i) {
            if (mask != nullptr && mask[i] == 0) return;
            auto st = call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                LAPACKE_sgetrf, LAPACKE_dgetrf, LAPACKE_cgetrf, LAPACKE_zgetrf,
                Layout::ColMajor,
                m,
                n,
                A_view[i].data_ptr(),
                A_view.ld(),
                piv_i32.data() + i * mn);
            if (want_info) info[i] = static_cast<int32_t>(st);
        });
    });
    return ::batchlas::detail::widen_pivots(ctx, piv_i32, piv, mn, batch, mask);
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
size_t getrf_vendor_buffer_size(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    return workspace_bytes([&](BumpAllocator& p) {
        return ::batchlas::detail::pivot_scratch(ctx, p, std::min(A.rows(), A.cols()), A.batch_size());
    });
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
Event getri_vendor(Queue& ctx,
            const MatrixView<Scalar, MatrixFormat::Dense>& A,
            const MatrixView<Scalar, MatrixFormat::Dense>& C,
            Span<int64_t> pivots,
            Span<std::byte> workspace,
            Span<int32_t> info_out) {
    // I4: the copy and the host loop skip an inactive item, whose C and info stay untouched.
    const auto mask_span = ::batchlas::detail::call_mask("getri_vendor", A, C);
    const std::uint8_t* const mask = ::batchlas::detail::mask_ptr(mask_span);
    BumpAllocator pool(workspace);
    auto A_view = A.with_batch_mask(mask_span);
    auto C_view = C.with_batch_mask(mask_span);
    auto piv = pivots;
    const int n = A_view.rows();
    const int batch = A_view.batch_size();
    auto piv_i32 = ::batchlas::detail::pivot_scratch(ctx, pool, n, batch);
    // See potrf above: the LAPACKE return was discarded, so an item with no
    // inverse was indistinguishable from one that inverted (issue #73).
    auto info = info_out;
    const bool want_info = info.size() >= static_cast<size_t>(batch);
    // ld- and stride-aware; submit_host_task waits for it before the LAPACKE calls.
    (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(ctx, C_view, A_view);
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.getri", [=] {
        auto piv_in = piv.as_span<int64_t>();
        const auto work = ::batchlas::detail::host_factorization<Scalar>(n, n, n * 0.7);
        ::batchlas::detail::for_each_host_item(batch, work, [&](int b) {
            if (mask != nullptr && mask[b] == 0) return;
            auto Cb = C_view[b];
            for (int i = 0; i < n; ++i) {
                piv_i32[b * n + i] = static_cast<int>(piv_in[b * n + i]);
            }

            auto st = call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                LAPACKE_sgetri, LAPACKE_dgetri, LAPACKE_cgetri, LAPACKE_zgetri,
                Layout::ColMajor,
                n,
                Cb.data_ptr(),
                Cb.ld(),
                piv_i32.data() + b * n);
            if (st < 0) fill_nan(C_view.batch_item(b));
            if (want_info) info[b] = static_cast<int32_t>(st);
        });
    });
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
size_t getri_vendor_buffer_size(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& A) {
    return workspace_bytes([&](BumpAllocator& p) { return ::batchlas::detail::pivot_scratch(ctx, p, A.rows(), A.batch_size()); });
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
Event geqrf_vendor(Queue& ctx,
            const MatrixView<Scalar, MatrixFormat::Dense>& A,
            Span<Scalar> tau,
            Span<std::byte> workspace) {
    // I4: the host loop reads the (possibly device-only, host-addressable here) mask itself;
    // an inactive item's A and tau are untouched.
    const std::uint8_t* const mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("geqrf_vendor", A));
    static_cast<void>(workspace);
    auto A_view = A;
    auto tau_view = tau;
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.geqrf", [=] {
        int m = A_view.rows();
        int n = A_view.cols();
        const auto work = ::batchlas::detail::host_factorization<Scalar>(m, n, std::min(m, n));
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int i) {
            if (mask != nullptr && mask[i] == 0) return;
            const int k = std::min(m, n);
            const auto st = call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                LAPACKE_sgeqrf, LAPACKE_dgeqrf, LAPACKE_cgeqrf, LAPACKE_zgeqrf,
                Layout::ColMajor,
                m,
                n,
                A_view[i].data_ptr(),
                A_view.ld(),
                tau_view.data() + i * k);
            if (st < 0) {
                fill_nan(A_view.batch_item(i));
                fill_nan(MatrixView<Scalar, MatrixFormat::Dense>(tau_view.data() + i * k, k, 1, k));
            }
        });
    });
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
size_t geqrf_vendor_buffer_size(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& A,
                         Span<Scalar> tau) {
    static_cast<void>(ctx);
    static_cast<void>(A);
    static_cast<void>(tau);
    return 0;
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
Event orgqr_vendor(Queue& ctx,
            const MatrixView<Scalar, MatrixFormat::Dense>& A,
            Span<Scalar> tau,
            Span<std::byte> workspace) {
    // I4, as geqrf_vendor: an inactive item's A is untouched.
    const std::uint8_t* const mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("orgqr_vendor", A));
    static_cast<void>(workspace);
    auto A_view = A;
    auto tau_view = tau;
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "netlib.orgqr", [=] {
        int m = A_view.rows();
        int n = A_view.cols();
        int k = std::min(m, n);
        const auto work = ::batchlas::detail::host_factorization<Scalar>(m, n, k);
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int i) {
            if (mask != nullptr && mask[i] == 0) return;
            const auto st = call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                LAPACKE_sorgqr, LAPACKE_dorgqr, LAPACKE_cungqr, LAPACKE_zungqr,
                Layout::ColMajor,
                m,
                n,
                k,
                A_view[i].data_ptr(),
                A_view.ld(),
                tau_view.data() + i * k);
            if (st < 0) fill_nan(A_view.batch_item(i));
        });
    });
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
size_t orgqr_vendor_buffer_size(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& A,
                         Span<Scalar> tau) {
    static_cast<void>(ctx);
    static_cast<void>(A);
    static_cast<void>(tau);
    return 0;
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
Event ormqr_vendor(Queue& ctx,
                  const MatrixView<Scalar, MatrixFormat::Dense>& A,
                  const MatrixView<Scalar, MatrixFormat::Dense>& C,
                  Side side,
                  Transpose trans,
                  Span<Scalar> tau,
                  Span<std::byte> workspace) {
    // I4, as geqrf_vendor: an inactive item's C is untouched.
    const std::uint8_t* const mask = ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("ormqr_vendor", A, C));
    auto A_view = A;
    auto C_view = C;
    auto tau_view = tau;
    return ::batchlas::detail::submit_host_task<Scalar>(ctx, "lapacke.ormqr_vendor", [=] {
        static_cast<void>(workspace);
        const int m = C_view.rows();
        const int k = std::min(A_view.rows(), A_view.cols());
        const auto work = ::batchlas::detail::host_product<Scalar>(m, C_view.cols(), 2.0 * k);
        ::batchlas::detail::for_each_host_item(A_view.batch_size(), work, [&](int i) {
            if (mask != nullptr && mask[i] == 0) return;
            const auto apply = [&](Scalar* c, int cols) {
                return call_backend_nh_r<Scalar, BackendLibrary::LAPACKE>(
                    LAPACKE_sormqr, LAPACKE_dormqr, LAPACKE_cunmqr, LAPACKE_zunmqr,
                    Layout::ColMajor,
                    side,
                    trans,
                    m,
                    cols,
                    k,
                    A_view[i].data_ptr(),
                    A_view.ld(),
                    tau_view.data() + i * k,
                    c,
                    C_view.ld());
            };
            if (side == Side::Left) {
                columns_or_nan(C_view.batch_item(i), apply);
            } else if (apply(C_view[i].data_ptr(), C_view.cols()) < 0) {
                fill_nan(C_view.batch_item(i));
            }
        });
    });
}

template <Backend B, typename Scalar>
size_t ormqr_vendor_buffer_size(Queue& ctx,
                                const MatrixView<Scalar, MatrixFormat::Dense>& A,
                                const MatrixView<Scalar, MatrixFormat::Dense>& C,
                                Side side,
                                Transpose trans,
                                Span<Scalar> tau) {
    static_cast<void>(ctx);
    static_cast<void>(A);
    static_cast<void>(C);
    static_cast<void>(side);
    static_cast<void>(trans);
    static_cast<void>(tau);
    return static_cast<size_t>(0);
}

}  // namespace backend

namespace backend {

template <Backend B, typename Scalar>
size_t potrf_vendor_buffer_size(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& descrA,
                         Uplo uplo) {
    static_cast<void>(ctx);
    static_cast<void>(descrA);
    static_cast<void>(uplo);
    return 0;
}

}  // namespace backend

// ONLY `backend::*_vendor` rows: a public-op row would duplicate src/ops/.
// evidence: docs/design/runtime-internals.md#runtime-internals-vendor-tus-instantiate-only-vendor-symbols
#define B_ Backend::NETLIB

// Local shim: there is no _BACKEND_FORMAT_OP for backend::spmm_vendor.
#define NETLIB_FORMAT_BACKEND_OP(B, fp, F, OP) \
    BATCHLAS_INSTANTIATE(sig::OP<BATCHLAS_UNPAREN fp BATCHLAS_COMMA F>, backend::OP, B, BATCHLAS_UNPAREN fp, F)

#define NETLIB_OPS(B, fp) \
    NETLIB_FORMAT_BACKEND_OP(B, fp, MatrixFormat::CSR, spmm_vendor) \
    NETLIB_FORMAT_BACKEND_OP(B, fp, MatrixFormat::CSR, spmm_vendor_buffer_size) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, gemm_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, gemv_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, trsm_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, trmm_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, geqrf_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, geqrf_vendor_buffer_size) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, getrs_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, getrs_vendor_buffer_size) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, getrf_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, getrf_vendor_buffer_size) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, getri_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, getri_vendor_buffer_size) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, ormqr_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, ormqr_vendor_buffer_size) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, orgqr_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, orgqr_vendor_buffer_size) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, potrf_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, potrf_vendor_buffer_size) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, syev_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, syev_vendor_buffer_size) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, gesvd_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, gesvd_vendor_buffer_size)

// hemm/herk/her2k are complex-only, so they get their own table.
#define NETLIB_SYMMETRIC_OPS(B, fp) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, symm_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, syrk_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, syr2k_vendor)

#define NETLIB_COMPLEX_OPS(B, fp) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, hemm_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, herk_vendor) \
    BATCHLAS_INSTANTIATE_BACKEND_OP(B, fp, her2k_vendor)

// Instantiate for the floating-point types of interest.
BATCHLAS_FOR_EACH_SCALAR_TYPE_1(NETLIB_OPS, B_)
BATCHLAS_FOR_EACH_SCALAR_TYPE_1(NETLIB_SYMMETRIC_OPS, B_)
BATCHLAS_FOR_EACH_COMPLEX_TYPE_1(NETLIB_COMPLEX_OPS, B_)

#undef NETLIB_OPS
#undef NETLIB_SYMMETRIC_OPS
#undef NETLIB_COMPLEX_OPS
#undef NETLIB_FORMAT_BACKEND_OP
#undef B_
}  // namespace batchlas
