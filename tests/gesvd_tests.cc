// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <batchlas/backend_config.h>
#include <batchlas/blas/linalg.hh>
// gesvdj_cta and GesvdjParams: the `info` cases below reach the Jacobi tier
// directly, because ops::gesvd::launch hands it a default-constructed GesvdjParams
// and so no sweep cap is reachable from the public entry point.
#include <batchlas/blas/extensions.hh>
#include <batchlas/sycl_interop.hh>
#include <batchlas/tuning_params.hh>
#include <batchlas/util/env.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-vector.hh>

#include <batchlas/verify/reference.hh>
#include <batchlas/verify/tolerance.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <tests/test_support/storage.hh>
#include <tests/test_utils.hh>
#include <tests/eigen_verify.hh>

#include <src/ops/gesvd/choice.hh>
#include <src/ops/gesvd/gesvd_native.hh>
#include <src/util/resident_capacity.hh>

using namespace batchlas;
namespace ts = test_support;

template <typename Scalar, Backend B>
struct GesvdConfig {
    using ScalarType = Scalar;
    static constexpr Backend BackendVal = B;
};

// Blocked runs on a GPU backend and, vendor-free, on the host (select::natives_run_on); Jacobi and
// Cta stay GPU-only.
template <Backend B>
inline constexpr bool kBlockedRuns = B == Backend::CUDA || B == Backend::ROCM ||
                                     (B == Backend::NETLIB && select::kHostNative);

template <template <typename, Backend> class Config>
struct backend_real_types {
    using tuple_type = decltype(std::tuple_cat(
#if BATCHLAS_HAS_HOST_BACKEND && BATCHLAS_HAS_CPU_TARGET
        std::tuple<Config<float, Backend::NETLIB>,
                   Config<double, Backend::NETLIB>>{},
#endif
#if BATCHLAS_HAS_CUDA_BACKEND
        std::tuple<Config<float, Backend::CUDA>,
                   Config<double, Backend::CUDA>>{},
#endif
#if BATCHLAS_HAS_ROCM_BACKEND
        std::tuple<Config<float, Backend::ROCM>,
                   Config<double, Backend::ROCM>>{},
#endif
        std::tuple<>{}));

    using type = typename test_utils::tuple_to_types<tuple_type>::type;
};

template <template <typename, Backend> class Config>
struct backend_complex_types {
    using tuple_type = decltype(std::tuple_cat(
#if BATCHLAS_HAS_HOST_BACKEND && BATCHLAS_HAS_CPU_TARGET
        std::tuple<Config<std::complex<float>, Backend::NETLIB>,
                   Config<std::complex<double>, Backend::NETLIB>>{},
#endif
#if BATCHLAS_HAS_CUDA_BACKEND
        std::tuple<Config<std::complex<float>, Backend::CUDA>,
                   Config<std::complex<double>, Backend::CUDA>>{},
#endif
#if BATCHLAS_HAS_ROCM_BACKEND
        std::tuple<Config<std::complex<float>, Backend::ROCM>,
                   Config<std::complex<double>, Backend::ROCM>>{},
#endif
        std::tuple<>{}));

    using type = typename test_utils::tuple_to_types<tuple_type>::type;
};

using GesvdTestTypes = typename backend_real_types<GesvdConfig>::type;
using GesvdHermitianComplexTestTypes = typename backend_complex_types<GesvdConfig>::type;

template <typename Config>
class GesvdTest : public test_utils::BatchLASTest<Config> {
protected:
    using Scalar = typename Config::ScalarType;
    using Real = typename base_type<Scalar>::type;
    static constexpr Backend B = Config::BackendVal;

};

template <typename Config>
class GesvdHermitianComplexTest : public test_utils::BatchLASTest<Config> {
protected:
    using Scalar = typename Config::ScalarType;
    using Real = typename base_type<Scalar>::type;
    static constexpr Backend B = Config::BackendVal;
};

// Complex GENERAL input, as distinct from the Hermitian-complex fixture above.
// The suite had no such case at all: blocked runs complex only Hermitian (can_run),
// so before gesvdj_cta covered the 33..64 band these shapes fell through to
// Vendor and threw.
template <typename Config>
class GesvdGeneralComplexTest : public test_utils::BatchLASTest<Config> {
protected:
    using Scalar = typename Config::ScalarType;
    using Real = typename base_type<Scalar>::type;
    static constexpr Backend B = Config::BackendVal;

    // ops::gesvd::gesvd_jacobi_max_dim at this device's budget: at the 99 KiB opt-in only
    // complex<double> with vectors misses the C=64 rung (gesvdj_cta_tests pins both budgets).
    int max_dim_with_vectors() const {
        const std::size_t budget =
            resident::device_slm_budget(this->ctx->device().get_property(DeviceProperty::LOCAL_MEM_SIZE));
        const int cap = static_cast<int>(ops::gesvd::gesvd_jacobi_max_dim<Scalar>(true, budget));
        if (!test_utils::kSlmCappedAt48KiB) {
            EXPECT_EQ(cap, (std::is_same_v<Scalar, std::complex<double>> ? 32 : 64)) << "budget " << budget;
        }
        return cap;
    }
};

TYPED_TEST_SUITE(GesvdTest, GesvdTestTypes);
TYPED_TEST_SUITE(GesvdHermitianComplexTest, GesvdHermitianComplexTestTypes);
TYPED_TEST_SUITE(GesvdGeneralComplexTest, GesvdHermitianComplexTestTypes);

TYPED_TEST(GesvdTest, ValuesOnlyMatchesLapacke) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    // The reference is LAPACKE, or vendor-free the host Jacobi of expect_singular_values_match_lapacke.
    const int n = 8;
    const int batch = 3;

    Matrix<Scalar, MatrixFormat::Dense> A = Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, false, batch, 1337);
    Matrix<Scalar, MatrixFormat::Dense> A_ref(n, n, batch);
    MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

    UnifiedVector<Real> s(static_cast<size_t>(n) * static_cast<size_t>(batch));
    Matrix<Scalar, MatrixFormat::Dense> U_dummy(n, n, batch);
    Matrix<Scalar, MatrixFormat::Dense> Vh_dummy(n, n, batch);

    const size_t ws_bytes = gesvd_buffer_size(*this->ctx,
                                                  A,
                                                  s.to_span(),
                                                  U_dummy,
                                                  Vh_dummy,
                                                  SvdVectors::None,
                                                  SvdVectors::None);
    UnifiedVector<std::byte> ws(ws_bytes);

    auto evt = gesvd(*this->ctx,
                        A,
                        s.to_span(),
                        U_dummy,
                        Vh_dummy,
                        SvdVectors::None,
                        SvdVectors::None,
                        ws.to_span());
    evt.wait();

    test_utils::expect_singular_values_match_lapacke(A_ref, s);
}

namespace {

// BATCHLAS_GESVD_BIDIAG=normal selects the old normal-equations bidiagonal path, kept only so the
// three solvers can be A/B'd: it squares the condition number (~4e-1 relative error at kappa = 1e4),
// so the checks below that it reaches carry their own bound or slack.
inline bool gesvd_bidiag_is_normal_equations() {
    const char* v = std::getenv("BATCHLAS_GESVD_BIDIAG");
    return v != nullptr && std::string(v) == "normal";
}

// The cta provider always takes the normal-equations bidiagonal path, which squares the condition
// number. Measured c needed for orthogonality: ~52 float, ~113 double. The factors keep the bounds
// accepted on 2026-10-09 (64 n eps float, 128 n eps double), tighter than orthogonality_rotations'
// c = 256. Pass it to the orthogonality checks of results produced by a "cta" pin on a real-typed
// input (the Hermitian complex cta case measures c ~ 2.8 and needs none).
template <typename Real>
inline batchlas::verify::Slack gesvd_cta_slack() {
    return {std::is_same_v<Real, float> ? 0.25 : 0.5,
            "gesvd cta provider solves the bidiagonal directly since defect 18 (measured c 3.2 float / 4.8 double at n=16); the normal-equations path it replaced fails 64 / 128 n eps (U 1.7e-3 float, 8.4e-12 double, case AN), as BATCHLAS_GESVD_BIDIAG=normal still shows"};
}

template <typename Scalar, Backend B>
std::string run_gesvd_with_provider(Queue& ctx,
                                    Matrix<Scalar, MatrixFormat::Dense>& A,
                                    UnifiedVector<typename base_type<Scalar>::type>& s,
                                    Matrix<Scalar, MatrixFormat::Dense>& U,
                                    Matrix<Scalar, MatrixFormat::Dense>& Vh,
                                    SvdVectors jobu,
                                    SvdVectors jobvh,
                                    const char* provider,
                                    std::optional<Uplo> hermitian_uplo = std::nullopt) {
    // A pin is a ScopedPin: a refused one throws (R6) and lands in the returned message.
    std::optional<select::ScopedPin<ops::gesvd::GesvdChoice>> pin;
    if (provider != nullptr) {
        pin.emplace("gesvd", std::string_view(provider));
    }

    try {
        const size_t ws_bytes = hermitian_uplo.has_value()
            ? gesvd_buffer_size(ctx,
                                   A,
                                   s.to_span(),
                                   U,
                                   Vh,
                                   jobu,
                                   jobvh,
                                   *hermitian_uplo)
            : gesvd_buffer_size(ctx,
                                   A,
                                   s.to_span(),
                                   U,
                                   Vh,
                                   jobu,
                                   jobvh);
        UnifiedVector<std::byte> ws(ws_bytes);
        auto evt = hermitian_uplo.has_value()
            ? gesvd(ctx,
                       A,
                       s.to_span(),
                       U,
                       Vh,
                       jobu,
                       jobvh,
                       *hermitian_uplo,
                       ws.to_span())
            : gesvd(ctx,
                       A,
                       s.to_span(),
                       U,
                       Vh,
                       jobu,
                       jobvh,
                       ws.to_span());
        evt.wait();
    } catch (const std::exception& ex) {
        return ex.what();
    }

    return {};
}

// s (k values per item, packed) against ref[item] over @p items at Check::values, relative to the
// largest reference value; no items, nothing to check.
template <typename Real>
void expect_singular_values_near(const UnifiedVector<Real>& s, const std::vector<std::vector<double>>& ref, int k, int batch,
                                 const std::vector<int>& items) {
    if (items.empty()) return;
    double scale = 0.0;
    for (int b : items)
        for (double r : ref[static_cast<size_t>(b)]) scale = batchlas::verify::nanmax(scale, std::fabs(r));
    const VectorView<Real> w(const_cast<Real*>(s.data()), k, batch);
    const double err = MatrixView<Real, MatrixFormat::Dense>::values_error(w, ref, scale, items);
    EXPECT_VERIFY(Real, batchlas::verify::Check::values, k, err);
}

// s against another run's values (thin vs full, blocked vs unblocked) at Check::values, every item.
template <typename Real>
void expect_singular_values_agree(const UnifiedVector<Real>& s, const UnifiedVector<Real>& s_ref, int k, int batch) {
    std::vector<std::vector<double>> ref(static_cast<size_t>(batch));
    for (int b = 0; b < batch; ++b)
        ref[static_cast<size_t>(b)].assign(s_ref.begin() + static_cast<std::ptrdiff_t>(b) * k, s_ref.begin() + static_cast<std::ptrdiff_t>(b + 1) * k);
    expect_singular_values_near(s, ref, k, batch, VectorView<Real>(const_cast<Real*>(s.data()), k, batch).all_items());
}

template <typename Real>
void expect_sorted_singular_values(const UnifiedVector<Real>& s,
                                   int n,
                                   int batch,
                                   const std::vector<Real>& expected_desc) {
    ASSERT_EQ(static_cast<int>(expected_desc.size()), n);
    const std::vector<std::vector<double>> ref(static_cast<size_t>(batch), std::vector<double>(expected_desc.begin(), expected_desc.end()));
    expect_singular_values_near(s, ref, n, batch, VectorView<Real>(const_cast<Real*>(s.data()), n, batch).all_items());
}

// Orthogonality_rotations n is the number of vectors checked: M.cols() here, and M.rows() for
// expect_orthonormal_rows (the columns of M^H).
template <typename Scalar>
void expect_orthonormal_columns(Queue& ctx, const Matrix<Scalar, MatrixFormat::Dense>& M,
                                batchlas::verify::Slack slack = {1.0, "-"}) {
    using Real = typename base_type<Scalar>::type;
    const double err = MatrixView<Scalar, MatrixFormat::Dense>::orthogonality(ctx, M, M.all_items());
    if (std::is_same_v<Real, float> && gesvd_bidiag_is_normal_equations()) {
        const batchlas::verify::Slack normal{0.5, "BATCHLAS_GESVD_BIDIAG=normal squares the condition number: measured once, ThinTallUnderNormalEquationsBidiag n=48, c 7.18 (2.05e-5); a whole-binary sweep under BIDIAG=normal is not measured. Accepted bound 128 n eps (0.5x of c=256)"};
        // A tighter slack the caller passed wins, with its own reason.
        EXPECT_VERIFY_SLACK(Scalar, batchlas::verify::Check::orthogonality_rotations, M.cols(), err, slack.factor < normal.factor ? slack : normal);
    } else if (slack.factor != 1.0) {
        EXPECT_VERIFY_SLACK(Scalar, batchlas::verify::Check::orthogonality_rotations, M.cols(), err, slack);
    } else {
        EXPECT_VERIFY(Scalar, batchlas::verify::Check::orthogonality_rotations, M.cols(), err);
    }
}

// Rows are orthonormal when the columns of M^H are.
template <typename Scalar>
void expect_orthonormal_rows(Queue& ctx, const Matrix<Scalar, MatrixFormat::Dense>& M,
                             batchlas::verify::Slack slack = {1.0, "-"}) {
    Matrix<Scalar, MatrixFormat::Dense> Mh(M.cols(), M.rows(), M.batch_size());
    for (int b = 0; b < M.batch_size(); ++b) {
        auto Mb = M.batch_item(b);
        auto Hb = Mh.batch_item(b);
        for (int j = 0; j < M.cols(); ++j) {
            for (int i = 0; i < M.rows(); ++i) {
                Hb(j, i, 0) = MatrixView<Scalar, MatrixFormat::Dense>::conj(Mb(i, j, 0));
            }
        }
    }
    expect_orthonormal_columns(ctx, Mh, slack);
}

// ||A - U S V^H||_F / ||A||_F (MatrixView::svd_residual) at Check::factorization, every item.
template <typename Scalar>
void expect_reconstruction(Queue& ctx, const Matrix<Scalar, MatrixFormat::Dense>& A_ref,
                           const UnifiedVector<typename base_type<Scalar>::type>& s,
                           const Matrix<Scalar, MatrixFormat::Dense>& U,
                           const Matrix<Scalar, MatrixFormat::Dense>& Vh) {
    using Real = typename base_type<Scalar>::type;
    using MV = MatrixView<Scalar, MatrixFormat::Dense>;
    const int m = A_ref.rows(), n = A_ref.cols(), k = std::min(m, n);
    const VectorView<Real> sv(const_cast<Real*>(s.data()), k, A_ref.batch_size());
    const double err = MV::svd_residual(ctx, A_ref, U, sv, Vh, A_ref.all_items());
    EXPECT_VERIFY(Scalar, batchlas::verify::Check::factorization, std::max(m, n), err);
}

TYPED_TEST(GesvdHermitianComplexTest, ValuesOnlyMatchesLapacke) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    // The reference is LAPACKE, or vendor-free the host Jacobi of expect_singular_values_match_lapacke.
    const int n = 12;
    const int batch = 2;

    Matrix<Scalar, MatrixFormat::Dense> A = Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, true, batch, 4242);
    Matrix<Scalar, MatrixFormat::Dense> A_ref(n, n, batch);
    MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

    UnifiedVector<Real> s(static_cast<size_t>(n) * static_cast<size_t>(batch));
    Matrix<Scalar, MatrixFormat::Dense> U_dummy(1, 1, batch);
    Matrix<Scalar, MatrixFormat::Dense> Vh_dummy(1, 1, batch);

    const size_t ws_bytes = gesvd_buffer_size(*this->ctx,
                                                 A,
                                                 s.to_span(),
                                                 U_dummy,
                                                 Vh_dummy,
                                                 SvdVectors::None,
                                                 SvdVectors::None,
                                                 Uplo::Lower);
    UnifiedVector<std::byte> ws(ws_bytes);

    auto evt = gesvd(*this->ctx,
                        A,
                        s.to_span(),
                        U_dummy,
                        Vh_dummy,
                        SvdVectors::None,
                        SvdVectors::None,
                        Uplo::Lower,
                        ws.to_span());
    evt.wait();

    test_utils::expect_singular_values_match_lapacke(A_ref, s);
}

TYPED_TEST(GesvdHermitianComplexTest, BlockedProviderFullVectorsMatchHermitianSvd) {
    using Scalar = typename TestFixture::Scalar;
    constexpr Backend B = TestFixture::B;

    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        const int n = 48;
        const int batch = 2;

        auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, true, batch, 5151);
        Matrix<Scalar, MatrixFormat::Dense> A_ref(n, n, batch);
        MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

        UnifiedVector<typename base_type<Scalar>::type> s(static_cast<size_t>(n) * static_cast<size_t>(batch));
        Matrix<Scalar, MatrixFormat::Dense> U(n, n, batch);
        Matrix<Scalar, MatrixFormat::Dense> Vh(n, n, batch);

        const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx,
                                                                   A,
                                                                   s,
                                                                   U,
                                                                   Vh,
                                                                   SvdVectors::All,
                                                                   SvdVectors::All,
                                                                   "blocked",
                                                                   Uplo::Lower);
        ASSERT_TRUE(err.empty()) << err;

        test_utils::expect_singular_values_match_lapacke(A_ref, s);
        expect_orthonormal_columns(*this->ctx, U);
        expect_orthonormal_rows(*this->ctx, Vh);
        expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
    }
}

TYPED_TEST(GesvdHermitianComplexTest, CtaProviderFullVectorsMatchHermitianSvd) {
    using Scalar = typename TestFixture::Scalar;
    constexpr Backend B = TestFixture::B;

    if constexpr (B != Backend::CUDA) {
        GTEST_SKIP() << "CTA native provider is only covered on CUDA in this test pass.";
    } else {
        const int n = 16;
        const int batch = 2;

        auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, true, batch, 6161);
        Matrix<Scalar, MatrixFormat::Dense> A_ref(n, n, batch);
        MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

        UnifiedVector<typename base_type<Scalar>::type> s(static_cast<size_t>(n) * static_cast<size_t>(batch));
        Matrix<Scalar, MatrixFormat::Dense> U(n, n, batch);
        Matrix<Scalar, MatrixFormat::Dense> Vh(n, n, batch);

        const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx,
                                                                   A,
                                                                   s,
                                                                   U,
                                                                   Vh,
                                                                   SvdVectors::All,
                                                                   SvdVectors::All,
                                                                   "cta",
                                                                   Uplo::Lower);
        ASSERT_TRUE(err.empty()) << err;

        test_utils::expect_singular_values_match_lapacke(A_ref, s);
        expect_orthonormal_columns(*this->ctx, U);
        expect_orthonormal_rows(*this->ctx, Vh);
        expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
    }
}

template <typename Scalar>
Matrix<Scalar, MatrixFormat::Dense> make_repeated_tiny_spectrum_matrix(int n, int batch) {
    using Real = typename base_type<Scalar>::type;
    Matrix<Scalar, MatrixFormat::Dense> A = Matrix<Scalar, MatrixFormat::Dense>::Zeros(n, n, batch);

    std::vector<Real> diag(static_cast<size_t>(n), Real(0));
    if (n > 0) diag[0] = Real(10);
    if (n > 1) diag[1] = Real(10);
    for (int i = 2; i < std::max(2, n - 2); ++i) {
        diag[static_cast<size_t>(i)] = std::max<Real>(Real(0.5), Real(9.0) - Real(0.1 * (i - 2)));
    }
    if (n > 2) diag[static_cast<size_t>(n - 2)] = Real(1e-4);
    if (n > 3) diag[static_cast<size_t>(n - 1)] = Real(1e-7);

    for (int b = 0; b < batch; ++b) {
        auto Ab = A.batch_item(b);
        const int shift = (3 * b) % std::max(1, n);
        for (int i = 0; i < n; ++i) {
            const int src = (i + shift) % std::max(1, n);
            Ab(i, i, 0) = static_cast<Scalar>(diag[static_cast<size_t>(src)]);
        }
    }

    return A;
}

struct GesvdJobCase {
    SvdVectors jobu;
    SvdVectors jobvh;
    const char* name;
};

constexpr std::array<GesvdJobCase, 4> kGesvdJobCases{{
    {SvdVectors::None, SvdVectors::None, "NN"},
    {SvdVectors::All, SvdVectors::None, "AN"},
    {SvdVectors::None, SvdVectors::All, "NA"},
    {SvdVectors::All, SvdVectors::All, "AA"},
}};

}  // namespace

TYPED_TEST(GesvdTest, BlockedProviderCoversAllJobCombinations) {
    using Scalar = typename TestFixture::Scalar;
    constexpr Backend B = TestFixture::B;

    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        const int n = 64;
        const int batch = 2;

        for (size_t case_idx = 0; case_idx < kGesvdJobCases.size(); ++case_idx) {
            const auto& job = kGesvdJobCases[case_idx];
            SCOPED_TRACE(std::string("provider=blocked case=") + job.name);

            auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, false, batch, 4000u + static_cast<unsigned>(case_idx));
            Matrix<Scalar, MatrixFormat::Dense> A_ref(n, n, batch);
            MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

            UnifiedVector<typename base_type<Scalar>::type> s(static_cast<size_t>(n) * static_cast<size_t>(batch));
            Matrix<Scalar, MatrixFormat::Dense> U(n, n, batch);
            Matrix<Scalar, MatrixFormat::Dense> Vh(n, n, batch);

            const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx,
                                                                       A,
                                                                       s,
                                                                       U,
                                                                       Vh,
                                                                       job.jobu,
                                                                       job.jobvh,
                                                                       "blocked");
            ASSERT_TRUE(err.empty()) << err;

            test_utils::expect_singular_values_match_lapacke(A_ref, s);
            if (job.jobu == SvdVectors::All) {
                expect_orthonormal_columns(*this->ctx, U);
            }
            if (job.jobvh == SvdVectors::All) {
                expect_orthonormal_rows(*this->ctx, Vh);
            }
            if (job.jobu == SvdVectors::All && job.jobvh == SvdVectors::All) {
                expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
            }
        }
    }
}

TYPED_TEST(GesvdTest, CtaProviderCoversAllJobCombinations) {
    using Scalar = typename TestFixture::Scalar;
    constexpr Backend B = TestFixture::B;

    if constexpr (B != Backend::CUDA) {
        GTEST_SKIP() << "CTA native provider is only covered on CUDA in this test pass.";
    } else {
        const int n = 16;
        const int batch = 2;

        for (size_t case_idx = 0; case_idx < kGesvdJobCases.size(); ++case_idx) {
            const auto& job = kGesvdJobCases[case_idx];
            SCOPED_TRACE(std::string("provider=cta case=") + job.name);

            auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, false, batch, 5000u + static_cast<unsigned>(case_idx));
            Matrix<Scalar, MatrixFormat::Dense> A_ref(n, n, batch);
            MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

            UnifiedVector<typename base_type<Scalar>::type> s(static_cast<size_t>(n) * static_cast<size_t>(batch));
            Matrix<Scalar, MatrixFormat::Dense> U(n, n, batch);
            Matrix<Scalar, MatrixFormat::Dense> Vh(n, n, batch);

            const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx,
                                                                       A,
                                                                       s,
                                                                       U,
                                                                       Vh,
                                                                       job.jobu,
                                                                       job.jobvh,
                                                                       "cta");
            ASSERT_TRUE(err.empty()) << err;

            test_utils::expect_singular_values_match_lapacke(A_ref, s);
            if (job.jobu == SvdVectors::All) {
                expect_orthonormal_columns(*this->ctx, U, gesvd_cta_slack<typename TestFixture::Real>());
            }
            if (job.jobvh == SvdVectors::All) {
                expect_orthonormal_rows(*this->ctx, Vh, gesvd_cta_slack<typename TestFixture::Real>());
            }
            if (job.jobu == SvdVectors::All && job.jobvh == SvdVectors::All) {
                expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
            }
        }
    }
}

TYPED_TEST(GesvdTest, BlockedProviderHandlesRepeatedAndTinySingularValues) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        const int n = 64;
        const int batch = 2;

        auto A = make_repeated_tiny_spectrum_matrix<Scalar>(n, batch);
        Matrix<Scalar, MatrixFormat::Dense> A_ref(n, n, batch);
        MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

        UnifiedVector<Real> s(static_cast<size_t>(n) * static_cast<size_t>(batch));
        Matrix<Scalar, MatrixFormat::Dense> U(n, n, batch);
        Matrix<Scalar, MatrixFormat::Dense> Vh(n, n, batch);

        const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx,
                                                                   A,
                                                                   s,
                                                                   U,
                                                                   Vh,
                                                                   SvdVectors::All,
                                                                   SvdVectors::All,
                                                                   "blocked");
        ASSERT_TRUE(err.empty()) << err;

        std::vector<Real> expected(static_cast<size_t>(n), Real(0));
        if (n > 0) expected[0] = Real(10);
        if (n > 1) expected[1] = Real(10);
        for (int i = 2; i < std::max(2, n - 2); ++i) {
            expected[static_cast<size_t>(i)] = std::max<Real>(Real(0.5), Real(9.0) - Real(0.1 * (i - 2)));
        }
        if (n > 2) expected[static_cast<size_t>(n - 2)] = Real(1e-4);
        if (n > 3) expected[static_cast<size_t>(n - 1)] = Real(1e-7);
        std::sort(expected.begin(), expected.end(), std::greater<Real>());

        expect_sorted_singular_values(s, n, batch, expected);
        expect_orthonormal_columns(*this->ctx, U);
        expect_orthonormal_rows(*this->ctx, Vh);
        expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
    }
}

TYPED_TEST(GesvdTest, CtaProviderHandlesRepeatedAndTinySingularValues) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    if constexpr (B != Backend::CUDA) {
        GTEST_SKIP() << "CTA native provider is only covered on CUDA in this test pass.";
    } else {
        const int n = 16;
        const int batch = 2;

        auto A = make_repeated_tiny_spectrum_matrix<Scalar>(n, batch);
        Matrix<Scalar, MatrixFormat::Dense> A_ref(n, n, batch);
        MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

        UnifiedVector<Real> s(static_cast<size_t>(n) * static_cast<size_t>(batch));
        Matrix<Scalar, MatrixFormat::Dense> U(n, n, batch);
        Matrix<Scalar, MatrixFormat::Dense> Vh(n, n, batch);

        const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx,
                                                                   A,
                                                                   s,
                                                                   U,
                                                                   Vh,
                                                                   SvdVectors::All,
                                                                   SvdVectors::All,
                                                                   "cta");
        ASSERT_TRUE(err.empty()) << err;

        std::vector<Real> expected(static_cast<size_t>(n), Real(0));
        if (n > 0) expected[0] = Real(10);
        if (n > 1) expected[1] = Real(10);
        for (int i = 2; i < std::max(2, n - 2); ++i) {
            expected[static_cast<size_t>(i)] = std::max<Real>(Real(0.5), Real(9.0) - Real(0.1 * (i - 2)));
        }
        if (n > 2) expected[static_cast<size_t>(n - 2)] = Real(1e-4);
        if (n > 3) expected[static_cast<size_t>(n - 1)] = Real(1e-7);
        std::sort(expected.begin(), expected.end(), std::greater<Real>());

        expect_sorted_singular_values(s, n, batch, expected);
        expect_orthonormal_columns(*this->ctx, U, gesvd_cta_slack<typename TestFixture::Real>());
        expect_orthonormal_rows(*this->ctx, Vh, gesvd_cta_slack<typename TestFixture::Real>());
        expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
    }
}

TYPED_TEST(GesvdTest, BlockedProviderTallRectangularFullVectors) {
    using Scalar = typename TestFixture::Scalar;
    constexpr Backend B = TestFixture::B;

    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        const int m = 24;
        const int n = 16;
        const int batch = 2;

        auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, 7001);
        Matrix<Scalar, MatrixFormat::Dense> A_ref(m, n, batch);
        MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

        UnifiedVector<typename base_type<Scalar>::type> s(static_cast<size_t>(n) * static_cast<size_t>(batch));
        Matrix<Scalar, MatrixFormat::Dense> U(m, m, batch);
        Matrix<Scalar, MatrixFormat::Dense> Vh(n, n, batch);

        const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx,
                                                                   A,
                                                                   s,
                                                                   U,
                                                                   Vh,
                                                                   SvdVectors::All,
                                                                   SvdVectors::All,
                                                                   "blocked");
        ASSERT_TRUE(err.empty()) << err;

        test_utils::expect_singular_values_match_lapacke(A_ref, s);
        expect_orthonormal_columns(*this->ctx, U);
        expect_orthonormal_rows(*this->ctx, Vh);
        expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
    }
}

// Uniformly tiny input (A scaled by 2^-30 float / 2^-60 double, every sigma far below eps): a
// zero-sigma threshold of eps * max(1, sigma_max) calls every singular value zero. The threshold
// lives on the tridiagonal-of-B^T B path, so the bidiagonal solver is pinned to it.
TYPED_TEST(GesvdTest, BlockedUniformlyTinyInput) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    using MV = MatrixView<Scalar, MatrixFormat::Dense>;
    constexpr Backend B = TestFixture::B;

    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        const int m = 24, n = 16, batch = 2;
        const Real tiny = std::ldexp(Real(1), std::is_same_v<Real, float> ? -30 : -60);
        auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, 7002);
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i) A.view()(i, j, b) *= tiny;
        Matrix<Scalar, MatrixFormat::Dense> A_ref(m, n, batch);
        MV::copy(*this->ctx, A_ref, A).wait();

        UnifiedVector<Real> s(static_cast<size_t>(n) * static_cast<size_t>(batch));
        Matrix<Scalar, MatrixFormat::Dense> U(m, m, batch);
        Matrix<Scalar, MatrixFormat::Dense> Vh(n, n, batch);
        ScopedEnvVar bidiag("BATCHLAS_GESVD_BIDIAG", "normal");
        const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx, A, s, U, Vh, SvdVectors::All,
                                                                   SvdVectors::All, "blocked");
        ASSERT_TRUE(err.empty()) << err;

        test_utils::expect_singular_values_match_lapacke(A_ref, s);
        expect_orthonormal_columns(*this->ctx, U);
        expect_orthonormal_rows(*this->ctx, Vh);
        const VectorView<Real> sv(s.to_span(), n, batch, 1, n);
        EXPECT_VERIFY(Scalar, batchlas::verify::Check::factorization, m,
                      MV::svd_residual(*this->ctx, A_ref, U, sv, Vh, A_ref.all_items()));
    }
}

TYPED_TEST(GesvdTest, CtaProviderWideRectangularFullVectors) {
    using Scalar = typename TestFixture::Scalar;
    constexpr Backend B = TestFixture::B;

    if constexpr (B != Backend::CUDA) {
        GTEST_SKIP() << "CTA native provider is only covered on CUDA in this test pass.";
    } else {
        const int m = 12;
        const int n = 16;
        const int batch = 2;

        auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, 7002);
        Matrix<Scalar, MatrixFormat::Dense> A_ref(m, n, batch);
        MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

        UnifiedVector<typename base_type<Scalar>::type> s(static_cast<size_t>(m) * static_cast<size_t>(batch));
        Matrix<Scalar, MatrixFormat::Dense> U(m, m, batch);
        Matrix<Scalar, MatrixFormat::Dense> Vh(n, n, batch);

        const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx,
                                                                   A,
                                                                   s,
                                                                   U,
                                                                   Vh,
                                                                   SvdVectors::All,
                                                                   SvdVectors::All,
                                                                   "cta");
        ASSERT_TRUE(err.empty()) << err;

        test_utils::expect_singular_values_match_lapacke(A_ref, s);
        expect_orthonormal_columns(*this->ctx, U, gesvd_cta_slack<typename TestFixture::Real>());
        expect_orthonormal_rows(*this->ctx, Vh, gesvd_cta_slack<typename TestFixture::Real>());
        expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
    }
}

TYPED_TEST(GesvdTest, BlockedProviderLargeTallRectangularFullVectors) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename base_type<Scalar>::type;
    constexpr Backend B = TestFixture::B;

    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        const int m = 192;
        const int n = 128;
        const int batch = 1;

        auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, 7003);
        Matrix<Scalar, MatrixFormat::Dense> A_ref(m, n, batch);
        MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

        UnifiedVector<typename base_type<Scalar>::type> s(static_cast<size_t>(n) * static_cast<size_t>(batch));
        Matrix<Scalar, MatrixFormat::Dense> U(m, m, batch);
        Matrix<Scalar, MatrixFormat::Dense> Vh(n, n, batch);

        const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx,
                                                                   A,
                                                                   s,
                                                                   U,
                                                                   Vh,
                                                                   SvdVectors::All,
                                                                   SvdVectors::All,
                                                                   "blocked");
        ASSERT_TRUE(err.empty()) << err;

        test_utils::expect_singular_values_match_lapacke(A_ref, s);
        expect_orthonormal_columns(*this->ctx, U);
        expect_orthonormal_rows(*this->ctx, Vh);
        expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
    }
}

// ---------------------------------------------------------------------------
// Default-provider routing for n <= 32.
//
// gesvdj_cta used to sit behind BatchLAS_CTA in the shared provider order, so
// Auto never reached it for real input. The CTA path forms the normal
// equations; measured at n=32/float/256 samples, its singular-value relative
// error runs 1.4e-6 -> 3.1e-3 -> 0.235 -> 1.857 across log10(kappa) 1..6 while
// gesvdj_cta holds 4.8e-6 -> 1.2e-5 -> 7.1e-5 -> 5.6e-3. Jacobi leads every
// n <= 32 row of tuned/gesvd.*.txt.
//
// The dispatch decision itself is pinned by gesvd_candidates_tests
// (AutoReadsTheTranscribedTable); the test below pins the numerical consequence
// on the default path, so neither a table nor a can_run change can undo it.
// ---------------------------------------------------------------------------

namespace {

// sigma_i = 10^(-log10cond * i/(k-1)): graded from 1 down to 10^-log10cond.
inline double graded_sigma(int i, int k, double log10cond) {
    const double t = (k > 1) ? static_cast<double>(i) / static_cast<double>(k - 1) : 0.0;
    return std::pow(10.0, -log10cond * t);
}

// A = H(u) * diag(sigma) * H(v), with H(x) = I - 2 x x^T the Householder
// reflector of a unit vector x. Both factors are orthogonal, so the singular
// values of A are exactly sigma -- no reference solve is needed.
//
// It has to be DENSE to discriminate here. make_repeated_tiny_spectrum_matrix
// above builds a diagonal matrix, whose columns are already orthogonal: Jacobi
// converges in zero sweeps and A^T A is diagonal, so the normal-equation path
// is exact too and the two are indistinguishable however ill-conditioned the
// spectrum is.
template <typename Scalar>
Matrix<Scalar, MatrixFormat::Dense> make_graded_dense_matrix(int n,
                                                             int batch,
                                                             double log10cond) {
    using Real = typename base_type<Scalar>::type;

    std::vector<double> sigma(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) sigma[static_cast<size_t>(i)] = graded_sigma(i, n, log10cond);

    Matrix<Scalar, MatrixFormat::Dense> A = Matrix<Scalar, MatrixFormat::Dense>::Zeros(n, n, batch);

    for (int b = 0; b < batch; ++b) {
        // Deterministic per-batch-item reflectors; a fixed LCG keeps this
        // reproducible without pulling in a generator that is itself suspect.
        std::vector<double> u(static_cast<size_t>(n)), v(static_cast<size_t>(n));
        uint64_t state = 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(b) * 0x1000193ull;
        auto next = [&state] {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            return static_cast<double>((state >> 11) & ((1ull << 53) - 1)) / static_cast<double>(1ull << 53) - 0.5;
        };
        double nu = 0.0, nv = 0.0;
        for (int i = 0; i < n; ++i) {
            u[static_cast<size_t>(i)] = next();
            v[static_cast<size_t>(i)] = next();
            nu += u[static_cast<size_t>(i)] * u[static_cast<size_t>(i)];
            nv += v[static_cast<size_t>(i)] * v[static_cast<size_t>(i)];
        }
        nu = std::sqrt(nu);
        nv = std::sqrt(nv);
        for (int i = 0; i < n; ++i) {
            u[static_cast<size_t>(i)] /= nu;
            v[static_cast<size_t>(i)] /= nv;
        }

        auto Ab = A.batch_item(b);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double acc = 0.0;
                for (int k = 0; k < n; ++k) {
                    const double h1 = (i == k ? 1.0 : 0.0) - 2.0 * u[static_cast<size_t>(i)] * u[static_cast<size_t>(k)];
                    const double h2 = (k == j ? 1.0 : 0.0) - 2.0 * v[static_cast<size_t>(k)] * v[static_cast<size_t>(j)];
                    acc += h1 * sigma[static_cast<size_t>(k)] * h2;
                }
                Ab(i, j, 0) = static_cast<Scalar>(static_cast<Real>(acc));
            }
        }
    }

    return A;
}

}  // namespace

TYPED_TEST(GesvdTest, DefaultProviderKeepsSingularValuesAtHighCondition) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        const int n = 32;
        const int batch = 4;
        const double log10cond = 5.0;

        auto A = make_graded_dense_matrix<Scalar>(n, batch, log10cond);

        UnifiedVector<Real> s(static_cast<size_t>(n) * static_cast<size_t>(batch));
        Matrix<Scalar, MatrixFormat::Dense> U(n, n, batch);
        Matrix<Scalar, MatrixFormat::Dense> Vh(n, n, batch);

        // nullptr => no pin, i.e. the Auto order.
        const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx,
                                                                   A,
                                                                   s,
                                                                   U,
                                                                   Vh,
                                                                   SvdVectors::All,
                                                                   SvdVectors::All,
                                                                   nullptr);
        ASSERT_TRUE(err.empty()) << err;

        std::vector<Real> expected(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            expected[static_cast<size_t>(i)] = static_cast<Real>(graded_sigma(i, n, log10cond));

        // RELATIVE error, per singular value -- the quantity the normal-equation
        // path destroys and an absolute check cannot see. At kappa = 1e5 the CTA
        // path measures ~1.0 here and gesvdj_cta ~6e-4, so this threshold
        // separates them by two orders of magnitude in each direction.
        const Real sv_rel_tol = std::is_same_v<Real, float> ? Real(1e-2f) : Real(1e-8);

        for (int b = 0; b < batch; ++b) {
            for (int i = 0; i < n; ++i) {
                const Real got = s[static_cast<size_t>(b) * static_cast<size_t>(n) + static_cast<size_t>(i)];
                const Real want = expected[static_cast<size_t>(i)];
                EXPECT_LE(std::abs(got - want) / want, sv_rel_tol)
                    << "batch " << b << " sigma[" << i << "] = " << got << ", expected " << want;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Thin (economy) singular vectors on the blocked path.
//
// Note there is deliberately no GTEST_SKIP on the CUDA backend in the first
// test: dispatch pins NETLIB to Vendor, so running it on GesvdTest/0 and /1 is
// what exercises the new LAPACKE jobu='S' mapping, which is in turn the
// reference the GPU results are checked against.
// ---------------------------------------------------------------------------

TYPED_TEST(GesvdTest, ThinTallRectangular) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    const int m = 192;
    const int n = 64;
    const int k = std::min(m, n);
    const int batch = 2;

    auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, 8101);
    Matrix<Scalar, MatrixFormat::Dense> A_ref(m, n, batch);
    MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

    UnifiedVector<Real> s(static_cast<size_t>(k) * static_cast<size_t>(batch));
    Matrix<Scalar, MatrixFormat::Dense> U(m, k, batch);      // thin: m x k, not m x m
    Matrix<Scalar, MatrixFormat::Dense> Vh(k, n, batch);     // k == n here, so this is full

    const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx, A, s, U, Vh,
                                                               SvdVectors::Thin,
                                                               SvdVectors::Thin,
                                                               nullptr);
    ASSERT_TRUE(err.empty()) << err;

    test_utils::expect_singular_values_match_lapacke(A_ref, s);
    expect_orthonormal_columns(*this->ctx, U);
    expect_orthonormal_rows(*this->ctx, Vh);
    expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
}

TYPED_TEST(GesvdTest, ThinWideRectangular) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    // m < n takes the transpose branch, where the thin factor is V^H and the
    // workspace view it is produced through (ut_view) had to become rectangular.
    const int m = 64;
    const int n = 192;
    const int k = std::min(m, n);
    const int batch = 2;

    auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, 8102);
    Matrix<Scalar, MatrixFormat::Dense> A_ref(m, n, batch);
    MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

    UnifiedVector<Real> s(static_cast<size_t>(k) * static_cast<size_t>(batch));
    Matrix<Scalar, MatrixFormat::Dense> U(m, k, batch);      // k == m here, so this is full
    Matrix<Scalar, MatrixFormat::Dense> Vh(k, n, batch);     // thin: k x n, not n x n

    const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx, A, s, U, Vh,
                                                               SvdVectors::Thin,
                                                               SvdVectors::Thin,
                                                               nullptr);
    ASSERT_TRUE(err.empty()) << err;

    test_utils::expect_singular_values_match_lapacke(A_ref, s);
    expect_orthonormal_columns(*this->ctx, U);
    expect_orthonormal_rows(*this->ctx, Vh);
    expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
}

// The point of the whole item: a thin request must not pay the full U cost,
// in U *or* in the workspace. Without the direct-bidiag forcing rule the
// m x m allocation simply migrates into the scratch buffer and the caller
// still cannot run the shape.
TYPED_TEST(GesvdTest, ThinWorkspaceIsSmallerThanFull) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        const int m = 512;
        const int n = 32;
        const int k = std::min(m, n);
        const int batch = 2;

        Matrix<Scalar, MatrixFormat::Dense> A(m, n, batch);
        UnifiedVector<Real> s(static_cast<size_t>(k) * static_cast<size_t>(batch));

        Matrix<Scalar, MatrixFormat::Dense> U_full(m, m, batch);
        Matrix<Scalar, MatrixFormat::Dense> Vh_full(n, n, batch);
        const size_t ws_full = gesvd_buffer_size<B, Scalar>(
            *this->ctx, A, s.to_span(), U_full, Vh_full,
            SvdVectors::All, SvdVectors::All);

        Matrix<Scalar, MatrixFormat::Dense> U_thin(m, k, batch);
        Matrix<Scalar, MatrixFormat::Dense> Vh_thin(k, n, batch);
        const size_t ws_thin = gesvd_buffer_size<B, Scalar>(
            *this->ctx, A, s.to_span(), U_thin, Vh_thin,
            SvdVectors::Thin, SvdVectors::Thin);

        EXPECT_LT(ws_thin, ws_full)
            << "thin workspace " << ws_thin << " is not smaller than full " << ws_full;
    }
}

// Thin must be an economy mode, not a differently-computed answer.
TYPED_TEST(GesvdTest, ThinMatchesFullLeadingColumns) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    const int m = 96;
    const int n = 48;
    const int k = std::min(m, n);
    const int batch = 2;

    auto A_full = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, 8103);
    Matrix<Scalar, MatrixFormat::Dense> A_thin(m, n, batch);
    MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_thin, A_full).wait();

    UnifiedVector<Real> s_full(static_cast<size_t>(k) * static_cast<size_t>(batch));
    Matrix<Scalar, MatrixFormat::Dense> U_full(m, m, batch), Vh_full(n, n, batch);
    const std::string err_full = run_gesvd_with_provider<Scalar, B>(
        *this->ctx, A_full, s_full, U_full, Vh_full, SvdVectors::All, SvdVectors::All, nullptr);
    ASSERT_TRUE(err_full.empty()) << err_full;

    UnifiedVector<Real> s_thin(static_cast<size_t>(k) * static_cast<size_t>(batch));
    Matrix<Scalar, MatrixFormat::Dense> U_thin(m, k, batch), Vh_thin(k, n, batch);
    const std::string err_thin = run_gesvd_with_provider<Scalar, B>(
        *this->ctx, A_thin, s_thin, U_thin, Vh_thin, SvdVectors::Thin, SvdVectors::Thin, nullptr);
    ASSERT_TRUE(err_thin.empty()) << err_thin;

    expect_singular_values_agree(s_thin, s_full, k, batch);
    for (int b = 0; b < batch; ++b) {
        auto Uf = U_full.batch_item(b);
        auto Ut = U_thin.batch_item(b);
        for (int c = 0; c < k; ++c) {
            // |<u_thin, u_full>| == 1: a singular vector's sign/phase is not
            // determined, so an entrywise comparison would be wrong.
            using MV = MatrixView<Scalar, MatrixFormat::Dense>;
            typename MV::promoted_type acc = 0;
            for (int i = 0; i < m; ++i) acc += MV::conj(MV::up(Ut(i, c, 0))) * MV::up(Uf(i, c, 0));
            EXPECT_VERIFY(Scalar, batchlas::verify::Check::orthogonality_rotations, k, std::fabs(1.0 - std::abs(acc)))
                << "U column " << c << " differs at b=" << b;
        }
    }
}

// gesvd_cta cannot produce a genuinely thin factor: mode CTA always takes the
// normal-equations branch, whose patch_zero_left_vectors writes m columns of U
// unconditionally. Two different things are asserted here, and they differ:
//
//  * A DIRECT gesvd_cta call must throw. Silently writing m columns into a U
//    that has k is an overrun.
//  * A `cta` pin through gesvd() throws (R6: a pin whose can_run is false is an
//    error, never a silent fall back to Auto), and Auto still
//    returns the right answer on a family that can serve it.
TYPED_TEST(GesvdTest, CtaRejectsGenuinelyThinAndItsPinThrows) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    if constexpr (B != Backend::CUDA && B != Backend::ROCM) {
        GTEST_SKIP() << "native CTA provider is only dispatched on GPU backends.";
    } else {
        const int m = 32, n = 8, k = 8, batch = 2;
        auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, 8104);
        Matrix<Scalar, MatrixFormat::Dense> A_ref(m, n, batch);
        MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

        UnifiedVector<Real> s(static_cast<size_t>(k) * static_cast<size_t>(batch));
        Matrix<Scalar, MatrixFormat::Dense> U(m, k, batch), Vh(k, n, batch);

        EXPECT_THROW(
            (gesvd_cta_buffer_size<B, Scalar>(*this->ctx, A, s.to_span(),
                                              U, Vh,
                                              SvdVectors::Thin, SvdVectors::Thin)),
            std::invalid_argument);

        const std::string pinned = run_gesvd_with_provider<Scalar, B>(
            *this->ctx, A, s, U, Vh, SvdVectors::Thin, SvdVectors::Thin, "cta");
        EXPECT_NE(pinned.find("cannot run this shape"), std::string::npos) << pinned;
        MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A, A_ref).wait();
        const std::string err = run_gesvd_with_provider<Scalar, B>(
            *this->ctx, A, s, U, Vh, SvdVectors::Thin, SvdVectors::Thin, nullptr);
        ASSERT_TRUE(err.empty()) << err;
        expect_orthonormal_columns(*this->ctx, U);
        expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
    }
}

// gesvd_cta under BATCHLAS_GESVD_BIDIAG=normal with a thin tall U: the normal equations would
// write m columns into a k-column U. The run entry itself must refuse (not only the size query
// and can_run), with a workspace large enough for the full-U path and a U inside a wider, padded
// buffer whose every entry, the k..m-1 overrun columns included, keeps its poison.
TYPED_TEST(GesvdTest, CtaThinTallUnderNormalEquationsIsRefused) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    if constexpr (B != Backend::CUDA && B != Backend::ROCM) {
        GTEST_SKIP() << "native CTA provider is only dispatched on GPU backends.";
    } else {
        ScopedEnvVar bidiag("BATCHLAS_GESVD_BIDIAG", "normal");
        const int m = 32, n = 8, k = 8, batch = 3;
        constexpr Real kPoison = Real(7777.25);
        auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, 8106);
        Matrix<Scalar, MatrixFormat::Dense> Ubig(m + 3, m, batch), Ufull(m, m, batch), Vh(k, n, batch);
        Scalar* up = Ubig.view().data_ptr();
        const size_t u_elems = static_cast<size_t>(Ubig.view().stride()) * batch;
        for (size_t i = 0; i < u_elems; ++i) up[i] = Scalar(kPoison);
        const auto U = Ubig.view()({0, m}, {0, k});
        UnifiedVector<Real> s(static_cast<size_t>(k) * batch, kPoison);

        EXPECT_THROW((gesvd_cta_buffer_size<B, Scalar>(*this->ctx, A, s.to_span(), U, Vh, SvdVectors::Thin,
                                                       SvdVectors::Thin)),
                     std::invalid_argument);
        const size_t ws_bytes = gesvd_cta_buffer_size<B, Scalar>(*this->ctx, A, s.to_span(), Ufull, Vh,
                                                                 SvdVectors::All, SvdVectors::Thin);
        UnifiedVector<std::byte> ws(ws_bytes);
        EXPECT_THROW(((void)gesvd_cta<B, Scalar>(*this->ctx, A, s.to_span(), U, Vh, SvdVectors::Thin,
                                                 SvdVectors::Thin, ws.to_span()),
                      this->ctx->wait()),
                     std::invalid_argument);
        this->ctx->wait();
        size_t inside = 0, outside = 0;
        const int64_t ld = Ubig.view().ld(), stride = Ubig.view().stride();
        for (size_t i = 0; i < u_elems; ++i) {
            const int64_t r = (static_cast<int64_t>(i) % stride) % ld, c = (static_cast<int64_t>(i) % stride) / ld;
            (r < m && c < k ? inside : outside) += up[i] != Scalar(kPoison);
        }
        EXPECT_EQ(inside, 0u) << "gesvd_cta wrote U on a refused thin call";
        EXPECT_EQ(outside, 0u) << "gesvd_cta wrote past U's m x k block (the m-column overrun)";
        for (size_t i = 0; i < s.size(); ++i) EXPECT_EQ(s[i], kPoison) << "wrote s[" << i << "]";

        Matrix<Scalar, MatrixFormat::Dense> Uthin(m, k, batch);
        const std::string pinned = run_gesvd_with_provider<Scalar, B>(*this->ctx, A, s, Uthin, Vh,
                                                                      SvdVectors::Thin, SvdVectors::Thin, "cta");
        EXPECT_NE(pinned.find("cannot run this shape"), std::string::npos) << pinned;
    }
}

// gesvd_blocked's and gesvdj_cta's shape checks, at their run and size entries: each refusal's
// type and exact message, prefixed by the entry that raised it. Views sit in padded buffers
// (ld != rows); s is exactly k * batch in the U/Vh cases, so its size check is straddled, and a
// garbage U under jobu = None must reach the Vh check.
TYPED_TEST(GesvdTest, ShapeChecksRefuseWithExactMessages) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    using View = MatrixView<Scalar, MatrixFormat::Dense>;
    using Entry = std::function<void(const View&, Span<Real>, const View&, const View&, SvdVectors, SvdVectors)>;
    constexpr Backend B = TestFixture::B;
    const int m = 6, n = 4, k = 4, batch = 3;
    Matrix<Scalar, MatrixFormat::Dense> Abig(m + 3, n, batch), Ubig(m + 2, m, batch), Vhbig(n + 1, n, batch);
    const View A = Abig.view()({0, m}, {0, n});
    const View U = Ubig.view()({0, m}, {0, k}), Vh = Vhbig.view()({0, k}, {0, n});
    UnifiedVector<Real> s(static_cast<size_t>(k) * batch);
    UnifiedVector<std::byte> ws(1);
    Queue& q = *this->ctx;
    const std::vector<std::pair<std::string, Entry>> entries = {
        {"gesvd_blocked", [&](const View& a, Span<Real> sv, const View& u, const View& vh, SvdVectors ju,
                              SvdVectors jv) { (void)gesvd_blocked<B, Scalar>(q, a, sv, u, vh, ju, jv, ws.to_span()); }},
        {"gesvd_blocked_buffer_size",
         [&](const View& a, Span<Real> sv, const View& u, const View& vh, SvdVectors ju, SvdVectors jv) {
             (void)gesvd_blocked_buffer_size<B, Scalar>(q, a, sv, u, vh, ju, jv);
         }},
        {"gesvdj_cta", [&](const View& a, Span<Real> sv, const View& u, const View& vh, SvdVectors ju,
                           SvdVectors jv) { (void)gesvdj_cta<B, Scalar>(q, a, sv, u, vh, ju, jv); }},
        {"gesvdj_cta_buffer_size",
         [&](const View& a, Span<Real> sv, const View& u, const View& vh, SvdVectors ju, SvdVectors jv) {
             (void)gesvdj_cta_buffer_size<B, Scalar>(q, a, sv, u, vh, ju, jv);
         }},
    };
    struct Case {
        View a;
        size_t s_len;
        View u, vh;
        SvdVectors ju, jv;
        std::string msg;
    };
    const auto T = SvdVectors::Thin, All = SvdVectors::All, None = SvdVectors::None;
    const size_t ks = static_cast<size_t>(k) * batch;
    const std::string bad_dims = "invalid matrix dimensions or batch size";
    const std::string u_m_by_k = "U must be (6 x 4) with matching batch size";
    const std::string vh_k_by_n = "Vh must be (4 x 4) with matching batch size";
    const std::vector<Case> cases = {
        {View(A.data_ptr(), 0, n, A.ld(), A.stride(), batch), ks, U, Vh, T, T, bad_dims},
        {View(A.data_ptr(), m, 0, A.ld(), A.stride(), batch), ks, U, Vh, T, T, bad_dims},
        {View(A.data_ptr(), m, n, A.ld(), A.stride(), 0), ks, U, Vh, T, T, bad_dims},
        {A, ks - 1, U, Vh, T, T, "singular_values span too small"},
        {A, ks, U, Vh, All, T, "U must be (6 x 6) with matching batch size"},
        {A, ks, Ubig.view()({0, m}, {0, m}), Vh, T, T, u_m_by_k},
        {A, ks, Ubig.view()({0, m - 1}, {0, k}), Vh, T, T, u_m_by_k},
        {A, ks, U.batch_range(0, batch - 1), Vh, T, T, u_m_by_k},
        {A, ks, Ubig.view()({0, 2}, {0, 2}), Vhbig.view()({0, k - 1}, {0, n}), None, All, vh_k_by_n},
        {A, ks, U, Vhbig.view()({0, k}, {0, n - 1}), T, T, vh_k_by_n},
        {A, ks, U, Vh.batch_range(1, batch - 1), T, T, vh_k_by_n},
    };
    for (const auto& [where, call] : entries) {
        for (size_t i = 0; i < cases.size(); ++i) {
            const Case& c = cases[i];
            try {
                call(c.a, s.to_span().subspan(0, c.s_len), c.u, c.vh, c.ju, c.jv);
                ADD_FAILURE() << where << " case " << i << ": no throw, expected " << c.msg;
            } catch (const batchlas::invalid_argument& e) {
                EXPECT_EQ(std::string(e.what()), where + ": " + c.msg) << "case " << i;
            }
        }
    }
}

// The only test of the direct-bidiag forcing rule. Without it, a thin tall U
// under BATCHLAS_GESVD_BIDIAG=normal reaches patch_zero_left_vectors, which
// writes m columns into a U that has only k.
TYPED_TEST(GesvdTest, ThinTallUnderNormalEquationsBidiag) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        ScopedEnvVar bidiag("BATCHLAS_GESVD_BIDIAG", "normal");

        const int m = 128, n = 48;
        const int k = std::min(m, n);
        const int batch = 2;

        auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, 8105);
        Matrix<Scalar, MatrixFormat::Dense> A_ref(m, n, batch);
        MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

        UnifiedVector<Real> s(static_cast<size_t>(k) * static_cast<size_t>(batch));
        Matrix<Scalar, MatrixFormat::Dense> U(m, k, batch), Vh(k, n, batch);

        const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx, A, s, U, Vh,
                                                                   SvdVectors::Thin,
                                                                   SvdVectors::Thin,
                                                                   nullptr);
        ASSERT_TRUE(err.empty()) << err;

        expect_orthonormal_columns(*this->ctx, U);
        expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
    }
}

// ---------------------------------------------------------------------------
// Tall input with min(m, n) <= 32.
//
// This band had no coverage at all, which is why it stayed 64-179x slow. It
// needs min(m,n) <= 32 to reach the blocked provider's small-n branch and
// m > 32 for the level-2 bidiagonalisation to hurt, and until the gesvd
// benchmarks took m and n separately, every one of them built a square
// Random(n, n). The CTA and Jacobi predicates both require max(m,n) <= 32, so
// these shapes reach neither -- they are blocked-provider-only by construction.
// ---------------------------------------------------------------------------
TYPED_TEST(GesvdTest, TallNarrowBelowCtaCap) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        struct Shape { int m; int n; };
        const Shape shapes[] = {{256, 8}, {256, 16}, {512, 32}};

        for (const auto& sh : shapes) {
            SCOPED_TRACE("m=" + std::to_string(sh.m) + " n=" + std::to_string(sh.n));
            const int k = std::min(sh.m, sh.n);
            const int batch = 3;

            auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(sh.m, sh.n, false, batch, 9101);
            Matrix<Scalar, MatrixFormat::Dense> A_ref(sh.m, sh.n, batch);
            MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

            UnifiedVector<Real> s(static_cast<size_t>(k) * batch);
            Matrix<Scalar, MatrixFormat::Dense> U(sh.m, k, batch);
            Matrix<Scalar, MatrixFormat::Dense> Vh(k, sh.n, batch);

            // nullptr => the Auto order, which must land on Blocked here.
            const std::string err = run_gesvd_with_provider<Scalar, B>(
                *this->ctx, A, s, U, Vh, SvdVectors::Thin, SvdVectors::Thin, nullptr);
            ASSERT_TRUE(err.empty()) << err;

            test_utils::expect_singular_values_match_lapacke(A_ref, s);
            expect_orthonormal_columns(*this->ctx, U);
            expect_orthonormal_rows(*this->ctx, Vh);
            expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
        }
    }
}

// The blocked bidiagonalisation must agree with the unblocked one it now
// replaces at small n. BATCHLAS_GESVD_BLOCKED_GEBRD_MIN restores the old path,
// so this is differential rather than absolute.
TYPED_TEST(GesvdTest, BlockedGebrdMatchesUnblockedAtSmallN) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        const int m = 192, n = 16, k = 16, batch = 3;

        auto A_ref = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, 9102);
        Matrix<Scalar, MatrixFormat::Dense> A_blk(m, n, batch), A_unb(m, n, batch);
        MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_blk, A_ref).wait();
        MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_unb, A_ref).wait();

        UnifiedVector<Real> s_blk(static_cast<size_t>(k) * batch), s_unb(static_cast<size_t>(k) * batch);
        Matrix<Scalar, MatrixFormat::Dense> U_blk(m, k, batch), Vh_blk(k, n, batch);
        Matrix<Scalar, MatrixFormat::Dense> U_unb(m, k, batch), Vh_unb(k, n, batch);

        {
            const std::string err = run_gesvd_with_provider<Scalar, B>(
                *this->ctx, A_blk, s_blk, U_blk, Vh_blk, SvdVectors::Thin, SvdVectors::Thin, "blocked");
            ASSERT_TRUE(err.empty()) << "blocked gebrd: " << err;
        }
        {
            ScopedEnvVar old_path("BATCHLAS_GESVD_BLOCKED_GEBRD_MIN", "9999");
            const std::string err = run_gesvd_with_provider<Scalar, B>(
                *this->ctx, A_unb, s_unb, U_unb, Vh_unb, SvdVectors::Thin, SvdVectors::Thin, "blocked");
            ASSERT_TRUE(err.empty()) << "unblocked gebrd: " << err;
        }

        expect_singular_values_agree(s_blk, s_unb, k, batch);
        expect_orthonormal_columns(*this->ctx, U_blk);
        expect_reconstruction(*this->ctx, A_ref, s_blk, U_blk, Vh_blk);
    }
}

// ---------------------------------------------------------------------------
// Complex GENERAL SVD above n = 32 (follow-up item 5).
//
// Blocked refuses complex general input and cta refuses it outside the Hermitian
// branch, so above 32 only the vendor would remain, whose only binding is
// gesvdjBatched at max(m,n) <= 32. Widening gesvdj_cta to 64 is what closes the band.
//
// Note the follow-up list attributes "18 gesvd_tests cases skip for this" to
// this gap. That is not so: all 18 skips are NETLIB-backend skips of GPU-only
// provider tests, none of them would newly pass, and there was no complex
// GENERAL case in the suite to un-skip. These are new.
// ---------------------------------------------------------------------------

TYPED_TEST(GesvdGeneralComplexTest, GeneralComplexAboveThirtyTwo) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;

    if constexpr (B != Backend::CUDA && B != Backend::ROCM) {
        GTEST_SKIP() << "native gesvd providers are only dispatched on GPU backends.";
    } else {
        if (this->max_dim_with_vectors() < 64) {
            GTEST_SKIP() << "gesvdj_cta with vectors is capped below 64 here (local memory)";
        }

        struct Shape { int m; int n; };
        const Shape shapes[] = {{48, 48}, {64, 40}, {40, 64}};

        for (const auto& sh : shapes) {
            SCOPED_TRACE("m=" + std::to_string(sh.m) + " n=" + std::to_string(sh.n));
            const int k = std::min(sh.m, sh.n);
            const int batch = 2;

            // hermitian=false: this is the GENERAL path, not the Hermitian one.
            auto A = Matrix<Scalar, MatrixFormat::Dense>::Random(sh.m, sh.n, false, batch, 6161);
            Matrix<Scalar, MatrixFormat::Dense> A_ref(sh.m, sh.n, batch);
            MatrixView<Scalar, MatrixFormat::Dense>::copy(*this->ctx, A_ref, A).wait();

            UnifiedVector<Real> s(static_cast<size_t>(k) * batch);
            Matrix<Scalar, MatrixFormat::Dense> U(sh.m, sh.m, batch);
            Matrix<Scalar, MatrixFormat::Dense> Vh(sh.n, sh.n, batch);

            // nullptr => the Auto order. Reaching a result at all is the point.
            const std::string err = run_gesvd_with_provider<Scalar, B>(
                *this->ctx, A, s, U, Vh, SvdVectors::All, SvdVectors::All, nullptr);
            ASSERT_TRUE(err.empty()) << err;

            for (int b = 0; b < batch; ++b) {
                for (int i = 1; i < k; ++i) {
                    const size_t idx = static_cast<size_t>(b) * k;
                    EXPECT_LE(s[idx + i], s[idx + i - 1] * Real(1 + 1e-4))
                        << "sigma not descending at b=" << b << " i=" << i;
                }
            }
            expect_orthonormal_columns(*this->ctx, U);
            expect_orthonormal_rows(*this->ctx, Vh);
            expect_reconstruction(*this->ctx, A_ref, s, U, Vh);
        }
    }
}

// ---------------------------------------------------------------------------
// The complex blocked path (complex gebrd to a REAL bidiagonal, bdsdc, unmbr) above the Jacobi
// cap, and Hermitian Upper on blocked (syev_blocked mirrors Upper into Lower). Inputs and outputs
// live at a padded ld and batch stride whose padding holds a large finite poison.
// ---------------------------------------------------------------------------
namespace {

using cd = std::complex<double>;
constexpr double kGesvdPoison = 7.5e3;  // finite and in range: only a kernel that derives ld reads it

template <typename Scalar>
Scalar gesvd_scalar(cd v) {
    if constexpr (test_utils::is_complex<Scalar>::value) return Scalar(v.real(), v.imag());
    else return Scalar(v.real());
}

// ld = rows + 3, items ld * cols + 5 apart; everything outside the matrix is poison.
template <typename Scalar>
struct PaddedBatch {
    int rows, cols, batch, ld;
    int64_t stride;
    UnifiedVector<Scalar> buf;
    PaddedBatch(int r, int c, int b)
        : rows(r), cols(c), batch(b), ld(r + 3), stride(int64_t(r + 3) * c + 5),
          buf(static_cast<size_t>(int64_t(r + 3) * c + 5) * b, gesvd_scalar<Scalar>(cd(kGesvdPoison, -kGesvdPoison))) {}
    MatrixView<Scalar, MatrixFormat::Dense> view() { return {buf.data(), rows, cols, ld, static_cast<int>(stride), batch}; }
    Scalar& at(int i, int j, int b) { return buf[static_cast<size_t>(b * stride + int64_t(j) * ld + i)]; }
    Matrix<Scalar, MatrixFormat::Dense> dense() {
        Matrix<Scalar, MatrixFormat::Dense> M(rows, cols, batch);
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < cols; ++j)
                for (int i = 0; i < rows; ++i) M.batch_item(b)(i, j, 0) = at(i, j, b);
        return M;
    }
};

// Q = H(u1) H(u2), H(u) = I - 2 u u^H, column-major; complex u for complex Scalar.
template <typename Scalar>
std::vector<cd> two_reflectors(std::mt19937& gen, int n) {
    std::uniform_real_distribution<double> d(-1.0, 1.0);
    auto unit = [&] {
        std::vector<cd> u(static_cast<size_t>(n));
        double nrm = 0.0;
        for (auto& x : u) {
            x = cd(d(gen), test_utils::is_complex<Scalar>::value ? d(gen) : 0.0);
            nrm += std::norm(x);
        }
        for (auto& x : u) x /= std::sqrt(nrm);
        return u;
    };
    const auto u1 = unit(), u2 = unit();
    cd dot = 0.0;
    for (int i = 0; i < n; ++i) dot += std::conj(u1[i]) * u2[i];
    std::vector<cd> w(static_cast<size_t>(n)), q(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i) w[i] = u2[i] - 2.0 * u1[i] * dot;  // H(u1) u2
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            q[static_cast<size_t>(j) * n + i] = (i == j ? 1.0 : 0.0) - 2.0 * u1[i] * std::conj(u1[j]) -
                                                2.0 * w[i] * std::conj(u2[j]);
    return q;
}

// Every item: A = Qm diag(sigma) Qn^H with sigma graded 1 .. 10^-log10cond (general), or
// A = Q diag(lambda) Q^H with lambda graded and of alternating sign (Hermitian, stored in the
// upper triangle; the strictly lower one is poison). Returns the singular values, descending.
template <typename Scalar>
std::vector<double> fill_graded(PaddedBatch<Scalar>& A, double log10cond, bool hermitian_upper, unsigned seed,
                                int distinct_items) {
    const int m = A.rows, n = A.cols, k = std::min(m, n);
    std::vector<double> sigma(static_cast<size_t>(k));
    for (int l = 0; l < k; ++l) sigma[l] = graded_sigma(l, k, log10cond);
    std::mt19937 gen(seed);
    for (int b = 0; b < A.batch; ++b) {
        if (b >= distinct_items) {
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i) A.at(i, j, b) = A.at(i, j, b % distinct_items);
            continue;
        }
        const auto qm = two_reflectors<Scalar>(gen, m);
        const auto qn = hermitian_upper ? qm : two_reflectors<Scalar>(gen, n);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
                cd acc = 0.0;
                for (int l = 0; l < k; ++l) {
                    const double s = hermitian_upper && (l % 2) ? -sigma[l] : sigma[l];
                    acc += qm[static_cast<size_t>(l) * m + i] * s * std::conj(qn[static_cast<size_t>(l) * n + j]);
                }
                const bool poison = hermitian_upper && i > j;
                A.at(i, j, b) = gesvd_scalar<Scalar>(poison ? cd(-kGesvdPoison, kGesvdPoison) : acc);
            }
    }
    return sigma;
}

// The full matrices the poisoned Hermitian batch stands for.
template <typename Scalar>
Matrix<Scalar, MatrixFormat::Dense> hermitian_from_upper(PaddedBatch<Scalar>& A) {
    auto M = A.dense();
    for (int b = 0; b < A.batch; ++b)
        for (int j = 0; j < A.cols; ++j)
            for (int i = j + 1; i < A.rows; ++i)
                M.batch_item(b)(i, j, 0) = MatrixView<Scalar, MatrixFormat::Dense>::conj(A.at(j, i, b));
    return M;
}

// gesvd on padded views under @p pin (nullptr: Auto); "" or the exception text.
template <typename Scalar>
std::string run_gesvd_views(Queue& ctx, PaddedBatch<Scalar>& A, UnifiedVector<typename base_type<Scalar>::type>& s,
                            PaddedBatch<Scalar>& U, PaddedBatch<Scalar>& Vh, SvdVectors ju, SvdVectors jv,
                            const char* pin_word, std::optional<Uplo> herm = std::nullopt) {
    std::optional<select::ScopedPin<ops::gesvd::GesvdChoice>> pin;
    if (pin_word) pin.emplace("gesvd", std::string_view(pin_word));
    try {
        const auto a = A.view(), u = U.view(), vh = Vh.view();
        const size_t bytes = herm ? gesvd_buffer_size(ctx, a, s.to_span(), u, vh, ju, jv, *herm)
                                  : gesvd_buffer_size(ctx, a, s.to_span(), u, vh, ju, jv);
        UnifiedVector<std::byte> ws(std::max<size_t>(bytes, 1));
        const Span<std::byte> w(ws.data(), bytes);
        (herm ? gesvd(ctx, a, s.to_span(), u, vh, ju, jv, *herm, w) : gesvd(ctx, a, s.to_span(), u, vh, ju, jv, w))
            .wait();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

template <typename Scalar>
void expect_graded_values(const UnifiedVector<typename base_type<Scalar>::type>& s, const std::vector<double>& sigma,
                          int batch) {
    using Real = typename base_type<Scalar>::type;
    const int k = static_cast<int>(sigma.size());
    expect_singular_values_near(s, std::vector<std::vector<double>>(static_cast<size_t>(batch), sigma), k, batch,
                                VectorView<Real>(const_cast<Real*>(s.data()), k, batch).all_items());
}

// Square, tall and wide through every job pair. Graded input (log10cond >= 3) checks the values
// only: bdsdc's vectors lose orthogonality ~ eps * kappa on it, for real input too (gesvd.md).
template <typename Scalar, Backend B>
void check_blocked_general_padded(Queue& ctx, int m, int n, SvdVectors ju, SvdVectors jv, const char* pin,
                                  double log10cond) {
    using Real = typename base_type<Scalar>::type;
    const int k = std::min(m, n), batch = 3;
    const int ucols = ju == SvdVectors::All ? m : (ju == SvdVectors::Thin ? k : 1);
    const int vrows = jv == SvdVectors::All ? n : (jv == SvdVectors::Thin ? k : 1);
    PaddedBatch<Scalar> A(m, n, batch), U(ju == SvdVectors::None ? 1 : m, ucols, batch),
        Vh(vrows, jv == SvdVectors::None ? 1 : n, batch);
    const auto sigma = fill_graded(A, log10cond, false, 9000u + m * 31u + n, batch);
    auto A_ref = A.dense();
    UnifiedVector<Real> s(static_cast<size_t>(k) * batch);
    const std::string err = run_gesvd_views(ctx, A, s, U, Vh, ju, jv, pin);
    ASSERT_TRUE(err.empty()) << err;
    expect_graded_values<Scalar>(s, sigma, batch);
    if constexpr (std::is_same_v<Real, double>) {
        // Relative accuracy: the quantity a normal-equations shortcut destroys. eps * kappa = 1e-10.
        for (int b = 0; b < batch; ++b)
            for (int l = 0; l < k; ++l)
                EXPECT_LE(std::abs(double(s[static_cast<size_t>(b) * k + l]) - sigma[l]) / sigma[l], 1e-6)
                    << "item " << b << " sigma " << l;
    }
    if (log10cond >= 3.0) return;
    if (ju != SvdVectors::None) expect_orthonormal_columns(ctx, U.dense());
    if (jv != SvdVectors::None) expect_orthonormal_rows(ctx, Vh.dense());
    if (ju != SvdVectors::None && jv != SvdVectors::None) {
        if (ucols == k && vrows == k) {
            expect_reconstruction(ctx, A_ref, s, U.dense(), Vh.dense());
        } else {
            // A full factor's trailing columns multiply zeros; reconstruct from the leading k.
            Matrix<Scalar, MatrixFormat::Dense> Uk(m, k, batch), Vk(k, n, batch);
            auto Ud = U.dense();
            auto Vd = Vh.dense();
            for (int b = 0; b < batch; ++b) {
                for (int j = 0; j < k; ++j)
                    for (int i = 0; i < m; ++i) Uk.batch_item(b)(i, j, 0) = Ud.batch_item(b)(i, j, 0);
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < k; ++i) Vk.batch_item(b)(i, j, 0) = Vd.batch_item(b)(i, j, 0);
            }
            expect_reconstruction(ctx, A_ref, s, Uk, Vk);
        }
    }
}

template <typename Scalar, Backend B>
void check_hermitian_upper(Queue& ctx, int n, const char* pin) {
    using Real = typename base_type<Scalar>::type;
    const int batch = 2;
    PaddedBatch<Scalar> A(n, n, batch), U(n, n, batch), Vh(n, n, batch);
    const auto sigma = fill_graded(A, 3.0, true, 7100u + n, batch);
    auto H = hermitian_from_upper(A);
    UnifiedVector<Real> s(static_cast<size_t>(n) * batch);
    const std::string err = run_gesvd_views(ctx, A, s, U, Vh, SvdVectors::All, SvdVectors::All, pin, Uplo::Upper);
    ASSERT_TRUE(err.empty()) << err;
    expect_graded_values<Scalar>(s, sigma, batch);
    expect_orthonormal_columns(ctx, U.dense());
    expect_orthonormal_rows(ctx, Vh.dense());
    expect_reconstruction(ctx, H, s, U.dense(), Vh.dense());
}

}  // namespace

TYPED_TEST(GesvdGeneralComplexTest, BlockedGradedPaddedShapesAndJobs) {
    using Scalar = typename TestFixture::Scalar;
    constexpr Backend B = TestFixture::B;
    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        const std::pair<int, int> shapes[] = {{48, 48}, {96, 96}, {130, 70}, {70, 130}};
        const SvdVectors jobs[][2] = {{SvdVectors::All, SvdVectors::All},
                                      {SvdVectors::Thin, SvdVectors::Thin},
                                      {SvdVectors::None, SvdVectors::None},
                                      {SvdVectors::All, SvdVectors::None},
                                      {SvdVectors::None, SvdVectors::Thin}};
        for (auto [m, n] : shapes)
            for (const auto& j : jobs) {
                SCOPED_TRACE("m=" + std::to_string(m) + " n=" + std::to_string(n) + " jobs " +
                             std::to_string(int(j[0])) + std::to_string(int(j[1])));
                for (double c : {1.0, 6.0})
                    check_blocked_general_padded<Scalar, B>(*this->ctx, m, n, j[0], j[1], "blocked", c);
            }
    }
}

// Above the Jacobi cap no vendor binding runs complex general (gesvdjBatched stops at 32), so Auto
// must land on blocked in every build.
TYPED_TEST(GesvdGeneralComplexTest, AutoServesComplexGeneralAboveTheJacobiCap) {
    using Scalar = typename TestFixture::Scalar;
    constexpr Backend B = TestFixture::B;
    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        for (auto [m, n] : {std::pair{96, 96}, std::pair{160, 100}, std::pair{100, 160}}) {
            SCOPED_TRACE("m=" + std::to_string(m) + " n=" + std::to_string(n));
            check_blocked_general_padded<Scalar, B>(*this->ctx, m, n, SvdVectors::All, SvdVectors::All, nullptr, 1.0);
        }
    }
}

// docs/developer/agent-guide.md §8.5 for the complex panel kernel (gebrd_blocked's local work
// array): 1024 copies of one matrix, every item's values and U bit-identical to item 0's.
TYPED_TEST(GesvdGeneralComplexTest, BlockedSaturatingBatchIsBitIdentical) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;
    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        const int n = 72, batch = 1024;
        PaddedBatch<Scalar> A(n, n, batch), U(n, n, batch), Vh(n, n, batch);
        (void)fill_graded(A, 2.0, false, 4242u, 1);
        UnifiedVector<Real> s(static_cast<size_t>(n) * batch);
        const std::string err =
            run_gesvd_views(*this->ctx, A, s, U, Vh, SvdVectors::All, SvdVectors::All, "blocked");
        ASSERT_TRUE(err.empty()) << err;
        for (int b = 1; b < batch; ++b) {
            ASSERT_EQ(std::memcmp(&s[static_cast<size_t>(b) * n], &s[0], sizeof(Real) * n), 0) << "item " << b;
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i)
                    ASSERT_EQ(std::memcmp(&U.at(i, j, b), &U.at(i, j, 0), sizeof(Scalar)), 0)
                        << "item " << b << " U(" << i << "," << j << ")";
        }
    }
}

TYPED_TEST(GesvdHermitianComplexTest, BlockedUpperIgnoresTheLowerTriangle) {
    constexpr Backend B = TestFixture::B;
    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        for (int n : {48, 96}) check_hermitian_upper<typename TestFixture::Scalar, B>(*this->ctx, n, "blocked");
        check_hermitian_upper<typename TestFixture::Scalar, B>(*this->ctx, 96, nullptr);  // Auto
    }
}

TYPED_TEST(GesvdTest, BlockedUpperIgnoresTheLowerTriangle) {
    constexpr Backend B = TestFixture::B;
    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host.";
    } else {
        for (int n : {48, 96}) check_hermitian_upper<typename TestFixture::Scalar, B>(*this->ctx, n, "blocked");
        check_hermitian_upper<typename TestFixture::Scalar, B>(*this->ctx, 96, nullptr);  // Auto
    }
}

// ---------------------------------------------------------------------------
// Per-item convergence status (`info`).
//
// The SVD is the other half of the "LAPACK returns info > 0" family, and its
// status was dropped in three different ways before this work package: bdsqr
// computed a per-item fail_flags array, then collapsed it into one bool and
// threw for the WHOLE batch; the netlib arm captured LAPACKE_?gesvd's info and
// destroyed it in the same throw; gesvdj_cta's sweep loop had no flag at all,
// only an optional sweep COUNT that the public gesvd cannot even reach because
// ops::gesvd::launch passes a default-constructed GesvdjParams.
//
// A batch-wide throw is not a status: it says some item failed, never which, and
// it takes the good items' answers down with it.
// ---------------------------------------------------------------------------

namespace {

// Diagonal with distinct descending entries: singular values are exactly
// n, n-1, ..., 1, so "converged" can be checked against a closed form rather
// than against another run of the same code.
//
// Both fills take the view BY VALUE: MatrixView::operator() has a const overload
// returning `const Scalar&`, so a const-reference parameter would make every
// assignment below a compile error. The view is a non-owning descriptor.
template <typename Scalar>
void fill_diagonal_svd_matrix(MatrixView<Scalar, MatrixFormat::Dense> A) {
    const int n = A.rows();
    const int batch = A.batch_size();
    for (int b = 0; b < batch; ++b) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) A(i, j, b) = Scalar(0);
        }
        for (int i = 0; i < n; ++i) A(i, i, b) = Scalar(n - i);
    }
}

// Even items diagonal (a one-sided Jacobi sweep finds nothing to rotate, so they
// converge at the smallest budget that can prove convergence at all); odd items
// dense and generic (they do not). The mix is what lets the forced case below
// assert both directions from one run.
template <typename Scalar>
void fill_mixed_svd_matrices(MatrixView<Scalar, MatrixFormat::Dense> A, unsigned seed) {
    const int n = A.rows();
    const int batch = A.batch_size();
    unsigned state = seed;
    auto next = [&state] {
        state = state * 1664525u + 1013904223u;
        return double(state >> 8) / double(1u << 24);
    };
    for (int b = 0; b < batch; ++b) {
        const bool easy = (b % 2) == 0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                A(i, j, b) = easy ? Scalar(0) : Scalar(next() * 2.0 - 1.0);
            }
        }
        if (easy) {
            for (int i = 0; i < n; ++i) A(i, i, b) = Scalar(n - i);
        }
    }
}

}  // namespace

TYPED_TEST(GesvdTest, InfoIsZeroOnAConvergingBatch) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;
    const int n = 32;
    const int batch = 8;

    Matrix<Scalar, MatrixFormat::Dense> A(n, n, batch);
    fill_diagonal_svd_matrix<Scalar>(A);
    Matrix<Scalar, MatrixFormat::Dense> U(n, n, batch), Vh(n, n, batch);
    UnifiedVector<Real> s(static_cast<size_t>(n) * static_cast<size_t>(batch));

    // -1, NOT 0: a zero-filled span cannot distinguish "the solver wrote 0" from
    // "nothing wrote it", and the entry point is required to clear the span
    // itself, so a surviving -1 is a defect and not a missing write.
    UnifiedVector<int32_t> info(batch, int32_t(-1));

    const size_t bytes = gesvd_buffer_size<B, Scalar>(*this->ctx, A, s.to_span(), U,
                                                      Vh, SvdVectors::All, SvdVectors::All);
    UnifiedVector<std::byte> ws(bytes);
    (void)gesvd<B, Scalar>(*this->ctx, A, s.to_span(), U, Vh, SvdVectors::All,
                     SvdVectors::All, ws.to_span(), info.to_span());
    this->ctx->wait();

    for (int b = 0; b < batch; ++b) {
        ASSERT_NE(info[b], -1) << "info[" << b << "] still holds the poison value: nothing wrote "
                                  "the span, so a zero here would have proved nothing";
        EXPECT_EQ(info[b], 0) << "item " << b << " reported non-convergence on a diagonal matrix";
    }
    std::vector<std::vector<double>> exact(static_cast<size_t>(batch));
    std::vector<int> converged;
    for (int b = 0; b < batch; ++b) {
        if (info[b] != 0) continue;
        converged.push_back(b);
        for (int i = 0; i < n; ++i) exact[static_cast<size_t>(b)].push_back(double(n - i));
    }
    expect_singular_values_near(s, exact, n, batch, converged);
}

// cuSOLVER returns V; the V^H transpose is a SYCL kernel that must run after the vendor call
// even on an out-of-order Queue. Called directly: the public gesvd hands its drivers an
// in-order Queue (select::on_in_order_queue), so only the vendor entry point sees one.
// SMOKE TEST, NOT A GUARD: DPC++/CUDA orders get_native's stream before the next kernel, so
// removing both the wait and the barrier stayed green 20/20. It cannot go red on this toolchain;
// the cusolver.cc wait is a documented invariant for runtimes that do not order it (acpp).
TYPED_TEST(GesvdTest, OutOfOrderQueueGesvdVendorVhSmoke) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;
    if constexpr (B != Backend::CUDA || !BATCHLAS_HAS_CUSOLVER) {
        GTEST_SKIP() << "the V -> V^H transpose is cuSOLVER's binding only";
    } else {
        using MV = MatrixView<Scalar, MatrixFormat::Dense>;
        const int n = 32, batch = 2048;
        const auto A0 = Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, false, batch, 4711u);
        Matrix<Scalar, MatrixFormat::Dense> A = A0.clone(), U(n, n, batch), Vh(n, n, batch);
        Vh.fill(Scalar(-9.75e3));
        UnifiedVector<Real> s(static_cast<size_t>(n) * batch);
        this->ctx->wait();
        Queue ooo(*this->ctx, false);
        UnifiedVector<std::byte> ws(std::max<size_t>(
            1, backend::gesvd_vendor_buffer_size<B, Scalar>(ooo, A, s.to_span(), U, Vh,
                                                            SvdVectors::All, SvdVectors::All)));
        (void)backend::gesvd_vendor<B, Scalar>(ooo, A, s.to_span(), U, Vh, SvdVectors::All,
                                               SvdVectors::All, ws.to_span());
        ooo.wait();
        EXPECT_VERIFY(Scalar, verify::Check::factorization, n,
                      MV::svd_residual(*this->ctx, A0, U, VectorView<Real>(s, n, batch, 1, n), Vh,
                                       A0.all_items()));
    }
}

// An empty span is "not requested": neither the workspace query nor the answer
// may move. gesvd_buffer_size takes no `info` argument at all, so the first half
// holds by construction; the second is what a caller could observe.
TYPED_TEST(GesvdTest, EmptyInfoSpanChangesNeitherAnswerNorWorkspace) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;
    const int n = 32;
    const int batch = 4;

    Matrix<Scalar, MatrixFormat::Dense> A0(n, n, batch), A1(n, n, batch);
    fill_diagonal_svd_matrix<Scalar>(A0);
    fill_diagonal_svd_matrix<Scalar>(A1);
    Matrix<Scalar, MatrixFormat::Dense> U0(n, n, batch), Vh0(n, n, batch);
    Matrix<Scalar, MatrixFormat::Dense> U1(n, n, batch), Vh1(n, n, batch);
    UnifiedVector<Real> s0(static_cast<size_t>(n) * batch), s1(static_cast<size_t>(n) * batch);
    UnifiedVector<int32_t> info(batch, int32_t(-1));

    const size_t bytes_a = gesvd_buffer_size<B, Scalar>(
        *this->ctx, A0, s0.to_span(), U0, Vh0, SvdVectors::All, SvdVectors::All);
    const size_t bytes_b = gesvd_buffer_size<B, Scalar>(
        *this->ctx, A1, s1.to_span(), U1, Vh1, SvdVectors::All, SvdVectors::All);
    EXPECT_EQ(bytes_a, bytes_b);

    UnifiedVector<std::byte> ws0(bytes_a), ws1(bytes_a);
    (void)gesvd<B, Scalar>(*this->ctx, A0, s0.to_span(), U0, Vh0, SvdVectors::All,
                     SvdVectors::All, ws0.to_span(), info.to_span());
    (void)gesvd<B, Scalar>(*this->ctx, A1, s1.to_span(), U1, Vh1, SvdVectors::All,
                     SvdVectors::All, ws1.to_span(), Span<int32_t>{});
    this->ctx->wait();

    for (size_t i = 0; i < s0.size(); ++i) {
        EXPECT_EQ(s0[i], s1[i]) << "requesting status changed the answer at index " << i;
    }
}

// THE FORCED DIRECTION, through the tier rather than the facade.
//
// ops::gesvd::launch hands gesvdj_cta a DEFAULT GesvdjParams (src/ops/gesvd/gesvd.cc),
// so no sweep cap is reachable from the public entry point -- not even the
// sweep_counts channel that has existed all along. gesvdj_cta itself takes its
// params, so that is where the cap goes.
//
// max_sweeps = 2, not 1, and the reason is the termination rule: gesvdj_cta
// requires TWO CONSECUTIVE zero-rotation sweeps before it will call an item
// converged (gesvdj_cta.cc:736-740, whose comment explains that one is a silent
// wrong answer). At a cap of 1 NOTHING can converge, so "the items reporting
// info == 0 are still correct" would be vacuously true. At 2 the diagonal items
// converge and the dense ones do not, which is the mixed outcome this case needs
// in order to assert both directions.
#if BATCHLAS_HAS_CUDA_BACKEND || BATCHLAS_HAS_ROCM_BACKEND
// Batch 0 into gebrd_cta: no launch, no throw, nothing written (acpp 25.10 launches an empty
// nd_range as a 0-block grid).
TYPED_TEST(GesvdTest, GebrdCtaEmptyBatchIsANoOp) {
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;
    if constexpr (B == Backend::NETLIB) {
        GTEST_SKIP() << "gebrd_cta requires sub-group 32";
    } else {
        const int n = 16;
        UnifiedVector<Real> sentinel(3 * n * n, Real(7));
        MatrixView<Real, MatrixFormat::Dense> A(sentinel.data(), n, n, n + 2, (n + 2) * n, 0);
        Real* v = sentinel.data() + 2 * n * n + 2 * n;
        VectorView<Real> d(v, n, 0), e(v + n, n - 1, 0), tauq(v + 2 * n, n, 0), taup(v + 3 * n, n, 0);
        const auto run = [&] {
            (void)gebrd_cta<B, Real>(*this->ctx, A, d, e, tauq, taup, 1);
            this->ctx->wait();
        };
        EXPECT_NO_THROW(run());
        for (size_t i = 0; i < sentinel.size(); ++i) ASSERT_EQ(sentinel[i], Real(7)) << "index " << i;
    }
}

// A batch tail: batch 1025 at n = 13 (P = 16, two partitions per sub-group) leaves dead
// partitions in the last work-group, beside the live one in its sub-group (multiplier 1) and
// as whole dead warps (multiplier 4). gebrd_cta's barriers are work-group wide, so a dead
// partition runs to the end and stores nothing (known-defects.md, defect 23). Every item is
// held BITWISE to batch 1024 at multiplier 1 (no dead partition), and no slot outside the
// items (ld/inc/stride gaps, items past the batch) may change. Dropping one `live` store
// guard writes item 0 and turns this red.
TYPED_TEST(GesvdTest, GebrdCtaBatchTailStoresNothingAndKeepsItemsBitwise) {
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;
    if constexpr (B == Backend::NETLIB) {
        GTEST_SKIP() << "gebrd_cta requires sub-group 32";
    } else {
        constexpr int n = 13, ld = n + 3, stride = ld * n + 5, inc = 2, vstride = inc * n + 3, pad = 3;
        const Real poison = ts::poison<Real>();
        std::mt19937 rng(20261028u);
        std::uniform_real_distribution<Real> dist(Real(-1), Real(1));
        std::vector<Real> a0(n * n);
        for (auto& x : a0) x = dist(rng);
        const std::array<int, 5> rows{n, 1, 1, 1, 1}, cols{n, n, n - 1, n, n}, lds{ld, inc, inc, inc, inc};
        const auto run = [&](int batch, size_t mul) {
            std::vector<UnifiedVector<Real>> out;
            out.emplace_back(static_cast<size_t>(batch + pad) * stride, poison);
            for (int v = 0; v < 4; ++v) out.emplace_back(static_cast<size_t>(batch + pad) * vstride, poison);
            for (int b = 0; b < batch; ++b)
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < n; ++i) out[0][static_cast<size_t>(b) * stride + i + j * ld] = a0[i + j * n];
            MatrixView<Real, MatrixFormat::Dense> A(out[0].data(), n, n, ld, stride, batch);
            VectorView<Real> d(out[1].data(), n, batch, inc, vstride), e(out[2].data(), n - 1, batch, inc, vstride);
            VectorView<Real> tauq(out[3].data(), n, batch, inc, vstride), taup(out[4].data(), n, batch, inc, vstride);
            (void)gebrd_cta<B, Real>(*this->ctx, A, d, e, tauq, taup, mul);
            this->ctx->wait();
            return out;
        };
        const auto ref = run(1024, 1);
        for (const size_t mul : {size_t(1), size_t(4)}) {
            SCOPED_TRACE(::testing::Message() << "cta_wg_size_multiplier " << mul);
            const auto got = run(1025, mul);
            const char* names[5] = {"A", "d", "e", "tauq", "taup"};
            for (int k = 0; k < 5; ++k) {
                SCOPED_TRACE(names[k]);
                const int s = k == 0 ? stride : vstride;
                const auto view = [&](const UnifiedVector<Real>& v, int off, int batch) {
                    return ts::MV<Real>(const_cast<Real*>(v.data()) + static_cast<size_t>(off) * s, rows[k], cols[k], lds[k], s, batch);
                };
                // items 0..1023 and the last live item against the batch-1024 reference, whole stride
                EXPECT_TRUE(ts::items_bit_identical_to(view(got[k], 0, 1024), view(ref[k], 0, 1024)));
                EXPECT_TRUE(ts::items_bit_identical_to(view(got[k], 1024, 1), view(ref[k], 0, 1)));
                // the gaps of the live items and every slot of the items past the batch stay poison
                EXPECT_TRUE(ts::unwritten_outside(view(got[k], 0, 1025), ts::Live::block()));
                const std::array<int, 3> tail{1025, 1026, 1027};
                EXPECT_TRUE(ts::unwritten_outside(view(got[k], 0, 1025 + pad), ts::Live::nothing(), tail));
            }
        }
    }
}

TYPED_TEST(GesvdTest, InfoReportsItemsThatExhaustTheSweepBudget) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;
    if constexpr (B == Backend::NETLIB) {
        GTEST_SKIP() << "gesvdj_cta requires sub-group 32; not available on the host backend";
    } else {
        const int n = 32;
        const int batch = 8;

        // Full budget first: this is the reference the capped run's converged
        // items are held to, and it is the SAME tier on the SAME input, so a
        // difference can only come from the cap.
        Matrix<Scalar, MatrixFormat::Dense> A_ref(n, n, batch);
        fill_mixed_svd_matrices<Scalar>(A_ref, 20260909u);
        Matrix<Scalar, MatrixFormat::Dense> U_ref(n, n, batch), Vh_ref(n, n, batch);
        UnifiedVector<Real> s_ref(static_cast<size_t>(n) * batch);
        UnifiedVector<int32_t> info_ref(batch, int32_t(-1));

        GesvdjParams<Scalar> full;
        (void)gesvdj_cta<B, Scalar>(*this->ctx, A_ref, s_ref.to_span(), U_ref,
                              Vh_ref, SvdVectors::All, SvdVectors::All, Span<std::byte>{},
                              full, info_ref.to_span());
        this->ctx->wait();
        for (int b = 0; b < batch; ++b) {
            ASSERT_NE(info_ref[b], -1) << "info_ref[" << b << "] still holds the poison value";
            EXPECT_EQ(info_ref[b], 0)
                << "item " << b << " did not converge at the DEFAULT sweep cap; the forced case "
                   "below can then prove nothing about the cap";
        }

        Matrix<Scalar, MatrixFormat::Dense> A(n, n, batch);
        fill_mixed_svd_matrices<Scalar>(A, 20260909u);
        Matrix<Scalar, MatrixFormat::Dense> U(n, n, batch), Vh(n, n, batch);
        UnifiedVector<Real> s(static_cast<size_t>(n) * batch);
        UnifiedVector<int32_t> info(batch, int32_t(-1));

        GesvdjParams<Scalar> capped;
        capped.max_sweeps = 2;
        (void)gesvdj_cta<B, Scalar>(*this->ctx, A, s.to_span(), U, Vh,
                              SvdVectors::All, SvdVectors::All, Span<std::byte>{}, capped,
                              info.to_span());
        this->ctx->wait();

        int reported = 0;
        for (int b = 0; b < batch; ++b) {
            ASSERT_NE(info[b], -1) << "info[" << b << "] still holds the poison value";
            ASSERT_GE(info[b], 0) << "info is LAPACK-like: 0 or a positive count, never negative";
            if (info[b] != 0) ++reported;
        }
        EXPECT_GT(reported, 0)
            << "a two-sweep budget on dense 32x32 items reported universal convergence; "
               "either the status is not written, or it is written unconditionally zero";

        // An item reporting info == 0 must match the full-budget run.
        std::vector<std::vector<double>> full_run(static_cast<size_t>(batch));
        std::vector<int> converged;
        for (int b = 0; b < batch; ++b) {
            if (info[b] != 0) continue;
            converged.push_back(b);
            full_run[static_cast<size_t>(b)].assign(s_ref.begin() + static_cast<std::ptrdiff_t>(b) * n, s_ref.begin() + static_cast<std::ptrdiff_t>(b + 1) * n);
        }
        expect_singular_values_near(s, full_run, n, batch, converged);
    }
}
#endif  // BATCHLAS_HAS_CUDA_BACKEND || BATCHLAS_HAS_ROCM_BACKEND

// ---- L2 batch chunking (docs/perf/gesvd.md#gesvd-l2-batch-chunking) -------------------------

namespace {

// A padded batch: ld = rows + 3, stride = ld * cols + 5 (odd), every element first set to kPad,
// an in-range finite value the driver must neither read into a result nor overwrite.
template <typename Scalar>
struct ChunkPaddedBatch {
    static constexpr double kPad = 1.0e3;
    int rows, cols, batch, ld, stride;
    UnifiedVector<Scalar> buf;
    ChunkPaddedBatch(int r, int c, int b)
        : rows(r), cols(c), batch(b), ld(r + 3), stride((r + 3) * c + 5),
          buf(static_cast<size_t>((r + 3) * c + 5) * b, Scalar(kPad)) {}
    MatrixView<Scalar, MatrixFormat::Dense> view() { return {buf.data(), rows, cols, ld, stride, batch}; }
    Matrix<Scalar, MatrixFormat::Dense> packed(Queue& ctx) {
        Matrix<Scalar, MatrixFormat::Dense> out(rows, cols, batch);
        MatrixView<Scalar, MatrixFormat::Dense>::copy(ctx, out, view()).wait();
        return out;
    }
    int padding_overwritten() const {
        int bad = 0;
        for (int b = 0; b < batch; ++b)
            for (int p = 0; p < stride; ++p) {
                const bool inside = p < ld * cols && p % ld < rows;
                if (!inside && buf[static_cast<size_t>(b) * stride + p] != Scalar(kPad)) ++bad;
            }
        return bad;
    }
};

struct ChunkJob {
    SvdVectors jobu, jobvh;
    const char* name;
};

constexpr std::array<ChunkJob, 9> kChunkJobs{{
    {SvdVectors::None, SvdVectors::None, "NN"}, {SvdVectors::All, SvdVectors::None, "AN"},
    {SvdVectors::None, SvdVectors::All, "NA"},  {SvdVectors::All, SvdVectors::All, "AA"},
    {SvdVectors::Thin, SvdVectors::Thin, "TT"}, {SvdVectors::Thin, SvdVectors::None, "TN"},
    {SvdVectors::None, SvdVectors::Thin, "NT"}, {SvdVectors::All, SvdVectors::Thin, "AT"},
    {SvdVectors::Thin, SvdVectors::All, "TA"},
}};

// Pinned blocked over padded A, U and V^H with info and singular values poisoned, then every
// item checked: values against LAPACKE, orthonormal factors, the reconstruction, info == 0 and
// untouched padding. An unwanted factor is a 1 x 1 x 1 view: a driver slicing it throws.
// @p diag_items become diagonal (item-scaled, so items differ); those also in @p zero_items get
// one zero entry (exactly rank-deficient).
template <typename Scalar, Backend B>
void check_blocked_chunked(Queue& ctx, Queue& run_q, int m, int n, int batch, const ChunkJob& job, unsigned seed,
                           const std::vector<int>& diag_items = {}, const std::vector<int>& zero_items = {}) {
    using Real = typename base_type<Scalar>::type;
    using MV = MatrixView<Scalar, MatrixFormat::Dense>;
    const int k = std::min(m, n);
    const SvdVectors ju = canonical_jobu(job.jobu, m, k), jv = canonical_jobvh(job.jobvh, n, k);
    const bool want_u = ju != SvdVectors::None, want_vh = jv != SvdVectors::None;
    const int ucols = want_u ? int(svd_u_cols(ju, m, k)) : 1, vrows = want_vh ? int(svd_vh_rows(jv, n, k)) : 1;

    auto A0 = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, seed);
    for (int b : diag_items) {
        auto Ab = A0.batch_item(b);
        const bool zero = std::find(zero_items.begin(), zero_items.end(), b) != zero_items.end();
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i)
                Ab(i, j, 0) = i == j && !(zero && i == k / 2) ? Scalar(Real(k - i) * Real(1 + b % 5)) : Scalar(0);
    }
    ChunkPaddedBatch<Scalar> A(m, n, batch), U(want_u ? m : 1, ucols, want_u ? batch : 1),
        Vh(want_vh ? vrows : 1, n, want_vh ? batch : 1);
    MV::copy(ctx, A.view(), A0).wait();
    UnifiedVector<Real> s(static_cast<size_t>(k) * batch, Real(0.5));
    UnifiedVector<int32_t> info(batch, int32_t(-1));

    {
        select::ScopedPin<ops::gesvd::GesvdChoice> pin("gesvd", "blocked");
        const size_t bytes =
            gesvd_buffer_size<B, Scalar>(run_q, A.view(), s.to_span(), U.view(), Vh.view(), job.jobu, job.jobvh);
        UnifiedVector<std::byte> ws(bytes);   // exactly the query: a part-size mismatch overruns it
        (void)gesvd<B, Scalar>(run_q, A.view(), s.to_span(), U.view(), Vh.view(), job.jobu, job.jobvh, ws.to_span(),
                               info.to_span());
        run_q.wait();
    }

    test_utils::expect_singular_values_match_lapacke(MV(A0), s);
    int info_bad = 0;
    for (int b = 0; b < batch; ++b) info_bad += info[b] != 0;
    EXPECT_EQ(info_bad, 0) << "items whose info is not 0 (poisoned -1)";
    EXPECT_EQ(A.padding_overwritten(), 0) << "A padding written";
    if (want_u) {
        EXPECT_EQ(U.padding_overwritten(), 0) << "U padding written";
        expect_orthonormal_columns(ctx, U.packed(ctx));
    }
    if (want_vh) {
        EXPECT_EQ(Vh.padding_overwritten(), 0) << "Vh padding written";
        expect_orthonormal_rows(ctx, Vh.packed(ctx));
    }
    if (want_u && want_vh) expect_reconstruction(ctx, A0, s, U.packed(ctx), Vh.packed(ctx));
}

}  // namespace

// Chunk forced to 7 over 23 items (7 + 7 + 9) for every job pair the blocked family takes, on
// tall, square and wide (the transposed path) input. Items 6, 7, 13 and 22 straddle the part
// boundaries and sit in the last part; they are exactly rank-deficient diagonals.
TYPED_TEST(GesvdTest, BlockedChunksKeepEveryItemAndJob) {
    using Scalar = typename TestFixture::Scalar;
    constexpr Backend B = TestFixture::B;
    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host";
    } else {
        const ScopedEnvVar chunk("BATCHLAS_TUNE_L2_CHUNK_ITEMS", "7");
        ASSERT_EQ(tuning::blocked_chunk_items(23, 1, 1, 1), 7) << "the override did not reach the accessor";
        const std::array<std::pair<int, int>, 3> shapes{{{44, 36}, {36, 36}, {36, 44}}};
        unsigned seed = 7300u;
        for (const auto& [m, n] : shapes)
            for (const auto& job : kChunkJobs) {
                SCOPED_TRACE(std::to_string(m) + "x" + std::to_string(n) + " " + job.name);
                check_blocked_chunked<Scalar, B>(*this->ctx, *this->ctx, m, n, 23, job, seed++, {6, 7, 13, 22},
                                                 {6, 7, 13, 22});
            }
    }
}

// The normal-equations bidiagonal path scans the singular values on the host for zeros; with
// parts the scan is per part. Square input reaches the scan (tall input always solves the left
// problem), and exactly diagonal items keep the squared kappa out of it: zeros in parts 0 and 2,
// none in part 1. Random square input fails orthogonality here unchunked too (squared kappa).
TYPED_TEST(GesvdTest, BlockedChunksUnderNormalEquationsBidiag) {
    using Scalar = typename TestFixture::Scalar;
    constexpr Backend B = TestFixture::B;
    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host";
    } else {
        const ScopedEnvVar bidiag("BATCHLAS_GESVD_BIDIAG", "normal");
        const ScopedEnvVar chunk("BATCHLAS_TUNE_L2_CHUNK_ITEMS", "7");
        std::vector<int> every(23);
        for (int b = 0; b < 23; ++b) every[size_t(b)] = b;
        for (const auto& job : {kChunkJobs[1], kChunkJobs[3]}) {
            SCOPED_TRACE(job.name);
            check_blocked_chunked<Scalar, B>(*this->ctx, *this->ctx, 36, 36, 23, job, 7400u, every, {2, 20});
        }
    }
}

// The public entry point on an out-of-order queue: the parts run on the in-order queue the
// facade hands the driver, so they still share one part's workspace safely.
TYPED_TEST(GesvdTest, BlockedChunksOnAnOutOfOrderQueue) {
    using Scalar = typename TestFixture::Scalar;
    constexpr Backend B = TestFixture::B;
    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host";
    } else {
        const ScopedEnvVar chunk("BATCHLAS_TUNE_L2_CHUNK_ITEMS", "7");
        Queue ooo(*this->ctx, false);
        check_blocked_chunked<Scalar, B>(*this->ctx, ooo, 40, 36, 23, kChunkJobs[3], 7500u, {7, 22}, {7, 22});
        check_blocked_chunked<Scalar, B>(*this->ctx, ooo, 36, 40, 23, kChunkJobs[4], 7501u);
    }
}

// The query is one part's: chunk 7 over 23 items needs what 9 items (7 + 23 % 7) need unchunked,
// and less than all 23. The driver's L2 chunk is a GPU schedule: a CPU queue (vendor-free host)
// runs gesvd in one pass, where the knob can only shrink a child's own parts (measured 8574208 B
// chunked against 8706816 B whole, float), never grow the query.
TYPED_TEST(GesvdTest, BlockedChunksWorkspaceIsTheLargestPart) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;
    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host";
    } else {
        const int m = 44, n = 36, batch = 23;
        Matrix<Scalar, MatrixFormat::Dense> A(m, n, batch), U(m, m, batch), Vh(n, n, batch);
        UnifiedVector<Real> s(static_cast<size_t>(n) * batch);
        select::ScopedPin<ops::gesvd::GesvdChoice> pin("gesvd", "blocked");
        auto query = [&](int items) {
            return gesvd_buffer_size<B, Scalar>(*this->ctx, A.batch_range(0, items), s.to_span(),
                                                U.batch_range(0, items), Vh.batch_range(0, items), SvdVectors::All,
                                                SvdVectors::All);
        };
        size_t chunked = 0, nine = 0, whole = 0;
        {
            const ScopedEnvVar chunk("BATCHLAS_TUNE_L2_CHUNK_ITEMS", "7");
            chunked = query(batch);
        }
        {
            const ScopedEnvVar off("BATCHLAS_TUNE_L2_CHUNK_ITEMS", "100000000");
            nine = query(9);
            whole = query(batch);
        }
        if (this->ctx->device().type == DeviceType::GPU) {
            EXPECT_EQ(chunked, nine);
            EXPECT_LT(chunked, whole);
        } else {
            EXPECT_LE(chunked, whole);
            EXPECT_LT(nine, whole);
        }
    }
}

// Past the grid: ormbr's pack kernels are plain range launches with the batch in dimension 0, and
// DPC++ range rounding lifts 65505 items to 65536 there (n = 40; before the cap: CUDA_ERROR_INVALID_VALUE
// and a SIGFPE). The chunk is forced above the batch, so only select::grid_capped_chunk splits it.
// 32-bit scalars only: the rounding is type independent and 64-bit operands double the 2.5 GB.
template <typename Scalar, Backend B>
void blocked_past_the_grid_is_bit_identical(Queue& ctx) {
    using Real = typename base_type<Scalar>::type;
    using MV = MatrixView<Scalar, MatrixFormat::Dense>;
    if constexpr (B != Backend::CUDA || sizeof(Real) != 4) {
        GTEST_SKIP() << "CUDA grid limit, 32-bit scalars";
    } else {
        const int n = 40, batch = 65505;
        const ScopedEnvVar chunk("BATCHLAS_TUNE_L2_CHUNK_ITEMS", "10000000");
        const auto one = Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, false, 1, 7601u);
        Matrix<Scalar, MatrixFormat::Dense> A(n, n, batch), U(n, n, batch), Vh(n, n, batch);
        const size_t nn = static_cast<size_t>(n) * n;
        Scalar* a = A.data_ptr();
        const Scalar* o = one.data_ptr();
        sycl_queue(ctx).parallel_for(sycl::range<1>(nn * batch), [=](sycl::id<1> i) { a[i[0]] = o[i[0] % nn]; });
        ctx.wait();
        const auto A0 = A.clone();
        UnifiedVector<Real> s(static_cast<size_t>(n) * batch, Real(0.5));
        const std::string err = run_gesvd_with_provider<Scalar, B>(ctx, A, s, U, Vh, SvdVectors::All, SvdVectors::All,
                                                                   "blocked");
        ASSERT_TRUE(err.empty()) << err;
        ctx.wait();
        int wrong = 0, first = -1;
        for (int b = 1; b < batch; ++b) {
            const bool same = std::memcmp(s.data() + size_t(b) * n, s.data(), sizeof(Real) * n) == 0 &&
                              std::memcmp(U.data_ptr() + b * nn, U.data_ptr(), sizeof(Scalar) * nn) == 0 &&
                              std::memcmp(Vh.data_ptr() + b * nn, Vh.data_ptr(), sizeof(Scalar) * nn) == 0;
            if (!same && wrong++ == 0) first = b;
        }
        EXPECT_EQ(wrong, 0) << "items differing from item 0; first at " << first;
        const VectorView<Real> s0(s.data(), n, 1);
        EXPECT_VERIFY(Scalar, batchlas::verify::Check::factorization, n,
                      MV::svd_residual(ctx, A0.batch_range(0, 1), U.batch_range(0, 1), s0, Vh.batch_range(0, 1)));
    }
}

TYPED_TEST(GesvdTest, BlockedPastTheGridIsBitIdentical) {
    blocked_past_the_grid_is_bit_identical<typename TestFixture::Scalar, TestFixture::B>(*this->ctx);
}

TYPED_TEST(GesvdGeneralComplexTest, BlockedPastTheGridIsBitIdentical) {
    blocked_past_the_grid_is_bit_identical<typename TestFixture::Scalar, TestFixture::B>(*this->ctx);
}

// SATURATING: 1024 copies of one matrix in four parts of 256; every item's values and factors
// must be bit-identical to item 0's, so parts that overlap or skip items show.
TYPED_TEST(GesvdTest, BlockedChunksAtSaturatingBatchAreBitIdentical) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;
    if constexpr (!kBlockedRuns<B>) {
        GTEST_SKIP() << "blocked runs on GPU backends and a vendor-free host";
    } else {
        using MV = MatrixView<Scalar, MatrixFormat::Dense>;
        const int n = 36, batch = 1024;
        const ScopedEnvVar chunk("BATCHLAS_TUNE_L2_CHUNK_ITEMS", "256");
        auto one = Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, false, 1, 7600u);
        Matrix<Scalar, MatrixFormat::Dense> A(n, n, batch), U(n, n, batch), Vh(n, n, batch);
        for (int b = 0; b < batch; ++b) MV::copy(*this->ctx, A.batch_item(b), one);
        this->ctx->wait();
        const auto A0 = A.clone();
        U.fill(Scalar(ChunkPaddedBatch<Scalar>::kPad));
        Vh.fill(Scalar(ChunkPaddedBatch<Scalar>::kPad));
        UnifiedVector<Real> s(static_cast<size_t>(n) * batch, Real(0.5));
        const std::string err = run_gesvd_with_provider<Scalar, B>(*this->ctx, A, s, U, Vh, SvdVectors::All,
                                                                   SvdVectors::All, "blocked");
        ASSERT_TRUE(err.empty()) << err;
        this->ctx->wait();
        const size_t nn = static_cast<size_t>(n) * n;
        int wrong = 0, first = -1;
        for (int b = 1; b < batch; ++b) {
            const bool same = std::memcmp(s.data() + size_t(b) * n, s.data(), sizeof(Real) * n) == 0 &&
                              std::memcmp(U.data_ptr() + b * nn, U.data_ptr(), sizeof(Scalar) * nn) == 0 &&
                              std::memcmp(Vh.data_ptr() + b * nn, Vh.data_ptr(), sizeof(Scalar) * nn) == 0;
            if (!same && wrong++ == 0) first = b;
        }
        EXPECT_EQ(wrong, 0) << "items differing from item 0; first at " << first;
        const VectorView<Real> s0(s.data(), n, 1);
        EXPECT_VERIFY(Scalar, batchlas::verify::Check::factorization, n,
                      MV::svd_residual(*this->ctx, A0.batch_range(0, 1), U.batch_range(0, 1), s0, Vh.batch_range(0, 1)));
    }
}

// gebrd's reflector norms when the squares of the entries leave the range: the same 40 x 33
// matrix at 2^0 (control), then with squares subnormal and below the smallest subnormal (float
// 2^-70 / 2^-76, double 2^-520 / 2^-560); padded A, d / e / tau at gapped strides, d / e poisoned.
// gebrd_unblocked runs gebd2 (one matrix per work-item), gebrd_blocked the labrd panel (device
// backends). Oracle: the bidiagonal's singular values (host Jacobi in double, rescaled by the
// exact 2^-x) against the unscaled matrix's.
template <typename Config>
class GebrdScaledTest : public test_utils::BatchLASTest<Config> {
protected:
    using Scalar = typename Config::ScalarType;
    using Real = typename base_type<Scalar>::type;
    static constexpr Backend B = Config::BackendVal;
};
using GebrdScaledTypes = typename test_utils::backend_types<GesvdConfig>::type;
TYPED_TEST_SUITE(GebrdScaledTest, GebrdScaledTypes);

TYPED_TEST(GebrdScaledTest, ReflectorNormsSurviveSquaresBelowTheNormalRange) {
    using Scalar = typename TestFixture::Scalar;
    using Real = typename TestFixture::Real;
    constexpr Backend B = TestFixture::B;
    const int m = 40, n = 33, batch = 3, nb = 8, sd = n + 2, se = n + 1;
    const auto R0 = Matrix<Scalar, MatrixFormat::Dense>::Random(m, n, false, batch, 20261123);
    const std::array<int, 3> exps = std::is_same_v<Real, float> ? std::array<int, 3>{0, -70, -76} : std::array<int, 3>{0, -520, -560};
    for (const std::string kernel : {"unblocked", "blocked"})
    for (int x : exps) {
        if (B == Backend::NETLIB && kernel == "blocked") continue;  // the host's gesvd runs gebd2 only
        SCOPED_TRACE(::testing::Message() << "gebrd " << kernel << ", entries scaled by 2^" << x);
        auto A = ts::padded<Scalar>(m, n, batch);
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i) A.view()(i, j, b) = R0.view()(i, j, b) * Real(std::ldexp(1.0, x));
        UnifiedVector<Real> d(std::size_t(sd) * batch, Real(1000)), e(std::size_t(se) * batch, Real(1000));
        UnifiedVector<Scalar> tq(std::size_t(sd) * batch), tp(std::size_t(sd) * batch);
        const VectorView<Real> dv(d.data(), n, batch, 1, sd), ev(e.data(), n - 1, batch, 1, se);
        const VectorView<Scalar> tqv(tq.data(), n, batch, 1, sd), tpv(tp.data(), n, batch, 1, sd);
        UnifiedVector<std::byte> ws(kernel == "blocked" ? gebrd_blocked_buffer_size<B, Scalar>(*this->ctx, A.view(), dv, ev, tqv, tpv, nb) : 0);
        if (kernel == "unblocked") (void)gebrd_unblocked<B, Scalar>(*this->ctx, A.view(), dv, ev, tqv, tpv);
        else (void)gebrd_blocked<B, Scalar>(*this->ctx, A.view(), dv, ev, tqv, tpv, ws.to_span(), nb);
        this->ctx->wait();
        UnifiedVector<Real> s(std::size_t(n) * batch);
        for (int b = 0; b < batch; ++b) {
            std::vector<double> bd(std::size_t(n) * n, 0.0), sv;
            for (int i = 0; i < n; ++i) bd[std::size_t(i) * n + i] = std::ldexp(double(d[std::size_t(b) * sd + i]), -x);
            for (int i = 0; i + 1 < n; ++i) bd[std::size_t(i + 1) * n + i] = std::ldexp(double(e[std::size_t(b) * se + i]), -x);
            ASSERT_TRUE(test_utils::jacobi_singular_values<double>(n, n, bd, sv)) << "item " << b;
            for (int j = 0; j < n; ++j) s[std::size_t(b) * n + j] = Real(sv[std::size_t(j)]);
        }
        test_utils::expect_singular_values_match_lapacke(R0.view(), s);
    }
}
