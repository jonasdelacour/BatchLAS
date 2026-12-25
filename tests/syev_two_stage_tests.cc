// SPDX-License-Identifier: MIT
// End-to-end checks for syev_two_stage in eigenvector mode.
//
// Until sytrd_sb2st_hh existed, this path forced kd=1 (syev_two_stage.cc), so
// stage 1 degenerated to an unblocked BLAS-2 reduction and stage 2 was a no-op.
// Now kd > 1 is used and the eigenvectors come back through two back-transforms,
// Z := Q1 (Q2 Z). These tests pin the properties that ordering has to satisfy:
// the residual A Z = Z diag(w), orthonormality of Z, and the spectrum against
// LAPACKE.

#include <gtest/gtest.h>

#include <batchlas/blas/enums.hh>
#include <batchlas/blas/extensions.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <deque>
#include <future>
#include <string>
#include <type_traits>
#include <vector>

#include <tests/eigen_verify.hh>
#include <tests/test_utils.hh>

#include <batchlas/verify/tolerance.hh>

#include <src/kernels/common/two_stage_common.hh>
#include <src/ops/syev/sytrd/sytrd_sb2st_hh.hh>
#include <src/queue.hh>
#include <src/select/select.hh>

using namespace batchlas;

namespace {

template <typename Scalar>
inline Scalar conj_if(const Scalar& x) {
    if constexpr (std::is_same_v<Scalar, std::complex<float>> ||
                  std::is_same_v<Scalar, std::complex<double>>) {
        return std::conj(x);
    } else {
        return x;
    }
}

// ||A0 Z - Z diag(w)||_F / ||A0||_F for every item (Z overwrote A; A0 is the saved input).
template <typename T>
void expect_residual(Queue& ctx, const Matrix<T, MatrixFormat::Dense>& A0, const Matrix<T, MatrixFormat::Dense>& Z,
                     UnifiedVector<typename base_type<T>::type>& w, int n, const char* what) {
    using Real = typename base_type<T>::type;
    const VectorView<Real> wv(w, n, Z.batch_size());
    const double resid = MatrixView<T, MatrixFormat::Dense>::eigen_residual(ctx, A0, Z, wv, Z.all_items());
    EXPECT_VERIFY(T, batchlas::verify::Check::eigen_residual, n, resid)
        << what << " n=" << n;
}

template <typename Scalar, Backend Back>
struct TwoStageConfig {
    using ScalarType = Scalar;
    static constexpr Backend BackendVal = Back;
};

template <typename Config>
class SyevTwoStageTest : public test_utils::BatchLASTest<Config> {};

#if BATCHLAS_HAS_CUDA_BACKEND
using TwoStageTypes = ::testing::Types<
    TwoStageConfig<float, Backend::CUDA>,
    TwoStageConfig<double, Backend::CUDA>,
    TwoStageConfig<std::complex<float>, Backend::CUDA>,
    TwoStageConfig<std::complex<double>, Backend::CUDA>>;
#elif BATCHLAS_HAS_ROCM_BACKEND
using TwoStageTypes = ::testing::Types<
    TwoStageConfig<float, Backend::ROCM>,
    TwoStageConfig<double, Backend::ROCM>>;
#elif BATCHLAS_HAS_SYCL_BACKEND
// AdaptiveCpp Metal: the native kernels in float and complex<float>; double needs device fp64.
using TwoStageTypes = ::testing::Types<
    TwoStageConfig<float, Backend::SYCL>,
#if BATCHLAS_HAS_DEVICE_FP64
    TwoStageConfig<double, Backend::SYCL>,
    TwoStageConfig<std::complex<double>, Backend::SYCL>,
#endif
    TwoStageConfig<std::complex<float>, Backend::SYCL>>;
#else
using TwoStageTypes = ::testing::Types<TwoStageConfig<float, Backend::NETLIB>>;
#endif

TYPED_TEST_SUITE(SyevTwoStageTest, TwoStageTypes);

#if BATCHLAS_HAS_CUDA_BACKEND || BATCHLAS_HAS_ROCM_BACKEND || BATCHLAS_HAS_SYCL_BACKEND
TYPED_TEST(SyevTwoStageTest, EigenvectorResidualAndOrthogonality) {
    using T = typename TestFixture::ScalarType;
    using Real = typename base_type<T>::type;
    constexpr Backend B = TestFixture::BackendType;

    auto& ctx = *this->ctx;

    for (int n : {32, 64, 129}) {
        const int batch = 3;

        Matrix<T, MatrixFormat::Dense> A0 =
            Matrix<T, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/17);

        // Keep a host copy: syev_two_stage overwrites A with the eigenvectors.
        Matrix<T, MatrixFormat::Dense> Aref(n, n, batch);
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) Aref(i, j, b) = A0(i, j, b);

        UnifiedVector<Real> w(static_cast<size_t>(n) * batch);
        UnifiedVector<std::byte> ws(syev_two_stage_buffer_size(
            ctx, A0, JobType::EigenVectors, Uplo::Lower, StedcParams<Real>{}));

        syev_two_stage(ctx, A0, w.to_span(), JobType::EigenVectors,
                             Uplo::Lower, ws.to_span(), StedcParams<Real>{})
            .wait();

        test_utils::expect_eigenpairs<T>(ctx, Aref, A0, w, n, A0.all_items());
    }
}

// None of 100/130/150/200/250 is a multiple of the nominal kd=32, so each one
// leaves a short final panel in sy2sb. That used to skip part of the two-sided
// update and return garbage with a residual of 0.1-0.8 -- silently, which is
// what made it survive so long. Keep these sizes covered: they are the cheapest
// guard against the trailing-panel handling regressing.
TYPED_TEST(SyevTwoStageTest, AwkwardSizesStayAccurate) {
    using T = typename TestFixture::ScalarType;
    using Real = typename base_type<T>::type;
    constexpr Backend B = TestFixture::BackendType;

    auto& ctx = *this->ctx;

    for (int n : {100, 130, 150, 200, 250}) {
        const int batch = 2;

        Matrix<T, MatrixFormat::Dense> A0 =
            Matrix<T, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/29);

        Matrix<T, MatrixFormat::Dense> Aref(n, n, batch);
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) Aref(i, j, b) = A0(i, j, b);

        UnifiedVector<Real> w(static_cast<size_t>(n) * batch);
        UnifiedVector<std::byte> ws(syev_two_stage_buffer_size(
            ctx, A0, JobType::EigenVectors, Uplo::Lower, StedcParams<Real>{}));

        syev_two_stage(ctx, A0, w.to_span(), JobType::EigenVectors,
                             Uplo::Lower, ws.to_span(), StedcParams<Real>{})
            .wait();

        expect_residual(ctx, Aref, A0, w, n, "two-stage");
    }
}

// Baseline: the identical residual check run through syev_blocked. If both this
// and the two-stage test fail at a given size/type, the fault is shared
// machinery (ormqr_blocked, stedc), not the two-stage path.
TYPED_TEST(SyevTwoStageTest, BlockedBaselineResidual) {
    using T = typename TestFixture::ScalarType;
    using Real = typename base_type<T>::type;
    constexpr Backend B = TestFixture::BackendType;

    auto& ctx = *this->ctx;

    for (int n : {32, 64, 129}) {
        const int batch = 3;
        Matrix<T, MatrixFormat::Dense> A0 =
            Matrix<T, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/17);
        Matrix<T, MatrixFormat::Dense> Aref(n, n, batch);
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) Aref(i, j, b) = A0(i, j, b);

        UnifiedVector<Real> w(static_cast<size_t>(n) * batch);
        UnifiedVector<std::byte> ws(syev_blocked_buffer_size(
            ctx, A0, JobType::EigenVectors, Uplo::Lower, StedcParams<Real>{}));
        syev_blocked(ctx, A0, w.to_span(), JobType::EigenVectors,
                           Uplo::Lower, ws.to_span(), StedcParams<Real>{})
            .wait();

        expect_residual(ctx, Aref, A0, w, n, "blocked");
    }
}

// Eigenvalues-only exercises sy2sb with kd>1 plus the *Givens* stage 2.
//
// DISABLED, and the recorded cause is now STALE. It read: syev_two_stage passes
// NoEigenVectors to stedc, stedc_impl honours jobz only at the leaf, so above the
// leaves the merge reads child eigenvector rows that steqr_cta never formed and
// the returned values are those of the *split* matrix. Neither side does that any
// more -- two_stage routes values mode to stebz, and so does syev_blocked as of
// the WP1 change. Flip DISABLED_ off and re-measure; it sorts both sides before
// comparing, so it asserts spectra, not ordering.
TYPED_TEST(SyevTwoStageTest, DISABLED_EigenvaluesOnlyMatchesBlocked) {
    using T = typename TestFixture::ScalarType;
    using Real = typename base_type<T>::type;
    constexpr Backend B = TestFixture::BackendType;

    auto& ctx = *this->ctx;

    for (int n : {32, 64, 129}) {
        const int batch = 3;
        Matrix<T, MatrixFormat::Dense> A1 =
            Matrix<T, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/23);
        Matrix<T, MatrixFormat::Dense> A2(n, n, batch);
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) A2(i, j, b) = A1(i, j, b);
        const Matrix<T, MatrixFormat::Dense> A0 = A2;

        UnifiedVector<Real> w1(static_cast<size_t>(n) * batch);
        UnifiedVector<Real> w2(static_cast<size_t>(n) * batch);

        UnifiedVector<std::byte> ws1(syev_two_stage_buffer_size(
            ctx, A1, JobType::NoEigenVectors, Uplo::Lower, StedcParams<Real>{}));
        syev_two_stage(ctx, A1, w1.to_span(), JobType::NoEigenVectors,
                             Uplo::Lower, ws1.to_span(), StedcParams<Real>{})
            .wait();

        UnifiedVector<std::byte> ws2(syev_blocked_buffer_size(
            ctx, A2, JobType::EigenVectors, Uplo::Lower, StedcParams<Real>{}));
        syev_blocked(ctx, A2, w2.to_span(), JobType::EigenVectors,
                           Uplo::Lower, ws2.to_span(), StedcParams<Real>{})
            .wait();

        // Both paths against LAPACKE of the input (A0, copied before either solver ran).
        SCOPED_TRACE("n=" + std::to_string(n));
        test_utils::expect_eigenvalues_match_lapacke<T>(A0, w1, n, /*sorted_copy=*/true, A0.all_items());
        test_utils::expect_eigenvalues_match_lapacke<T>(A0, w2, n, /*sorted_copy=*/true, A0.all_items());
    }
}

TYPED_TEST(SyevTwoStageTest, SpectrumMatchesBlocked) {
    using T = typename TestFixture::ScalarType;
    using Real = typename base_type<T>::type;
    constexpr Backend B = TestFixture::BackendType;

    auto& ctx = *this->ctx;

    for (int n : {32, 64, 129}) {
        const int batch = 3;

        Matrix<T, MatrixFormat::Dense> A1 =
            Matrix<T, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/23);
        Matrix<T, MatrixFormat::Dense> A2(n, n, batch);
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) A2(i, j, b) = A1(i, j, b);
        const Matrix<T, MatrixFormat::Dense> A0 = A2;

        UnifiedVector<Real> w1(static_cast<size_t>(n) * batch);
        UnifiedVector<Real> w2(static_cast<size_t>(n) * batch);

        UnifiedVector<std::byte> ws1(syev_two_stage_buffer_size(
            ctx, A1, JobType::EigenVectors, Uplo::Lower, StedcParams<Real>{}));
        syev_two_stage(ctx, A1, w1.to_span(), JobType::EigenVectors,
                             Uplo::Lower, ws1.to_span(), StedcParams<Real>{})
            .wait();

        UnifiedVector<std::byte> ws2(syev_blocked_buffer_size(
            ctx, A2, JobType::EigenVectors, Uplo::Lower, StedcParams<Real>{}));
        syev_blocked(ctx, A2, w2.to_span(), JobType::EigenVectors,
                           Uplo::Lower, ws2.to_span(), StedcParams<Real>{})
            .wait();

        // Both paths against LAPACKE of the input (A0, copied before either solver ran).
        SCOPED_TRACE("n=" + std::to_string(n));
        test_utils::expect_eigenvalues_match_lapacke<T>(A0, w1, n, /*sorted_copy=*/true, A0.all_items());
        test_utils::expect_eigenvalues_match_lapacke<T>(A0, w2, n, /*sorted_copy=*/true, A0.all_items());
    }
}

#if BATCHLAS_HAS_CUDA_BACKEND && !BATCHLAS_SYCL_IMPL_ACPP  // AdaptiveCpp has no host_task for the gate
// The Q2 back-transform reads its reflector schedule from vectors syev_two_stage owns, so the call may
// not free them under that kernel. The gate holds the in-order queue until the call has returned and
// blocks of the same sizes are taken and zeroed, or for 300 ms: a correct call waits for the kernel
// and so for the gate. Without that wait the kernel reads freed memory: a crash or a wrong residual.
// The strict pins must stay: a vendor call blocks on the pending host_task (impl::run_native), so one
// ahead of Q2 would sit out the gate, and the case would pass without the wait it guards.
TYPED_TEST(SyevTwoStageTest, ScheduleOutlivesTheBackTransform) {
    using T = typename TestFixture::ScalarType;
    using Real = typename base_type<T>::type;

    auto& ctx = *this->ctx;
    const int n = 65, batch = 5;
    const int kd = two_stage_detail::choose_two_stage_kd_for_job(n, JobType::EigenVectors);
    const auto sched = detail::build_sb2st_hh_schedule(n, kd);
    const auto waves = detail::build_sb2st_hh_wave_offsets(sched, n);
    ASSERT_GT(sched.size(), 0u);
    std::deque<select::ScopedPin<std::string>> pins;
    for (const char* op : {"geqrf", "ormqr", "gemm", "trmm", "symm", "hemm", "syr2k", "her2k"})
        pins.emplace_back(op, "native", select::StrictPin{});

    const auto Aref = Matrix<T, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/41);
    UnifiedVector<Real> w(static_cast<size_t>(n) * batch);
    UnifiedVector<std::byte> ws(syev_two_stage_buffer_size(
        ctx, Aref, JobType::EigenVectors, Uplo::Lower, StedcParams<Real>{}));
    // The first rep may spend the gate's 300 ms building kernels; the second is warm.
    for (int r = 0; r < 2; ++r) {
        Matrix<T, MatrixFormat::Dense> A = Aref;
        ctx.wait();
        std::promise<void> reused;
        ctx->submit([&](sycl::handler& h) {
            h.host_task([gate = reused.get_future().share()] { gate.wait_for(std::chrono::milliseconds(300)); });
        });
        (void)syev_two_stage(ctx, A, w.to_span(), JobType::EigenVectors, Uplo::Lower, ws.to_span(),
                             StedcParams<Real>{});
        const UnifiedVector<int32_t> starts(sched.size(), 0), lens(sched.size(), 0), offsets(waves.size(), 0);
        reused.set_value();
        ctx.wait();
        expect_residual(ctx, Aref, A, w, n, "two-stage, schedule memory reused");
    }
}
#endif
#endif

// Isolates stage 1: sy2sb must be a similarity, so the band it produces has to
// have the same spectrum as the input. sytrd_sy2sb_tests covers only float and
// double, and eigenvector mode is the first caller to use kd>1, so this is also
// the first complex coverage sy2sb has had.
//
// The (n, kd) pairs are chosen around the trailing-panel bug this test found:
// sy2sb skipped Q^H on columns [i+pk, i+kd) of the final panel whenever
// pk = n % kd was < kd, corrupting the band for every n % kd >= 2. The first
// four pairs all have n % kd >= 2 and failed at O(0.1); {129,16} has n % kd == 1
// and failed for complex only, because a 1x1 complex larfg still returns a
// nonzero tau (it rotates the diagonal real) where the real one returns 0; the
// last two divide evenly and always passed.
TYPED_TEST(SyevTwoStageTest, Sy2sbBandPreservesSpectrum) {
    using T = typename TestFixture::ScalarType;
    using Real = typename base_type<T>::type;
    constexpr Backend B = TestFixture::BackendType;

    auto& ctx = *this->ctx;
    const std::vector<std::pair<int, int>> cases = {
        {64, 48}, {96, 64}, {128, 48}, {100, 32}, {129, 16}, {128, 16}, {96, 24}};

    for (const auto& nk : cases) {
        const int n = nk.first;
        const int kd = nk.second;
        {
        const int batch = 2;

        Matrix<T, MatrixFormat::Dense> A =
            Matrix<T, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/31);
        Matrix<T, MatrixFormat::Dense> Acopy(n, n, batch);
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) Acopy(i, j, b) = A(i, j, b);

        Matrix<T, MatrixFormat::Dense> ab(kd + 1, n, batch);
        Vector<T> tau1(std::max(1, n - kd), batch);
        UnifiedVector<std::byte> ws1(sytrd_sy2sb_buffer_size(
            ctx, A, ab, tau1, Uplo::Lower, kd));
        sytrd_sy2sb(ctx, A, ab, tau1, Uplo::Lower, kd, ws1.to_span())
            .wait();

        // Expand the band back to a dense Hermitian matrix.
        Matrix<T, MatrixFormat::Dense> Bdense(n, n, batch);
        for (int b = 0; b < batch; ++b) {
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) Bdense(i, j, b) = T(0);
            for (int j = 0; j < n; ++j)
                for (int r = 0; r <= kd; ++r) {
                    const int i = j + r;
                    if (i >= n) continue;
                    const T v = ab(r, j, b);
                    if (r == 0) {
                        // Hermitian diagonal must be real; writing v then
                        // conj(v) would flip the sign of any imaginary residue.
                        if constexpr (std::is_same_v<T, std::complex<float>> ||
                                      std::is_same_v<T, std::complex<double>>) {
                            Bdense(j, j, b) = T(v.real(), typename base_type<T>::type(0));
                        } else {
                            Bdense(j, j, b) = v;
                        }
                    } else {
                        Bdense(i, j, b) = v;
                        Bdense(j, i, b) = conj_if(v);
                    }
                }
        }

        UnifiedVector<Real> wB(static_cast<size_t>(n) * batch);
        UnifiedVector<std::byte> wsB(syev_blocked_buffer_size(
            ctx, Bdense, JobType::EigenVectors, Uplo::Lower, StedcParams<Real>{}));
        syev_blocked(ctx, Bdense, wB.to_span(), JobType::EigenVectors,
                           Uplo::Lower, wsB.to_span(), StedcParams<Real>{}).wait();

        // The band's spectrum (through syev_blocked) against LAPACKE of the untouched input.
        SCOPED_TRACE("n=" + std::to_string(n) + " kd=" + std::to_string(kd));
        test_utils::expect_eigenvalues_match_lapacke<T>(Acopy, wB, n, /*sorted_copy=*/true, Acopy.all_items());
      }
    }
}

}  // namespace
