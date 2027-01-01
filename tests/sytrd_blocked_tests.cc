// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <batchlas/blas/enums.hh>
#include <batchlas/blas/extensions.hh>
#include <batchlas/blas/functions.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/device/lapack/sytrd.hh>
#include <batchlas/util/env.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include <batchlas/backend_config.h>
#include <src/queue.hh>
#include <src/select/vendor.hh>
#include <tests/test_utils.hh>
#include <tests/eigen_verify.hh>
#include <tests/test_support/coverage_rows.hh>
#include <tests/test_support/storage.hh>

using namespace batchlas;

namespace {

// The tridiagonalization's backward error seen through its spectrum: max |eig(T) - eig(A0)| / ||A0||_2
// over `items` (default: first, middle, last), both from LAPACKE in double, or without it from the
// host references of eigen_verify.hh. T's spectrum comes from (Re d, |e|): a unitary diagonal
// similarity makes a Hermitian tridiagonal's spectrum the real one's.
template <typename Scalar>
double spectrum_error(const MatrixView<Scalar, MatrixFormat::Dense>& A0, Vector<Scalar>& d, Vector<Scalar>& e,
                      std::span<const int> items = {}) {
    using MV = MatrixView<Scalar, MatrixFormat::Dense>;
    using P = typename MV::promoted_type;
    const int n = A0.rows();
    const int batch = A0.batch_size();
    const std::vector<int> picked = items.empty() ? A0.default_items() : std::vector<int>(items.begin(), items.end());
    std::vector<std::vector<double>> ref(static_cast<std::size_t>(batch));
    std::vector<double> got(static_cast<std::size_t>(n) * batch, 0.0);
    double scale = 0;
    for (int b : picked) {
        std::vector<double> dd(n), ee(std::max(0, n - 1));
        for (int i = 0; i < n; ++i) dd[i] = std::real(MV::up(d(i, b)));
        for (int i = 0; i + 1 < n; ++i) ee[i] = std::abs(MV::up(e(i, b)));
        if constexpr (!verify::have_reference) {
            ref[static_cast<std::size_t>(b)] = test_utils::host_hermitian_eigenvalues<P>(n, verify::detail::item_vector<P>(A0, b));
            dd = test_utils::host_tridiagonal_eigenvalues(dd, ee);
        } else if (!verify::eigenvalues(A0, b, ref[static_cast<std::size_t>(b)]) || !verify::tridiagonal_eigenvalues(dd, ee)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        std::copy(dd.begin(), dd.end(), got.begin() + static_cast<std::ptrdiff_t>(b) * n);
        for (double l : ref[static_cast<std::size_t>(b)]) scale = verify::nanmax(scale, std::fabs(l));
    }
    return MatrixView<double, MatrixFormat::Dense>::values_error(VectorView<double>(got.data(), n, batch), ref, scale, picked);
}

// float only. The old float bounds, 1e4 x test_utils::tolerance<double>() = 1e-6 relative per value
// (floors 2.5e-6 / 3e-6 / 3e-4 absolute), sat near n u ||A||_2, far under the kind's 32 n u; these
// keep that power. double keeps the kind: its old 1e-8 relative was looser.
template <typename Real>
std::optional<verify::Slack> float_slack(verify::Slack s) {
    if constexpr (std::is_same_v<Real, float>) return s;
    return std::nullopt;
}
// factor = 1e-6 / (32 n u): the old float 1e-6 relative; measured float errors are 0.1-0.2 of it.
template <typename Real>
std::optional<verify::Slack> float_old_power(int n) {
    return float_slack<Real>({1e-6 / (32.0 * n * verify::eps<float>()), "old float bound 1e-6 relative (1e4 x test_utils::tolerance<double>)"});
}
const verify::Slack kSlackLatrd{0.05, "old float floor 3e-4 absolute over n = 65..256; measured <= 0.0015"};

template <typename Scalar>
void expect_values_err(int n, double err, std::optional<verify::Slack> slack) {
    if (slack) EXPECT_VERIFY_SLACK(Scalar, verify::Check::values, n, err, *slack);
    else EXPECT_VERIFY(Scalar, verify::Check::values, n, err);
}

// spectrum_error at Check::values (n = the order).
template <typename Scalar>
void expect_spectrum(const MatrixView<Scalar, MatrixFormat::Dense>& A0, Vector<Scalar>& d, Vector<Scalar>& e,
                     std::optional<verify::Slack> slack = std::nullopt, std::span<const int> items = {}) {
    expect_values_err<Scalar>(A0.rows(), spectrum_error(A0, d, e, items), slack);
}

// Pins sytrd_blocked's path: "resident" the local-memory reduction, else a latrd panel implementation.
struct SytrdRoute {
    ScopedEnvVar local, latrd;
    explicit SytrdRoute(const std::string& r)
        : local("BATCHLAS_SYTRD_FORCE_LOCAL_SMALL", r == "resident" ? "1" : "0"),
          latrd("BATCHLAS_LATRD_IMPL", r == "resident" ? nullptr : r.c_str()) {}
};

template <typename Real, Backend B>
struct SytrdBlockedConfig {
    using ScalarType = Real;
    static constexpr Backend BackendVal = B;
};

}  // namespace

#if BATCHLAS_HAS_CUDA_BACKEND
using SytrdBlockedTestTypes = ::testing::Types<SytrdBlockedConfig<float, Backend::CUDA>, SytrdBlockedConfig<double, Backend::CUDA>>;
#elif BATCHLAS_HAS_ROCM_BACKEND
using SytrdBlockedTestTypes = ::testing::Types<SytrdBlockedConfig<float, Backend::ROCM>, SytrdBlockedConfig<double, Backend::ROCM>>;
#elif BATCHLAS_HAS_SYCL_BACKEND && BATCHLAS_HAS_DEVICE_FP64
using SytrdBlockedTestTypes = ::testing::Types<SytrdBlockedConfig<float, Backend::SYCL>, SytrdBlockedConfig<double, Backend::SYCL>>;
#elif BATCHLAS_HAS_SYCL_BACKEND  // Metal: no fp64 on the GPU
using SytrdBlockedTestTypes = ::testing::Types<SytrdBlockedConfig<float, Backend::SYCL>>;
#else
using SytrdBlockedTestTypes = ::testing::Types<SytrdBlockedConfig<float, Backend::NETLIB>>;
#endif

template <typename Config>
class SytrdBlockedTest : public test_utils::BatchLASTest<Config> {};

TYPED_TEST_SUITE(SytrdBlockedTest, SytrdBlockedTestTypes);

#if BATCHLAS_HAS_CUDA_BACKEND || BATCHLAS_HAS_ROCM_BACKEND
TYPED_TEST(SytrdBlockedTest, RandomSymmetricLower) {
    using Real = typename TestFixture::ScalarType;
    constexpr Backend B = TestFixture::BackendType;

    const int n = 128;
    const int batch = 128;
    const int nb = 32;

    Matrix<Real, MatrixFormat::Dense> A0 = Matrix<Real, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/789);
    Matrix<Real, MatrixFormat::Dense> A = A0;
    Vector<Real> d(n, batch);
    Vector<Real> e(n - 1, batch);
    Vector<Real> tau(n - 1, batch);

    const size_t ws_bytes = sytrd_blocked_buffer_size<B, Real>(*this->ctx, A, d, e, tau, Uplo::Lower, nb);
    UnifiedVector<std::byte> ws(ws_bytes, std::byte{0});

    sytrd_blocked<B, Real>(*this->ctx, A, d, e, tau, Uplo::Lower, ws.to_span(), nb).wait();

    expect_spectrum<Real>(A0, d, e, float_old_power<Real>(n));
}

// The blocked trailing update (A22 -= V W^H + W V^H) only runs when the trailing
// block is wider than 128; below that sytrd_blocked takes update_vw_lower_small
// instead. Every other case in this file is n <= 128, so none of them reach it --
// which matters now that the trailing update defaults to syr2k rather than the
// GEMM pair on CUDA/float.
//
// n = 320 with nb = 32 leaves n2 = 288 on the first panel and stays above 128 for
// six of them. Both routes are run against each other as well as against the
// reference, so a divergence points at the route rather than at sytrd generally.
TYPED_TEST(SytrdBlockedTest, TrailingUpdateRoutesAgree) {
    using Real = typename TestFixture::ScalarType;
    constexpr Backend B = TestFixture::BackendType;

    const int n = 320;
    const int batch = 8;
    const int nb = 32;
    Matrix<Real, MatrixFormat::Dense> A0 =
        Matrix<Real, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/20260806);
    const auto items = A0.all_items();
    const auto slack = float_slack<Real>({0.25, "old bound 4 n eps(2^-23) ||A|| = 8 n u ||A||"});

    // Runs one trailing-update route; returns its spectrum_error, checked at Check::values.
    auto run_route = [&](const char* route) {
        ScopedEnvVar mode("BATCHLAS_SYTRD_TRAILING_UPDATE", route);

        Matrix<Real, MatrixFormat::Dense> A = A0;
        Vector<Real> d(n, batch);
        Vector<Real> e(n - 1, batch);
        Vector<Real> tau(n - 1, batch);

        const size_t ws_bytes =
            sytrd_blocked_buffer_size<B, Real>(*this->ctx, A, d, e, tau, Uplo::Lower, nb);
        UnifiedVector<std::byte> ws(ws_bytes, std::byte{0});

        sytrd_blocked<B, Real>(*this->ctx, A, d, e, tau, Uplo::Lower, ws.to_span(), nb).wait();
        const double err = spectrum_error(A0, d, e, items);
        SCOPED_TRACE(route);
        expect_values_err<Real>(n, err, slack);
        return err;
    };

    const double worst_gemm = run_route("gemm");
    const double worst_syr2k = run_route("syr2k");

    // Both routes perform the same rank-2 update, summed in a different order, so they agree only
    // to rounding. The kind's bound is ~1000x the error either route incurs (measured 2.6e-6
    // absolute at n=320, float), so this is the assertion with teeth: syr2k no worse than the GEMM
    // pair, 4x plus 16 u of the spectrum (both errors are relative to ||A||_2).
    EXPECT_LT(worst_syr2k, 4.0 * worst_gemm + 16.0 * verify::eps<Real>())
        << "syr2k route is materially less accurate than the GEMM pair: " << worst_syr2k << " vs " << worst_gemm;
}

TYPED_TEST(SytrdBlockedTest, RandomSymmetricLower33) {
    using Real = typename TestFixture::ScalarType;
    constexpr Backend B = TestFixture::BackendType;

    const int n = 33;
    const int batch = 64;
    const int nb = 8;

    Matrix<Real, MatrixFormat::Dense> A0 = Matrix<Real, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/1337);
    Matrix<Real, MatrixFormat::Dense> A = A0;
    Vector<Real> d(n, batch);
    Vector<Real> e(n - 1, batch);
    Vector<Real> tau(n - 1, batch);

    const size_t ws_bytes = sytrd_blocked_buffer_size<B, Real>(*this->ctx, A, d, e, tau, Uplo::Lower, nb);
    UnifiedVector<std::byte> ws(ws_bytes, std::byte{0});

    sytrd_blocked<B, Real>(*this->ctx, A, d, e, tau, Uplo::Lower, ws.to_span(), nb).wait();

    expect_spectrum<Real>(A0, d, e, float_old_power<Real>(n));
}
#endif

#if BATCHLAS_HAS_CUDA_BACKEND || BATCHLAS_HAS_ROCM_BACKEND || BATCHLAS_HAS_SYCL_BACKEND
namespace {
#if BATCHLAS_HAS_CUDA_BACKEND
constexpr Backend kGpu = Backend::CUDA;
#elif BATCHLAS_HAS_ROCM_BACKEND
constexpr Backend kGpu = Backend::ROCM;
#else
constexpr Backend kGpu = Backend::SYCL;
#endif

// max |A - Q T Q^H| / (n ||A||_max eps) of item b, from the packed reflectors, in double.
template <typename Scalar>
double reduction_error(const MatrixView<Scalar, MatrixFormat::Dense>& A0, const MatrixView<Scalar, MatrixFormat::Dense>& A,
                       Vector<Scalar>& d, Vector<Scalar>& e, Vector<Scalar>& tau, int b) {
    using C = std::complex<double>;
    const int n = A0.rows();
    const auto at = [&](const auto& M, int r, int c) { return C(M.data_ptr()[std::size_t(b) * M.stride() + std::size_t(c) * M.ld() + r]); };
    std::vector<C> M(std::size_t(n) * n), v(n);
    for (int i = 0; i < n; ++i) M[i + i * n] = C(d(i, b));
    for (int i = 0; i + 1 < n; ++i) M[i + 1 + i * n] = C(e(i, b)), M[i + (i + 1) * n] = std::conj(C(e(i, b)));
    for (int i = n - 2; i >= 0; --i) {
        std::fill(v.begin(), v.end(), C(0));
        v[i + 1] = 1;
        for (int r = i + 2; r < n; ++r) v[r] = at(A, r, i);
        const C t(tau(i, b));
        for (int c = 0; c < n; ++c) {
            C s = 0;
            for (int r = 0; r < n; ++r) s += std::conj(v[r]) * M[r + c * n];
            for (int r = 0; r < n; ++r) M[r + c * n] -= t * v[r] * s;
        }
        for (int r = 0; r < n; ++r) {
            C s = 0;
            for (int c = 0; c < n; ++c) s += M[r + c * n] * v[c];
            for (int c = 0; c < n; ++c) M[r + c * n] -= std::conj(t) * s * std::conj(v[c]);
        }
    }
    double err = 0, scale = 0;
    for (int c = 0; c < n; ++c)
        for (int r = c; r < n; ++r) {
            const C x = r == c ? C(at(A0, r, c).real()) : at(A0, r, c);
            err = verify::nanmax(err, std::abs(M[r + c * n] - x));
            scale = std::max(scale, std::abs(x));
        }
    return err / (n * scale * verify::eps<Scalar>());
}

// The largest order the local-memory reduction holds.
template <typename Scalar>
int resident_ceiling(const Queue& q) {
    const std::size_t cap = std::min(device::detail::kSytrdResidentBytes, batchlas::device::local_mem_bytes(q->get_device(), 256));
    int n = 1;
    while (device::detail::sytrd_resident_slots(n + 1) * sizeof(Scalar) <= cap) ++n;
    return n;
}

// The default route at n: graded items, padded storage, the unread triangle NaN. Only the blocked
// path writes the workspace, so its fill says which one ran. `copies`: every item is item 0.
template <typename Scalar>
void expect_resident(Queue& q, int n, int batch, bool resident, bool copies = false) {
    SCOPED_TRACE(::testing::Message() << "n=" << n << " batch=" << batch << " bytes=" << sizeof(Scalar));
    using Real = typename base_type<Scalar>::type;
    const int distinct = copies ? 1 : batch;
    const auto R = Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, distinct, /*seed=*/20270101 + n);
    auto A0 = test_support::padded<Scalar>(n, n, distinct);
    auto A = test_support::padded<Scalar>(n, n, batch);
    const Scalar nan = Scalar(std::numeric_limits<Real>::quiet_NaN());
    for (int b = 0; b < batch; ++b)
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < n; ++r) {
                const int s = copies ? 0 : b;
                const Scalar x = R.data_ptr()[std::size_t(s) * R.stride() + std::size_t(c) * R.ld() + r] *
                                 Real(std::pow(10.0, -3.0 * (r + c) / (2.0 * n)) * (s + 1));
                A.data_ptr()[std::size_t(b) * A.stride() + std::size_t(c) * A.ld() + r] = r >= c ? x : nan;
                if (b < distinct) A0.data_ptr()[std::size_t(b) * A0.stride() + std::size_t(c) * A0.ld() + r] = r >= c ? x : nan;
            }
    Vector<Scalar> d(n, batch), e(n - 1, batch), tau(n - 1, batch);
    constexpr std::byte kFill{0x7f};
    UnifiedVector<std::byte> ws(sytrd_blocked_buffer_size<kGpu, Scalar>(q, A, d, e, tau, Uplo::Lower, 32), kFill);
    sytrd_blocked<kGpu, Scalar>(q, A, d, e, tau, Uplo::Lower, ws.to_span(), 32).wait();
    EXPECT_EQ(std::all_of(ws.begin(), ws.end(), [&](std::byte x) { return x == kFill; }), resident) << "which path ran";
    for (int b = 0; b < distinct; ++b) EXPECT_LT(reduction_error<Scalar>(A0, A, d, e, tau, b), 2.0) << "item " << b;
    int differ = 0, pads = 0;
    for (int b = 0; b < batch; ++b) {
        const Scalar* const item = A.data_ptr() + std::size_t(b) * A.stride();
        for (int c = 0; c < n; ++c)
            for (int r = n; r < A.ld(); ++r) pads += !test_support::same_bits(item[std::size_t(c) * A.ld() + r], test_support::poison<Scalar>());
        if (!copies) continue;
        for (int i = 0; i < n; ++i)
            differ += !test_support::same_bits(d(i, b), d(i, 0)) ||
                      (i + 1 < n && !(test_support::same_bits(e(i, b), e(i, 0)) && test_support::same_bits(tau(i, b), tau(i, 0))));
    }
    EXPECT_EQ(pads, 0) << "elements written past the n rows";
    EXPECT_EQ(differ, 0) << "copies of one matrix reduced differently";
}
}  // namespace

template <typename T>
class SytrdResidentTest : public ::testing::Test {};
#if BATCHLAS_HAS_DEVICE_FP64
using SytrdResidentTypes = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
#else
using SytrdResidentTypes = ::testing::Types<float, std::complex<float>>;
#endif
TYPED_TEST_SUITE(SytrdResidentTest, SytrdResidentTypes);

// The local-memory reduction is the default from n = 33 to the largest matrix that fits, and the
// blocked path takes over one past it.
TYPED_TEST(SytrdResidentTest, ReducesUpToItsCeiling) {
    if (Queue probe; probe.device().type != DeviceType::GPU) GTEST_SKIP() << "GPU only";
    Queue q(Device("gpu"), true);
    const int top = resident_ceiling<TypeParam>(q);
    ASSERT_GT(top, 33);
    for (int n : {33, 37, top}) expect_resident<TypeParam>(q, n, 5, true);
    expect_resident<TypeParam>(q, top + 1, 5, false);
    // fp64 goes back to the blocked path past batch 128.
    expect_resident<TypeParam>(q, 33, 128, true);
    expect_resident<TypeParam>(q, 33, 129, sizeof(typename base_type<TypeParam>::type) < 8);
}

TYPED_TEST(SytrdResidentTest, CopiesInASaturatingBatchAreBitIdentical) {
    if (Queue probe; probe.device().type != DeviceType::GPU) GTEST_SKIP() << "GPU only";
    Queue q(Device("gpu"), true);
    const ScopedEnvVar pin("BATCHLAS_SYTRD_FORCE_LOCAL_SMALL", "1");
    expect_resident<TypeParam>(q, 35, 1100, true, /*copies=*/true);
}
#endif

// The latrd panel's ||x|| when the squares of the entries leave the float range: the same
// Hermitian matrix at 2^0 (control), 2^-70 and 2^-76 (squares near 2^-140 and 2^-152, subnormal
// or zero; double 2^-520 and 2^-830), padded storage. Both latrd paths pinned: legacy (the panel body latrd_lower_run) and
// grid (3 work-groups at n = 96 on CUDA; Metal and the host never take it and run legacy). "resident"
// is the local-memory reduction (float at n = 96; double does not fit and repeats the default panel).
// BREAK (2026-11-21, apple_m5_max, Backend::SYCL float): latrd_lower_run's unscaled sum of
// squares gives spectrum error 0.82 relative at both 2^-70 and 2^-76 (Metal flushes the
// subnormal squares); the power-of-two scaled norm passes all three. BREAK (2026-11-21, RTX 4090,
// CUDA float): the grid kernel's unscaled sum gives 1.8e-4 at 2^-70 and 0.55 at 2^-76.
TYPED_TEST(SytrdBlockedTest, LatrdPanelNormSurvivesSquaresBelowTheNormalRange) {
    using Real = typename TestFixture::ScalarType;
    constexpr Backend B = TestFixture::BackendType;
    const int n = 96, batch = 4, nb = 32;
    const Matrix<Real, MatrixFormat::Dense> R =
        Matrix<Real, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/20261121);
    const std::array<int, 3> exps = std::is_same_v<Real, float> ? std::array{0, -70, -76} : std::array{0, -520, -830};
    for (const char* latrd : {"legacy", "grid", "resident"})
    for (int scale_exp : exps) {
        const SytrdRoute pin(latrd);
        SCOPED_TRACE(::testing::Message() << "latrd " << latrd << ", entries scaled by 2^" << scale_exp);
        Matrix<Real, MatrixFormat::Dense> A0 = test_support::padded<Real>(n, n, batch);
        Matrix<Real, MatrixFormat::Dense> A = test_support::padded<Real>(n, n, batch);
        for (int b = 0; b < batch; ++b)
            for (int c = 0; c < n; ++c)
                for (int r = 0; r < n; ++r) {
                    const Real v = std::ldexp(R.data_ptr()[std::size_t(b) * R.stride() + std::size_t(c) * R.ld() + r], scale_exp);
                    A0.data_ptr()[std::size_t(b) * A0.stride() + std::size_t(c) * A0.ld() + r] = v;
                    A.data_ptr()[std::size_t(b) * A.stride() + std::size_t(c) * A.ld() + r] = v;
                }
        Vector<Real> d(n, batch);
        Vector<Real> e(n - 1, batch);
        Vector<Real> tau(n - 1, batch);
        const size_t ws_bytes = sytrd_blocked_buffer_size<B, Real>(*this->ctx, A, d, e, tau, Uplo::Lower, nb);
        UnifiedVector<std::byte> ws(ws_bytes, std::byte{0});
        sytrd_blocked<B, Real>(*this->ctx, A, d, e, tau, Uplo::Lower, ws.to_span(), nb).wait();
        expect_spectrum<Real>(A0, d, e, float_old_power<Real>(n), A0.all_items());
    }
}

// A rank-one c * ones(n): past the first reflector every column is rounding noise, and each
// panel shrinks it by about eps, so by n = 64 at nb = 8 the float columns are all subnormal.
// A scaled ||x|| keeps their norm nonzero, and 1 / (alpha - beta) then overflowed: inf scale,
// NaN tridiagonal (NormTest.SpectralOutOfOrder, d from i = 44 on). Both latrd paths pinned;
// item b holds c = b + 1, padded storage. Every d and e finite, the spectrum {n c, 0, ...}.
TYPED_TEST(SytrdBlockedTest, RankOneNoiseDecaysThroughSubnormals) {
    using Real = typename TestFixture::ScalarType;
    constexpr Backend B = TestFixture::BackendType;
    const int n = 64, batch = 4, nb = 8;
    for (const char* latrd : {"legacy", "grid", "resident"}) {
        const SytrdRoute pin(latrd);
        SCOPED_TRACE(::testing::Message() << "latrd " << latrd);
        Matrix<Real, MatrixFormat::Dense> A0 = test_support::padded<Real>(n, n, batch);
        Matrix<Real, MatrixFormat::Dense> A = test_support::padded<Real>(n, n, batch);
        for (int b = 0; b < batch; ++b)
            for (int c = 0; c < n; ++c)
                for (int r = 0; r < n; ++r) {
                    const std::size_t at = std::size_t(b) * A0.stride() + std::size_t(c) * A0.ld() + r;
                    A0.data_ptr()[at] = A.data_ptr()[at] = Real(b + 1);
                }
        Vector<Real> d(n, batch);
        Vector<Real> e(n - 1, batch);
        Vector<Real> tau(n - 1, batch);
        const size_t ws_bytes = sytrd_blocked_buffer_size<B, Real>(*this->ctx, A, d, e, tau, Uplo::Lower, nb);
        UnifiedVector<std::byte> ws(ws_bytes, std::byte{0});
        sytrd_blocked<B, Real>(*this->ctx, A, d, e, tau, Uplo::Lower, ws.to_span(), nb).wait();
        int nonfinite = 0;
        for (int b = 0; b < batch; ++b)
            for (int i = 0; i < n; ++i)
                nonfinite += !std::isfinite(d(i, b)) + (i < n - 1 && !std::isfinite(e(i, b)));
        EXPECT_EQ(nonfinite, 0) << "non-finite d or e";
        expect_spectrum<Real>(A0, d, e, std::nullopt, A0.all_items());
    }
}

#if BATCHLAS_HAS_CUDA_BACKEND
TEST(SytrdBlockedFloatCudaTest, Syr2kTrailingUpdateMatchesNetlibReference) {
    using Real = float;
    constexpr Backend B = Backend::CUDA;

    Queue probe;
    if (probe.device().type != DeviceType::GPU) {
        GTEST_SKIP() << "SYTRD SYR2K trailing-update test requires a GPU device";
    }

    for (const int n : {192, 256}) {
        const int batch = 32;
        const int nb = 32;

        auto ctx = std::make_shared<Queue>(Device("gpu"), true);

        Matrix<Real, MatrixFormat::Dense> A0 =
            Matrix<Real, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/1000 + n);
        Matrix<Real, MatrixFormat::Dense> A = A0;
        Vector<Real> d(n, batch);
        Vector<Real> e(n - 1, batch);
        Vector<Real> tau(n - 1, batch);

        const size_t ws_bytes = sytrd_blocked_buffer_size<B, Real>(*ctx, A, d, e, tau, Uplo::Lower, nb);
        UnifiedVector<std::byte> ws(ws_bytes, std::byte{0});

        {
            ScopedEnvVar trailing_update("BATCHLAS_SYTRD_TRAILING_UPDATE", "syr2k");
            sytrd_blocked<B, Real>(*ctx, A, d, e, tau, Uplo::Lower, ws.to_span(), nb).wait();
        }

        expect_spectrum<Real>(A0, d, e, float_old_power<Real>(n));
    }
}

TEST(SytrdBlockedComplexDoubleCudaTest, TridiagonalSpectrumMatchesNetlibReference) {
    using Scalar = std::complex<double>;
    using Real = typename base_type<Scalar>::type;
    constexpr Backend B = Backend::CUDA;

    Queue probe;
    if (probe.device().type != DeviceType::GPU) {
        GTEST_SKIP() << "Complex<double> SYTRD blocked test requires a GPU device";
    }

    const int n = 96;
    const int batch = 16;
    const int nb = 32;

    auto ctx = std::make_shared<Queue>(Device("gpu"), true);

    Matrix<Scalar, MatrixFormat::Dense> A0 =
        Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/4242);
    Matrix<Scalar, MatrixFormat::Dense> A = A0;
    Vector<Scalar> d(n, batch);
    Vector<Scalar> e(n - 1, batch);
    Vector<Scalar> tau(n - 1, batch);

    const size_t ws_bytes = sytrd_blocked_buffer_size<B, Scalar>(*ctx, A, d, e, tau, Uplo::Lower, nb);
    UnifiedVector<std::byte> ws(ws_bytes, std::byte{0});

    sytrd_blocked<B, Scalar>(*ctx, A, d, e, tau, Uplo::Lower, ws.to_span(), nb).wait();

    expect_spectrum<Scalar>(A0, d, e);
}
#endif

#if BATCHLAS_HAS_CUDA_BACKEND
// The grid LATRD path (BATCHLAS_LATRD_IMPL=grid) only engages when
// MAX_COMPUTE_UNITS / batch >= 2, i.e. in the small-batch regime that no other
// test in this file covers. It also runs the same shapes through the legacy
// path so a divergence is attributable.
template <typename Scalar>
void run_latrd_grid_case(int n, int batch, int nb, const char* impl) {
    using Real = typename base_type<Scalar>::type;
    constexpr Backend B = Backend::CUDA;

    auto ctx = std::make_shared<Queue>(Device("gpu"), true);

    Matrix<Scalar, MatrixFormat::Dense> A0 =
        Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, batch, /*seed=*/4242 + n + batch);
    Matrix<Scalar, MatrixFormat::Dense> A = A0;
    Vector<Scalar> d(n, batch);
    Vector<Scalar> e(n - 1, batch);
    Vector<Scalar> tau(n - 1, batch);

    const size_t ws_bytes = sytrd_blocked_buffer_size<B, Scalar>(*ctx, A, d, e, tau, Uplo::Lower, nb);
    UnifiedVector<std::byte> ws(ws_bytes, std::byte{0});

    {
        const SytrdRoute pin(impl);
        sytrd_blocked<B, Scalar>(*ctx, A, d, e, tau, Uplo::Lower, ws.to_span(), nb).wait();
    }
    ctx->wait();

    SCOPED_TRACE(::testing::Message() << "impl=" << impl << " n=" << n << " batch=" << batch << " nb=" << nb);
    expect_spectrum<Scalar>(A0, d, e, float_slack<Real>(kSlackLatrd), A0.all_items());
}

TEST(SytrdBlockedLatrdGridCudaTest, SmallBatchMatchesNetlibReference) {
    Queue probe;
    if (probe.device().type != DeviceType::GPU) {
        GTEST_SKIP() << "LATRD grid path test requires a GPU device";
    }

    for (const int batch : {1, 2, 8}) {
        for (const int n : {65, 96, 129, 256}) {
            for (const int nb : {8, 16, 32}) {
                for (const char* impl : {"grid", "legacy"}) {
                    run_latrd_grid_case<float>(n, batch, nb, impl);
                    run_latrd_grid_case<double>(n, batch, nb, impl);
                }
            }
        }
    }
}

// n=1024, batch=1 is the regime the grid path targets: 32 work-groups of 32
// work-items per matrix instead of a single work-group.
TEST(SytrdBlockedLatrdGridCudaTest, LargeNBatchOneMatchesNetlibReference) {
    Queue probe;
    if (probe.device().type != DeviceType::GPU) {
        GTEST_SKIP() << "LATRD grid path test requires a GPU device";
    }
    for (const char* impl : {"grid", "legacy"}) {
        run_latrd_grid_case<double>(1024, 1, 32, impl);
    }
}

TEST(SytrdBlockedLatrdGridCudaTest, SmallBatchComplexMatchesNetlibReference) {
    Queue probe;
    if (probe.device().type != DeviceType::GPU) {
        GTEST_SKIP() << "LATRD grid path test requires a GPU device";
    }

    for (const int batch : {1, 8}) {
        for (const int n : {96, 257}) {
            run_latrd_grid_case<std::complex<double>>(n, batch, 32, "grid");
        }
    }
}

TEST(SytrdBlockedLatrdGridCudaTest, GridMatchesLegacyTridiagonal) {
    using Scalar = double;
    constexpr Backend B = Backend::CUDA;
    Queue probe;
    if (probe.device().type != DeviceType::GPU) {
        GTEST_SKIP() << "LATRD grid path test requires a GPU device";
    }

    auto ctx = std::make_shared<Queue>(Device("gpu"), true);
    // n=1024/batch=1 is the target regime for the grid path (G == 32 groups of
    // 32 work-items per matrix) and also the deadlock smoke test.
    for (const int n : {96, 129, 1024}) {
        for (const int batch : (n >= 1024 ? std::vector<int>{1, 8} : std::vector<int>{1, 4})) {
            for (const int nb : (n >= 1024 ? std::vector<int>{32} : std::vector<int>{8, 16, 32})) {
                for (const int seed : {456, 789}) {
                    Matrix<Scalar, MatrixFormat::Dense> A0 =
                        Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, true, batch, seed);
                    UnifiedVector<Scalar> ds[2], es[2];
                    for (int k = 0; k < 2; ++k) {
                        Matrix<Scalar, MatrixFormat::Dense> A = A0;
                        Vector<Scalar> d(n, batch), e(n - 1, batch), tau(n - 1, batch);
                        const size_t wsb = sytrd_blocked_buffer_size<B, Scalar>(*ctx, A, d, e, tau, Uplo::Lower, nb);
                        // Deliberately NOT zero-initialized: sytrd's W workspace
                        // comes from a shared BumpAllocator in syev_blocked, so
                        // any read of an unwritten W entry must be caught here.
                        UnifiedVector<std::byte> ws(wsb, std::byte{0x7f});
                        {
                            ScopedEnvVar impl("BATCHLAS_LATRD_IMPL", k == 0 ? "legacy" : "grid");
                            sytrd_blocked<B, Scalar>(*ctx, A, d, e, tau, Uplo::Lower, ws.to_span(), nb).wait();
                        }
                        ctx->wait();
                        ds[k] = UnifiedVector<Scalar>(static_cast<std::size_t>(n) * batch);
                        es[k] = UnifiedVector<Scalar>(static_cast<std::size_t>(n - 1) * batch);
                        for (int b = 0; b < batch; ++b) {
                            for (int i = 0; i < n; ++i) ds[k][b * n + i] = d(i, b);
                            for (int i = 0; i < n - 1; ++i) es[k][b * (n - 1) + i] = e(i, b);
                        }
                    }
                    // The grid path reduces per work-group and then combines the
                    // G partials, so rounding differs from the legacy single
                    // group tree reduction; the difference accumulates over the
                    // n sequential reflector steps. Scale with n accordingly.
                    const double elem_tol = 1e-11 * n;
                    for (std::size_t i = 0; i < ds[0].size(); ++i) {
                        ASSERT_NEAR(ds[1][i], ds[0][i], elem_tol * std::max(1.0, std::abs(ds[0][i])))
                            << "d mismatch n=" << n << " batch=" << batch << " nb=" << nb
                            << " seed=" << seed << " i=" << i;
                    }
                    for (std::size_t i = 0; i < es[0].size(); ++i) {
                        ASSERT_NEAR(std::abs(es[1][i]), std::abs(es[0][i]),
                                    elem_tol * std::max(1.0, std::abs(es[0][i])))
                            << "e mismatch n=" << n << " batch=" << batch << " nb=" << nb
                            << " seed=" << seed << " i=" << i;
                    }
                }
            }
        }
    }
}

// End-to-end: syev_blocked must produce the same spectrum whichever LATRD
// implementation runs underneath.
TEST(SytrdBlockedLatrdGridCudaTest, SyevBlockedSpectrumMatchesLegacy) {
    using Scalar = double;
    constexpr Backend B = Backend::CUDA;
    Queue probe;
    if (probe.device().type != DeviceType::GPU) GTEST_SKIP();
    auto ctx = std::make_shared<Queue>(Device("gpu"), true);

    for (const int batch : {1, 16}) {
        for (const auto jobz : {JobType::NoEigenVectors, JobType::EigenVectors}) {
            const int n = 96;
            Matrix<Scalar, MatrixFormat::Dense> A0 =
                Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, true, batch, 456);
            UnifiedVector<Scalar> W[2];
            for (int k = 0; k < 2; ++k) {
                Matrix<Scalar, MatrixFormat::Dense> A = A0;
                W[k] = UnifiedVector<Scalar>(static_cast<std::size_t>(n) * batch);
                StedcParams<Scalar> params;
                params.recursion_threshold = 32;
                UnifiedVector<std::byte> ws(
                    syev_blocked_buffer_size<B, Scalar>(*ctx, A, jobz, Uplo::Lower, params));
                ScopedEnvVar impl("BATCHLAS_LATRD_IMPL", k == 0 ? "legacy" : "grid");
                syev_blocked<B, Scalar>(*ctx, A, W[k].to_span(), jobz, Uplo::Lower,
                                        ws.to_span(), params).wait();
                ctx->wait();
            }
            // Two results of the code under test (grid vs legacy LATRD), not a reference.
            SCOPED_TRACE(::testing::Message() << "batch=" << batch << " jobz=" << (jobz == JobType::EigenVectors ? "EV" : "NoEV"));
            test_utils::expect_eigenvalues_agree<Scalar>(W[1], W[0], n, batch);
        }
    }
}

TEST(SytrdBlockedLatrdGridCudaTest, ForcedGroupCountsAgree) {
    Queue probe;
    if (probe.device().type != DeviceType::GPU) {
        GTEST_SKIP() << "LATRD grid path test requires a GPU device";
    }

    // Exercise group counts / work-group sizes the heuristic would not pick,
    // including partitions where trailing work-groups end up empty.
    for (const char* groups : {"2", "3", "7", "16", "64"}) {
        for (const char* wgs : {"32", "128"}) {
            ScopedEnvVar g("BATCHLAS_LATRD_GRID_GROUPS", groups);
            ScopedEnvVar w("BATCHLAS_LATRD_GRID_WG", wgs);
            run_latrd_grid_case<double>(129, 1, 32, "grid");
        }
    }
}
#endif

#if BATCHLAS_HAS_HOST_BACKEND && BATCHLAS_HAS_CPU_TARGET
namespace {
// sytrd_blocked on a vendor-free host at n = 200, nb = 32 (n2 > 128 on the first two panels, so
// the blocked trailing update runs): the tridiagonal's spectrum is A0's (host reference), and each
// level-3 child it reached on NETLIB is a native family. The update there is the gemm pair:
// syr2k / her2k replace it only under select::level3_tile_substitution_enabled, a GPU backend's.
template <typename Scalar>
void expect_host_sytrd_native(Queue& ctx) {
    SCOPED_TRACE(is_std_complex_v<Scalar> ? "complex<float>" : "float");
    const int n = 200, batch = 3, nb = 32;
    Matrix<Scalar, MatrixFormat::Dense> A0 = Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, true, batch, 2611);
    Matrix<Scalar, MatrixFormat::Dense> A = A0;
    Vector<Scalar> d(n, batch), e(n - 1, batch), tau(n - 1, batch);
    UnifiedVector<std::byte> ws(sytrd_blocked_buffer_size<Backend::NETLIB, Scalar>(ctx, A, d, e, tau, Uplo::Lower, nb));
    const auto rows = test_support::reached_rows([&] {
        (void)sytrd_blocked<Backend::NETLIB, Scalar>(ctx, A, d, e, tau, Uplo::Lower, ws.to_span(), nb);
        ctx.wait();
    });
    int wide_gemm = 0;
    for (const auto& r : rows) {
        if (r.op != "gemm" && r.op != "syr2k" && r.op != "her2k") continue;
        EXPECT_EQ(r.backend, "NETLIB") << r.op;
        EXPECT_NE(r.spelling, "vendor") << r.op << " m " << r.m;
        wide_gemm += r.op == "gemm" && r.m > 128;
    }
    EXPECT_GT(wide_gemm, 0) << "the blocked trailing update (n2 > 128) was not reached";
    expect_spectrum<Scalar>(A0, d, e, float_old_power<Scalar>(n));
}

// sytrd_lower_local_small_legacy at n = 48 (33..64) on the same Hermitian matrix at 2^0, 2^-70 and
// 2^-76 (squares near 2^-140, subnormal, and 2^-152, zero; double 2^-520 and 2^-830), padded storage;
// float by default, complex<float> and double under BATCHLAS_SYTRD_FORCE_LOCAL_SMALL. No level-3 child is reached: the legacy
// kernel returns before the blocked path's trailing update.
template <typename Scalar>
void expect_local_small_scaled(Queue& ctx, bool force) {
    SCOPED_TRACE((std::is_same_v<Scalar, double> ? "double" : is_std_complex_v<Scalar> ? "complex<float>" : "float"));
    const int n = 48, batch = 3, nb = 32;
    const Matrix<Scalar, MatrixFormat::Dense> R = Matrix<Scalar, MatrixFormat::Dense>::Random(n, n, true, batch, 20261122);
    std::optional<ScopedEnvVar> pin;
    if (force) pin.emplace("BATCHLAS_SYTRD_FORCE_LOCAL_SMALL", "1");
    using Real = typename base_type<Scalar>::type;
    const std::array<int, 3> exps = std::is_same_v<Real, float> ? std::array{0, -70, -76} : std::array{0, -520, -830};
    for (int scale_exp : exps) {
        SCOPED_TRACE(::testing::Message() << "entries scaled by 2^" << scale_exp);
        Matrix<Scalar, MatrixFormat::Dense> A0 = test_support::padded<Scalar>(n, n, batch);
        Matrix<Scalar, MatrixFormat::Dense> A = test_support::padded<Scalar>(n, n, batch);
        for (int b = 0; b < batch; ++b)
            for (int c = 0; c < n; ++c)
                for (int r = 0; r < n; ++r) {
                    const Scalar v = R.data_ptr()[std::size_t(b) * R.stride() + std::size_t(c) * R.ld() + r] *
                                     std::ldexp(Real(1), scale_exp);
                    A0.data_ptr()[std::size_t(b) * A0.stride() + std::size_t(c) * A0.ld() + r] = v;
                    A.data_ptr()[std::size_t(b) * A.stride() + std::size_t(c) * A.ld() + r] = v;
                }
        Vector<Scalar> d(n, batch), e(n - 1, batch), tau(n - 1, batch);
        UnifiedVector<std::byte> ws(sytrd_blocked_buffer_size<Backend::NETLIB, Scalar>(ctx, A, d, e, tau, Uplo::Lower, nb));
        const auto rows = test_support::reached_rows([&] {
            (void)sytrd_blocked<Backend::NETLIB, Scalar>(ctx, A, d, e, tau, Uplo::Lower, ws.to_span(), nb);
            ctx.wait();
        });
        for (const auto& r : rows)
            EXPECT_TRUE(r.op != "gemm" && r.op != "syr2k" && r.op != "her2k") << r.op << ": the blocked path ran, not the legacy kernel";
        expect_spectrum<Scalar>(A0, d, e, float_old_power<Scalar>(n), A0.all_items());
    }
}
}  // namespace

// The legacy kernel's ||x|| when the squares of the entries leave the float range. It runs where
// native_backend<B> is false: the host NETLIB backend of a build with a host BLAS, and ROCm.
TEST(SytrdBlockedHostTest, LocalSmallNormSurvivesSquaresBelowTheNormalRange) {
    if (batchlas::select::native_backend<Backend::NETLIB>) GTEST_SKIP() << "vendor-free host: no legacy local kernel (native_backend)";
    Queue ctx(Device("cpu"), Backend::NETLIB, true);
    expect_local_small_scaled<float>(ctx, false);
    expect_local_small_scaled<std::complex<float>>(ctx, true);
    expect_local_small_scaled<double>(ctx, true);
}

TEST(SytrdBlockedHostTest, VendorFreeTrailingUpdateIsNative) {
    if (!batchlas::select::kHostNative) GTEST_SKIP() << "netlib present: the host's level-3 children are its BLAS";
    Queue ctx(Device("cpu"), Backend::NETLIB, true);
    expect_host_sytrd_native<float>(ctx);
    expect_host_sytrd_native<std::complex<float>>(ctx);
}
#endif
