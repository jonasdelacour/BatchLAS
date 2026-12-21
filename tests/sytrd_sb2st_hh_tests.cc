// SPDX-License-Identifier: MIT
// Validation for the Householder stage-2 chase (sytrd_sb2st_hh).
//
// The point of this routine, versus the shipped Givens sytrd_sb2st, is that it
// *retains* the reflectors so the eigenvector back-transform is possible. So the
// load-bearing test is not "does the spectrum match" -- it is "do the stored
// reflectors reproduce the similarity transform":
//
//     Q = H_1 H_2 ... H_m  (generation order),  Q^H A Q = T
//
// This mirrors playground/validate_hous2_q.py, which established the same
// property for the Python reference. As there, we compare magnitudes on the
// subdiagonal, because the |.| taken when forming the real tridiagonal is a
// diagonal phase similarity and not part of Q.

#include <gtest/gtest.h>

#include <batchlas/blas/enums.hh>
#include <batchlas/blas/extensions.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/env.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include <src/ops/syev/sytrd/sytrd_sb2st_hh.hh>
#include <tests/host_eigen_reference.hh>
#include <tests/test_utils.hh>

#include <batchlas/verify/tolerance.hh>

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

template <typename Scalar>
inline typename base_type<Scalar>::type abs_of(const Scalar& x) {
    if constexpr (std::is_same_v<Scalar, std::complex<float>> ||
                  std::is_same_v<Scalar, std::complex<double>>) {
        return std::abs(x);
    } else {
        return std::abs(x);
    }
}

// Dense Hermitian band matrix, row-major n x n on the host.
template <typename Scalar>
std::vector<Scalar> make_banded_hermitian(int n, int kd, unsigned seed) {
    using Real = typename base_type<Scalar>::type;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<Scalar> A(static_cast<size_t>(n) * n, Scalar(0));
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n && i <= j + kd; ++i) {
            Scalar v;
            if constexpr (std::is_same_v<Scalar, std::complex<float>> ||
                          std::is_same_v<Scalar, std::complex<double>>) {
                const auto re = static_cast<Real>(dist(gen)), im = static_cast<Real>(dist(gen));
                v = Scalar(re, im);
                if (i == j) v = Scalar(v.real(), Real(0));
            } else {
                v = static_cast<Scalar>(dist(gen));
            }
            A[static_cast<size_t>(i) * n + j] = v;
            A[static_cast<size_t>(j) * n + i] = conj_if(v);
        }
    }
    return A;
}

template <typename Scalar, Backend Back>
struct Sb2stHhConfig {
    using ScalarType = Scalar;
    static constexpr Backend BackendVal = Back;
};

template <typename Config>
class Sb2stHhTest : public test_utils::BatchLASTest<Config> {};

#if BATCHLAS_HAS_CUDA_BACKEND
using Sb2stHhTypes = ::testing::Types<
    Sb2stHhConfig<float, Backend::CUDA>,
    Sb2stHhConfig<double, Backend::CUDA>,
    Sb2stHhConfig<std::complex<float>, Backend::CUDA>,
    Sb2stHhConfig<std::complex<double>, Backend::CUDA>>;
#elif BATCHLAS_HAS_ROCM_BACKEND
using Sb2stHhTypes = ::testing::Types<
    Sb2stHhConfig<float, Backend::ROCM>,
    Sb2stHhConfig<double, Backend::ROCM>>;
#elif BATCHLAS_HAS_SYCL_BACKEND && BATCHLAS_HAS_DEVICE_FP64
using Sb2stHhTypes = ::testing::Types<
    Sb2stHhConfig<float, Backend::SYCL>,
    Sb2stHhConfig<double, Backend::SYCL>,
    Sb2stHhConfig<std::complex<float>, Backend::SYCL>,
    Sb2stHhConfig<std::complex<double>, Backend::SYCL>>;
#elif BATCHLAS_HAS_SYCL_BACKEND  // Metal: no fp64 on the GPU
using Sb2stHhTypes = ::testing::Types<
    Sb2stHhConfig<float, Backend::SYCL>,
    Sb2stHhConfig<std::complex<float>, Backend::SYCL>>;
#else
using Sb2stHhTypes = ::testing::Types<Sb2stHhConfig<float, Backend::NETLIB>>;
#endif

TYPED_TEST_SUITE(Sb2stHhTest, Sb2stHhTypes);

TYPED_TEST(Sb2stHhTest, StoredReflectorsReproduceSimilarity) {
    using T = typename TestFixture::ScalarType;
    using Real = typename base_type<T>::type;
    constexpr Backend B = TestFixture::BackendType;

    auto& ctx = *this->ctx;

    const Real tol = std::is_same_v<Real, float> ? Real(2e-3) : Real(1e-10);

    for (int n : {16, 24, 32, 48, 129, 200}) {
        for (int kd : {2, 3, 4, 8, 16, 33, 48, 64}) {
            if (kd >= n) continue;
            const int batch = 3;

            // Host dense reference matrices, one per batch item.
            std::vector<std::vector<T>> Adense;
            for (int b = 0; b < batch; ++b) {
                Adense.push_back(make_banded_hermitian<T>(n, kd, 991u + 7u * n + 13u * kd + b));
            }

            // Pack into lower band storage (kd+1) x n.
            Matrix<T, MatrixFormat::Dense> ab(kd + 1, n, batch);
            for (int b = 0; b < batch; ++b) {
                for (int j = 0; j < n; ++j) {
                    for (int r = 0; r <= kd; ++r) {
                        const int i = j + r;
                        ab(r, j, b) = (i < n) ? Adense[b][static_cast<size_t>(i) * n + j] : T(0);
                    }
                }
            }

            const auto sched = detail::build_sb2st_hh_schedule(n, kd);
            const int nrefl = std::max<int>(1, static_cast<int>(sched.size()));

            Matrix<T, MatrixFormat::Dense> ab_tri(2, n, batch);
            Matrix<T, MatrixFormat::Dense> vmat(std::max(1, kd), nrefl, batch);
            Vector<T> tau(nrefl, batch);
            Vector<Real> d(n, batch);
            Vector<Real> e(std::max(1, n - 1), batch);

            const size_t ws_bytes =
                detail::sytrd_sb2st_hh_buffer_size<B, T>(ctx, n, kd, batch);
            UnifiedVector<std::byte> ws(ws_bytes);

            (void)detail::sytrd_sb2st_hh<B, T>(ctx, ab, ab_tri, d, e, vmat, tau,
                                           Uplo::Lower, kd, ws.to_span());
            ctx.wait();

            for (int b = 0; b < batch; ++b) {
                // Q = H_1 ... H_m in generation order, accumulated as Q <- Q H_k.
                std::vector<T> Q(static_cast<size_t>(n) * n, T(0));
                for (int i = 0; i < n; ++i) Q[static_cast<size_t>(i) * n + i] = T(1);

                for (int k = 0; k < static_cast<int>(sched.size()); ++k) {
                    const T tk = tau(k, b);
                    if (tk == T(0)) continue;
                    const int s = sched[k].start;
                    const int m = sched[k].len;
                    // Q[:, s:s+m] -= (Q[:, s:s+m] v) (tau v^H)
                    for (int i = 0; i < n; ++i) {
                        T acc = T(0);
                        for (int j = 0; j < m; ++j) {
                            acc += Q[static_cast<size_t>(i) * n + (s + j)] * vmat(j, k, b);
                        }
                        for (int j = 0; j < m; ++j) {
                            Q[static_cast<size_t>(i) * n + (s + j)] -=
                                acc * tk * conj_if(vmat(j, k, b));
                        }
                    }
                }

                // B = Q^H A Q
                std::vector<T> AQ(static_cast<size_t>(n) * n, T(0));
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j) {
                        T acc = T(0);
                        for (int l = 0; l < n; ++l)
                            acc += Adense[b][static_cast<size_t>(i) * n + l] *
                                   Q[static_cast<size_t>(l) * n + j];
                        AQ[static_cast<size_t>(i) * n + j] = acc;
                    }
                std::vector<T> Bm(static_cast<size_t>(n) * n, T(0));
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j) {
                        T acc = T(0);
                        for (int l = 0; l < n; ++l)
                            acc += conj_if(Q[static_cast<size_t>(l) * n + i]) *
                                   AQ[static_cast<size_t>(l) * n + j];
                        Bm[static_cast<size_t>(i) * n + j] = acc;
                    }

                Real scale = Real(0);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                        scale += abs_of(Adense[b][static_cast<size_t>(i) * n + j]) *
                                 abs_of(Adense[b][static_cast<size_t>(i) * n + j]);
                scale = std::max(std::sqrt(scale), Real(1));

                // Q must be orthogonal.
                const double orth = MatrixView<T, MatrixFormat::Dense>::orthogonality(ctx, MatrixView<T, MatrixFormat::Dense>(Q.data(), n, n, n));
                EXPECT_LT(orth, tol) << "n=" << n << " kd=" << kd << " b=" << b;

                // Q^H A Q must be tridiagonal, with diag == d and |subdiag| == e.
                Real offtri = Real(0);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                        if (std::abs(i - j) > 1)
                            offtri += abs_of(Bm[static_cast<size_t>(i) * n + j]) *
                                      abs_of(Bm[static_cast<size_t>(i) * n + j]);
                EXPECT_LT(std::sqrt(offtri) / scale, tol)
                    << "off-tridiagonal n=" << n << " kd=" << kd << " b=" << b;

                for (int i = 0; i < n; ++i) {
                    const T bii = Bm[static_cast<size_t>(i) * n + i];
                    Real re;
                    if constexpr (std::is_same_v<T, std::complex<float>> ||
                                  std::is_same_v<T, std::complex<double>>) {
                        re = bii.real();
                    } else {
                        re = bii;
                    }
                    EXPECT_NEAR(re, d(i, b), tol * scale)
                        << "d[" << i << "] n=" << n << " kd=" << kd;
                }
                for (int i = 0; i + 1 < n; ++i) {
                    const Real got = abs_of(Bm[static_cast<size_t>(i + 1) * n + i]);
                    EXPECT_NEAR(got, e(i, b), tol * scale)
                        << "e[" << i << "] n=" << n << " kd=" << kd;
                }
            }
        }
    }
}

// The chase's reflector norm when the squares of the band leave the float range: one band at 2^0
// (control) and at 2^-64 and 2^-70 (double 2^-70 and 2^-830); the tridiagonal's spectrum against the band's, from the host
// references in double, relative to the band's own largest eigenvalue (no floor at 1, which
// hides a tiny matrix). BREAK (2026-11-21, apple_m5_max): the unscaled ||x|| flushed to zero at
// 2^-64, every tau was 0 and the band came back unreduced; the power-of-two scaled norm passes.
TYPED_TEST(Sb2stHhTest, ReflectorNormSurvivesSquaresBelowTheNormalRange) {
    using T = typename TestFixture::ScalarType;
    using Real = typename base_type<T>::type;
    using P = std::conditional_t<std::is_same_v<T, Real>, double, std::complex<double>>;
    constexpr Backend B = TestFixture::BackendType;
    auto& ctx = *this->ctx;
    const int n = 48, kd = 8, batch = 2;
    const std::array<int, 3> exps = std::is_same_v<Real, float> ? std::array{0, -64, -70} : std::array{0, -70, -830};
    for (int scale_exp : exps) {
        SCOPED_TRACE(::testing::Message() << "band scaled by 2^" << scale_exp);
        std::vector<std::vector<T>> Adense;
        for (int b = 0; b < batch; ++b) {
            Adense.push_back(make_banded_hermitian<T>(n, kd, 4242u + 5u * b));
            for (auto& v : Adense.back()) v = v * T(std::ldexp(Real(1), scale_exp));
        }
        Matrix<T, MatrixFormat::Dense> ab(kd + 1, n, batch);
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < n; ++j)
                for (int r = 0; r <= kd; ++r)
                    ab(r, j, b) = (j + r < n) ? Adense[b][static_cast<size_t>(j + r) * n + j] : T(0);
        const auto sched = detail::build_sb2st_hh_schedule(n, kd);
        const int nrefl = std::max<int>(1, static_cast<int>(sched.size()));
        Matrix<T, MatrixFormat::Dense> ab_tri(2, n, batch);
        Matrix<T, MatrixFormat::Dense> vmat(kd, nrefl, batch);
        Vector<T> tau(nrefl, batch);
        Vector<Real> d(n, batch);
        Vector<Real> e(n - 1, batch);
        UnifiedVector<std::byte> ws(detail::sytrd_sb2st_hh_buffer_size<B, T>(ctx, n, kd, batch));
        (void)detail::sytrd_sb2st_hh<B, T>(ctx, ab, ab_tri, d, e, vmat, tau, Uplo::Lower, kd, ws.to_span());
        ctx.wait();
        for (int b = 0; b < batch; ++b) {
            const double up = std::ldexp(1.0, -scale_exp);  // exact: the host references see the unscaled band
            std::vector<P> a(Adense[b].begin(), Adense[b].end());
            for (auto& x : a) x *= up;
            const auto want = test_utils::host_hermitian_eigenvalues<P>(n, a);
            std::vector<double> dd(n), ee(n - 1);
            for (int i = 0; i < n; ++i) dd[i] = d(i, b) * up;
            for (int i = 0; i + 1 < n; ++i) ee[i] = std::abs(double(e(i, b))) * up;
            const auto got = test_utils::host_tridiagonal_eigenvalues(dd, ee);
            double err = 0, norm2 = 0;
            for (int i = 0; i < n; ++i) {
                err = std::max(err, std::abs(got[i] - want[i]));
                norm2 = std::max(norm2, std::abs(want[i]));
            }
            EXPECT_LT(err / norm2, 1e-4) << "item " << b;
        }
    }
}

// The back-transform must implement Z := Q2 Z for the same Q2 the previous test
// validated. Feeding it the identity therefore has to produce Q2 itself, which
// we check against a host accumulation of the stored reflectors.
TYPED_TEST(Sb2stHhTest, BackTransformAppliesQ2) {
    using T = typename TestFixture::ScalarType;
    using Real = typename base_type<T>::type;
    constexpr Backend B = TestFixture::BackendType;

    auto& ctx = *this->ctx;
    const Real tol = std::is_same_v<Real, float> ? Real(2e-3) : Real(1e-10);

    // The default wave kernel, the streaming kernel, and a forced wave geometry (3, 8) that is not
    // instantiated: it must fall back to the streaming kernel, not skip the back-transform.
    for (const std::string route : {"wave", "streaming", "uninstantiated"})
    for (int n : {16, 32, 48, 160}) {
        for (int kd : {2, 4, 8, 40, 64}) {
            if (kd >= n) continue;
            const int batch = 2;
            SCOPED_TRACE(route);
            const bool forced = route == "uninstantiated";
            const ScopedEnvVar wave("BATCHLAS_SB2ST_BACK_WAVE", route == "streaming" ? "0" : nullptr);
            const ScopedEnvVar tile("BATCHLAS_SB2ST_BACK_TILE_W", forced ? "3" : nullptr);
            const ScopedEnvVar subs("BATCHLAS_SB2ST_BACK_SUBS", forced ? "8" : nullptr);

            std::vector<std::vector<T>> Adense;
            for (int b = 0; b < batch; ++b) {
                Adense.push_back(make_banded_hermitian<T>(n, kd, 55u + 3u * n + 17u * kd + b));
            }

            Matrix<T, MatrixFormat::Dense> ab(kd + 1, n, batch);
            for (int b = 0; b < batch; ++b)
                for (int j = 0; j < n; ++j)
                    for (int r = 0; r <= kd; ++r) {
                        const int i = j + r;
                        ab(r, j, b) = (i < n) ? Adense[b][static_cast<size_t>(i) * n + j] : T(0);
                    }

            const auto sched = detail::build_sb2st_hh_schedule(n, kd);
            const int nrefl = std::max<int>(1, static_cast<int>(sched.size()));

            Matrix<T, MatrixFormat::Dense> ab_tri(2, n, batch);
            Matrix<T, MatrixFormat::Dense> vmat(std::max(1, kd), nrefl, batch);
            Vector<T> tau(nrefl, batch);
            Vector<Real> d(n, batch);
            Vector<Real> e(std::max(1, n - 1), batch);

            UnifiedVector<std::byte> ws(
                detail::sytrd_sb2st_hh_buffer_size<B, T>(ctx, n, kd, batch));
            (void)detail::sytrd_sb2st_hh<B, T>(ctx, ab, ab_tri, d, e, vmat, tau,
                                           Uplo::Lower, kd, ws.to_span());
            ctx.wait();

            // Z = I, then Z := Q2 Z.
            Matrix<T, MatrixFormat::Dense> Z(n, n, batch);
            for (int b = 0; b < batch; ++b)
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j) Z(i, j, b) = (i == j) ? T(1) : T(0);

            UnifiedVector<int32_t> starts(static_cast<size_t>(sched.size()));
            UnifiedVector<int32_t> lens(static_cast<size_t>(sched.size()));
            for (size_t k = 0; k < sched.size(); ++k) {
                starts[k] = sched[k].start;
                lens[k] = sched[k].len;
            }

            const auto wave_host = detail::build_sb2st_hh_wave_offsets(sched, n);
            UnifiedVector<int32_t> waves(wave_host.size());
            for (size_t k = 0; k < wave_host.size(); ++k) waves[k] = wave_host[k];

            (void)detail::unmqr_hb2st<B, T>(
                ctx, vmat, tau, Z, n, kd,
                Span<const int32_t>(starts.data(), sched.size()),
                Span<const int32_t>(lens.data(), sched.size()),
                Span<const int32_t>(waves.data(), wave_host.size()));
            ctx.wait();

            for (int b = 0; b < batch; ++b) {
                std::vector<T> Qref(static_cast<size_t>(n) * n, T(0));
                for (int i = 0; i < n; ++i) Qref[static_cast<size_t>(i) * n + i] = T(1);
                for (int k = 0; k < static_cast<int>(sched.size()); ++k) {
                    const T tk = tau(k, b);
                    if (tk == T(0)) continue;
                    const int s = sched[k].start;
                    const int m = sched[k].len;
                    for (int i = 0; i < n; ++i) {
                        T acc = T(0);
                        for (int j = 0; j < m; ++j)
                            acc += Qref[static_cast<size_t>(i) * n + (s + j)] * vmat(j, k, b);
                        for (int j = 0; j < m; ++j)
                            Qref[static_cast<size_t>(i) * n + (s + j)] -=
                                acc * tk * conj_if(vmat(j, k, b));
                    }
                }
                Real err = Real(0);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j) {
                        const T diff = Z(i, j, b) - Qref[static_cast<size_t>(i) * n + j];
                        err += abs_of(diff) * abs_of(diff);
                    }
                EXPECT_LT(std::sqrt(err), tol)
                    << "Q2 mismatch n=" << n << " kd=" << kd << " b=" << b;
            }
        }
    }
}

// The wave back-transform applies every reflector in a wave concurrently, which
// is only sound because reflectors in a wave touch disjoint rows. That property
// is the whole safety argument for the kernel, so check it directly rather than
// relying on the residual tests to notice a race.
TEST(Sb2stHhWaves, ReflectorsInAWaveAreDisjoint) {
    for (int n : {16, 33, 64, 100, 129, 256, 512}) {
        for (int kd : {2, 3, 8, 16, 32, 64}) {
            if (kd >= n) continue;
            const auto sched = detail::build_sb2st_hh_schedule(n, kd);
            const auto off = detail::build_sb2st_hh_wave_offsets(sched, n);
            if (sched.empty()) continue;

            ASSERT_GE(off.size(), 2u) << "n=" << n << " kd=" << kd;
            EXPECT_EQ(off.front(), 0);
            EXPECT_EQ(off.back(), static_cast<int32_t>(sched.size()));

            for (size_t w = 0; w + 1 < off.size(); ++w) {
                EXPECT_LT(off[w], off[w + 1]) << "empty wave " << w;
                // Pairwise disjoint inside the wave.
                for (int32_t a = off[w]; a < off[w + 1]; ++a) {
                    for (int32_t b = a + 1; b < off[w + 1]; ++b) {
                        const int32_t a0 = sched[a].start, a1 = a0 + sched[a].len;
                        const int32_t b0 = sched[b].start, b1 = b0 + sched[b].len;
                        EXPECT_TRUE(a1 <= b0 || b1 <= a0)
                            << "overlap n=" << n << " kd=" << kd << " wave=" << w
                            << " [" << a0 << "," << a1 << ") vs [" << b0 << "," << b1 << ")";
                    }
                }
            }
        }
    }
}

}  // namespace
