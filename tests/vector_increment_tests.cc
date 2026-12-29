// SPDX-License-Identifier: MIT
// Functions that take a VectorView must honour its increment and batch stride: the same call on
// packed and on spaced-out vectors gives the same numbers and leaves the gaps alone.
#include <gtest/gtest.h>

#include <batchlas/blas/extensions.hh>
#include <batchlas/blas/functions.hh>
#include <batchlas/blas/matrix.hh>

#include <tests/test_utils.hh>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

using namespace batchlas;

namespace {

constexpr int kBatch = 3;

template <typename Real, Backend B>
struct IncrementConfig {
    using ScalarType = Real;
    static constexpr Backend BackendVal = B;
};

// Vectors of one batch with increment `inc`; every element outside them holds NaN.
template <typename T>
struct Spaced {
    int n, inc, stride;
    UnifiedVector<T> store;

    Spaced(int size, int increment)
        : n(size), inc(increment), stride(size * increment + (increment > 1 ? 5 : 0)),
          store(static_cast<size_t>(stride) * kBatch, std::numeric_limits<T>::quiet_NaN()) {
        for (int b = 0; b < kBatch; ++b)
            for (int i = 0; i < n; ++i) at(i, b) = T(0);
    }
    T& at(int i, int b) { return store[static_cast<size_t>(b) * stride + static_cast<size_t>(i) * inc]; }
    VectorView<T> view() { return VectorView<T>(store.to_span(), n, kBatch, Inc{inc}, Stride{stride}); }

    void append_to(std::vector<T>& out) {
        for (int b = 0; b < kBatch; ++b)
            for (int i = 0; i < n; ++i) out.push_back(at(i, b));
    }
    bool gaps_untouched() {
        for (size_t k = 0; k < store.size(); ++k) {
            const size_t in_item = k % static_cast<size_t>(stride);
            const bool entry = in_item % inc == 0 && in_item / inc < static_cast<size_t>(n);
            if (!entry && !std::isnan(store[k])) return false;
        }
        return true;
    }
};

// Diagonally dominant, so every solver converges and no entry of a result is zero by symmetry.
template <typename Real>
void fill_tridiagonal(Spaced<Real>& d, Spaced<Real>& e) {
    for (int b = 0; b < kBatch; ++b) {
        for (int i = 0; i < d.n; ++i) d.at(i, b) = Real(3) + Real((7 * i + 3 * b) % 11) / Real(8);
        for (int i = 0; i < e.n; ++i) e.at(i, b) = Real(1) / Real(2 + (5 * i + b) % 7);
    }
}

template <typename Real>
void append(const Matrix<Real, MatrixFormat::Dense>& m, std::vector<Real>& out) {
    for (int b = 0; b < m.batch_size(); ++b)
        for (int j = 0; j < m.cols(); ++j)
            for (int i = 0; i < m.rows(); ++i) out.push_back(m.view().at(i, j, b));
}

// `run(inc)` returns every output of the call made with that increment.
template <typename Run>
void expect_increment_honoured(Run run) {
    const auto packed = run(1);
    const auto spaced = run(3);
    ASSERT_EQ(packed.size(), spaced.size());
    // Not bit for bit: the vendor BLAS and the threaded kernels may round differently from run to run.
    using Real = typename std::decay_t<decltype(packed)>::value_type;
    Real largest = 0;
    for (const Real x : packed) largest = std::max(largest, std::abs(x));
    ASSERT_GT(largest, Real(0));
    const Real tol = Real(2000) * std::numeric_limits<Real>::epsilon() * largest;
    for (size_t k = 0; k < packed.size(); ++k) {
        ASSERT_TRUE(std::isfinite(packed[k])) << "output " << k;
        ASSERT_NEAR(packed[k], spaced[k], tol) << "output " << k;
    }
}

}  // namespace

template <typename Config>
class VectorIncrementTest : public test_utils::BatchLASTest<Config> {};

using VectorIncrementTypes = typename test_utils::backend_types_filtered<IncrementConfig, false>::type;
TYPED_TEST_SUITE(VectorIncrementTest, VectorIncrementTypes);

#define UNPACK_CONFIG()                             \
    using Real = typename TestFixture::ScalarType;  \
    constexpr Backend B = TestFixture::BackendType; \
    Queue& q = *this->ctx

TYPED_TEST(VectorIncrementTest, Bdsqr) {
    UNPACK_CONFIG();
    const int n = 12;
    for (const bool vectors : {false, true}) {
        SCOPED_TRACE(vectors ? "with vectors" : "values only");
        expect_increment_honoured([&](int inc) {
            Spaced<Real> d(n, inc), e(n - 1, inc);
            fill_tridiagonal(d, e);
            UnifiedVector<Real> s(n * kBatch);
            auto u = Matrix<Real, MatrixFormat::Dense>::Identity(n, kBatch);
            auto vh = Matrix<Real, MatrixFormat::Dense>::Identity(n, kBatch);
            UnifiedVector<std::byte> ws(bdsqr_buffer_size<Real>(q, d.view(), e.view(), s.to_span()));
            if (vectors) {
                bdsqr<B, Real>(q, d.view(), e.view(), s.to_span(), ws.to_span(), u.view(), vh.view()).wait();
            } else {
                bdsqr<B, Real>(q, d.view(), e.view(), s.to_span(), ws.to_span()).wait();
            }
            EXPECT_TRUE(d.gaps_untouched() && e.gaps_untouched());
            std::vector<Real> out(s.begin(), s.end());
            append(u, out);
            append(vh, out);
            return out;
        });
    }
}

TYPED_TEST(VectorIncrementTest, Bdsdc) {
    UNPACK_CONFIG();
    const int n = 12;
    expect_increment_honoured([&](int inc) {
        Spaced<Real> d(n, inc), e(n - 1, inc);
        fill_tridiagonal(d, e);
        UnifiedVector<Real> s(n * kBatch);
        UnifiedVector<std::byte> ws(bdsdc_buffer_size<B, Real>(q, d.view(), e.view(), s.to_span(), false));
        bdsdc<B, Real>(q, d.view(), e.view(), s.to_span(), ws.to_span()).wait();
        EXPECT_TRUE(d.gaps_untouched() && e.gaps_untouched());
        return std::vector<Real>(s.begin(), s.end());
    });
}

TYPED_TEST(VectorIncrementTest, Steqr) {
    UNPACK_CONFIG();
    for (const int n : {12, 40}) {
        SCOPED_TRACE(n);
        expect_increment_honoured([&](int inc) {
            Spaced<Real> d(n, inc), e(n - 1, inc), w(n, 1);
            fill_tridiagonal(d, e);
            Matrix<Real, MatrixFormat::Dense> z(n, n, kBatch);
            const auto jobz = JobType::EigenVectors;
            UnifiedVector<std::byte> ws(steqr_buffer_size<Real>(q, d.view(), e.view(), w.view(), jobz));
            steqr<B, Real>(q, d.view(), e.view(), w.view(), ws.to_span(), jobz, SteqrParams<Real>(), z.view()).wait();
            EXPECT_TRUE(d.gaps_untouched() && e.gaps_untouched());
            std::vector<Real> out;
            w.append_to(out);
            append(z, out);
            return out;
        });
    }
}

TYPED_TEST(VectorIncrementTest, Stedc) {
    UNPACK_CONFIG();
    const int n = 40;
    expect_increment_honoured([&](int inc) {
        Spaced<Real> d(n, inc), e(n - 1, inc), w(n, 1);
        fill_tridiagonal(d, e);
        Matrix<Real, MatrixFormat::Dense> z(n, n, kBatch);
        const auto jobz = JobType::EigenVectors;
        const StedcParams<Real> params;
        UnifiedVector<std::byte> ws(stedc_buffer_size<B, Real>(q, n, kBatch, jobz, params));
        stedc<B, Real>(q, d.view(), e.view(), w.view(), ws.to_span(), jobz, params, z.view()).wait();
        EXPECT_TRUE(d.gaps_untouched() && e.gaps_untouched());
        std::vector<Real> out;
        w.append_to(out);
        append(z, out);
        return out;
    });
}

TYPED_TEST(VectorIncrementTest, StebzAndStein) {
    UNPACK_CONFIG();
    const int n = 20;
    expect_increment_honoured([&](int inc) {
        Spaced<Real> d(n, inc), e(n - 1, inc), w(n, inc);
        fill_tridiagonal(d, e);
        UnifiedVector<int32_t> m(kBatch);
        Matrix<Real, MatrixFormat::Dense> z(n, n, kBatch);
        UnifiedVector<std::byte> ws(std::max(stebz_buffer_size<B, Real>(q, n, kBatch, StebzParams<Real>()),
                                             stein_buffer_size<B, Real>(q, n, n, kBatch, SteinParams<Real>())));
        (void)stebz<B, Real>(q, d.view(), e.view(), w.view(), m.to_span(), ws.to_span());
        stein<B, Real>(q, d.view(), e.view(), w.view(), n, z.view(), ws.to_span()).wait();
        EXPECT_TRUE(d.gaps_untouched() && e.gaps_untouched() && w.gaps_untouched());
        std::vector<Real> out;
        w.append_to(out);
        append(z, out);
        return out;
    });
}

TYPED_TEST(VectorIncrementTest, SytrdBlocked) {
    UNPACK_CONFIG();
    // 40: two panels. 200: the first trailing blocks are wide enough for the BLAS-3 update.
    for (const int n : {40, 200}) {
        SCOPED_TRACE(n);
        const int nb = 32;
        expect_increment_honoured([&](int inc) {
            auto a = Matrix<Real, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, kBatch, /*seed=*/11);
            Spaced<Real> d(n, inc), e(n - 1, inc), tau(n - 1, inc);
            UnifiedVector<std::byte> ws(
                sytrd_blocked_buffer_size<B, Real>(q, a.view(), d.view(), e.view(), tau.view(), Uplo::Lower, nb));
            sytrd_blocked<B, Real>(q, a.view(), d.view(), e.view(), tau.view(), Uplo::Lower, ws.to_span(), nb).wait();
            EXPECT_TRUE(d.gaps_untouched() && e.gaps_untouched() && tau.gaps_untouched());
            std::vector<Real> out;
            d.append_to(out);
            e.append_to(out);
            tau.append_to(out);
            append(a, out);
            return out;
        });
    }
}

TYPED_TEST(VectorIncrementTest, SytrdSy2sb) {
    UNPACK_CONFIG();
    if (!q.device().supports_sub_group_size(32)) GTEST_SKIP() << "sytrd_sy2sb runs at sub-group size 32";
    const int n = 40, kd = 8;
    expect_increment_honoured([&](int inc) {
        auto a = Matrix<Real, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/true, kBatch, /*seed=*/12);
        Matrix<Real, MatrixFormat::Dense> ab(kd + 1, n, kBatch);
        Spaced<Real> tau(n - kd, inc);
        UnifiedVector<std::byte> ws(
            sytrd_sy2sb_buffer_size<B, Real>(q, a.view(), ab.view(), tau.view(), Uplo::Lower, kd));
        sytrd_sy2sb<B, Real>(q, a.view(), ab.view(), tau.view(), Uplo::Lower, kd, ws.to_span()).wait();
        EXPECT_TRUE(tau.gaps_untouched());
        std::vector<Real> out;
        tau.append_to(out);
        return out;
    });
}

TYPED_TEST(VectorIncrementTest, BandToTridiagonal) {
    UNPACK_CONFIG();
    const int n = 40, kd = 6;
    for (const bool reduction : {false, true}) {
        SCOPED_TRACE(reduction ? "sytrd_band_reduction" : "sytrd_sb2st");
        expect_increment_honoured([&](int inc) {
            auto ab = Matrix<Real, MatrixFormat::Dense>::Random(kd + 1, n, /*hermitian=*/false, kBatch, /*seed=*/13);
            Spaced<Real> d(n, inc), e(n - 1, inc), tau(n - 1, inc);
            if (reduction) {
                UnifiedVector<std::byte> ws(sytrd_band_reduction_buffer_size<B, Real>(
                    q, ab.view(), d.view(), e.view(), tau.view(), Uplo::Lower, kd, 8));
                sytrd_band_reduction<B, Real>(q, ab.view(), d.view(), e.view(), tau.view(), Uplo::Lower, kd,
                                              ws.to_span(), 8).wait();
            } else {
                UnifiedVector<std::byte> ws(sytrd_sb2st_buffer_size<B, Real>(
                    q, ab.view(), d.view(), e.view(), tau.view(), Uplo::Lower, kd, 8));
                sytrd_sb2st<B, Real>(q, ab.view(), d.view(), e.view(), tau.view(), Uplo::Lower, kd, ws.to_span(), 8)
                    .wait();
            }
            EXPECT_TRUE(d.gaps_untouched() && e.gaps_untouched() && tau.gaps_untouched());
            std::vector<Real> out;
            d.append_to(out);
            e.append_to(out);
            return out;
        });
    }
}

TYPED_TEST(VectorIncrementTest, Gebrd) {
    UNPACK_CONFIG();
    const int n = 24;
    for (const bool blocked : {false, true}) {
        SCOPED_TRACE(blocked ? "gebrd_blocked" : "gebrd_unblocked");
        expect_increment_honoured([&](int inc) {
            auto a = Matrix<Real, MatrixFormat::Dense>::Random(n, n, /*hermitian=*/false, kBatch, /*seed=*/14);
            Spaced<Real> d(n, inc), e(n - 1, inc), tauq(n, inc), taup(n, inc);
            if (blocked) {
                UnifiedVector<std::byte> ws(gebrd_blocked_buffer_size<B, Real>(q, a.view(), d.view(), e.view(),
                                                                               tauq.view(), taup.view(), 8));
                gebrd_blocked<B, Real>(q, a.view(), d.view(), e.view(), tauq.view(), taup.view(), ws.to_span(), 8)
                    .wait();
            } else {
                gebrd_unblocked<B, Real>(q, a.view(), d.view(), e.view(), tauq.view(), taup.view()).wait();
            }
            EXPECT_TRUE(d.gaps_untouched() && e.gaps_untouched() && tauq.gaps_untouched() && taup.gaps_untouched());
            std::vector<Real> out;
            for (auto* v : {&d, &e, &tauq, &taup}) v->append_to(out);
            append(a, out);
            return out;
        });
    }
}
