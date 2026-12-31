// SPDX-License-Identifier: MIT
// syev_warm: eigenpairs from a nearby start. A_0 = Q diag(d) Q^H on chosen spectra gives the start
// (its eigenvectors by syev), A = A_0 + size * E is the problem. max_passes is always given, since
// the automatic choice ignores the start on a CPU queue; `passes` proves which way an item went.
// evidence: docs/algorithms/syev_warm.md#syev-warm-tests
#include <gtest/gtest.h>

#include <batchlas/backend_config.h>
#include <batchlas/blas/functions/syev.hh>
#include <batchlas/blas/functions/syev_warm.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>
#include <batchlas/util/sycl-vector.hh>

#include <tests/test_support/storage.hh>
#include <tests/test_utils.hh>

#include <batchlas/verify/tolerance.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <vector>

using namespace batchlas;

namespace {

namespace ts = test_support;
using verify::Check;
using batchlas::float_t;

template <typename T>
using MV = MatrixView<T, MatrixFormat::Dense>;
using Spectrum = std::function<double(int, int)>;  // (k, n)

constexpr int kPasses = 7;

double spaced(int k, int n) { return -1.0 + 2.0 * (k + 0.3 * ((k * 7) % 5) / 5.0) / n; }
double projector(int k, int n) { return k < n / 3 ? 0.0 : 1.0; }
double clusters(int k, int) { return (k / 5) * 0.4 - 2.0; }

template <typename Config>
class SyevWarmTest : public test_utils::BatchLASTest<Config> {
protected:
    using T = typename Config::ScalarType;
    using R = float_t<T>;
    static constexpr Backend B = Config::BackendVal;

    void SetUp() override {
        test_utils::BatchLASTest<Config>::SetUp();
        if (this->IsSkipped()) return;
        if (!this->ctx->device().supports_fp64()) ref_.emplace(Device::default_device_for<double>());
    }
    Queue& rq() { return ref_ ? *ref_ : *this->ctx; }  // runs the double-precision checks

    struct Problem {
        Matrix<T> A, V;  // A in full; V the start
        UnifiedVector<R> w;
        UnifiedVector<int32_t> info, passes;
    };

    // Items share a spectrum and differ in their vectors; item b's change is size(b).
    Problem make(int n, int batch, const Spectrum& d, const std::function<double(int)>& size, unsigned seed = 3) {
        std::mt19937 gen(seed);
        std::normal_distribution<double> nd;
        const auto draw = [&] { return MV<T>::make(nd(gen), is_std_complex_v<T> ? nd(gen) : 0.0); };
        Matrix<T> G(n, n, batch), A(n, n, batch), V(n, n, batch);
        const auto fill = [&] {
            for (int b = 0; b < batch; ++b)
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i <= j; ++i) {
                        const T x = i == j ? MV<T>::make(nd(gen), 0.0) : draw();
                        G(i, j, b) = x;
                        G(j, i, b) = MV<T>::conj(x);
                    }
        };
        fill();
        UnifiedVector<R> w(size_t(n) * batch);
        (void)MV<T>::copy(*this->ctx, A.view(), G.view());
        solve(A.view(), w.to_span());  // a random orthonormal basis
        Matrix<T> D = Matrix<T>::Zeros(n, n, batch), QD(n, n, batch);
        double scale = 0;
        for (int k = 0; k < n; ++k) scale = std::max(scale, std::abs(d(k, n)));
        for (int b = 0; b < batch; ++b)
            for (int k = 0; k < n; ++k) D(k, k, b) = T(R(d(k, n)));
        (void)MV<T>::product(*this->ctx, A, Transpose::NoTrans, D, Transpose::NoTrans, QD);
        (void)MV<T>::product(*this->ctx, QD, Transpose::NoTrans, A, Transpose::ConjTrans, V);
        this->ctx->wait();
        fill();  // the change must not commute with A_0, whose vectors come from the first G
        Problem p{Matrix<T>(n, n, batch), Matrix<T>(n, n, batch), UnifiedVector<R>(size_t(n) * batch),
                  UnifiedVector<int32_t>(size_t(batch), -77), UnifiedVector<int32_t>(size_t(batch), -77)};
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i <= j; ++i) {
                    const T base = V(i, j, b), a = i == j ? T(std::real(base)) : base;
                    const T x = a + T(R(size(b) * scale / std::sqrt(double(n)))) * T(G(i, j, b));
                    p.V(i, j, b) = a;
                    p.V(j, i, b) = MV<T>::conj(a);
                    p.A(i, j, b) = x;
                    p.A(j, i, b) = MV<T>::conj(x);
                }
        solve(p.V.view(), w.to_span());
        return p;
    }

    void solve(const MV<T>& a, Span<R> w) {
        UnifiedVector<std::byte> ws(syev_buffer_size<B, T>(*this->ctx, a, w, JobType::EigenVectors, Uplo::Lower));
        syev<B, T>(*this->ctx, a, w, JobType::EigenVectors, Uplo::Lower, ws.to_span()).wait();
        this->ctx->wait();
    }

    void warm(const MV<T>& A, const MV<T>& V, Problem& p, Uplo uplo = Uplo::Lower, int max_passes = kPasses) {
        const size_t bytes = syev_warm_buffer_size<B, T>(*this->ctx, A, V, p.w.to_span(), uplo, max_passes);
        UnifiedVector<std::byte> ws(bytes, std::byte(0xA5));
        (void)syev_warm<B, T>(*this->ctx, A, V, p.w.to_span(), uplo, max_passes, ws.to_span(), p.info.to_span(), p.passes.to_span());
        this->ctx->wait();
    }

    void check(const Problem& p, const MV<T>& V, std::vector<int> items = {}) {
        const int n = p.A.rows(), batch = p.A.batch_size();
        if (items.empty())
            for (int b = 0; b < batch; ++b) items.push_back(b);
        const VectorView<R> w(const_cast<R*>(p.w.data()), n, batch, 1, n);
        EXPECT_VERIFY(T, Check::eigen_residual, n, MV<T>::eigen_residual(rq(), p.A, V, w, items));
        EXPECT_VERIFY(T, Check::orthogonality, n, MV<T>::orthogonality(rq(), V, items));
        for (int b : items) {
            EXPECT_EQ(p.info[size_t(b)], 0) << "item " << b;
            EXPECT_TRUE(std::is_sorted(p.w.data() + b * n, p.w.data() + (b + 1) * n)) << "item " << b;
        }
    }

    std::optional<Queue> ref_;
};

using Types = typename test_utils::backend_types<ts::Config>::type;
TYPED_TEST_SUITE(SyevWarmTest, Types);

// Small changes on easy, clustered and two-valued spectra: every item converges from its start.
TYPED_TEST(SyevWarmTest, NearStartConverges) {
    const std::pair<const char*, Spectrum> spectra[] = {{"spaced", spaced}, {"projector", projector}, {"clusters", clusters}};
    for (const auto& [name, d] : spectra)
        for (int n : {1, 2, 7, 33, 64}) {
            SCOPED_TRACE(std::string(name) + " n " + std::to_string(n));
            auto p = this->make(n, 5, d, [](int b) { return b == 0 ? 0.0 : 3e-3 * b / std::sqrt(2.0); });
            this->warm(p.A, p.V, p);
            this->check(p, p.V);
            EXPECT_GE(p.passes[0], 1) << "an exact start was not used";
            // A change splits equal eigenvalues along directions no start can know: those may fall back.
            if (std::string(name) == "spaced") {
                EXPECT_EQ(p.passes[0], 1) << "an exact start needs one pass";
                for (int b = 1; b < 5; ++b) EXPECT_GT(p.passes[size_t(b)], 0) << "item " << b << " did not use its start";
            }
        }
}

// Items that finish at different passes, a random start, a zero start and a NaN start in one batch:
// the last three are solved from scratch and nothing leaks between items.
TYPED_TEST(SyevWarmTest, MixedBatchFallsBackPerItem) {
    using T = typename TestFixture::T;
    using R = typename TestFixture::R;
    const int n = 40, batch = 9;
    auto p = this->make(n, batch, spaced, [](int b) { return b % 2 ? 1e-6 : 6e-3; });
    auto other = this->make(n, batch, spaced, [](int) { return 0.0; }, 99);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            p.V(i, j, 2) = other.V(i, j, 2);
            p.V(i, j, 5) = T(0);
            p.V(i, j, 6) = T(std::numeric_limits<R>::quiet_NaN());
        }
    this->warm(p.A, p.V, p);
    this->check(p, p.V);
    for (int b = 0; b < batch; ++b) {
        if (b == 2 || b == 5 || b == 6) EXPECT_EQ(p.passes[size_t(b)], 0) << "item " << b;
        else EXPECT_GT(p.passes[size_t(b)], 0) << "item " << b;
    }
    EXPECT_LT(p.passes[1], p.passes[0]) << "the items were meant to finish at different passes";
}

// Padded, poisoned operands and both triangles: only V's block is written, A's other triangle is not read.
TYPED_TEST(SyevWarmTest, StorageAndTriangles) {
    using T = typename TestFixture::T;
    const int n = 21, batch = 4;
    for (Uplo uplo : {Uplo::Lower, Uplo::Upper}) {
        SCOPED_TRACE(ts::uplo_name(uplo));
        auto p = this->make(n, batch, spaced, [](int b) { return b == 3 ? 0.5 : 2e-3; });  // item 3 falls back
        auto A = ts::padded<T>(n, n, batch), V = ts::padded<T>(n, n, batch);
        ts::store(A.view(), p.A.view(), ts::Live::triangle(uplo));
        ts::store(V.view(), p.V.view());
        const auto before = A.clone();
        this->warm(A, V, p, uplo);
        this->check(p, V);
        EXPECT_TRUE(ts::unwritten_outside(V.view(), ts::Live::block()));
        EXPECT_TRUE(ts::items_bit_identical_to(A.view(), before.view()));
        EXPECT_GT(p.passes[0], 0);
        EXPECT_EQ(p.passes[3], 0);
    }
}

TYPED_TEST(SyevWarmTest, MaskSkipsItems) {
    using R = typename TestFixture::R;
    const int n = 18, batch = 6;
    auto p = this->make(n, batch, spaced, [](int b) { return b == 4 ? 0.5 : 2e-3; });
    const auto start = p.V.clone();
    UnifiedVector<std::uint8_t> mask(size_t(batch), 1);
    mask[0] = mask[3] = 0;
    std::fill_n(p.w.data(), p.w.size(), ts::poison<R>());
    this->warm(p.A.view().with_batch_mask(mask.to_span()), p.V, p);
    this->check(p, p.V, {1, 2, 4, 5});
    const std::vector<int> off = {0, 3};
    EXPECT_TRUE(ts::items_bit_identical_to(p.V.view(), start.view(), off));
    for (int b : off) {
        EXPECT_EQ(p.info[size_t(b)], -77);
        EXPECT_EQ(p.passes[size_t(b)], -77);
        for (int k = 0; k < n; ++k) EXPECT_EQ(p.w[size_t(b * n + k)], ts::poison<R>());
    }
}

// A saturating batch of one repeated problem: a race or a wrong slot shows as a differing item.
TYPED_TEST(SyevWarmTest, LargeBatchAgrees) {
    using T = typename TestFixture::T;
    using R = typename TestFixture::R;
    const int n = 12, batch = 1024;
    auto one = this->make(n, 1, spaced, [](int) { return 3e-3; });
    typename TestFixture::Problem p{Matrix<T>(n, n, batch), Matrix<T>(n, n, batch), UnifiedVector<R>(size_t(n) * batch),
                                    UnifiedVector<int32_t>(size_t(batch), -77), UnifiedVector<int32_t>(size_t(batch), -77)};
    ts::store(p.A.view(), one.A.view());
    ts::store(p.V.view(), one.V.view());
    this->warm(p.A, p.V, p);
    this->check(p, p.V, {0, batch - 1});
    EXPECT_TRUE(ts::items_bit_identical(p.V.view()));
    EXPECT_GT(p.passes[0], 0);
}

TYPED_TEST(SyevWarmTest, ZeroPassesIsSyevAndAutomaticIgnoresTheStartOnACpu) {
    const int n = 24, batch = 3;
    auto p = this->make(n, batch, spaced, [](int) { return 1e-3; });
    auto want = p.A.clone();
    this->solve(want.view(), p.w.to_span());
    const auto start = p.V.clone();
    this->warm(p.A, p.V, p, Uplo::Lower, 0);
    EXPECT_TRUE(ts::items_bit_identical_to(p.V.view(), want.view()));
    EXPECT_EQ(p.passes[0], 0);
    MV<typename TestFixture::T>::copy(*this->ctx, p.V.view(), start.view()).wait();
    this->warm(p.A, p.V, p, Uplo::Lower, -1);
    this->check(p, p.V);
    if (this->ctx->device().type == DeviceType::GPU) EXPECT_GT(p.passes[0], 0);
    else EXPECT_EQ(p.passes[0], 0);
}

TYPED_TEST(SyevWarmTest, RefusesBadArguments) {
    using T = typename TestFixture::T;
    auto p = this->make(6, 2, spaced, [](int) { return 1e-3; });
    Matrix<T> small(5, 5, 2);
    EXPECT_THROW(this->warm(p.A, small, p), batchlas::invalid_argument);
    EXPECT_THROW(this->warm(p.A, p.A, p), batchlas::invalid_argument);
    EXPECT_THROW(this->warm(p.A, p.V, p, Uplo::Lower, -2), batchlas::invalid_argument);
    constexpr Backend B = TestFixture::B;
    const size_t bytes = syev_warm_buffer_size<B, T>(*this->ctx, p.A, p.V, p.w.to_span(), Uplo::Lower, kPasses);
    UnifiedVector<std::byte> ws(bytes);
    const auto call = [&](size_t len, Span<int32_t> info) {
        (void)syev_warm<B, T>(*this->ctx, p.A, p.V, p.w.to_span(), Uplo::Lower, kPasses, Span<std::byte>(ws.data(), len), info, {});
    };
    EXPECT_THROW(call(bytes / 2, {}), batchlas::workspace_error);
    EXPECT_THROW(call(bytes, Span<int32_t>(p.info.data(), 1)), batchlas::invalid_argument);
}

}  // namespace
