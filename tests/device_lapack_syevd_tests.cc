// SPDX-License-Identifier: MIT
// device_lapack_syevd_tests: device::syevd<J, UL, tier::Blocked<32>> (include/batchlas/device/
// lapack/syevd.hh: syev Blocked's sytrd and ormqr around the in-group stedc) from a user-style
// kernel. Guards (docs/developer/agent-guide.md section 8):
//   - eigenvalues against LAPACKE dsyevd / zheevd on the stored matrix (Check::values, scaled by
//     max |lambda|), residual and orthogonality by EXPECT_VERIFY; no self-reference
//   - inputs: graded spectrum 1e-6 .. 1e6, a cluster 1 + k eps, multiplicity 8 (each H D H with H
//     a Householder reflector), glued Wilkinson W21+ blocks (already tridiagonal: tau = 0)
//   - n straddles the leaf cap and the 64-wide gemm tile: 1, 2, 31, 32, 33, 63, 65, 320, and 511,
//     512 (the ceiling launch, fp64 the heaviest)
//   - lda = n + 3 with NaN pads, W at inc 2 with NaN pads (both untouched), the workspace filled
//     with 1e30; Upper input with NaN in the lower triangle
//   - batch 1024 of one matrix: every item bit-identical to item 0 (Saturating, heavy tier)
//   - a 2^60 (fp32) / 2^830 (fp64, past the squares' range) scaled copy, up and down: the same vectors bit for bit, W
//     scaled exactly (stedc's power-of-two scaling)
//   - info straddled on random input: max_sec_iter 1 gives 1, 50 gives 0
//   - J = NoEigenVectors (stedc<NoEigenVectors>): values against LAPACKE and W bit for bit the
//     vectors run's, through the same cases (n = 512, multiplicity 8 at batch 512, batch 1024
//     bit-identical, subnormal, NaN / inf, info straddle); its buffer_size against the stages
//   - multiplicity 8 at batch 512 (n 128, 160, 240), each item its own reflector pair: info 0 on
//     every item, values against the exact spectrum, residual and orthogonality over all 512
//   - a tridiagonal scaled into the subnormal range: the same vectors, W with one rounding
//   - an all-NaN and an all-inf item beside a finite one: no fault, info 1, the finite one accurate
//   - every case for float, double and their complex types; complex items carry complex data
//     (complex reflectors, Hermitian random entries, e = i |e| in the subnormal tridiagonal)
// Deliberate breaks, one per axis, each red on the 4090 (2026-12-03):
//   rescale with do_rescale = false              -> orthogonality (HardSpectra, Upper, Complex)
//   laed2's deflation tolerances x 1e-3          -> info 1 (HardSpectra, Upper, Complex), residual
//   no barrier after the leaves                  -> values, residual (HardSpectra), SaturatingBatch
//   every merge's roots but the first skipped    -> values, residual, orthogonality
//   ormqr skipped                                -> residual (every accuracy case)
// and (2026-12-03):
//   laed2's |t c s| pair test as a gap test       -> info 1 (SaturatingClusteredBatchConverges,
//                                                    GradedHermitianRunsAtN512 fp64), residual
//   stedc scales by the product with 2^-ilogb     -> SubnormalScaledTridiagonal (fp32 bits; fp64
//                                                    an illegal address)
//   stedc's sort_rank without the NaN order       -> NonFiniteInputReportsWithoutFaulting (an
//                                                    illegal address)
// and (2026-12-04):
//   the phase chain S left at 1                   -> every complex vectors case
//   the values-only step skips stedc              -> every ValuesOnly case, all four types
//   the values-only step ignores max_sec_iter     -> ValuesOnlyInfoStraddlesTheSecularCap
//   the values-only step sized as the vectors one -> ValuesOnlyBufferSizeIsItsStages, and an
//                                                    illegal address
#include <gtest/gtest.h>
#include <tests/test_utils.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <batchlas/device/lapack/syevd.hh>
#include <batchlas/verify/reference.hh>
#include <src/queue.hh>

using namespace batchlas;
using batchlas::verify::Check;
using test_utils::uval;

namespace {

namespace dv = batchlas::device;
constexpr int kNB = 32;
using Tier = dv::tier::Blocked<kNB>;
constexpr JobType kV = JobType::EigenVectors;
constexpr JobType kN = JobType::NoEigenVectors;
constexpr int kWInc = 2;
constexpr int kKinds = 4;

template <class T> using Re = typename dv::Arith<T>::real_t;
template <class T> constexpr bool kCplx = dv::Arith<T>::is_complex;
template <class T> bool same_bits(const T& a, const T& b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }
template <class T> T nan_v() { return T(std::numeric_limits<Re<T>>::quiet_NaN()); }

struct Dev {
    std::optional<Queue> ctx = test_utils::sycl_device_visible() ? std::optional<Queue>(std::in_place, Device::default_device()) : std::nullopt;
    sycl::queue& q() { return sycl_queue(*ctx); }
    // Shared USM: eigen_residual / orthogonality read the views on the host.
    template <class T> T* up(const std::vector<T>& h) {
        T* p = sycl::malloc_shared<T>(std::max<std::size_t>(h.size(), 1), q());
        if (!h.empty()) q().memcpy(p, h.data(), h.size() * sizeof(T)).wait();
        ptrs.push_back(p);
        return p;
    }
    template <class T> std::vector<T> down(const T* p, std::size_t n) {
        std::vector<T> h(n);
        if (n) q().memcpy(h.data(), p, n * sizeof(T)).wait();
        return h;
    }
    ~Dev() {
        if (ctx)
            for (void* p : ptrs) sycl::free(p, q());
    }
    std::vector<void*> ptrs;
};

// Matrix kind k of order n (column-major, ld n), in double: 0 graded (+-1e-6 .. 1e6), 1 a cluster
// 1 + k eps(T), 2 multiplicity 8, each H D H; 3 glued Wilkinson W21+ (d = |10 - i mod 21|, e = 1,
// glue 1e-7). seed varies H.
template <class T> std::vector<std::complex<double>> kind_matrix(int k, int n, std::uint64_t seed) {
    std::vector<std::complex<double>> a(std::size_t(n) * n, 0.0);
    if (k == 3) {
        for (int i = 0; i < n; ++i) {
            a[i + std::size_t(i) * n] = std::abs(10 - i % 21);
            if (i + 1 < n) a[i + 1 + std::size_t(i) * n] = a[i + std::size_t(i + 1) * n] = (i % 21 == 20) ? 1e-7 : 1.0;
        }
        return a;
    }
    const double eps = std::numeric_limits<Re<T>>::epsilon();
    std::vector<double> d(n);
    for (int i = 0; i < n; ++i) {
        if (k == 0) d[i] = (i % 2 ? -1.0 : 1.0) * std::pow(10.0, n > 1 ? -6.0 + 12.0 * i / (n - 1) : 0.0);
        else if (k == 1) d[i] = 1.0 + (i % 9 - 4) * eps;
        else d[i] = (i % 2 ? -1.0 : 1.0) * (1.0 + i / 8);
    }
    // H D H^H = D - (u (D u)^H + (D u) u^H) 2 / uu + u u^H 4 (u^H D u) / uu^2.
    std::vector<std::complex<double>> u(n), du(n);
    double uu = 0, udu = 0;
    for (int i = 0; i < n; ++i) {
        u[i] = kCplx<T> ? std::complex<double>(uval(seed * 7919 + 2 * i), uval(seed * 7919 + 2 * i + 1)) : uval(seed * 7919 + i);
        du[i] = d[i] * u[i];
        uu += std::norm(u[i]);
        udu += d[i] * std::norm(u[i]);
    }
    for (int c = 0; c < n; ++c)
        for (int r = 0; r < n; ++r) {
            std::complex<double> s = r == c ? d[r] : 0.0;
            s -= (u[r] * std::conj(du[c]) + du[r] * std::conj(u[c])) * (2.0 / uu);
            s += u[r] * std::conj(u[c]) * (4.0 * udu / (uu * uu));
            if (r == c) s = s.real();
            a[r + std::size_t(c) * n] = s;
        }
    return a;
}
// A random symmetric (complex T: Hermitian) matrix of T-representable entries in [-1, 1).
template <class T> std::vector<std::complex<double>> random_sym(int n, std::uint64_t seed) {
    std::vector<std::complex<double>> m(std::size_t(n) * n);
    for (int c = 0; c < n; ++c)
        for (int r = c; r < n; ++r) {
            const double im = kCplx<T> && r != c ? double(Re<T>(uval(seed * 1000003 + r * n + c + 7777777))) : 0.0;
            m[r + std::size_t(c) * n] = {double(Re<T>(uval(seed * 1000003 + r * n + c))), im};
            m[c + std::size_t(r) * n] = std::conj(m[r + std::size_t(c) * n]);
        }
    return m;
}
template <class T> T narrow(std::complex<double> x) {
    if constexpr (kCplx<T>) return T(Re<T>(x.real()), Re<T>(x.imag()));
    else return T(x.real());
}

// A batch on the device layout: item b at stride ld * n, UL's triangle holds data, the other
// triangle (and the pad rows) NaN.
template <class T> struct Batch {
    int n, ld, batch;
    std::vector<T> a;     // device layout
    std::vector<T> full;  // every item, both triangles, ld n
};
template <class T> Batch<T> make_batch(int n, int batch, Uplo ul, auto&& item) {
    Batch<T> B{n, n + 3, batch, std::vector<T>(std::size_t(n + 3) * n * batch, nan_v<T>()), std::vector<T>(std::size_t(n) * n * batch)};
    for (int b = 0; b < batch; ++b) {
        const std::vector<std::complex<double>> m = item(b);
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < n; ++r) {
                const T x = narrow<T>(m[r + std::size_t(c) * n]);
                B.full[std::size_t(b) * n * n + r + std::size_t(c) * n] = x;
                if (ul == Uplo::Upper ? r <= c : r >= c) B.a[std::size_t(b) * B.ld * n + r + std::size_t(c) * B.ld] = x;
            }
    }
    return B;
}

template <class T> struct Out {
    T* a;      // the vectors, device layout (shared)
    Re<T>* w;  // stride n * kWInc + 1, inc kWInc
    int sw;
    std::vector<int> info;
};

template <JobType J, Uplo UL, class T> class SyevdKernel;
template <JobType J, Uplo UL, class T> Out<T> run(Dev& dev, const Batch<T>& B, std::int32_t max_sec_iter = 50) {
    using R = dv::routine::syevd<J, UL>;
    using L = dv::launch<R, Tier, T>;
    const int n = B.n, ld = B.ld, batch = B.batch;
    Out<T> o{dev.up(B.a), nullptr, n * kWInc + 1, {}};
    o.w = dev.up(std::vector<Re<T>>(std::size_t(o.sw) * batch, std::numeric_limits<Re<T>>::quiet_NaN()));
    int* info = dev.up(std::vector<int>(batch, -7));
    const auto sz = L::buffer_size(n);
    // The global workspace poisoned with 1e30 (every byte pattern a real 1e30).
    std::byte* gws = reinterpret_cast<std::byte*>(dev.up(std::vector<Re<T>>(sz.global_bytes * batch / sizeof(Re<T>) + 1, Re<T>(1e30))));
    T* const a = o.a;
    Re<T>* const w = o.w;
    const int sw = o.sw;
    dv::SyevdOptions<Re<T>> opts;
    opts.max_sec_iter = max_sec_iter;
    dev.q().submit([&](sycl::handler& h) {
           auto slm = dv::local_workspace<L>(h, sz);
           h.parallel_for<SyevdKernel<J, UL, T>>(L::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(L::sg_size) {
               const auto ex = L::exec(it);
               const auto s = L::slot(it, batch);
               const int r = dv::syevd<J, UL, Tier>(ex, dv::mat(a + std::size_t(s.b) * ld * n, n, n, ld), dv::vec(w + std::size_t(s.b) * sw, n, kWInc),
                                                    L::workspace(it, slm, gws, sz), opts, s.live);
               if (s.live && ex.leader()) info[s.b] = r;
           });
       }).wait_and_throw();
    o.info = dev.down(info, batch);
    return o;
}

// Item b's eigenvalues (dense, n) from the strided W.
template <class T> std::vector<double> w_of(const Out<T>& o, int n, int b) {
    std::vector<double> w(n);
    for (int i = 0; i < n; ++i) w[i] = o.w[std::size_t(b) * o.sw + std::size_t(i) * kWInc];
    return w;
}

// Pads: A's rows n..ld and W's gaps still NaN; for Lower, the strict upper triangle is
// overwritten by the vectors, so only the pad rows are checked.
template <class T> int pads_touched(const Batch<T>& B, const Out<T>& o) {
    int k = 0;
    for (int b = 0; b < B.batch; ++b) {
        for (int c = 0; c < B.n; ++c)
            for (int r = B.n; r < B.ld; ++r) k += !same_bits(o.a[std::size_t(b) * B.ld * B.n + r + std::size_t(c) * B.ld], nan_v<T>());
        for (int i = 0; i < o.sw; ++i)
            if (i % kWInc != 0 || i / kWInc >= B.n) k += !std::isnan(o.w[std::size_t(b) * o.sw + i]);
    }
    return k;
}

// Values against LAPACKE (?syevd / ?heevd on the stored matrix, promoted), residual and
// orthogonality, for items.
template <class T> void expect_values(const Batch<T>& B, const Out<T>& o, const std::vector<int>& items, const std::string& tag) {
    const int n = B.n;
    using D = std::conditional_t<kCplx<T>, std::complex<double>, double>;
    for (int b : items) {
        const auto w = w_of(o, n, b);
        EXPECT_TRUE(std::is_sorted(w.begin(), w.end())) << tag << " item " << b;
        std::vector<D> a(std::size_t(n) * n);
        for (std::size_t x = 0; x < a.size(); ++x) a[x] = D(B.full[std::size_t(b) * n * n + x]);
        std::vector<double> ref;
        ASSERT_TRUE(batchlas::verify::eigenvalues(n, a, ref)) << tag << ": LAPACKE ?syevd failed";
        double err = 0, scale = 1e-300;
        for (int i = 0; i < n; ++i) {
            err = std::max(err, std::fabs(w[i] - ref[i]));
            scale = std::max(scale, std::fabs(ref[i]));
        }
        EXPECT_VERIFY(T, Check::values, n, err / scale) << tag << " item " << b;
    }
}
template <class T> void expect_accurate(Dev& dev, const Batch<T>& B, const Out<T>& o, const std::vector<int>& items, const std::string& tag) {
    using MV = MatrixView<T, MatrixFormat::Dense>;
    const int n = B.n;
    expect_values(B, o, items, tag);
    T* full = dev.up(B.full);
    const MV A0(full, n, n, n, n * n, B.batch);
    const MV V(o.a, n, n, B.ld, B.ld * n, B.batch);
    const VectorView<Re<T>> W(o.w, n, B.batch, kWInc, o.sw);
    EXPECT_VERIFY(T, Check::eigen_residual, n, MV::eigen_residual(*dev.ctx, A0, V, W, items)) << tag;
    EXPECT_VERIFY(T, Check::orthogonality, n, MV::orthogonality(*dev.ctx, V, items)) << tag;
}

template <JobType J, class T> void expect_job(Dev& dev, const Batch<T>& B, const Out<T>& o, const std::vector<int>& items, const std::string& tag) {
    if constexpr (J == kV) expect_accurate(dev, B, o, items, tag);
    else expect_values(B, o, items, tag);
}
// W of a values-only run bit for bit equal to W of the vectors run on the same batch: both are
// the one stedc tree, the values-only one with Z in its workspace.
template <class T> int w_differs(const Out<T>& a, const Out<T>& b, int n, int batch) {
    int d = 0;
    for (int it = 0; it < batch; ++it)
        for (int i = 0; i < n; ++i) d += !same_bits(a.w[std::size_t(it) * a.sw + i * kWInc], b.w[std::size_t(it) * b.sw + i * kWInc]);
    return d;
}

template <class T> class DeviceApiSyevd : public ::testing::Test {
protected:
    void SetUp() override {
        if (!dev.ctx) GTEST_SKIP() << "no SYCL device visible";
        if (test_utils::lacks_fp64<T>(dev.q().get_device())) GTEST_SKIP() << "device has no fp64";
        if (!batchlas::verify::have_reference) GTEST_SKIP() << "no LAPACKE reference in this build";
        bool fits = false;
        try {
            dv::with_tier<dv::routine::syevd<kV, Uplo::Lower>, T>(dev.q().get_device(), 1, [&](auto) { fits = true; });
        } catch (const batchlas::invalid_argument&) {
        }
        if (!fits) GTEST_SKIP() << "no syevd tier fits this device (work-group 256, sub-group 32)";
    }
    Dev dev;
};
using SyevdTypes = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(DeviceApiSyevd, SyevdTypes);
template <class T> class DeviceApiSyevdComplex : public DeviceApiSyevd<T> {};
using ComplexTypes = ::testing::Types<std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(DeviceApiSyevdComplex, ComplexTypes);

// One launch per n, item k of kind k; Lower storage.
// Values only also: W bit for bit the vectors run's.
template <JobType J, class T> void hard_spectra(Dev& dev, std::initializer_list<int> ns) {
    for (int n : ns) {
        const std::string tag = "n=" + std::to_string(n);
        const auto B = make_batch<T>(n, kKinds, Uplo::Lower, [&](int b) { return kind_matrix<T>(b, n, 3 + b); });
        const auto o = run<J, Uplo::Lower>(dev, B);
        for (int b = 0; b < kKinds; ++b) EXPECT_EQ(o.info[b], 0) << tag << " kind " << b;
        EXPECT_EQ(pads_touched(B, o), 0) << tag;
        expect_job<J>(dev, B, o, {0, 1, 2, 3}, tag);
        if constexpr (J == kN) EXPECT_EQ(w_differs(o, run<kV, Uplo::Lower>(dev, B), n, kKinds), 0) << tag << ": values only against vectors";
    }
}
TYPED_TEST(DeviceApiSyevd, HardSpectraAgainstLapacke) { hard_spectra<kV, TypeParam>(this->dev, {1, 2, 31, 32, 33, 63, 65, 320}); }
TYPED_TEST(DeviceApiSyevd, ValuesOnlyHardSpectraAgainstLapacke) { hard_spectra<kN, TypeParam>(this->dev, {1, 2, 31, 32, 33, 63, 65, 320}); }
// The ceiling launch: n = 512 needs the most workspace and the deepest tree here (heavy tier).
TYPED_TEST(DeviceApiSyevd, HardSpectraGradedHermitianRunsAtN512) { hard_spectra<kV, TypeParam>(this->dev, {511, 512}); }
TYPED_TEST(DeviceApiSyevd, ValuesOnlyHardSpectraGradedHermitianRunsAtN512) { hard_spectra<kN, TypeParam>(this->dev, {511, 512}); }

// n / 8 distinct integers around 0, each of multiplicity 8 (a fullerene-like spectrum), as H2 H1
// D H1 H2 with the item's own reflector pair. Exact clusters split over the leaves: the merges
// meet poles a few ulps apart with weights orders of magnitude apart.
std::vector<double> clustered_spectrum(int n) {
    std::vector<double> d(n);
    for (int i = 0; i < n; ++i) d[i] = double(i % std::max(1, n / 8)) - double(n / 16);
    return d;
}
template <class T> std::vector<std::complex<double>> clustered_matrix(int n, std::uint64_t seed) {
    using C = std::complex<double>;
    const auto d = clustered_spectrum(n);
    std::vector<C> m(std::size_t(n) * n, 0.0), u(n), mu(n);
    for (int i = 0; i < n; ++i) m[i + std::size_t(i) * n] = d[i];
    for (int h = 0; h < 2; ++h) {  // M <- H M H, H = I - 2 u u^H / u^H u (complex u for complex T)
        double uu = 0, umu = 0;
        for (int i = 0; i < n; ++i) {
            u[i] = C(uval(seed * 7919 + 2 * i + h), kCplx<T> ? uval(seed * 7919 + 2 * i + h + 4999999) : 0.0);
            uu += std::norm(u[i]);
        }
        for (int r = 0; r < n; ++r) {
            mu[r] = 0;
            for (int c = 0; c < n; ++c) mu[r] += m[r + std::size_t(c) * n] * u[c];
            umu += (std::conj(u[r]) * mu[r]).real();
        }
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < n; ++r)
                m[r + std::size_t(c) * n] += (4.0 * umu / uu * u[r] * std::conj(u[c]) - 2.0 * (u[r] * std::conj(mu[c]) + mu[r] * std::conj(u[c]))) / uu;
    }
    for (int i = 0; i < n; ++i) m[i + std::size_t(i) * n] = m[i + std::size_t(i) * n].real();
    return m;
}

// 512 such items per n, info 0 on every one (the merges once stalled at info 1 on 0.2-3% of
// them), the values against the exact spectrum, residual and orthogonality over the whole batch.
template <JobType J, class T> void clustered_batch() {
    using MV = MatrixView<T, MatrixFormat::Dense>;
    constexpr int kBatch = 512;
    for (int n : {128, 160, 240}) {
        Dev dev;
        const std::string tag = "clustered n=" + std::to_string(n);
        const auto B = make_batch<T>(n, kBatch, Uplo::Lower, [&](int b) { return clustered_matrix<T>(n, 1000 + b); });
        const auto o = run<J, Uplo::Lower>(dev, B);
        int bad_info = 0;
        for (int b = 0; b < kBatch; ++b) bad_info += o.info[b] != 0;
        EXPECT_EQ(bad_info, 0) << tag;
        auto ref = clustered_spectrum(n);
        std::sort(ref.begin(), ref.end());
        double err = 0;
        for (int b = 0; b < kBatch; ++b) {
            const auto w = w_of(o, n, b);
            for (int i = 0; i < n; ++i) err = std::max(err, std::fabs(w[i] - ref[i]));
        }
        EXPECT_VERIFY(T, Check::values, n, err / std::max(std::fabs(ref.front()), std::fabs(ref.back()))) << tag;
        if constexpr (J == kN) continue;
        T* full = dev.up(B.full);
        const MV A0(full, n, n, n, n * n, kBatch);
        const MV V(o.a, n, n, B.ld, B.ld * n, kBatch);
        const VectorView<Re<T>> W(o.w, n, kBatch, kWInc, o.sw);
        std::vector<int> every(kBatch);
        std::iota(every.begin(), every.end(), 0);
        EXPECT_VERIFY(T, Check::eigen_residual, n, MV::eigen_residual(*dev.ctx, A0, V, W, every)) << tag;
        EXPECT_VERIFY(T, Check::orthogonality, n, MV::orthogonality(*dev.ctx, V, every)) << tag;
    }
}
TYPED_TEST(DeviceApiSyevd, SaturatingClusteredBatchConverges) { clustered_batch<kV, TypeParam>(); }
TYPED_TEST(DeviceApiSyevd, SaturatingClusteredValuesOnlyConverges) { clustered_batch<kN, TypeParam>(); }

TYPED_TEST(DeviceApiSyevd, UpperIgnoresThePoisonedLowerTriangle) {
    using T = TypeParam;
    for (int n : {33, 65}) {
        const auto B = make_batch<T>(n, kKinds, Uplo::Upper, [&](int b) { return kind_matrix<T>(b, n, 5 + b); });
        const auto o = run<kV, Uplo::Upper>(this->dev, B);
        for (int b = 0; b < kKinds; ++b) EXPECT_EQ(o.info[b], 0) << "n=" << n;
        EXPECT_EQ(pads_touched(B, o), 0) << "n=" << n;
        expect_accurate(this->dev, B, o, {0, 1, 2, 3}, "upper n=" + std::to_string(n));
    }
}

// Values only compares sytrd's reflectors left in A as well.
template <JobType J, class T> void saturating_batch(Dev& dev) {
    constexpr int kBatch = 1024;
    for (int n : {33, 65}) {
        const auto B = make_batch<T>(n, kBatch, Uplo::Lower, [&](int) { return kind_matrix<T>(0, n, 11); });
        const auto o = run<J, Uplo::Lower>(dev, B);
        const std::size_t per_a = std::size_t(B.ld) * n;
        int diff = 0, bad_info = 0;
        for (int b = 1; b < kBatch; ++b) {
            bad_info += o.info[b] != 0;
            for (std::size_t x = 0; x < per_a; ++x) diff += !same_bits(o.a[b * per_a + x], o.a[x]);
            for (int i = 0; i < o.sw; ++i) diff += !same_bits(o.w[std::size_t(b) * o.sw + i], o.w[i]);
        }
        EXPECT_EQ(diff, 0) << "n=" << n;
        EXPECT_EQ(bad_info + (o.info[0] != 0), 0) << "n=" << n;
        expect_job<J>(dev, B, o, {0, kBatch - 1}, "saturating n=" + std::to_string(n));
    }
}
TYPED_TEST(DeviceApiSyevd, SaturatingBatchIsBitIdentical) { saturating_batch<kV, TypeParam>(this->dev); }
TYPED_TEST(DeviceApiSyevd, SaturatingValuesOnlyBatchIsBitIdentical) { saturating_batch<kN, TypeParam>(this->dev); }

// Items: A, 2^k A, 2^-k A (k = 60 fp32, 830 fp64; random symmetric, no underflow on the way).
TYPED_TEST(DeviceApiSyevd, PowerOfTwoScaledCopyGivesTheSameVectors) {
    using T = TypeParam;
    const int k = std::is_same_v<Re<T>, float> ? 60 : 830;
    for (int n : {33, 65}) {
        const auto m = random_sym<T>(n, 977 + n);
        const double f[3] = {1.0, std::ldexp(1.0, k), std::ldexp(1.0, -k)};
        const auto B = make_batch<T>(n, 3, Uplo::Lower, [&](int b) {
            auto s = m;
            for (auto& x : s) x *= f[b];
            return s;
        });
        const auto o = run<kV, Uplo::Lower>(this->dev, B);
        const std::size_t per_a = std::size_t(B.ld) * n;
        for (int b = 1; b < 3; ++b) {
            EXPECT_EQ(o.info[b], 0);
            int diff = 0;
            for (std::size_t x = 0; x < per_a; ++x) diff += !same_bits(o.a[b * per_a + x], o.a[x]);
            for (int i = 0; i < n; ++i) diff += !same_bits(T(o.w[std::size_t(b) * o.sw + i * kWInc]), T(std::ldexp(o.w[i * kWInc], b == 1 ? k : -k)));
            EXPECT_EQ(diff, 0) << "n=" << n << " scale 2^" << (b == 1 ? k : -k);
        }
        expect_accurate(this->dev, B, o, {0}, "scaled n=" + std::to_string(n));
    }
}

// W21+ with a 2^-6 glue, already tridiagonal (real T: tau = 0; every entry exact), and its copy scaled
// into the subnormal range (largest entry 10 * 2^-k, k = 140 fp32, 1060 fp64): the same vectors
// bit for bit and W scaled with one rounding. stedc's 2^-ilogb(max) overflows there.
template <JobType J, class T> void subnormal_copy(Dev& dev) {
    const int k = std::is_same_v<Re<T>, float> ? 140 : 1060;
    for (int n : {33, 65}) {
        const auto B = make_batch<T>(n, 2, Uplo::Lower, [&](int b) {
            std::vector<std::complex<double>> a(std::size_t(n) * n, 0.0);
            const std::complex<double> ph = kCplx<T> ? std::complex<double>(0.0, 1.0) : 1.0;  // complex T: e = i |e|
            for (int i = 0; i < n; ++i) {
                a[i + std::size_t(i) * n] = std::ldexp(double(std::abs(10 - i % 21)), b ? -k : 0);
                if (i + 1 < n) {
                    a[i + 1 + std::size_t(i) * n] = ph * std::ldexp(i % 21 == 20 ? 0x1p-6 : 1.0, b ? -k : 0);
                    a[i + std::size_t(i + 1) * n] = std::conj(a[i + 1 + std::size_t(i) * n]);
                }
            }
            return a;
        });
        const auto o = run<J, Uplo::Lower>(dev, B);
        EXPECT_EQ(o.info[0], 0) << "n=" << n;
        EXPECT_EQ(o.info[1], 0) << "n=" << n;
        const std::size_t per_a = std::size_t(B.ld) * n;
        int diff = 0;
        if constexpr (J == kV)
            for (std::size_t x = 0; x < per_a; ++x) diff += !same_bits(o.a[per_a + x], o.a[x]);
        for (int i = 0; i < n; ++i) diff += !same_bits(T(o.w[std::size_t(o.sw) + i * kWInc]), T(std::ldexp(o.w[i * kWInc], -k)));
        EXPECT_EQ(diff, 0) << "n=" << n << " scale 2^-" << k;
        expect_job<J>(dev, B, o, {0}, "subnormal n=" + std::to_string(n));
    }
}
TYPED_TEST(DeviceApiSyevd, SubnormalScaledTridiagonalGivesTheSameVectors) { subnormal_copy<kV, TypeParam>(this->dev); }
TYPED_TEST(DeviceApiSyevd, ValuesOnlySubnormalScaledTridiagonal) { subnormal_copy<kN, TypeParam>(this->dev); }

// Every entry NaN (item 1) or +inf (item 2) beside a graded item 0, on the 1e30-poisoned workspace:
// no fault, info 1 on the non-finite items, item 0 accurate. stedc's rank once collided on NaN
// and gathered columns through unwritten (poisoned) workspace indices.
template <JobType J, class T> void non_finite(Dev& dev) {
    for (int n : {33, 320}) {
        const auto B = make_batch<T>(n, 3, Uplo::Lower, [&](int b) {
            if (b == 0) return kind_matrix<T>(0, n, 31);
            const double v = b == 1 ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
            return std::vector<std::complex<double>>(std::size_t(n) * n, std::complex<double>(v, kCplx<T> ? v : 0.0));
        });
        const auto o = run<J, Uplo::Lower>(dev, B);
        EXPECT_EQ(o.info[0], 0) << "n=" << n;
        EXPECT_EQ(o.info[1], 1) << "n=" << n << " NaN";
        EXPECT_EQ(o.info[2], 1) << "n=" << n << " inf";
        EXPECT_EQ(pads_touched(B, o), 0) << "n=" << n;
        expect_job<J>(dev, B, o, {0}, "non-finite neighbours n=" + std::to_string(n));
    }
}
TYPED_TEST(DeviceApiSyevd, NonFiniteInputReportsWithoutFaulting) { non_finite<kV, TypeParam>(this->dev); }
TYPED_TEST(DeviceApiSyevd, ValuesOnlyNonFiniteInputReportsWithoutFaulting) { non_finite<kN, TypeParam>(this->dev); }

template <JobType J, class T> void info_straddle(Dev& dev) {
    const int n = 65;
    // Random input: no item deflates so far that every root is exact in one step.
    const auto B = make_batch<T>(n, 3, Uplo::Lower, [&](int b) { return random_sym<T>(n, 17 + b); });
    const auto lo = run<J, Uplo::Lower>(dev, B, 1);
    const auto hi = run<J, Uplo::Lower>(dev, B, 50);
    for (int b = 0; b < 3; ++b) {
        EXPECT_EQ(lo.info[b], 1) << "max_sec_iter 1, item " << b;
        EXPECT_EQ(hi.info[b], 0) << "max_sec_iter 50, item " << b;
    }
}

TYPED_TEST(DeviceApiSyevd, InfoStraddlesTheSecularCap) { info_straddle<kV, TypeParam>(this->dev); }
TYPED_TEST(DeviceApiSyevd, ValuesOnlyInfoStraddlesTheSecularCap) { info_straddle<kN, TypeParam>(this->dev); }

TYPED_TEST(DeviceApiSyevdComplex, HermitianBothTriangles) {
    using T = TypeParam;
    for (int n : {33, 65}) {
        const auto lo = make_batch<T>(n, 3, Uplo::Lower, [&](int b) { return kind_matrix<T>(b, n, 29 + b); });
        const auto up = make_batch<T>(n, 3, Uplo::Upper, [&](int b) { return kind_matrix<T>(b, n, 29 + b); });
        const auto ol = run<kV, Uplo::Lower>(this->dev, lo);
        const auto ou = run<kV, Uplo::Upper>(this->dev, up);
        for (int b = 0; b < 3; ++b) EXPECT_EQ(ol.info[b] + ou.info[b], 0) << "n=" << n;
        EXPECT_EQ(pads_touched(lo, ol) + pads_touched(up, ou), 0) << "n=" << n;
        expect_accurate(this->dev, lo, ol, {0, 1, 2}, "lower n=" + std::to_string(n));
        expect_accurate(this->dev, up, ou, {0, 1, 2}, "upper n=" + std::to_string(n));
    }
}

// The values-only workspace from its stages, each slot 16-byte aligned: d, e, tau (T), the real
// tridiagonal (complex T), the ranks, then one slice for the larger of sytrd's and stedc's.
// stedc<NoEigenVectors>: 8 n-vectors of reals, 11 of ints (one n + 1 long), Q', its scratch and
// its own Z (n^2 reals each).
template <class T> void expect_values_only_size(int n) {
    const auto r16 = [](std::size_t b) { return (b + 15) / 16 * 16; };
    const std::size_t un = n, um = n > 1 ? un - 1 : 1, nn = un * un, S = sizeof(T), R = sizeof(Re<T>), I = sizeof(std::int32_t);
    const std::size_t stedc_g = 8 * r16(un * R) + 10 * r16(un * I) + r16((un + 1) * I) + 3 * r16(nn * R);
    const auto st = dv::buffer_size<dv::routine::stedc<kN>, dv::tier::Blocked<1>, Re<T>>(n);
    EXPECT_EQ(st.global_bytes, stedc_g) << n;
    const auto tr = dv::buffer_size<dv::routine::sytrd<Uplo::Lower>, Tier, T>(n);
    const std::size_t g = r16(un * S) + 2 * r16(um * S) + (kCplx<T> ? r16(un * R) + r16(um * R) : 0) + r16(un * I) + r16(std::max(tr.global_bytes, stedc_g));
    const auto s = dv::buffer_size<dv::routine::syevd<kN, Uplo::Lower>, Tier, T>(n);
    EXPECT_EQ(s.global_bytes, g) << n;
    EXPECT_EQ(s.local_bytes, std::max(tr.local_bytes, st.local_bytes)) << n;
}

TEST(DeviceApiSyevdTier, ValuesOnlyBufferSizeIsItsStages) {
    for (int n : {1, 2, 33, 320, 512, 1000}) {
        expect_values_only_size<float>(n);
        expect_values_only_size<double>(n);
        expect_values_only_size<std::complex<float>>(n);
        expect_values_only_size<std::complex<double>>(n);
    }
}

TEST(DeviceApiSyevdTier, WithTierAndBufferSize) {
    using T = double;
    using R = dv::routine::syevd<kV, Uplo::Lower>;
    for (int n : {1, 33, 320, 1000}) {
        const auto s = dv::buffer_size<R, Tier, T>(n);
        const auto q = dv::buffer_size<dv::routine::stedc<kV>, dv::tier::Blocked<1>, T>(n);
        const auto sv = dv::buffer_size<dv::routine::syev<kV, Uplo::Lower>, Tier, T>(n);
        // d, e, tau, Z, rank, then at least stedc's slice.
        EXPECT_GE(s.global_bytes, std::size_t(n) * n * sizeof(T) + q.global_bytes) << n;
        EXPECT_GE(s.local_bytes, q.local_bytes) << n;
        EXPECT_GE(s.global_bytes, sv.global_bytes) << n;
    }
    static_assert(std::is_same_v<dv::resolve_tier_t<R, T, dv::tier::upto<1 << 20>>, Tier>);
    Dev dev;
    if (!dev.ctx) GTEST_SKIP() << "no SYCL device visible";
    try {
        dv::with_tier<R, T>(dev.q().get_device(), 0, [](auto) {});
        ADD_FAILURE() << "with_tier admitted n = 0";
    } catch (const batchlas::invalid_argument& ex) {
        EXPECT_NE(std::string(ex.what()).find("syevd: no device tier admits n=0"), std::string::npos) << ex.what();
    }
}

}  // namespace
