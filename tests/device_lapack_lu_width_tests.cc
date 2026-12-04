// SPDX-License-Identifier: MIT
// device_lapack_lu_width_tests: getrf, getrs and gesv in tier::Blocked<32, l3::cfg::ForWidth<T, W>>
// at W in {32, 64, 128, 256} for float, double, complex<float> and complex<double>, one matrix
// per WorkGroup<W>, from a user-style kernel, against a
// long-double ?GETF2 oracle. A TU of its own so device_lapack_lu_tests keeps its compile time and
// its SASS (scripts/sass_parity.sh --identical against main).
// Guards (agent-guide section 8): n straddling NB = 32 and the tiles (1, 31|32|33, 64|65, 129);
// ld = rows + 3 and a batch stride past ld * cols, the pads poisoned with a large finite value
// that must survive; row-permuted inputs whose pivots the oracle fixes with a 4x margin; complex
// data with nonzero imaginary parts; NoTrans, Trans, ConjTrans; a dead slot (live = false) whose
// A, pivots, B and info keep their input bytes; 1024 items at every W, each bit-identical to item
// 0 (cross-sub-group SLM races), which runs the complex 16-wide tiles (16 x 16, 32 x 16) past
// their edges; ForWidth<T, 256> is the default tier's configuration, and buffer_size holds
// the preset's own stage at every W. getrs's tile switch: nrhs 16 (narrow tile for FP64), 17
// (wide) and 1, and the table of where it narrows.
#include <tests/device_core_common.hh>

#include <batchlas/device/lapack/gesv.hh>
#include <batchlas/device/lapack/getrf.hh>
#include <batchlas/device/lapack/getrs.hh>
#include <batchlas/verify/tolerance.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace device_core_test;
using batchlas::Transpose;
using batchlas::verify::Check;
namespace dv = batchlas::device;

namespace {

template <class T, int W> using TierW = dv::tier::Blocked<32, dv::l3::cfg::ForWidth<T, W>>;
constexpr int kNs[] = {1, 31, 32, 33, 64, 65, 129};
constexpr int kItems = 4, kDead = 2;  // the quick launches: item kDead runs live = false
constexpr int kSaturating = 1024, kSatN = 65;
// getrs's tile switch: nrhs <= 16 on the narrow tile, 17 on the wide one, 1 the emptiest tile.
constexpr int kNrhsNarrow = dv::detail::getrs_narrow_nrhs, kNrhsWide = kNrhsNarrow + 1;
constexpr Transpose kNT = Transpose::NoTrans, kTr = Transpose::Trans, kCT = Transpose::ConjTrans;
constexpr std::int32_t kPivPoison = -7, kInfoPoison = -12345;

template <class Scalar> Scalar poison() { return Scalar(real_of<Scalar>(1234.5)); }
template <class Scalar> LD<Scalar> cj(LD<Scalar> v) {
    if constexpr (is_cplx<Scalar>) return std::conj(v);
    else return v;
}
template <class Scalar> long double cabs1(LD<Scalar> v) {
    if constexpr (is_cplx<Scalar>) return std::fabs(v.real()) + std::fabs(v.imag());
    else return std::fabs(v);
}
template <class Scalar> long double sq(LD<Scalar> v) { return std::norm(std::complex<long double>(v)); }

// items copies of one rows x cols matrix, ld = rows + 3, stride = ld * cols + 5; poison outside.
template <class Scalar> struct Batch {
    int rows, cols, ld, items;
    std::size_t stride;
    std::vector<Scalar> h;
    Batch(int r, int c, int n_items, const std::vector<Scalar>& m)
        : rows(r), cols(c), ld(r + 3), items(n_items), stride(std::size_t(r + 3) * c + 5), h(stride * n_items, poison<Scalar>()) {
        for (int q = 0; q < items; ++q)
            for (int j = 0; j < cols; ++j)
                for (int i = 0; i < rows; ++i) h[off(q, i, j)] = m[i + std::size_t(j) * rows];
    }
    std::size_t off(int q, int i, int j) const { return std::size_t(q) * stride + i + std::size_t(j) * ld; }
    LD<Scalar> w(int q, int i, int j) const { return LD<Scalar>(h[off(q, i, j)]); }
    bool inside(std::size_t e) const {
        const std::size_t r = e % stride;
        return r < std::size_t(ld) * cols && int(r % ld) < rows;
    }
};

// A = P0 L0 U0 as device_lapack_lu_tests builds it: |L0| <= 0.17 off a unit diagonal, |U0(j, j)|
// >= 1, U0's off-diagonal scaled by min(1, 2 / sqrt(n)); P0 a seeded row permutation.
template <class Scalar> std::vector<Scalar> lu_input(int n, std::uint64_t seed) {
    using R = real_of<Scalar>;
    std::vector<LD<Scalar>> L(std::size_t(n) * n, LD<Scalar>(0)), U(std::size_t(n) * n, LD<Scalar>(0));
    const long double us = std::min(1.0L, 2.0L / std::sqrt(static_cast<long double>(n)));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j)
            L[i + std::size_t(j) * n] = i == j ? LD<Scalar>(1) : LD<Scalar>(val<Scalar>(seed + 7u * i + 1000u * j)) * (long double)0.17;
    for (int j = 0; j < n; ++j)
        for (int c = j; c < n; ++c) {
            LD<Scalar> u = LD<Scalar>(val<Scalar>(seed + 99991u + 13u * j + 1777u * c));
            if (c == j) u = LD<Scalar>(Scalar(R(1.5) + R(0.5) * uval<R>(seed + 31u * j))) + u * (long double)0.1;
            else u *= us;
            U[j + std::size_t(c) * n] = u;
        }
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    for (int i = n - 1; i > 0; --i) std::swap(perm[i], perm[mix(seed + 555u + i) % std::uint64_t(i + 1)]);
    std::vector<Scalar> a(std::size_t(n) * n);
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < n; ++c) {
            LD<Scalar> s = 0;
            for (int j = 0; j < n; ++j) s += L[i + std::size_t(j) * n] * U[j + std::size_t(c) * n];
            a[perm[i] + std::size_t(c) * n] = static_cast<Scalar>(s);
        }
    return a;
}

// LAPACK ?GETF2 in long double, cabs1 metric: the 1-based pivots and info.
template <class Scalar> std::pair<std::vector<std::int32_t>, int> oracle(const Batch<Scalar>& A0) {
    const int n = A0.rows;
    std::vector<LD<Scalar>> a(std::size_t(n) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) a[i + std::size_t(j) * n] = A0.w(0, i, j);
    auto at = [&](int i, int j) -> LD<Scalar>& { return a[i + std::size_t(j) * n]; };
    std::vector<std::int32_t> ipiv(n, 0);
    int info = 0;
    for (int k = 0; k < n; ++k) {
        int p = k;
        long double best = -1;
        for (int i = k; i < n; ++i)
            if (cabs1<Scalar>(at(i, k)) > best) best = cabs1<Scalar>(at(i, k)), p = i;
        ipiv[k] = p + 1;
        for (int c = 0; c < n; ++c) std::swap(at(k, c), at(p, c));
        const LD<Scalar> dk = at(k, k);
        if (dk == LD<Scalar>(0)) {
            if (info == 0) info = k + 1;
            continue;
        }
        for (int i = k + 1; i < n; ++i) at(i, k) /= dk;
        for (int j = k + 1; j < n; ++j)
            for (int i = k + 1; i < n; ++i) at(i, j) -= at(i, k) * at(k, j);
    }
    return {ipiv, info};
}

template <class Scalar> long double fro2(const Batch<Scalar>& a) {
    long double s = 0;
    for (int j = 0; j < a.cols; ++j)
        for (int i = 0; i < a.rows; ++i) s += sq<Scalar>(a.w(0, i, j));
    return s;
}
// ||P A - L U||_F / ||A||_F of item 0.
template <class Scalar> double factor_residual(const Batch<Scalar>& A0, const Batch<Scalar>& F, const std::vector<std::int32_t>& piv) {
    const int n = A0.rows;
    std::vector<LD<Scalar>> pa(std::size_t(n) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) pa[i + std::size_t(j) * n] = A0.w(0, i, j);
    for (int k = 0; k < n; ++k) {
        const int p = piv[k] - 1;
        if (p < k || p >= n) return std::numeric_limits<double>::quiet_NaN();
        for (int j = 0; j < n; ++j) std::swap(pa[k + std::size_t(j) * n], pa[p + std::size_t(j) * n]);
    }
    long double num = 0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            LD<Scalar> s = 0;
            for (int k = 0; k <= std::min(i, j); ++k) s += (k == i ? LD<Scalar>(1) : F.w(0, i, k)) * F.w(0, k, j);
            num += sq<Scalar>(pa[i + std::size_t(j) * n] - s);
        }
    return static_cast<double>(std::sqrt(num / fro2(A0)));
}
// ||op(A) X - B||_F / (||A||_F ||X||_F) of item 0.
template <class Scalar> double solve_residual(const Batch<Scalar>& A0, const Batch<Scalar>& X, const Batch<Scalar>& B0, Transpose tr) {
    const int n = A0.rows;
    long double num = 0;
    for (int c = 0; c < B0.cols; ++c)
        for (int i = 0; i < n; ++i) {
            LD<Scalar> s = -B0.w(0, i, c);
            for (int k = 0; k < n; ++k) {
                const LD<Scalar> a = tr == kNT ? A0.w(0, i, k) : tr == kTr ? A0.w(0, k, i) : cj<Scalar>(A0.w(0, k, i));
                s += a * X.w(0, k, c);
            }
            num += sq<Scalar>(s);
        }
    return static_cast<double>(std::sqrt(num / (fro2(A0) * fro2(X))));
}

// Items other than 0 and `dead` whose bytes, pads included, differ from item 0's.
template <class V> int differ_from_first(const std::vector<V>& v, std::size_t per, int dead) {
    int bad = 0;
    for (std::size_t q = 1; q < v.size() / per; ++q)
        if (int(q) != dead) bad += std::memcmp(v.data() + q * per, v.data(), sizeof(V) * per) != 0;
    return bad;
}
// Elements of item `dead` that changed, and elements outside the matrices that lost their poison.
template <class V> int dead_changed(const std::vector<V>& before, const std::vector<V>& after, std::size_t per, int dead) {
    if (dead < 0) return 0;
    return std::memcmp(before.data() + std::size_t(dead) * per, after.data() + std::size_t(dead) * per, sizeof(V) * per) != 0;
}
template <class Scalar> int pads_changed(const Batch<Scalar>& before, const std::vector<Scalar>& after) {
    int bad = 0;
    for (std::size_t e = 0; e < after.size(); ++e) bad += !before.inside(e) && !same_bits(before.h[e], after[e]);
    return bad;
}

// The user's kernel for tier Tr of routine R: items work-groups of tier_info::wg_size items at
// sub-group 32, the tier's local bytes, f(ex, b, workspace).
template <class R, class Tr, class Scalar, class F> void launch(Dev& d, int items, int n, F f) {
    using I = dv::tier_info<R, Tr, Scalar>;
    constexpr int WG = I::wg_size;
    const dv::WorkspaceSize ws = I::buffer_size(n);
    d.q().submit([&](sycl::handler& h) {
         sycl::local_accessor<std::byte, 1> lm(sycl::range<1>(std::max<std::size_t>(ws.local_bytes, 16)), h);
         h.parallel_for(sycl::nd_range<1>(std::size_t(items) * WG, WG), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(32) {
             const dv::WorkGroup<WG, 32> ex{it};
             const int b = static_cast<int>(it.get_group_linear_id());
             f(ex, b, dv::Workspace{lm.template get_multi_ptr<sycl::access::decorated::yes>(), nullptr});
         });
     }).wait_and_throw();
}

template <class Scalar> struct DevBatch {
    Scalar* p;
    int rows, cols, ld;
    std::size_t stride;
    auto mat(int q) const { return dv::mat_wide(p + std::ptrdiff_t(q) * std::ptrdiff_t(stride), rows, cols, ld); }
};
template <class Scalar> DevBatch<Scalar> to_dev(Dev& d, const Batch<Scalar>& b) { return {d.up(b.h), b.rows, b.cols, b.ld, b.stride}; }

template <class Tr, class Scalar> void dev_getrf(Dev& d, const DevBatch<Scalar>& a, int items, std::int32_t* piv, std::int32_t* info, int dead) {
    const int n = a.cols;
    launch<dv::routine::getrf, Tr, Scalar>(d, items, n, [=](const auto& ex, int b, const dv::Workspace& w) {
        const int r = dv::getrf<Tr>(ex, a.mat(b), dv::vec(piv + std::ptrdiff_t(b) * n, n), w, b != dead);
        if (b != dead && ex.leader()) info[b] = r;
    });
}
template <Transpose TR, class Tr, class Scalar>
void dev_getrs(Dev& d, const DevBatch<Scalar>& a, const DevBatch<Scalar>& x, int items, const std::int32_t* piv, int dead) {
    const int n = a.cols;
    launch<dv::routine::getrs<TR>, Tr, Scalar>(d, items, n, [=](const auto& ex, int b, const dv::Workspace& w) {
        (void)dv::getrs<TR, Tr>(ex, a.mat(b), dv::vec(piv + std::ptrdiff_t(b) * n, n), x.mat(b), w, b != dead);
    });
}
template <class Tr, class Scalar>
void dev_gesv(Dev& d, const DevBatch<Scalar>& a, const DevBatch<Scalar>& x, int items, std::int32_t* piv, std::int32_t* info, int dead) {
    const int n = a.cols;
    launch<dv::routine::gesv, Tr, Scalar>(d, items, n, [=](const auto& ex, int b, const dv::Workspace& w) {
        const int r = dv::gesv<Tr>(ex, a.mat(b), dv::vec(piv + std::ptrdiff_t(b) * n, n), x.mat(b), w, b != dead);
        if (b != dead && ex.leader()) info[b] = r;
    });
}

// One order n at width W: getrf, getrs (N, T, C) on its factor, gesv; item 0 against the oracle,
// every live item bit-identical to item 0, the dead item and the pads untouched.
template <class T, int W> void run_width(Dev& d, int n, int items, int dead, int nrhs) {
    using Tr = TierW<T, W>;
    static_assert(dv::tier_info<dv::routine::getrf, Tr, T>::wg_size == W);
    const std::string what = "W=" + std::to_string(W) + " n=" + std::to_string(n) + " items=" + std::to_string(items) + " nrhs=" + std::to_string(nrhs);
    const Batch<T> A0(n, n, items, lu_input<T>(n, 0x5100u + n));
    const Batch<T> B0(n, nrhs, items, vals<T>(std::size_t(n) * nrhs, 0x5200u + n + 97u * nrhs));
    const auto [opiv, oinfo] = oracle(A0);
    const std::size_t np = std::size_t(n) * items;
    const std::vector<std::int32_t> piv0(np, kPivPoison), info0(items, kInfoPoison);

    const auto a = to_dev(d, A0);
    std::int32_t* piv = d.up(piv0);
    std::int32_t* info = d.up(info0);
    dev_getrf<Tr>(d, a, items, piv, info, dead);
    const auto F = d.down(a.p, A0.h.size());
    const auto P = d.down(piv, np);
    const auto I = d.down(info, items);
    EXPECT_EQ(differ_from_first(F, A0.stride, dead) + differ_from_first(P, n, dead) + differ_from_first(I, 1, dead), 0) << what << " getrf";
    EXPECT_EQ(dead_changed(A0.h, F, A0.stride, dead) + dead_changed(piv0, P, n, dead) + dead_changed(info0, I, 1, dead), 0) << what << " getrf dead";
    EXPECT_EQ(pads_changed(A0, F), 0) << what << " getrf";
    EXPECT_EQ(std::vector<std::int32_t>(P.begin(), P.begin() + n), opiv) << what << " getrf pivots";
    EXPECT_EQ(I[0], oinfo) << what;
    Batch<T> Fb = A0;
    Fb.h = F;
    EXPECT_VERIFY(T, Check::factorization, n, factor_residual(A0, Fb, opiv)) << what;

    auto solve = [&]<Transpose TR>() {
        const auto x = to_dev(d, B0);
        dev_getrs<TR, Tr>(d, a, x, items, piv, dead);
        Batch<T> X = B0;
        X.h = d.down(x.p, B0.h.size());
        const std::string w2 = what + " getrs tr=" + std::to_string(int(TR));
        EXPECT_EQ(differ_from_first(X.h, B0.stride, dead), 0) << w2;
        EXPECT_EQ(dead_changed(B0.h, X.h, B0.stride, dead) + pads_changed(B0, X.h), 0) << w2;
        EXPECT_VERIFY(T, Check::solve, n, solve_residual(A0, X, B0, TR)) << w2;
    };
    solve.template operator()<kNT>();
    solve.template operator()<kTr>();
    solve.template operator()<kCT>();

    const auto ag = to_dev(d, A0), xg = to_dev(d, B0);
    std::int32_t* pivg = d.up(piv0);
    std::int32_t* infog = d.up(info0);
    dev_gesv<Tr>(d, ag, xg, items, pivg, infog, dead);
    const auto FG = d.down(ag.p, A0.h.size());
    Batch<T> X = B0;
    X.h = d.down(xg.p, B0.h.size());
    // gesv is getrf then getrs: its factor, pivots and info are getrf's, bit for bit.
    EXPECT_EQ(std::memcmp(FG.data(), F.data(), sizeof(T) * F.size()), 0) << what << " gesv factor";
    EXPECT_EQ(d.down(pivg, np), P) << what << " gesv pivots";
    EXPECT_EQ(d.down(infog, items), I) << what << " gesv info";
    EXPECT_EQ(differ_from_first(X.h, B0.stride, dead), 0) << what << " gesv";
    EXPECT_EQ(dead_changed(B0.h, X.h, B0.stride, dead) + pads_changed(B0, X.h), 0) << what << " gesv";
    EXPECT_VERIFY(T, Check::solve, n, solve_residual(A0, X, B0, kNT)) << what << " gesv";
}

template <class Scalar> class DeviceApiLuWidthTest : public DeviceCoreTest<Scalar> {};
using LuWidthTypes = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(DeviceApiLuWidthTest, LuWidthTypes);

template <class T, int W> void every_n(Dev& d) {
    for (int n : kNs) {
        run_width<T, W>(d, n, kItems, kDead, kNrhsNarrow);
        run_width<T, W>(d, n, kItems, kDead, kNrhsWide);
        if (n >= 64) run_width<T, W>(d, n, kItems, kDead, 1);
    }
}

// W = 256 is the default tier, here for getrs's narrow tile (it switches there too).
TYPED_TEST(DeviceApiLuWidthTest, EveryWidthFactorsAndSolvesAsTheOracle) {
    every_n<TypeParam, 32>(this->dev);
    every_n<TypeParam, 64>(this->dev);
    every_n<TypeParam, 128>(this->dev);
    every_n<TypeParam, 256>(this->dev);
}

TYPED_TEST(DeviceApiLuWidthTest, SaturatingBatchIsBitIdenticalAtEveryWidth) {
    for (int nrhs : {kNrhsNarrow, kNrhsWide}) {
        run_width<TypeParam, 32>(this->dev, kSatN, kSaturating, 517, nrhs);
        run_width<TypeParam, 64>(this->dev, kSatN, kSaturating, 517, nrhs);
        run_width<TypeParam, 128>(this->dev, kSatN, kSaturating, 517, nrhs);
        run_width<TypeParam, 256>(this->dev, kSatN, kSaturating, 517, nrhs);
    }
}

// ForWidth<T, 256> is the configuration the default tier already uses, so Blocked<32> and
// Blocked<32, ForWidth<T, 256>> instantiate the same code. The stage is the preset's: 552
// elements at 32 x 32, 280 at 16 x 16, 408 at 32 x 16.
template <class T, int W> constexpr std::size_t stage_elems() {
    using C = dv::l3::cfg::ForWidth<T, W>;
    return std::size_t(C::Stages) * ((C::TileM + 1) * C::TileK + (C::TileK + 1) * C::TileN);
}
template <class T> void expect_width_plans(const int (&tile_m)[4], const int (&tile_n)[4]) {
    using Default = dv::tier::Blocked<32>;
    static_assert(std::is_same_v<dv::l3::cfg::ForWidth<T, 256>, dv::l3::cfg::RegTiled<T, 32, 32, 8, 2, 2>>);
    static_assert(std::is_same_v<dv::detail::lu_blocked_cfg_t<T, Default>, dv::l3::cfg::ForWidth<T, 256>>);
    static_assert(dv::tier_info<dv::routine::getrf, TierW<T, 32>, T>::wg_size == 32);
    static_assert(dv::tier_info<dv::routine::getrs<kCT>, TierW<T, 64>, T>::wg_size == 64);
    static_assert(dv::tier_info<dv::routine::gesv, TierW<T, 128>, T>::wg_size == 128);
    static_assert(dv::tier_info<dv::routine::gesv, TierW<T, 256>, T>::wg_size == 256);
    const int tm[4] = {dv::l3::cfg::ForWidth<T, 32>::TileM, dv::l3::cfg::ForWidth<T, 64>::TileM, dv::l3::cfg::ForWidth<T, 128>::TileM, 32};
    const int tn[4] = {dv::l3::cfg::ForWidth<T, 32>::TileN, dv::l3::cfg::ForWidth<T, 64>::TileN, dv::l3::cfg::ForWidth<T, 128>::TileN, 32};
    for (int i = 0; i < 4; ++i) EXPECT_TRUE(tm[i] == tile_m[i] && tn[i] == tile_n[i]) << "W index " << i << ": " << tm[i] << " x " << tn[i];
    const std::size_t extra = 32 * sizeof(real_of<T>) + 32 * sizeof(int);
    for (int n : {1, 33, 4000}) {
        const auto ref = dv::buffer_size<dv::routine::getrf, Default, T>(n);
        EXPECT_EQ(ref.local_bytes, 552 * sizeof(T) + extra);
        auto expect_stage = [&](const dv::WorkspaceSize& ws, std::size_t elems, int w) {
            EXPECT_EQ(ws.local_bytes, elems * sizeof(T) + extra) << "n=" << n << " W=" << w;
            EXPECT_EQ(ws.global_bytes, ref.global_bytes) << "n=" << n << " W=" << w;
        };
        expect_stage(dv::buffer_size<dv::routine::getrf, TierW<T, 32>, T>(n), stage_elems<T, 32>(), 32);
        expect_stage(dv::buffer_size<dv::routine::getrs<kNT>, TierW<T, 64>, T>(n, 9), stage_elems<T, 64>(), 64);
        expect_stage(dv::buffer_size<dv::routine::gesv, TierW<T, 128>, T>(n), stage_elems<T, 128>(), 128);
        EXPECT_EQ((dv::buffer_size<dv::routine::getrf, TierW<T, 256>, T>(n)), ref);
    }
}
// getrs's narrow tile (nrhs <= 16): 16 columns, W items, a stage within getrf's (so getrs and gesv
// keep getrf's buffer_size at any nrhs), switched on where the table says.
template <class T, int W> void expect_getrs_tile(bool narrows, int tm) {
    using G = dv::detail::getrs_cfgs<dv::l3::cfg::ForWidth<T, W>>;
    using N = typename G::narrow;
    const std::string what = "W=" + std::to_string(W);
    EXPECT_EQ(G::narrows, narrows) << what;
    EXPECT_EQ(N::TileN, 16) << what;
    EXPECT_EQ(N::TileM, tm) << what;
    EXPECT_EQ(N::threads, W) << what;
    const std::size_t stage = std::size_t(N::Stages) * ((N::TileM + 1) * N::TileK + (N::TileK + 1) * N::TileN);
    EXPECT_LE(stage, (stage_elems<T, W>())) << what;
    EXPECT_EQ((std::is_same_v<typename G::ops, dv::arith::Fma>), dv::Arith<T>::is_complex) << what;
    for (int nrhs : {1, kNrhsNarrow, kNrhsWide, 200})
        EXPECT_EQ((dv::buffer_size<dv::routine::getrs<kNT>, TierW<T, W>, T>(65, nrhs)), (dv::buffer_size<dv::routine::getrf, TierW<T, W>, T>(65)))
            << what << " nrhs=" << nrhs;
}
TEST(DeviceApiLuWidthTier, GetrsNarrowTileByWidthAndType) {
    expect_getrs_tile<float, 32>(false, 32), expect_getrs_tile<float, 64>(false, 32), expect_getrs_tile<float, 128>(false, 32), expect_getrs_tile<float, 256>(false, 16);
    expect_getrs_tile<double, 32>(true, 32), expect_getrs_tile<double, 64>(true, 32), expect_getrs_tile<double, 128>(true, 32), expect_getrs_tile<double, 256>(false, 16);
    using CF = std::complex<float>;
    using CD = std::complex<double>;
    expect_getrs_tile<CF, 32>(false, 16), expect_getrs_tile<CF, 64>(false, 32), expect_getrs_tile<CF, 128>(false, 32), expect_getrs_tile<CF, 256>(false, 16);
    expect_getrs_tile<CD, 32>(false, 32), expect_getrs_tile<CD, 64>(true, 32), expect_getrs_tile<CD, 128>(true, 32), expect_getrs_tile<CD, 256>(true, 16);
}
TEST(DeviceApiLuWidthTier, ForWidth256IsTheDefaultAndBufferSizeFollowsTheTile) {
    expect_width_plans<float>({32, 32, 32, 32}, {32, 32, 32, 32});
    expect_width_plans<double>({32, 32, 32, 32}, {32, 32, 32, 32});
    expect_width_plans<std::complex<float>>({16, 32, 32, 32}, {16, 16, 32, 32});
    expect_width_plans<std::complex<double>>({32, 32, 32, 32}, {16, 32, 32, 32});
}

}  // namespace
