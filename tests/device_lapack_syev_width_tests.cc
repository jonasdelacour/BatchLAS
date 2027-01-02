// SPDX-License-Identifier: MIT
// device_lapack_syev_width_tests: syev<J, UL, tier::Blocked<32, l3::cfg::ForWidth<T, W>>> at W in
// {32, 64, 128}: sytrd, steqr and ormqr in one WorkGroup<W>, from a user-style kernel. A TU of its
// own so device_lapack_syev_tests keeps its compile time and its SASS (scripts/sass_parity.sh
// --identical against main).
// Guards (agent-guide section 8): n straddling NB = 32 and the tiles (1, 31|32|33, 64|65, 129);
// a graded spectrum known exactly (A = H D H^H, |D| from 1 to 1e-3, signs alternating) as the
// oracle, never the op itself; ld = n + 3 and a batch stride past ld * n, the pads and the
// triangle syev must not read holding a large finite value; complex data; both jobs, Lower at
// every n and Upper once per W; a dead slot (live = false) whose A, W and info keep their input
// bytes; 1024 items at every W, each bit-identical to item 0 (cross-sub-group SLM races);
// ForWidth<T, 256> is the default tier's configuration, and buffer_size follows the preset's stage
// (smaller for the complex 16-wide tiles). float, double (ormqr_nb 16), complex<float> and
// complex<double>, each with its own ForWidth tiles.
#include <tests/device_core_common.hh>

#include <batchlas/device/lapack/syev.hh>
#include <batchlas/device/lapack/syevd.hh>
#include <batchlas/verify/tolerance.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

using namespace device_core_test;
using batchlas::verify::Check;
namespace dv = batchlas::device;

namespace {

template <class T, int W> using TierW = dv::tier::Blocked<32, dv::l3::cfg::ForWidth<T, W>>;
constexpr int kNs[] = {1, 31, 32, 33, 64, 65, 129};
constexpr int kItems = 4, kDead = 2;  // the quick launches: item kDead runs live = false
constexpr int kSaturating = 1024, kSatN = 65;
constexpr JobType kV = JobType::EigenVectors, kN = JobType::NoEigenVectors;
constexpr int kInfoPoison = -12345;

template <class Scalar> Scalar poison() { return Scalar(real_of<Scalar>(1234.5)); }
template <class Scalar> LD<Scalar> cj(LD<Scalar> v) {
    if constexpr (is_cplx<Scalar>) return std::conj(v);
    else return v;
}

// One input: A = H D H^H, H = I - 2 u u^H / (u^H u), D(i) = (-1)^i 10^(-3 i / (n - 1)); h is A in
// long double, the spectrum ascending. ||A||_2 = 1.
template <class Scalar> struct Graded {
    int n;
    std::vector<LD<Scalar>> h;
    std::vector<long double> spectrum;
    explicit Graded(int n_) : n(n_), h(std::size_t(n_) * n_), spectrum(n_) {
        for (int i = 0; i < n; ++i) spectrum[i] = (i % 2 ? -1.0L : 1.0L) * std::pow(10.0L, n > 1 ? -3.0L * i / (n - 1) : 0.0L);
        std::vector<LD<Scalar>> u(n);
        long double uu = 0;
        for (int i = 0; i < n; ++i) {
            u[i] = wide(val<Scalar>(0x6100u + 7919u * n + i));
            uu += std::norm(std::complex<long double>(u[i]));
        }
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < n; ++r) {
                LD<Scalar> s = 0;
                for (int k = 0; k < n; ++k) {
                    const LD<Scalar> hr = (r == k ? LD<Scalar>(1) : LD<Scalar>(0)) - 2.0L * u[r] * cj<Scalar>(u[k]) / uu;
                    const LD<Scalar> hc = (c == k ? LD<Scalar>(1) : LD<Scalar>(0)) - 2.0L * u[c] * cj<Scalar>(u[k]) / uu;
                    s += hr * spectrum[k] * cj<Scalar>(hc);
                }
                h[r + std::size_t(c) * n] = s;
            }
        // Rounded and mirrored as the device reads it: the stored triangle, Im(diag) dropped.
        for (int c = 0; c < n; ++c)
            for (int r = c; r < n; ++r) {
                LD<Scalar> v = wide(static_cast<Scalar>(h[r + std::size_t(c) * n]));
                if (r == c) v = LD<Scalar>(std::real(v));
                h[r + std::size_t(c) * n] = v;
                h[c + std::size_t(r) * n] = cj<Scalar>(v);
            }
        std::sort(spectrum.begin(), spectrum.end());
    }
};

// items copies of the UL triangle of g (the other triangle and the pads poison), ld = n + 3,
// stride = ld * n + 5.
template <class Scalar> struct Batch {
    int n, ld, items;
    std::size_t stride;
    std::vector<Scalar> h;
    Batch(const Graded<Scalar>& g, Uplo ul, int n_items)
        : n(g.n), ld(g.n + 3), items(n_items), stride(std::size_t(g.n + 3) * g.n + 5), h(stride * n_items, poison<Scalar>()) {
        for (int q = 0; q < items; ++q)
            for (int c = 0; c < n; ++c)
                for (int r = 0; r < n; ++r)
                    if (ul == Uplo::Upper ? r <= c : r >= c) h[std::size_t(q) * stride + r + std::size_t(c) * ld] = static_cast<Scalar>(g.h[r + std::size_t(c) * n]);
    }
    bool pad(std::size_t e) const {
        const std::size_t r = e % stride;
        return r >= std::size_t(ld) * n || int(r % ld) >= n;
    }
};

template <class Scalar> struct Out {
    std::vector<Scalar> a;
    std::vector<real_of<Scalar>> w;
    std::vector<int> info;
};

// The user's kernel: one matrix per WorkGroup<W>, its slices of the tier's workspace; item `dead`
// runs live = false. W holds n + 1 reals per item, the last one poison.
template <JobType J, Uplo UL, class Tr, class Scalar> Out<Scalar> device_syev(Dev& d, const Batch<Scalar>& a0, int dead) {
    using R = dv::routine::syev<J, UL>;
    using Re = real_of<Scalar>;
    constexpr int WG = dv::tier_info<R, Tr, Scalar>::wg_size;
    const int n = a0.n, ld = a0.ld, items = a0.items;
    const std::size_t stride = a0.stride, ws_ = std::size_t(n) + 1;
    Scalar* A = d.up(a0.h);
    Re* w = d.alloc<Re>(ws_ * items, Re(1234.5));
    int* info = d.alloc<int>(items, kInfoPoison);
    const dv::WorkspaceSize sz = dv::buffer_size<R, Tr, Scalar>(n);
    std::byte* g = d.alloc<std::byte>(sz.global_bytes * std::size_t(items) + sz.align, std::byte{0});
    d.run<WG>(items, sz.local_bytes, [=](sycl::nd_item<1> it, unsigned char* lm) {
        const dv::WorkGroup<WG> ex{it};
        const int b = static_cast<int>(it.get_group_linear_id());
        const dv::Workspace ws{sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(reinterpret_cast<std::byte*>(lm)),
                               dv::global_slice(g, sz, b)};
        const int r = dv::syev<J, UL, Tr>(ex, dv::mat(A + std::size_t(b) * stride, n, n, ld), dv::vec(w + std::size_t(b) * ws_, n), ws,
                                          dv::SyevOptions<Re>{}, b != dead);
        if (b != dead && ex.leader()) info[b] = r;
    });
    return {d.down(A, a0.h.size()), d.down(w, ws_ * items), d.down(info, items)};
}

// Items other than 0 and `dead` whose bytes differ from item 0's.
template <class V> int differ_from_first(const std::vector<V>& v, std::size_t per, int dead) {
    int bad = 0;
    for (std::size_t q = 1; q < v.size() / per; ++q)
        if (int(q) != dead) bad += std::memcmp(v.data() + q * per, v.data(), sizeof(V) * per) != 0;
    return bad;
}

// One order and triangle at width W: item 0 against the graded oracle (values; with vectors the
// residual and orthogonality), every live item bit-identical to item 0, the dead item, the pads
// and W's poison slot untouched.
template <JobType J, Uplo UL, class T, int W> void run_width(Dev& d, const Graded<T>& g, int items, int dead) {
    using Tr = TierW<T, W>;
    using Re = real_of<T>;
    static_assert(dv::tier_info<dv::routine::syev<J, UL>, Tr, T>::wg_size == W);
    const int n = g.n;
    const std::string what = "W=" + std::to_string(W) + " n=" + std::to_string(n) + " items=" + std::to_string(items) +
                             (J == kV ? " vectors" : " values") + (UL == Uplo::Upper ? " Upper" : " Lower");
    const Batch<T> a0(g, UL, items);
    const auto o = device_syev<J, UL, Tr>(d, a0, dead);
    const std::size_t wn = std::size_t(n) + 1;
    EXPECT_EQ(differ_from_first(o.w, wn, dead) + differ_from_first(o.info, 1, dead), 0) << what;
    EXPECT_EQ(differ_from_first(o.a, a0.stride, dead), 0) << what;
    EXPECT_EQ(std::memcmp(o.a.data() + std::size_t(dead) * a0.stride, a0.h.data() + std::size_t(dead) * a0.stride, sizeof(T) * a0.stride), 0)
        << what << ": the dead item's A changed";
    int bad = o.info[dead] != kInfoPoison;
    for (std::size_t i = 0; i < wn; ++i) bad += !same_bits(o.w[std::size_t(dead) * wn + i], Re(1234.5));
    for (int q = 0; q < items; ++q) bad += !same_bits(o.w[std::size_t(q) * wn + n], Re(1234.5));
    for (std::size_t e = 0; e < o.a.size(); ++e) bad += a0.pad(e) && !same_bits(o.a[e], a0.h[e]);
    EXPECT_EQ(bad, 0) << what << ": the dead item, W's poison slot or the pads changed";
    EXPECT_EQ(o.info[0], 0) << what;
    double verr = 0;
    for (int i = 0; i < n; ++i) verr = batchlas::verify::nanmax(verr, static_cast<double>(std::fabs(static_cast<long double>(o.w[i]) - g.spectrum[i])));
    EXPECT_VERIFY(T, Check::values, n, verr) << what;
    if constexpr (J == kV) {
        long double fro = 0, res = 0, orth = 0;
        for (const auto& x : g.h) fro += std::norm(std::complex<long double>(x));
        const auto V = [&](int i, int j) { return wide(o.a[i + std::size_t(j) * a0.ld]); };
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                LD<T> s = -V(i, j) * static_cast<long double>(o.w[j]);
                LD<T> q = i == j ? LD<T>(-1) : LD<T>(0);
                for (int k = 0; k < n; ++k) {
                    s += g.h[i + std::size_t(k) * n] * V(k, j);
                    q += cj<T>(V(k, i)) * V(k, j);
                }
                res += std::norm(std::complex<long double>(s));
                orth += std::norm(std::complex<long double>(q));
            }
        EXPECT_VERIFY(T, Check::eigen_residual, n, static_cast<double>(std::sqrt(res / fro))) << what;
        EXPECT_VERIFY(T, Check::orthogonality_rotations, n, static_cast<double>(std::sqrt(orth))) << what;
    }
}

template <class T, int W> void every_n(Dev& d) {
    for (int n : kNs) {
        const Graded<T> g(n);
        run_width<kV, Uplo::Lower, T, W>(d, g, kItems, kDead);
        run_width<kN, Uplo::Lower, T, W>(d, g, kItems, kDead);
        if (n == 65) run_width<kV, Uplo::Upper, T, W>(d, g, kItems, kDead);
    }
}

template <class Scalar> class DeviceApiSyevWidthTest : public DeviceCoreTest<Scalar> {};
using SyevWidthTypes = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(DeviceApiSyevWidthTest, SyevWidthTypes);

TYPED_TEST(DeviceApiSyevWidthTest, EveryWidthSolvesTheGradedSpectrum) {
    every_n<TypeParam, 32>(this->dev);
    every_n<TypeParam, 64>(this->dev);
    every_n<TypeParam, 128>(this->dev);
}

TYPED_TEST(DeviceApiSyevWidthTest, SaturatingBatchIsBitIdenticalAtEveryWidth) {
    const Graded<TypeParam> g(kSatN);
    run_width<kV, Uplo::Lower, TypeParam, 32>(this->dev, g, kSaturating, 517);
    run_width<kV, Uplo::Lower, TypeParam, 64>(this->dev, g, kSaturating, 517);
    run_width<kV, Uplo::Lower, TypeParam, 128>(this->dev, g, kSaturating, 517);
}

// ForWidth<T, 256> is the configuration the default tier already uses, so Blocked<32> and
// Blocked<32, ForWidth<T, 256>> instantiate the same code. Below 256 the global workspace has no W term;
// the local one is the default's for a 32 x 32 preset and no larger for a 16-wide one, and
// sytrd's is smaller by exactly the stage difference. Only 256 items hold a small matrix whole in
// local memory, so at those n the default's local workspace is that matrix's instead.
template <class T, JobType J, int W> void expect_width_plan(int n, const dv::WorkspaceSize& ref) {
    using C = dv::l3::cfg::ForWidth<T, W>;
    const auto ws = dv::buffer_size<dv::routine::syev<J, Uplo::Lower>, TierW<T, W>, T>(n);
    EXPECT_EQ(ws.global_bytes, ref.global_bytes) << "n=" << n << " W=" << W;
    const bool whole = dv::detail::sytrd_resident_slots(n) * sizeof(T) <= dv::detail::kSytrdResidentBytes;
    if (whole) EXPECT_GE(ref.local_bytes, dv::detail::sytrd_resident_slots(n) * sizeof(T)) << "n=" << n;
    else if constexpr (C::TileM == 32 && C::TileN == 32) EXPECT_EQ(ws, ref) << "n=" << n << " W=" << W;
    else EXPECT_LE(ws.local_bytes, ref.local_bytes) << "n=" << n << " W=" << W;
    const auto sy = dv::buffer_size<dv::routine::sytrd<Uplo::Lower>, TierW<T, W>, T>(n);
    const auto sy_ref = dv::buffer_size<dv::routine::sytrd<Uplo::Lower>, dv::tier::Blocked<32>, T>(n);
    const std::size_t stage = std::size_t(C::Stages) * ((C::TileM + 1) * C::TileK + (C::TileK + 1) * C::TileN);
    EXPECT_EQ(sy.global_bytes, sy_ref.global_bytes) << "n=" << n << " W=" << W;
    if (!whole) EXPECT_EQ(sy_ref.local_bytes - sy.local_bytes, (552 - stage) * sizeof(T)) << "n=" << n << " W=" << W;
}
template <class T, JobType J> void expect_width_plans() {
    using R = dv::routine::syev<J, Uplo::Lower>;
    using Default = dv::tier::Blocked<32>;
    using St = dv::routine::steqr<J>;
    static_assert(std::is_same_v<dv::detail::blocked_cfg<T>, dv::l3::cfg::ForWidth<T, 256>>);
    static_assert(dv::tier_info<R, Default, T>::wg_size == 256);
    static_assert(dv::tier_info<R, TierW<T, 32>, T>::wg_size == 32);
    static_assert(dv::tier_info<dv::routine::syev<J, Uplo::Upper>, TierW<T, 64>, T>::wg_size == 64);
    static_assert(dv::tier_info<dv::routine::sytrd<Uplo::Lower>, TierW<T, 128>, T>::wg_size == 128);
    static_assert(dv::tier_info<St, dv::tier::Blocked<1, dv::l3::cfg::ForWidth<T, 32>>, real_of<T>>::wg_size == 32);
    static_assert(dv::tier_info<St, dv::tier::Blocked<1>, real_of<T>>::wg_size == 256);
    for (int n : {1, 33, 1000}) {
        const auto ref = dv::buffer_size<R, Default, T>(n);
        // Below 256 items the solver is steqr; at 256, with vectors, syevd's.
        const auto ql = dv::detail::syev_blocked_plan<J == kV, 32, dv::alg::Default, T>(n).plan.size();
        expect_width_plan<T, J, 32>(n, ql);
        expect_width_plan<T, J, 64>(n, ql);
        expect_width_plan<T, J, 128>(n, ql);
        if constexpr (J == kV) EXPECT_EQ(ref, (dv::buffer_size<dv::routine::syevd<J, Uplo::Lower>, Default, T>(n))) << "n=" << n;
        else EXPECT_EQ(ref, ql) << "n=" << n;
        EXPECT_EQ((dv::buffer_size<R, TierW<T, 256>, T>(n)), ref) << "n=" << n;
    }
}
TEST(DeviceApiSyevWidthTier, ForWidth256IsTheDefaultAndBufferSizeFollowsTheStage) {
    expect_width_plans<float, kV>();
    expect_width_plans<float, kN>();
    expect_width_plans<double, kV>();
    expect_width_plans<std::complex<float>, kV>();
    expect_width_plans<std::complex<double>, kV>();
    expect_width_plans<std::complex<double>, kN>();
}

}  // namespace
