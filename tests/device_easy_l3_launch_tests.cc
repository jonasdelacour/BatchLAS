// SPDX-License-Identifier: MIT
// device_easy_l3_launch_tests: l3::launch, l3::cfg::Default and the admission check
// (include/batchlas/device/level3/launch.hh) against the hand-written frame of
// examples/device/gemm_group.cc. Guards (agent-guide section 8): each member call bit-identical
// to its free function in the hand-written frame, pads included (complex data, ld = rows + 3, a
// batch stride past ld * cols, Im(diag) != 0 so symm != hemm and syrk != herk); the frame's local
// pointer, slot, team, executor and slab count compared item by item; a 1024-item batch of one
// problem bit-identical to item 0 and to the hand-written frame; gemm against a long-double
// reference; every admission check straddled on hand-filled limits (stage rounding to 16-byte
// slabs, the per-item launch scratch, work-group size, sub-group size, fp64); an admitted
// configuration launched on the device, a refused one refused for the reason the limits give.
// Red set (each seen red, Apple M5 Max, acpp Metal): the member symm forwarding to hemm
// (MembersMatchFreeFunctions, complex only); workspace() 16 bytes past the slab start
// (FrameMatchesHandWritten only: the shifted stage still gave the right bits); nd_range one group
// short (NdRangeIsTheHandWrittenOne and every device case); the scratch term dropped
// (AdmissionStraddlesLocalMemory); the fp64 check dropped (AdmissionFp64).
#include <tests/device_core_common.hh>

#include <batchlas/device/level3/launch.hh>
#include <batchlas/verify/tolerance.hh>

#include <complex>
#include <string>
#include <vector>

using namespace device_core_test;
using batchlas::Diag;
using batchlas::Side;
using batchlas::Transpose;
using batchlas::Uplo;
using batchlas::verify::Check;
namespace l3 = batchlas::device::l3;

namespace {

constexpr int kItems = 3;
constexpr int kM = 45, kN = 70, kK = 37;
constexpr Transpose kNT = Transpose::NoTrans, kTr = Transpose::Trans, kCT = Transpose::ConjTrans;

static_assert(std::is_same_v<l3::cfg::Default<float>, l3::cfg::RegTiled<float, 32, 32, 8, 2, 2>>);
static_assert(std::is_same_v<l3::launch<l3::cfg::Default<double>>::executor, batchlas::device::WorkGroup<256, 32>>);
static_assert(l3::smem_bytes<l3::cfg::Default<float>>() == 2208 && l3::smem_bytes<l3::cfg::Default<std::complex<double>>>() == 8832);
static_assert(l3::launch<l3::cfg::Default<float>>::buffer_size() == batchlas::device::WorkspaceSize{2208, 0});
static_assert(l3::launch<l3::cfg::Default<float>>::buffer_size(17, 3) == batchlas::device::WorkspaceSize{2208, 0});
static_assert(l3::launch<l3::cfg::Default<float>>::wg_size == 256 && l3::launch<l3::cfg::Default<float>>::per_group == 1);
static_assert(l3::launch<l3::cfg::Default<float>, 16>::executor::sg_size == 16);

// A batch of rows x cols matrices, ld = rows + 3, stride = ld * cols + 5, pads included in h.
template <class T> struct Batch {
    int rows, cols, ld, items;
    std::size_t stride;
    std::vector<T> h;
    Batch(int r, int c, int n, std::uint64_t seed) : rows(r), cols(c), ld(r + 3), items(n), stride(std::size_t(r + 3) * c + 5), h(vals<T>(stride * n, seed)) {}
    T& at(int q, int i, int j) { return h[std::size_t(q) * stride + i + std::size_t(j) * ld]; }
    LD<T> w(int q, int i, int j) const { return wide(h[std::size_t(q) * stride + i + std::size_t(j) * ld]); }
};
template <class T> struct DBatch {
    T* p;
    int rows, cols, ld;
    std::size_t stride;
    auto m(int q) const { return batchlas::device::mat(p + std::size_t(q) * stride, rows, cols, ld); }
};
template <class T> DBatch<T> up(Dev& d, const Batch<T>& b) { return {d.up(b.h), b.rows, b.cols, b.ld, b.stride}; }

// The hand-written frame of examples/device/gemm_group.cc: f(ex, b, ws) on batch work-groups.
template <class Cfg, class F> void old_frame(Dev& d, int batch, F f) {
    constexpr std::size_t stage = l3::smem_bytes<Cfg>();
    d.q().submit([&](sycl::handler& h) {
         batchlas::device::LocalWorkspace slm(sycl::range<1>((stage + 15) / 16), h);
         const sycl::nd_range<1> range(std::size_t(batch) * Cfg::threads, Cfg::threads);
         h.parallel_for(range, [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(32) {
             const batchlas::device::WorkGroup<Cfg::threads> ex{it};
             auto* base = reinterpret_cast<std::byte*>(slm.get_multi_ptr<sycl::access::decorated::no>().get());
             const batchlas::device::Workspace ws{sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(base), nullptr};
             f(ex, int(it.get_group_linear_id()), ws);
         });
     }).wait_and_throw();
}
// The same through l3::launch.
template <class Cfg, class F> void new_frame(Dev& d, int batch, F f) {
    using G = l3::launch<Cfg>;
    d.q().submit([&](sycl::handler& h) {
         auto slm = G::local_workspace(h);
         h.parallel_for(G::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(G::sg_size) {
             const auto s = G::slot(it, batch);
             f(G::exec(it), s.b, G::workspace(it, slm));
         });
     }).wait_and_throw();
}

template <class T> int bits_differ(const std::vector<T>& x, const std::vector<T>& y) {
    int n = x.size() == y.size() ? 0 : 1;
    for (std::size_t e = 0; e < x.size() && e < y.size(); ++e) n += !same_bits(x[e], y[e]);
    return n;
}

template <class Scalar> class EasyL3Test : public DeviceCoreTest<Scalar> {};
TYPED_TEST_SUITE(EasyL3Test, AllTypes);

// ---- the frame -----------------------------------------------------------------------------

TEST(EasyL3Host, NdRangeIsTheHandWrittenOne) {
    using G = l3::launch<l3::cfg::Default<float>>;
    for (int batch : {1, 3, 1024, 65537}) {
        const sycl::nd_range<1> hand(std::size_t(batch) * 256, 256);
        EXPECT_EQ(G::nd_range(batch).get_global_range()[0], hand.get_global_range()[0]) << batch;
        EXPECT_EQ(G::nd_range(batch).get_local_range()[0], hand.get_local_range()[0]) << batch;
    }
    EXPECT_EQ(G::nd_range(0).get_global_range()[0], 0u);
    EXPECT_EQ(G::nd_range(-4).get_global_range()[0], 0u);
}

// Per item: workspace() is the hand-written pointer, the 4-argument form adds matrix b's global
// slice, slot is {group, true}, team 0, exec(it).lid() the local id, and the slab count is the
// hand-written (stage + 15) / 16.
TYPED_TEST(EasyL3Test, FrameMatchesHandWritten) {
    using T = TypeParam;
    using Cfg = l3::cfg::Default<T>;
    using G = l3::launch<Cfg>;
    Dev& d = this->dev;
    constexpr int batch = 5, wg = G::wg_size;
    constexpr batchlas::device::WorkspaceSize sz{l3::smem_bytes<Cfg>(), 96};
    int* out = d.alloc<int>(std::size_t(batch) * wg, -1);
    std::byte* gws = d.alloc<std::byte>(std::size_t(batch) * sz.global_bytes, std::byte{0});
    d.q().submit([&](sycl::handler& h) {
         const batchlas::device::LocalWorkspace slm = G::local_workspace(h);
         h.parallel_for(G::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(G::sg_size) {
             auto* base = reinterpret_cast<std::byte*>(slm.get_multi_ptr<sycl::access::decorated::no>().get());
             const auto hand = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(base);
             const int g = int(it.get_group_linear_id()), lid = int(it.get_local_linear_id());
             const auto ws = G::workspace(it, slm), ws4 = G::workspace(it, slm, gws, sz);
             const auto s = G::slot(it, batch);
             int bad = 0;
             bad |= (ws.local.get() != hand.get()) << 0;
             bad |= (ws.global != nullptr) << 1;
             bad |= (ws4.local.get() != hand.get() || ws4.global != gws + std::size_t(g) * sz.global_bytes) << 2;
             bad |= (s.b != g || !s.live) << 3;
             bad |= (G::team(it) != 0 || G::exec(it).lid() != lid) << 4;
             bad |= (slm.size() != (l3::smem_bytes<Cfg>() + 15) / 16) << 5;
             out[g * wg + lid] = bad;
         });
     }).wait_and_throw();
    const auto got = d.down(out, std::size_t(batch) * wg);
    int bad = 0, first = 0;
    for (int v : got) {
        if (v != 0 && first == 0) first = v;
        bad += v != 0;
    }
    EXPECT_EQ(bad, 0) << "first failure mask " << first;
}

// ---- every member is its free function ------------------------------------------------------

// Runs body(ex, b, ws, A, B, C) in the hand-written frame with the free functions and in
// l3::launch with the members; C (and B for trsm) must come out bit-identical, pads included.
template <class T, class Old, class New> void same_as_free(Dev& d, const char* name, Batch<T> a, Batch<T> b, Batch<T> c, Old old_op, New new_op) {
    const auto a0 = up(d, a), b0 = up(d, b), c0 = up(d, c), a1 = up(d, a), b1 = up(d, b), c1 = up(d, c);
    old_frame<l3::cfg::Default<T>>(d, kItems, [=](const auto& ex, int q, const auto& ws) { old_op(ex, ws, a0.m(q), b0.m(q), c0.m(q)); });
    new_frame<l3::cfg::Default<T>>(d, kItems, [=](const auto& ex, int q, const auto& ws) { new_op(ex, ws, a1.m(q), b1.m(q), c1.m(q)); });
    const auto o = d.down(c0.p, c.h.size()), n = d.down(c1.p, c.h.size()), ob = d.down(b0.p, b.h.size()), nb = d.down(b1.p, b.h.size());
    EXPECT_EQ(bits_differ(o, n), 0) << name << ": C";
    EXPECT_EQ(bits_differ(ob, nb), 0) << name << ": B";
    EXPECT_GT(bits_differ(o, c.h) + bits_differ(ob, b.h), 0) << name << ": the op wrote nothing";
}

TYPED_TEST(EasyL3Test, MembersMatchFreeFunctions) {
    using T = TypeParam;
    using R = real_of<T>;
    using Cfg = l3::cfg::Default<T>;
    using G = l3::launch<Cfg>;
    namespace dv = batchlas::device;
    Dev& d = this->dev;
    const T al = val<T>(7), be = val<T>(8);
    const R ral = R(0.75), rbe = R(-1.25);
    Batch<T> tri(kN, kN, kItems, 9);
    for (int q = 0; q < kItems; ++q)
        for (int j = 0; j < kN; ++j)
            for (int i = 0; i < kN; ++i) tri.at(q, i, j) = i == j ? T(R(4)) + tri.at(q, i, j) : tri.at(q, i, j) * T(R(0.5) / R(kN));
    same_as_free<T>(d, "gemm", Batch<T>(kM, kK, kItems, 1), Batch<T>(kN, kK, kItems, 2), Batch<T>(kM, kN, kItems, 3),
        [=](const auto& ex, const auto& ws, auto A, auto B, auto C) { dv::gemm<kNT, kCT, Cfg>(ex, al, A, B, be, C, ws); },
        [=](const auto& ex, const auto& ws, auto A, auto B, auto C) { G::template gemm<kNT, kCT>(ex, al, A, B, be, C, ws); });
    same_as_free<T>(d, "symm", Batch<T>(kM, kM, kItems, 4), Batch<T>(kM, kN, kItems, 5), Batch<T>(kM, kN, kItems, 6),
        [=](const auto& ex, const auto& ws, auto A, auto B, auto C) { dv::symm<Side::Left, Uplo::Lower, Cfg>(ex, al, A, B, be, C, ws); },
        [=](const auto& ex, const auto& ws, auto A, auto B, auto C) { G::template symm<Side::Left, Uplo::Lower>(ex, al, A, B, be, C, ws); });
    same_as_free<T>(d, "hemm", Batch<T>(kN, kN, kItems, 7), Batch<T>(kM, kN, kItems, 8), Batch<T>(kM, kN, kItems, 10),
        [=](const auto& ex, const auto& ws, auto A, auto B, auto C) { dv::hemm<Side::Right, Uplo::Upper, Cfg>(ex, al, A, B, be, C, ws); },
        [=](const auto& ex, const auto& ws, auto A, auto B, auto C) { G::template hemm<Side::Right, Uplo::Upper>(ex, al, A, B, be, C, ws); });
    same_as_free<T>(d, "syrk", Batch<T>(kK, kN, kItems, 11), Batch<T>(1, 1, kItems, 12), Batch<T>(kN, kN, kItems, 13),
        [=](const auto& ex, const auto& ws, auto A, auto, auto C) { dv::syrk<Uplo::Upper, kTr, Cfg>(ex, al, A, be, C, ws); },
        [=](const auto& ex, const auto& ws, auto A, auto, auto C) { G::template syrk<Uplo::Upper, kTr>(ex, al, A, be, C, ws); });
    same_as_free<T>(d, "herk", Batch<T>(kN, kK, kItems, 14), Batch<T>(1, 1, kItems, 15), Batch<T>(kN, kN, kItems, 16),
        [=](const auto& ex, const auto& ws, auto A, auto, auto C) { dv::herk<Uplo::Lower, kNT, Cfg>(ex, ral, A, rbe, C, ws); },
        [=](const auto& ex, const auto& ws, auto A, auto, auto C) { G::template herk<Uplo::Lower, kNT>(ex, ral, A, rbe, C, ws); });
    same_as_free<T>(d, "syr2k", Batch<T>(kN, kK, kItems, 17), Batch<T>(kN, kK, kItems, 18), Batch<T>(kN, kN, kItems, 19),
        [=](const auto& ex, const auto& ws, auto A, auto B, auto C) { dv::syr2k<Uplo::Lower, kNT, Cfg>(ex, al, A, B, be, C, ws); },
        [=](const auto& ex, const auto& ws, auto A, auto B, auto C) { G::template syr2k<Uplo::Lower, kNT>(ex, al, A, B, be, C, ws); });
    same_as_free<T>(d, "her2k", Batch<T>(kK, kN, kItems, 20), Batch<T>(kK, kN, kItems, 21), Batch<T>(kN, kN, kItems, 22),
        [=](const auto& ex, const auto& ws, auto A, auto B, auto C) { dv::her2k<Uplo::Upper, kCT, Cfg>(ex, al, A, B, rbe, C, ws); },
        [=](const auto& ex, const auto& ws, auto A, auto B, auto C) { G::template her2k<Uplo::Upper, kCT>(ex, al, A, B, rbe, C, ws); });
    same_as_free<T>(d, "trmm_out", Batch<T>(kM, kM, kItems, 23), Batch<T>(kM, kN, kItems, 24), Batch<T>(kM, kN, kItems, 25),
        [=](const auto& ex, const auto& ws, auto A, auto B, auto C) { dv::trmm_out<Side::Left, Uplo::Upper, kCT, Diag::Unit, Cfg>(ex, al, A, B, C, ws); },
        [=](const auto& ex, const auto& ws, auto A, auto B, auto C) { G::template trmm_out<Side::Left, Uplo::Upper, kCT, Diag::Unit>(ex, al, A, B, C, ws); });
    same_as_free<T>(d, "trsm", tri, Batch<T>(kM, kN, kItems, 26), Batch<T>(1, 1, kItems, 27),
        [=](const auto& ex, const auto& ws, auto A, auto B, auto) { dv::trsm<Side::Right, Uplo::Lower, kNT, Diag::NonUnit, Cfg>(ex, al, A, B, ws); },
        [=](const auto& ex, const auto& ws, auto A, auto B, auto) { G::template trsm<Side::Right, Uplo::Lower, kNT, Diag::NonUnit>(ex, al, A, B, ws); });
}

// One problem over 1024 work-groups through l3::launch: every C bit-identical to item 0's and to
// the hand-written frame's; item 0 against a long-double reference.
TYPED_TEST(EasyL3Test, SaturatingBatchGemmBitIdenticalAndAccurate) {
    using T = TypeParam;
    using G = l3::launch<l3::cfg::Default<T>>;
    Dev& d = this->dev;
    constexpr int items = 1024;
    Batch<T> A(kM, kK, items, 31), B(kK, kN, items, 32), C(kM, kN, items, 33);
    for (Batch<T>* x : {&A, &B, &C})
        for (int q = 1; q < items; ++q) std::copy(x->h.begin(), x->h.begin() + x->stride, x->h.begin() + std::size_t(q) * x->stride);
    const T alpha = val<T>(5), beta = val<T>(6);
    const auto a = up(d, A), b = up(d, B), c = up(d, C), ch = up(d, C);
    new_frame<l3::cfg::Default<T>>(d, items, [=](const auto& ex, int q, const auto& ws) { G::template gemm<kNT, kNT>(ex, alpha, a.m(q), b.m(q), beta, c.m(q), ws); });
    old_frame<l3::cfg::Default<T>>(d, items, [=](const auto& ex, int q, const auto& ws) {
        batchlas::device::gemm<kNT, kNT, l3::cfg::Default<T>>(ex, alpha, a.m(q), b.m(q), beta, ch.m(q), ws);
    });
    const auto got = d.down(c.p, C.h.size()), hand = d.down(ch.p, C.h.size());
    int differ = 0;
    for (int q = 1; q < items; ++q)
        for (std::size_t e = 0; e < C.stride; ++e) differ += !same_bits(got[std::size_t(q) * C.stride + e], got[e]);
    EXPECT_EQ(differ, 0);
    EXPECT_EQ(bits_differ(got, hand), 0);
    double worst = 0;
    for (int j = 0; j < kN; ++j)
        for (int i = 0; i < kM; ++i) {
            LD<T> ab = 0;
            long double s = 0;
            for (int k = 0; k < kK; ++k) {
                ab += A.w(0, i, k) * B.w(0, k, j);
                s += std::abs(A.w(0, i, k) * B.w(0, k, j));
            }
            const LD<T> ref = wide(alpha) * ab + wide(beta) * C.w(0, i, j);
            const double scale = double(std::abs(wide(alpha)) * s + std::abs(wide(beta) * C.w(0, i, j)));
            worst = batchlas::verify::nanmax(worst, err(got[i + std::size_t(j) * C.ld], ref) / scale);
        }
    EXPECT_VERIFY(T, Check::blas, kK, worst);
}

// ---- admission ----------------------------------------------------------------------------

batchlas::device::DeviceLimits limits(std::size_t local, std::size_t scratch, std::size_t max_wg, std::vector<std::size_t> sgs, bool fp64) {
    batchlas::device::DeviceLimits lim;
    lim.local_mem_bytes = local;
    lim.local_scratch_per_item = scratch;
    lim.max_work_group_size = max_wg;
    lim.sub_group_sizes = std::move(sgs);
    lim.fp64 = fp64;
    return lim;
}
template <class Cfg, int SG = 32> std::string refusal(const batchlas::device::DeviceLimits& lim) {
    try {
        l3::require_launch<Cfg, SG>(lim, "gemm");
    } catch (const batchlas::unsupported& e) { return e.what(); }
    return "";
}

// Default<float>: 2208 bytes; a Metal-like 8 bytes per item over 256 items needs 4256 reported.
TEST(EasyL3Host, AdmissionStraddlesLocalMemory) {
    using F = l3::cfg::Default<float>;
    EXPECT_TRUE(l3::can_launch<F>(limits(4256, 8, 1024, {32}, false)));
    EXPECT_FALSE(l3::can_launch<F>(limits(4255, 8, 1024, {32}, false)));
    EXPECT_TRUE(l3::can_launch<F>(limits(2208, 0, 1024, {32}, false)));
    EXPECT_FALSE(l3::can_launch<F>(limits(2207, 0, 1024, {32}, false)));
    EXPECT_EQ(refusal<F>(limits(4255, 8, 1024, {32}, false)), "gemm: the local stage of 2208 bytes exceeds the 2207 bytes a work-group of 256 items may use");
    EXPECT_TRUE(l3::launch<F>::can_launch(limits(4256, 8, 1024, {32}, false)));
    EXPECT_FALSE(l3::launch<F>::can_launch(limits(4255, 8, 1024, {32}, false)));
    // A 140-byte stage takes nine 16-byte slabs, 144 bytes, as the hand-written frame allocates.
    using Odd = l3::cfg::RegTiled<float, 4, 3, 4, 1, 1>;
    static_assert(l3::smem_bytes<Odd>() == 140 && Odd::threads == 12);
    EXPECT_TRUE((l3::can_launch<Odd, 4>(limits(144, 0, 1024, {4}, false))));
    EXPECT_FALSE((l3::can_launch<Odd, 4>(limits(143, 0, 1024, {4}, false))));
}

TEST(EasyL3Host, AdmissionStraddlesWorkGroupAndSubGroup) {
    using F = l3::cfg::Default<float>;
    EXPECT_TRUE(l3::can_launch<F>(limits(1 << 15, 0, 256, {16, 32}, false)));
    EXPECT_EQ(refusal<F>(limits(1 << 15, 0, 255, {16, 32}, false)), "gemm: the configuration's work-group of 256 items exceeds the device's maximum of 255");
    EXPECT_EQ(refusal<F>(limits(1 << 15, 0, 1024, {16, 64}, false)), "gemm: the device does not offer sub-group size 32");
    EXPECT_TRUE((l3::can_launch<F, 16>(limits(1 << 15, 0, 1024, {16, 64}, false))));
    EXPECT_TRUE((l3::launch<F, 64>::can_launch(limits(1 << 15, 0, 1024, {16, 64}, false))));
    EXPECT_THROW(l3::launch<F>::require_launch(limits(1 << 15, 0, 1024, {64}, false)), batchlas::unsupported);
    EXPECT_NO_THROW(l3::launch<F>::require_launch(limits(1 << 15, 0, 1024, {32}, false)));
}

TEST(EasyL3Host, AdmissionFp64) {
    const auto with = limits(1 << 16, 0, 1024, {32}, true), without = limits(1 << 16, 0, 1024, {32}, false);
    EXPECT_TRUE(l3::can_launch<l3::cfg::Default<double>>(with));
    EXPECT_TRUE(l3::can_launch<l3::cfg::Default<std::complex<double>>>(with));
    EXPECT_EQ(refusal<l3::cfg::Default<double>>(without), "gemm: a double configuration needs fp64, which the device lacks");
    EXPECT_FALSE(l3::can_launch<l3::cfg::Default<std::complex<double>>>(without));
    EXPECT_TRUE(l3::can_launch<l3::cfg::Default<std::complex<float>>>(without));
    // fp64 is checked first, as with_tier does, so its reason wins over a too-small work-group.
    EXPECT_EQ(refusal<l3::cfg::Default<double>>(limits(16, 0, 64, {8}, false)), "gemm: a double configuration needs fp64, which the device lacks");
    try {
        l3::require_launch<l3::cfg::Default<double>>(without);
        ADD_FAILURE() << "require_launch did not throw";
    } catch (const batchlas::unsupported& e) { EXPECT_EQ(std::string(e.what()).rfind("l3::launch: ", 0), 0u) << e.what(); }
}

// The device's own answer: the sycl::device overloads read DeviceLimits::of(d); a configuration
// admitted there launches and computes gemm, one refused is refused for its local stage.
TYPED_TEST(EasyL3Test, AdmittedLaunchRunsRefusedIsTheStage) {
    using T = TypeParam;
    using Small = l3::cfg::Default<T>;
    using Big = l3::cfg::RegTiled<T, 64, 64, 16, 4, 4, 2>;  // 4256 elements: Metal admits float only
    Dev& d = this->dev;
    const sycl::device dev = d.q().get_device();
    const auto lim = batchlas::device::DeviceLimits::of(dev);
    EXPECT_EQ(l3::can_launch<Small>(dev), l3::can_launch<Small>(lim));
    EXPECT_EQ(l3::can_launch<Big>(dev), l3::can_launch<Big>(lim));
    EXPECT_TRUE(l3::can_launch<Small>(dev));
    if (!l3::can_launch<Big>(dev)) {
        EXPECT_GT((l3::smem_bytes<Big>() + 15) / 16 * 16, lim.local_mem_for(Big::threads));
        EXPECT_THROW(l3::require_launch<Big>(dev), batchlas::unsupported);
        return;
    }
    using G = l3::launch<Big>;
    const Batch<T> A(kM, kK, kItems, 41), B(kK, kN, kItems, 42), C(kM, kN, kItems, 43);
    const auto a = up(d, A), b = up(d, B), c = up(d, C);
    const T alpha = val<T>(3);
    new_frame<Big>(d, kItems, [=](const auto& ex, int q, const auto& ws) {
        G::template gemm<kNT, kNT>(ex, alpha, a.m(q), b.m(q), batchlas::device::Zero{}, c.m(q), ws);
    });
    const auto got = d.down(c.p, C.h.size());
    double worst = 0;
    for (int q = 0; q < kItems; ++q)
        for (int j = 0; j < kN; ++j)
            for (int i = 0; i < kM; ++i) {
                LD<T> ab = 0;
                long double s = 0;
                for (int k = 0; k < kK; ++k) {
                    ab += A.w(q, i, k) * B.w(q, k, j);
                    s += std::abs(A.w(q, i, k) * B.w(q, k, j));
                }
                worst = batchlas::verify::nanmax(worst, err(got[std::size_t(q) * C.stride + i + std::size_t(j) * C.ld], wide(alpha) * ab) /
                                                            double(std::abs(wide(alpha)) * s));
            }
    EXPECT_VERIFY(T, Check::blas, kK, worst);
}

}  // namespace
