// SPDX-License-Identifier: MIT
// device_easy_frame_tests: frame.hh (Frame, frame(), Frame::run, store_info, GlobalWorkspace,
// launch_set, sized, for_each_matrix), the frame_probe of every routine tag (frame_lapack.hh,
// frame_sparse.hh) and the additive pieces of launch.hh / workspace.hh (launch::local_workspace,
// store_info, max_size).
// Guards (agent-guide section 8): every spelling is compared bit for bit with the hand-written
// launch frame on the same input, with ld = n + 3, an odd batch whose packed last work-group has
// dead slots, a poisoned element past the batch in every output the dead slot could reach, real
// and complex data with nonzero imaginary parts, and non-default modes (potrf Upper, getrs Trans).
// Axes: a routine that takes live (potrf), a chain through launch_set (getrf + getrs), a deduced
// options type between ws and live on a packed tier (syev Cta<8>), routines without live (sytrf +
// sytrs), routines whose workspaces differ at m x n (geqrf + orgqr, gesvd 40x33 and 33x40),
// sized<> taking every extent, tiers every routine lists in either argument order, a caller-owned
// GlobalWorkspace grown and reused, the error messages when no tier runs.
// Probes: per tag, the form the probe picks is the routine's signature's, its operand shapes fit
// the probe's table, and routine_call compiles in it (static_asserts); EveryRoutineCallHasAProbe
// reads lapack_run.hh / sparse_run.hh, so a new tag fails here until it has a probe and a picks<> line.
// Red set (each break made once, 2026-12-03, AdaptiveCpp Metal, Apple M5 Max): store_info without
// `live &&` fails PotrfUpper (both types), SyevPacked and ReportsTheTier; frame_form trying (ws)
// before (ws, live), the syev probe without its options type, the potrf probe deleted, or naming
// lauum, each fails to compile (picks<> and the packed-tier static_assert); frame_call passing true
// for live fails PotrfUpper (every type) and MixedRoutines, or SyevPacked in the options form;
// launch_set::buffer_size(sized...) sizing the first routine only fails GeqrfOrgqr (every type);
// size_on at the first extent alone (the square-size bug) fails GeqrfOrgqr (both) and Gesvd; the
// extent-count check, the tier intersection or the shape table switched off each fails to compile
// (extents_pass, Common, operands_fit); no fp64 message fails ReportsTheTier; reserve that never
// grows fails CallerOwnedWorkspace. The device-copyable check is pinned by misuse builds instead
// (a body capturing a std::vector compiles without it).
#include <tests/device_core_common.hh>

#include <batchlas/device/frame_lapack.hh>
#include <batchlas/device/frame_sparse.hh>

#include <algorithm>
#include <complex>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <system_error>
#include <vector>

using namespace device_core_test;

namespace {

namespace dv = batchlas::device;
namespace rt = batchlas::device::routine;
using dv::tier::Blocked;
using dv::tier::Cta;
using dv::tier::Reg;

// ---- compile time -------------------------------------------------------------------------------
static_assert(dv::max_size(dv::WorkspaceSize{1, 9, 16}) == dv::WorkspaceSize{1, 9, 16});
static_assert(dv::max_size(dv::WorkspaceSize{1, 9, 16}, dv::WorkspaceSize{5, 2, 16}, dv::WorkspaceSize{3, 3, 32}) ==
              dv::WorkspaceSize{5, 9, 32});
using LuSet = dv::launch_set<Blocked<32>, float, rt::getrf, rt::getrs<Transpose::Trans>>;
static_assert(LuSet::contains<rt::getrf> && !LuSet::contains<rt::potrf<Uplo::Lower>>);
static_assert(LuSet::per_group == 1 && LuSet::wg_size == dv::launch<rt::getrf, Blocked<32>, float>::wg_size);
// The frame is the hand-written frame's values and nothing else.
using PotrfFrame = dv::Frame<dv::launch<rt::potrf<Uplo::Upper>, Reg<16>, float>>;
static_assert(std::is_aggregate_v<PotrfFrame> && std::is_trivially_copyable_v<PotrfFrame> && PotrfFrame::packed);
static_assert(std::is_same_v<decltype(std::declval<const PotrfFrame&>().run(dv::mat(static_cast<float*>(nullptr), 1, 1, 1))), int>);

// ---- every routine tag: the probe picks the form of the routine's signature, and routine_call
// compiles in that form. Operands as tests/device_lapack_launch-run_tests.cc; the form numbers are
// detail::frame_form's: 1 (ws, live), 2 (ws, options, live), 3 (ws), 0 options required.
// FrameProbeHost.EveryRoutineCallHasAProbeAndAFormHere keeps this list complete.
using F = float;
using M = decltype(dv::mat(static_cast<F*>(nullptr), 1, 1, 1));
using V = decltype(dv::vec(static_cast<F*>(nullptr), 1));
using P = decltype(dv::vec(static_cast<int*>(nullptr), 1));
using W = const dv::Workspace&;
template <class X> using C = const X&;
template <class Cs> using L3 = dv::l3::cfg::RegTiled<Cs, 32, 32, 8, 4, 2>;
template <class List> struct front;
template <class H, class... Rest> struct front<dv::tier::list<H, Rest...>> {
    using type = H;
};
template <class R, class Tier, int Form, class... A> constexpr bool picks_on() {
    using L = dv::launch<R, Tier, F>;
    using Ex = C<typename L::executor>;
    using O = dv::detail::options_for<R, F>;
    if constexpr (!dv::frame_probe<R>::known || dv::detail::frame_form<R, Tier, F, typename L::executor, A...>() != Form) return false;
    else if constexpr (!requires { dv::frame_probe<R>::operands; } || !dv::detail::operands_fit<R, A...>()) return false;  // the shape table
    else if constexpr (Form == 1) return std::is_same_v<decltype(L::run(std::declval<Ex>(), std::declval<A>()..., std::declval<W>(), true)), int>;
    else if constexpr (Form == 2)
        return std::is_same_v<decltype(L::run(std::declval<Ex>(), std::declval<A>()..., std::declval<W>(), std::declval<O>(), true)), int>;
    else if constexpr (Form == 3) return std::is_same_v<decltype(L::run(std::declval<Ex>(), std::declval<A>()..., std::declval<W>())), int>;
    else return true;
}
template <class R, int Form, class... A> constexpr bool picks = picks_on<R, typename front<dv::tiers_t<R, F>>::type, Form, A...>();
// Options given with device::options(o): 1 (ws, o, live) or 3 (ws, o), and routine_call agrees.
template <class R, class O, int Form, class... A> constexpr bool picks_given() {
    using L = dv::launch<R, typename front<dv::tiers_t<R, F>>::type, F>;
    using Tier = typename L::tier_type;
    using Ex = typename L::executor;
    if constexpr (dv::detail::frame_form_given<R, Tier, Ex, O, A...>() != Form || !dv::detail::operands_fit<R, A...>()) return false;
    else if constexpr (Form == 1)
        return std::is_same_v<decltype(L::run(std::declval<C<Ex>>(), std::declval<A>()..., std::declval<W>(), std::declval<C<O>>(), true)), int>;
    else return std::is_same_v<decltype(L::run(std::declval<C<Ex>>(), std::declval<A>()..., std::declval<W>(), std::declval<C<O>>())), int>;
}
static_assert(picks<rt::bdsdc, 3, C<V>, C<V>, C<V>, C<M>, C<M>>);
static_assert(picks<rt::bdsqr, 3, C<V>, C<V>, C<V>, C<M>, C<M>>);
static_assert(picks<rt::gebrd, 1, C<sycl::nd_item<1>>, C<M>, C<V>, C<V>, C<V>, C<V>>);
static_assert(picks<rt::geqrf, 3, C<M>, C<V>>);
static_assert(picks<rt::gesv, 1, C<M>, C<P>, C<M>>);
static_assert(picks<rt::getrf, 1, C<M>, C<P>>);
static_assert(picks<rt::getri, 1, C<M>, C<P>, C<M>>);
static_assert(picks<rt::inv, 1, C<M>, C<M>>);
static_assert(picks<rt::orgqr, 3, C<M>, C<V>>);
static_assert(picks<rt::stebz, 0, C<V>, C<V>, C<V>, int&> && picks_given<rt::stebz, dv::StebzOptions<F>, 3, C<V>, C<V>, C<V>, int&>());
static_assert(picks<rt::stein, 0, C<V>, C<V>, C<V>, int, C<M>> && picks_given<rt::stein, dv::SteinOptions<F>, 3, C<V>, C<V>, C<V>, int, C<M>>());
static_assert(picks<rt::potrf<Uplo::Upper>, 1, C<M>>);
static_assert(picks<rt::potrs<Uplo::Upper>, 3, C<M>, C<M>>);
static_assert(picks<rt::posv<Uplo::Upper>, 3, C<M>, C<M>>);
static_assert(picks<rt::potri<Uplo::Upper>, 3, C<M>>);
static_assert(picks<rt::lauum<Uplo::Upper>, 3, C<M>>);
static_assert(picks<rt::trtri<Uplo::Upper, Diag::Unit>, 3, C<M>>);
static_assert(picks<rt::sytrf<Uplo::Upper>, 3, C<M>, C<P>>);
static_assert(picks<rt::sytrs<Uplo::Upper>, 3, C<M>, C<P>, C<M>>);
static_assert(picks<rt::sysv<Uplo::Upper>, 3, C<M>, C<P>, C<M>>);
static_assert(picks<rt::sytrd<Uplo::Upper>, 1, C<M>, C<V>, C<V>, C<V>>);
static_assert(picks<rt::sy2sb<Uplo::Lower, 32>, 3, C<M>, C<M>, C<V>, int>);
static_assert(picks<rt::sb2st<Uplo::Lower, 32>, 3, C<M>, C<V>, C<V>, C<V>, int>);
static_assert(picks<rt::getrs<Transpose::Trans>, 1, C<M>, C<P>, C<M>>);
static_assert(picks<rt::ormqr<Side::Right, Transpose::Trans>, 3, C<M>, C<V>, C<M>>);
static_assert(picks<rt::ormbr<dv::Vect::P, Side::Right, Transpose::Trans>, 3, C<M>, C<V>, C<M>>);
static_assert(picks<rt::sygst<dv::Itype::AB, Uplo::Upper>, 3, C<M>, C<M>>);
static_assert(picks<rt::syev<JobType::EigenVectors, Uplo::Upper>, 2, C<M>, C<V>> &&
              picks_given<rt::syev<JobType::EigenVectors, Uplo::Upper>, dv::SyevOptions<F>, 1, C<M>, C<V>>());
static_assert(picks<rt::stedc<JobType::EigenVectors>, 0, C<V>, C<V>, C<V>, C<M>> &&
              picks_given<rt::stedc<JobType::EigenVectors>, dv::StedcOptions<F>, 3, C<V>, C<V>, C<V>, C<M>>());
static_assert(picks<rt::steqr<JobType::EigenVectors>, 2, C<V>, C<V>, C<M>>);
static_assert(picks<rt::gesvd<SvdVectors::All, SvdVectors::None>, 3, C<M>, C<V>, C<M>, C<M>>);
static_assert(picks_on<rt::ortho<Transpose::NoTrans, L3<F>, OrthoAlgorithm::Chol2>, Cta<16>, 3, C<M>>());
static_assert(picks_on<rt::ritz_values<L3<F>>, Blocked<3>, 3, C<M>, C<M>, C<V>>());
static_assert(picks<rt::spmm<Transpose::Trans, Transpose::NoTrans>, 3, F, C<dv::CsrItem<const F>>, C<M>, F, C<M>>);
static_assert(picks<rt::iluk_factorize, 3, C<dv::BasedVec<const F>>, C<dv::IlukPlan>, C<dv::BasedVec<F>>, C<dv::IlukOptions<F>>>);
static_assert(picks<rt::iluk_apply, 3, C<dv::IlukFactor<F>>, C<V>, C<V>>);
// A tag without a probe is known = false, and Frame::run refuses it (static_assert).
struct unprobed_tag {
    [[maybe_unused]] static constexpr const char* name = "unprobed";
};
static_assert(!dv::frame_probe<unprobed_tag>::known);
// The shape table refuses operands out of order or missing before the routine is instantiated.
static_assert(!dv::detail::operands_fit<rt::getrf, C<P>, C<M>>() && !dv::detail::operands_fit<rt::getrf, C<M>>() &&
              dv::detail::operands_fit<rt::gebrd, C<M>, C<V>, C<V>, C<V>, C<V>>() && dv::detail::operands_fit<rt::bdsqr, C<V>, C<V>, C<V>>());

// The tag names after `struct <kind><routine::` in a header (the routine_call and frame_probe
// specializations), and after `picks<rt::` / `picks_on<rt::` here.
std::set<std::string> tags_in(const std::filesystem::path& file, const std::string& marker) {
    std::ifstream in(file);
    EXPECT_TRUE(in.good()) << "cannot read " << file;
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::set<std::string> out;
    const std::regex re(marker + R"((\w+))");
    for (auto it = std::sregex_iterator(text.begin(), text.end(), re); it != std::sregex_iterator(); ++it) out.insert((*it)[1].str());
    return out;
}

// The source tree, whatever the working directory: BATCHLAS_EASY_FRAME_SOURCE_ROOT when the build
// defines it; else the first of __FILE__'s root and the parents of the working directory and of the
// executable (a build directory inside the tree) that holds this file. __FILE__ is relative under Ninja.
std::filesystem::path find_source_root() {
#ifdef BATCHLAS_EASY_FRAME_SOURCE_ROOT
    return BATCHLAS_EASY_FRAME_SOURCE_ROOT;
#else
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> starts{fs::path(__FILE__).parent_path().parent_path(), fs::current_path(ec)};
    if (const auto exe = fs::read_symlink("/proc/self/exe", ec); !ec) starts.push_back(exe.parent_path());
    for (fs::path p : starts)
        for (; !p.empty(); p = p.parent_path()) {
            if (fs::is_regular_file(p / "tests" / "device_easy_frame_tests.cc", ec)) return p;
            if (p == p.parent_path()) break;
        }
    return fs::path(__FILE__).parent_path().parent_path();
#endif
}
const std::filesystem::path source_root = find_source_root();

TEST(FrameProbeHost, EveryRoutineCallHasAProbeAndAFormHere) {
    const auto dev = source_root / "include" / "batchlas" / "device";
    ASSERT_TRUE(std::filesystem::is_regular_file(dev / "frame.hh"))
        << dev << " is not the source tree: define BATCHLAS_EASY_FRAME_SOURCE_ROOT (tests/CMakeLists.txt)";
    auto calls = tags_in(dev / "lapack_run.hh", R"(struct routine_call<routine::)");
    calls.merge(tags_in(dev / "sparse_run.hh", R"(struct routine_call<routine::)"));
    auto probes = tags_in(dev / "frame_lapack.hh", R"(struct frame_probe<routine::)");
    probes.merge(tags_in(dev / "frame_sparse.hh", R"(struct frame_probe<routine::)"));
    auto checked = tags_in(source_root / "tests" / "device_easy_frame_tests.cc", R"(picks(?:_on)?<rt::)");
    EXPECT_GE(calls.size(), 36u);
    EXPECT_EQ(probes, calls) << "a routine_call without a frame_probe (frame_lapack.hh / frame_sparse.hh), or the reverse";
    EXPECT_EQ(checked, calls) << "a routine tag without a picks<> line in this file";
}

template <class X> bool same_bits(const std::vector<X>& x, const std::vector<X>& y) {
    return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(X)) == 0;
}
template <class T> T poison() {
    if constexpr (is_cplx<T>) return T(-99, 7);
    else return T(-99);
}
// SPD matrices n I + a Hermitian Hilbert-like part, column-major at ld, poison in the padding.
template <class T> std::vector<T> spd(int n, int ld, int batch) {
    std::vector<T> a(std::size_t(ld) * n * batch, poison<T>());
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const float re = (i == j ? float(n) : 0.f) + 1.f / float(1 + i + j + b % 5);
                const float im = i == j ? 0.f : (i < j ? 0.25f : -0.25f) / float(1 + i + j);
                if constexpr (is_cplx<T>) a[(std::size_t(b) * n + j) * ld + i] = T(re, im);
                else a[(std::size_t(b) * n + j) * ld + i] = T(re);
            }
    return a;
}

// ---- potrf<Upper>: hand-written, frame() + k.run, for_each_matrix ------------------------------
struct Out {
    std::vector<char> bytes;
    std::vector<int> info;
};
template <class T> Out down_all(Dev& d, const T* a, std::size_t n, const int* info, int ninfo) {
    const auto h = d.down(a, n);
    Out o{std::vector<char>(n * sizeof(T)), d.down(info, ninfo)};
    std::memcpy(o.bytes.data(), h.data(), o.bytes.size());
    return o;
}

template <int Way, class Tier, class T> Out potrf_upper(Dev& d, const std::vector<T>& host, int n, int ld, int batch) {
    using R = rt::potrf<Uplo::Upper>;
    using Potrf = dv::launch<R, Tier, T>;
    T* a = d.up(host);
    int* info = d.alloc<int>(batch + 1, -7);  // [batch]: the dead slot's would-be info
    const long stride = long(ld) * n;
    const auto sz = Potrf::buffer_size(n);
    if constexpr (Way == 0) {
        std::byte* gws = sz.global_bytes ? d.alloc<std::byte>(sz.global_bytes * batch, std::byte{0}) : nullptr;
        d.q().submit([&](sycl::handler& h) {
             auto slm = dv::local_workspace<Potrf>(h, sz);
             h.parallel_for(Potrf::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Potrf::sg_size) {
                 const auto ex = Potrf::exec(it);
                 const auto s = Potrf::slot(it, batch);
                 const auto A = dv::mat(a + s.b * stride, n, n, ld);
                 const auto ws = Potrf::workspace(it, slm, gws, sz);
                 const int r = Potrf::run(ex, A, ws, s.live);
                 if (s.live && ex.leader()) info[s.b] = r;
             });
         }).wait_and_throw();
    } else if constexpr (Way == 1) {
        const dv::GlobalWorkspace gws(d.q(), sz, batch);
        std::byte* g = gws.get();
        d.q().submit([&](sycl::handler& h) {
             auto slm = Potrf::local_workspace(h, sz);
             h.parallel_for(Potrf::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Potrf::sg_size) {
                 const auto k = dv::frame<Potrf>(it, batch, slm, g, sz);
                 k.store_info(info, k.run(dv::mat(a + k.b * stride, n, n, ld)));
             });
         }).wait_and_throw();
    } else {
        const auto ran = dv::for_each_matrix<R, T, dv::tier::list<Tier>>(d.q(), batch, n, [=](const auto& k) {
            k.store_info(info, k.run(dv::mat(a + k.b * stride, n, n, ld)));
        });
        EXPECT_EQ(ran.per_group, Potrf::per_group);
        EXPECT_EQ(ran.workspace, sz);
    }
    return down_all(d, a, host.size(), info, batch + 1);
}

template <class T> class EasyFrame : public ::testing::Test {};
using Scalars = ::testing::Types<float, std::complex<float>, double, std::complex<double>>;
TYPED_TEST_SUITE(EasyFrame, Scalars);
// double and complex<double> run where the device has fp64 and are skipped elsewhere (Metal).
template <class T> bool lacks_fp64(Dev& d) {
    return (std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>>) && !d.q().get_device().has(sycl::aspect::fp64);
}

// Reg<16> packs two matrices per work-group: batch 1025 leaves one dead slot, which must run potrf
// with live = false and store nothing at info[1025]. Cta<64> at a saturating batch (local memory).
TYPED_TEST(EasyFrame, PotrfUpperEverySpellingMatchesTheHandWrittenFrame) {
    using T = TypeParam;
    Dev d;
    if (!d.ctx) GTEST_SKIP() << "no SYCL device";
    if (lacks_fp64<T>(d)) GTEST_SKIP() << "no fp64 on this device";
    const auto lim = dv::DeviceLimits::of(d.q().get_device());
    auto each = [&]<class Tier>(Tier, int n, int batch, const char* name) {
        using Potrf = dv::launch<rt::potrf<Uplo::Upper>, Tier, T>;
        if (Potrf::buffer_size(n).local_bytes * Potrf::per_group > lim.local_mem_for(Potrf::wg_size)) {
            std::printf("[ SKIPPED  ] %s: the tier's local memory does not fit this device\n", name);
            return;
        }
        const int ld = n + 3;
        const auto host = spd<T>(n, ld, batch + 1);  // [batch]: the dead slot's matrix, which live = false leaves alone
        const Out hand = potrf_upper<0, Tier>(d, host, n, ld, batch);
        EXPECT_EQ(hand.info, [&] { std::vector<int> v(batch + 1, 0); v[batch] = -7; return v; }()) << name;
        const std::size_t tail = std::size_t(ld) * n * sizeof(T);
        EXPECT_EQ(std::memcmp(hand.bytes.data() + hand.bytes.size() - tail, host.data() + host.size() - std::size_t(ld) * n, tail), 0)
            << name << ": the hand-written frame touched the dead slot's matrix";
        EXPECT_NE(std::memcmp(hand.bytes.data(), host.data(), tail), 0) << name << ": nothing was factored";
        const Out pieces = potrf_upper<1, Tier>(d, host, n, ld, batch);
        const Out whole = potrf_upper<2, Tier>(d, host, n, ld, batch);
        EXPECT_TRUE(hand.bytes == pieces.bytes && hand.info == pieces.info) << name << ": frame() + k.run";
        EXPECT_TRUE(hand.bytes == whole.bytes && hand.info == whole.info) << name << ": for_each_matrix";
    };
    each(Reg<16>{}, 13, 1025, "Reg<16>");
    each(Cta<64>{}, 45, 1025, "Cta<64>");
    if constexpr (dv::detail::reg_max_n<T> >= 32) each(Blocked<32>{}, 70, 33, "Blocked<32>");
    else each(Blocked<16>{}, 70, 33, "Blocked<16>");  // complex<double>: a 32-wide panel does not fit
}

// ---- getrf then getrs<Trans> through launch_set ---------------------------------------------------
template <bool Frame, class T> std::vector<T> lu_solve(Dev& d, const std::vector<T>& ha, const std::vector<T>& hb, int n, int nrhs, int ld, int batch) {
    using Tier = Blocked<32>;
    using Getrf = dv::launch<rt::getrf, Tier, T>;
    using Getrs = dv::launch<rt::getrs<Transpose::Trans>, Tier, T>;
    T* a = d.up(ha);
    T* b = d.up(hb);
    int* piv = d.alloc<int>(std::size_t(n) * batch, 0);
    const long sa = long(ld) * n, sb = long(ld) * nrhs;
    if constexpr (!Frame) {
        const auto sz = dv::max_size(Getrf::buffer_size(n), Getrs::buffer_size(n, nrhs));
        std::byte* gws = sz.global_bytes ? d.alloc<std::byte>(sz.global_bytes * batch, std::byte{0}) : nullptr;
        d.q().submit([&](sycl::handler& h) {
             auto slm = dv::local_workspace<Getrs>(h, sz);
             h.parallel_for(Getrs::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Getrs::sg_size) {
                 const auto ex = Getrs::exec(it);
                 const auto s = Getrs::slot(it, batch);
                 const auto A = dv::mat(a + s.b * sa, n, n, ld);
                 const auto P = dv::vec(piv + s.b * n, n);
                 const auto ws = Getrs::workspace(it, slm, gws, sz);
                 Getrf::run(ex, A, P, ws, s.live);
                 Getrs::run(ex, A, P, dv::mat(b + s.b * sb, n, nrhs, ld), ws, s.live);
             });
         }).wait_and_throw();
    } else {
        using Lu = dv::launch_set<Tier, T, rt::getrf, rt::getrs<Transpose::Trans>>;
        const auto sz = Lu::buffer_size(dv::sized<rt::getrf>(n), dv::sized<rt::getrs<Transpose::Trans>>(n, nrhs));
        const dv::GlobalWorkspace gws(d.q(), sz, batch);
        std::byte* g = gws.get();
        d.q().submit([&](sycl::handler& h) {
             auto slm = Lu::local_workspace(h, sz);
             h.parallel_for(Lu::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Lu::sg_size) {
                 const auto k = dv::frame<Lu>(it, batch, slm, g, sz);
                 const auto A = dv::mat(a + k.b * sa, n, n, ld);
                 const auto P = dv::vec(piv + k.b * n, n);
                 k.run(rt::getrf{}, A, P);
                 k.run(rt::getrs<Transpose::Trans>{}, A, P, dv::mat(b + k.b * sb, n, nrhs, ld));
             });
         }).wait_and_throw();
    }
    return d.down(b, hb.size());
}

TYPED_TEST(EasyFrame, GetrfGetrsTransThroughLaunchSetMatchesTheHandWrittenFrame) {
    using T = TypeParam;
    Dev d;
    if (!d.ctx) GTEST_SKIP() << "no SYCL device";
    if (lacks_fp64<T>(d)) GTEST_SKIP() << "no fp64 on this device";
    const int n = 37, nrhs = 3, ld = n + 3, batch = 65;
    auto ha = spd<T>(n, ld, batch);
    for (int b = 0; b < batch; ++b) ha[(std::size_t(b) * n + n - 1) * ld] += T(3);  // A != A^T
    std::vector<T> hb(std::size_t(ld) * nrhs * batch, poison<T>());
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < nrhs; ++j)
            for (int i = 0; i < n; ++i) hb[(std::size_t(b) * nrhs + j) * ld + i] = val<T>(std::uint64_t(b) * 977 + j * 131 + i);
    const auto hand = lu_solve<false>(d, ha, hb, n, nrhs, ld, batch);
    EXPECT_FALSE(same_bits(hand, hb)) << "nothing was solved";
    EXPECT_TRUE(same_bits(hand, lu_solve<true>(d, ha, hb, n, nrhs, ld, batch)));
}

// ---- syev on a packed tier: the options type is deduced, so live needs the named options --------
template <int Way> std::vector<float> syev_run(Dev& d, const std::vector<float>& ha, int n, int batch) {
    using R = rt::syev<JobType::EigenVectors, Uplo::Lower>;
    using Tier = Cta<8>;  // SgpPartition<8>: four matrices per work-group
    const int ld = n + 2;
    const long stride = long(ld) * n;
    float* a = d.up(ha);
    float* w = d.alloc<float>(std::size_t(n) * (batch + 3), -5.f);  // the dead slots' W lies past the batch
    int* info = d.alloc<int>(batch + 3, -7);
    const dv::SyevOptions<float> opts{37, SteqrShiftStrategy::Wilkinson};
    if constexpr (Way < 2) {  // hand-written: 0 default options, 1 opts
        using Syev = dv::launch<R, Tier, float>;
        const auto sz = Syev::buffer_size(n);
        std::byte* gws = sz.global_bytes ? d.alloc<std::byte>(sz.global_bytes * batch, std::byte{0}) : nullptr;
        d.q().submit([&](sycl::handler& h) {
             auto slm = dv::local_workspace<Syev>(h, sz);
             h.parallel_for(Syev::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Syev::sg_size) {
                 const auto ex = Syev::exec(it);
                 const auto s = Syev::slot(it, batch);
                 const int r = Syev::run(ex, dv::mat(a + s.b * stride, n, n, ld), dv::vec(w + s.b * n, n), Syev::workspace(it, slm, gws, sz),
                                         Way == 1 ? opts : dv::SyevOptions<float>{}, s.live);
                 if (s.live && ex.leader()) info[s.b] = r;
             });
         }).wait_and_throw();
    } else if constexpr (Way == 2) {
        dv::for_each_matrix<R, float, dv::tier::list<Tier>>(d.q(), batch, n, [=](const auto& k) {
            k.store_info(info, k.run(dv::mat(a + k.b * stride, n, n, ld), dv::vec(w + k.b * n, n)));
        });
    } else {
        dv::for_each_matrix<R, float, dv::tier::list<Tier>>(d.q(), batch, n, [=](const auto& k) {
            k.store_info(info, k.run(dv::mat(a + k.b * stride, n, n, ld), dv::vec(w + k.b * n, n), dv::options(opts)));
        });
    }
    auto v = d.down(a, ha.size());
    const auto hw = d.down(w, std::size_t(n) * (batch + 3));
    const auto hi = d.down(info, batch + 3);
    v.insert(v.end(), hw.begin(), hw.end());
    for (int i : hi) v.push_back(float(i));
    return v;
}

TEST(EasyFrameSyev, PackedTierDeadSlotsGetLiveFalseWithDefaultAndGivenOptions) {
    Dev d;
    if (!d.ctx) GTEST_SKIP() << "no SYCL device";
    const int n = 7, ld = n + 2, batch = 21;  // 21 = 5 * 4 + 1: three dead slots
    std::vector<float> ha(std::size_t(ld) * n * batch, -99.f);
    for (int b = 0; b < batch; ++b)  // graded diagonal plus a smooth coupling
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) ha[(std::size_t(b) * n + j) * ld + i] = (i == j ? float(i % 4 - 2 * (b % 3)) : 0.f) + 1.f / float(2 + i + j);
    const auto hand = syev_run<0>(d, ha, n, batch);
    const std::size_t past = ha.size() + std::size_t(n) * batch;
    EXPECT_EQ(hand[past], -5.f) << "the hand-written frame wrote a dead slot's W";
    EXPECT_TRUE(same_bits(hand, syev_run<2>(d, ha, n, batch))) << "k.run with the default options";
    EXPECT_TRUE(same_bits(syev_run<1>(d, ha, n, batch), syev_run<3>(d, ha, n, batch))) << "k.run with device::options(o)";
}

// ---- sytrf then sytrs: no live, each routine sized at its own extents ---------------------------
template <bool Easy, class Tier> std::vector<float> sytrs_run(Dev& d, const std::vector<float>& ha, const std::vector<float>& hb, int n, int nrhs,
                                                               int batch) {
    using RF = rt::sytrf<Uplo::Lower>;
    using RS = rt::sytrs<Uplo::Lower>;
    const int lda = n + 3, ldb = n + 1;
    const long sa = long(lda) * n, sb = long(ldb) * nrhs;
    float* a = d.up(ha);
    float* x = d.up(hb);
    int* ipiv = d.alloc<int>(std::size_t(n) * batch, 0);
    int* info = d.alloc<int>(batch, -7);
    const auto sz = dv::max_size(dv::buffer_size<RF, Tier, float>(n), dv::buffer_size<RS, Tier, float>(n, nrhs));
    if constexpr (!Easy) {
        using Sytrf = dv::launch<RF, Tier, float>;
        using Sytrs = dv::launch<RS, Tier, float>;
        std::byte* gws = sz.global_bytes ? d.alloc<std::byte>(sz.global_bytes * batch, std::byte{0}) : nullptr;
        d.q().submit([&](sycl::handler& h) {
             auto slm = dv::local_workspace<Sytrf>(h, sz);
             h.parallel_for(Sytrf::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Sytrf::sg_size) {
                 const auto ex = Sytrf::exec(it);
                 const auto s = Sytrf::slot(it, batch);
                 const auto ws = Sytrf::workspace(it, slm, gws, sz);
                 const auto A = dv::mat(a + s.b * sa, n, n, lda);
                 const auto P = dv::vec(ipiv + s.b * n, n);
                 int r = Sytrf::run(ex, A, P, ws);
                 if (r == 0) r = Sytrs::run(ex, A, P, dv::mat(x + s.b * sb, n, nrhs, ldb), ws);
                 if (s.live && ex.leader()) info[s.b] = r;
             });
         }).wait_and_throw();
    } else {
        const auto ran = dv::for_each_matrix<float, dv::tier::list<Tier>>(d.q(), batch, n, dv::sized<RF>(n), dv::sized<RS>(n, nrhs), [=](const auto& k) {
            const auto A = dv::mat(a + k.b * sa, n, n, lda);
            const auto P = dv::vec(ipiv + k.b * n, n);
            int r = k.run(RF{}, A, P);
            if (r == 0) r = k.run(RS{}, A, P, dv::mat(x + k.b * sb, n, nrhs, ldb));
            k.store_info(info, r);
        });
        EXPECT_EQ(ran.workspace, sz) << "the shared workspace is the max_size of both routines' own extents";
    }
    auto v = d.down(x, hb.size());
    for (int i : d.down(info, batch)) v.push_back(float(i));
    return v;
}

TEST(EasyFrameSytrs, SizedRoutinesWithoutLiveMatchTheHandWrittenFrame) {
    Dev d;
    if (!d.ctx) GTEST_SKIP() << "no SYCL device";
    auto each = [&]<class Tier>(Tier, int n, const char* name) {
        const int nrhs = 2, batch = 19, lda = n + 3, ldb = n + 1;
        std::vector<float> ha(std::size_t(lda) * n * batch, -99.f), hb(std::size_t(ldb) * nrhs * batch, -99.f);
        for (int b = 0; b < batch; ++b) {  // zeros on every third diagonal entry force 2 x 2 pivots
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i)
                    ha[(std::size_t(b) * n + j) * lda + i] =
                        i == j ? float(i % 3 == 0 ? 0 : (i % 2 ? 4 : -4)) : float(((i + j) * 5 + (i > j ? i - j : j - i) * 3 + b) % 11 - 5) / 5.f;
            for (int j = 0; j < nrhs; ++j)
                for (int i = 0; i < n; ++i) hb[(std::size_t(b) * nrhs + j) * ldb + i] = float(1 + (i * 7 + j * 3 + b) % 11) / 11.f;
        }
        const auto hand = sytrs_run<false, Tier>(d, ha, hb, n, nrhs, batch);
        EXPECT_EQ(std::vector<float>(hand.end() - batch, hand.end()), std::vector<float>(batch, 0.f)) << name << ": info";
        EXPECT_TRUE(same_bits(hand, sytrs_run<true, Tier>(d, ha, hb, n, nrhs, batch))) << name;
    };
    each(Cta<32>{}, 20, "Cta<32>");
    each(Blocked<1>{}, 45, "Blocked<1>");
}

// ---- geqrf then orgqr at m x n: orgqr needs more global workspace than geqrf ------------------
template <bool Easy, class T> std::vector<T> qr_run(Dev& d, const std::vector<T>& ha, int m, int n, int batch) {
    using Tier = Blocked<dv::larfb_default_nb<T>()>;
    const int lda = m + 3, ldq = m + 1;
    const long sa = long(lda) * n, sq = long(ldq) * n;
    T* a = d.up(ha);
    T* qm = d.alloc<T>(std::size_t(sq) * batch, poison<T>());
    T* tau = d.alloc<T>(std::size_t(n) * batch, poison<T>());
    const auto sz = dv::max_size(dv::buffer_size<rt::geqrf, Tier, T>(m, n), dv::buffer_size<rt::orgqr, Tier, T>(m, n));
    if constexpr (!Easy) {
        using Geqrf = dv::launch<rt::geqrf, Tier, T>;
        using Orgqr = dv::launch<rt::orgqr, Tier, T>;
        std::byte* gws = d.alloc<std::byte>(sz.global_bytes * batch, std::byte{0});
        d.q().submit([&](sycl::handler& h) {
             auto slm = dv::local_workspace<Geqrf>(h, sz);
             h.parallel_for(Geqrf::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Geqrf::sg_size) {
                 const auto ex = Geqrf::exec(it);
                 const auto s = Geqrf::slot(it, batch);
                 const auto ws = Geqrf::workspace(it, slm, gws, sz);
                 const auto A = dv::mat(a + s.b * sa, m, n, lda);
                 const auto Q = dv::mat(qm + s.b * sq, m, n, ldq);
                 const auto t = dv::vec(tau + s.b * n, n);
                 Geqrf::run(ex, A, t, ws);
                 dv::lacpy(ex, A, Q);
                 ex.barrier(dv::Mem::Global);
                 Orgqr::run(ex, Q, t, ws);
             });
         }).wait_and_throw();
    } else {
        const auto ran = dv::for_each_matrix<T>(d.q(), batch, n, dv::sized<rt::geqrf>(m, n), dv::sized<rt::orgqr>(m, n), [=](const auto& k) {
            const auto A = dv::mat(a + k.b * sa, m, n, lda);
            const auto Q = dv::mat(qm + k.b * sq, m, n, ldq);
            const auto t = dv::vec(tau + k.b * n, n);
            k.run(rt::geqrf{}, A, t);
            dv::lacpy(k.ex, A, Q);
            k.ex.barrier(dv::Mem::Global);
            k.run(rt::orgqr{}, Q, t);
        });
        EXPECT_EQ(ran.workspace, sz) << "the shared workspace is the max_size of both routines' own extents";
    }
    auto v = d.down(qm, std::size_t(sq) * batch);
    const auto r = d.down(a, ha.size());
    v.insert(v.end(), r.begin(), r.end());
    return v;
}

TYPED_TEST(EasyFrame, GeqrfOrgqrSizedAtMByNMatchTheHandWrittenFrame) {
    using T = TypeParam;
    Dev d;
    if (!d.ctx) GTEST_SKIP() << "no SYCL device";
    if (lacks_fp64<T>(d)) GTEST_SKIP() << "no fp64 on this device";
    const int m = 70, n = 45, batch = 9, lda = m + 3;
    std::vector<T> ha(std::size_t(lda) * n * batch, poison<T>());
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) ha[(std::size_t(b) * n + j) * lda + i] = val<T>(std::uint64_t(b) * 7919 + j * 101 + i) + (i == j ? T(2) : T(0));
    const auto hand = qr_run<false>(d, ha, m, n, batch);
    EXPECT_TRUE(same_bits(hand, qr_run<true>(d, ha, m, n, batch)));
}

// ---- host pieces ---------------------------------------------------------------------------------
TEST(EasyFrameHost, GlobalWorkspaceOwnsMovesAndRefusesANegativeBatch) {
    Dev d;
    if (!d.ctx) GTEST_SKIP() << "no SYCL device";
    const dv::GlobalWorkspace none(d.q(), dv::WorkspaceSize{64, 0, 16}, 100);
    EXPECT_EQ(none.get(), nullptr);
    EXPECT_EQ(none.bytes(), 0u);
    dv::GlobalWorkspace one(d.q(), dv::WorkspaceSize{0, 48, 16}, 7);
    EXPECT_NE(one.get(), nullptr);
    EXPECT_EQ(one.bytes(), 48u * 7);
    std::byte* const p = one.get();
    dv::GlobalWorkspace two(std::move(one));
    EXPECT_EQ(two.get(), p);
    EXPECT_EQ(one.get(), nullptr);
    one = std::move(two);
    EXPECT_EQ(one.get(), p);
    EXPECT_EQ(two.bytes(), 0u);
    try {
        dv::GlobalWorkspace bad(d.q(), dv::WorkspaceSize{0, 48, 16}, -1);
        ADD_FAILURE() << "no throw";
    } catch (const batchlas::invalid_argument& e) {
        EXPECT_EQ(std::string(e.what()).rfind("global_workspace:", 0), 0u) << e.what();
    }
}

TEST(EasyFrameHost, ForEachMatrixReportsTheTierAndThrowsWhenNoneAdmitsN) {
    Dev d;
    if (!d.ctx) GTEST_SKIP() << "no SYCL device";
    int* info = d.alloc<int>(4, -7);
    const auto body = [=](const auto& k) { k.store_info(info, 0); };
    using R = rt::potrf<Uplo::Lower>;
    const auto ran = dv::for_each_matrix<R, float, dv::tier::list<Reg<8>, Reg<16>>>(d.q(), 3, 12, body);
    EXPECT_EQ(std::string(ran.tier), "Reg<16>");  // Reg<8> does not admit 12; the list's next tier does
    EXPECT_EQ(std::string(ran.kind), "Reg");
    EXPECT_EQ(ran.bound, 16);
    EXPECT_EQ(ran.per_group, 2);
    EXPECT_EQ(d.down(info, 4), (std::vector<int>{0, 0, 0, -7}));
    try {
        dv::for_each_matrix<R, float, dv::tier::list<Reg<8>>>(d.q(), 3, 12, body);
        ADD_FAILURE() << "no throw";
    } catch (const batchlas::invalid_argument& e) {
        EXPECT_EQ(std::string(e.what()).rfind("potrf: no device tier admits n=12 on this device; device::explain_tier", 0), 0u) << e.what();
    }
    try {  // every routine of a multi-routine call is named
        dv::for_each_matrix<float, dv::tier::list<Reg<8>>>(d.q(), 3, 12, dv::sized<R>(12), dv::sized<rt::getrf>(12), body);
        ADD_FAILURE() << "no throw";
    } catch (const batchlas::invalid_argument& e) {
        EXPECT_EQ(std::string(e.what()).rfind("potrf+getrf: no device tier admits n=12", 0), 0u) << e.what();
    }
    if (d.q().get_device().has(sycl::aspect::fp64)) return;
    try {  // no fp64: the message names fp64, not n
        dv::for_each_matrix<R, double>(d.q(), 3, 8, body);
        ADD_FAILURE() << "no throw";
    } catch (const batchlas::unsupported& e) {
        EXPECT_EQ(std::string(e.what()).rfind("potrf: a double or complex<double> scalar needs fp64", 0), 0u) << e.what();
    }
}

// sized<> takes a routine's full extent list; the short form compiles only for routines sized by
// n alone (the static_assert in detail::sized_by_n_alone).
using NoTiers = dv::tier::list<>;
static_assert(dv::detail::extents_fewest<rt::geqrf, F, NoTiers>() == 2 &&
              dv::detail::extents_fewest<rt::gesvd<SvdVectors::All, SvdVectors::All>, F, NoTiers>() == 2);
static_assert(dv::detail::extents_fewest<rt::sytrs<Uplo::Lower>, F, NoTiers>() == 2);  // not the default nrhs = 1
static_assert(dv::detail::extents_fewest<rt::getrs<Transpose::NoTrans>, F, NoTiers>() == 1 &&
              dv::detail::extents_most<rt::getrs<Transpose::NoTrans>, F, NoTiers>() == 2);  // nrhs does not enter getrs' workspace
static_assert(dv::detail::extents_fewest<rt::potrf<Uplo::Lower>, F, NoTiers>() == 1);
template <class R, int Given> constexpr bool extents_pass =
    dv::detail::sized_with_every_extent<R, Given, dv::detail::extents_fewest<R, F, NoTiers>(), dv::detail::extents_most<R, F, NoTiers>()>::value;
static_assert(!extents_pass<rt::geqrf, 1> && extents_pass<rt::geqrf, 2> && !extents_pass<rt::geqrf, 3> && !extents_pass<rt::sytrs<Uplo::Lower>, 1> &&
              extents_pass<rt::getrs<Transpose::NoTrans>, 1> && extents_pass<rt::getrs<Transpose::NoTrans>, 2>);

// ---- gesvd at m x n through sized<> vs the hand-written frame at buffer_size(m, n) ---------------
template <bool Easy> std::vector<float> gesvd_run(Dev& d, const std::vector<float>& ha, int m, int n, int batch) {
    using R = rt::gesvd<SvdVectors::All, SvdVectors::All>;
    using Tier = typename front<dv::tiers_t<R, float>>::type;
    using G = dv::launch<R, Tier, float>;
    const int lda = m + 3, ldu = m + 2, ldv = n + 1, kk = std::min(m, n);
    const long sa = long(lda) * n, su = long(ldu) * m, sv = long(ldv) * n;
    float* a = d.up(ha);
    float* u = d.alloc<float>(std::size_t(su) * batch, -9.f);
    float* v = d.alloc<float>(std::size_t(sv) * batch, -9.f);
    float* s = d.alloc<float>(std::size_t(kk) * batch, -9.f);
    int* info = d.alloc<int>(batch, -7);
    const auto sz = G::buffer_size(m, n);
    if constexpr (!Easy) {
        std::byte* gws = sz.global_bytes ? d.alloc<std::byte>(sz.global_bytes * batch, std::byte{0}) : nullptr;
        d.q().submit([&](sycl::handler& h) {
             auto slm = dv::local_workspace<G>(h, sz);
             h.parallel_for(G::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(G::sg_size) {
                 const auto ex = G::exec(it);
                 const auto sl = G::slot(it, batch);
                 const int r = G::run(ex, dv::mat(a + sl.b * sa, m, n, lda), dv::vec(s + sl.b * kk, kk), dv::mat(u + sl.b * su, m, m, ldu),
                                      dv::mat(v + sl.b * sv, n, n, ldv), G::workspace(it, slm, gws, sz));
                 if (sl.live && ex.leader()) info[sl.b] = r;
             });
         }).wait_and_throw();
    } else {
        const auto ran = dv::for_each_matrix<float, dv::tier::list<Tier>>(d.q(), batch, std::max(m, n), dv::sized<R>(m, n), [=](const auto& k) {
            k.store_info(info, k.run(dv::mat(a + k.b * sa, m, n, lda), dv::vec(s + k.b * kk, kk), dv::mat(u + k.b * su, m, m, ldu),
                                     dv::mat(v + k.b * sv, n, n, ldv)));
        });
        EXPECT_EQ(ran.workspace, sz);
        EXPECT_NE(ran.workspace, G::buffer_size(std::max(m, n))) << "the square size is not the m x n size";
    }
    auto out = d.down(u, std::size_t(su) * batch);
    for (const float x : d.down(v, std::size_t(sv) * batch)) out.push_back(x);
    for (const float x : d.down(s, std::size_t(kk) * batch)) out.push_back(x);
    for (const int i : d.down(info, batch)) out.push_back(float(i));
    return out;
}

TEST(EasyFrameSized, GesvdRectangularMatchesTheHandWrittenFrame) {
    Dev d;
    if (!d.ctx) GTEST_SKIP() << "no SYCL device";
    for (auto [m, n] : {std::pair{40, 33}, std::pair{33, 40}}) {
        const int batch = 6, lda = m + 3;
        std::vector<float> ha(std::size_t(lda) * n * batch, -99.f);
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i)
                    ha[(std::size_t(b) * n + j) * lda + i] = float(int((i * 11 + j * 5 + b * 7) % 19) - 9) / 9.f + (i == j ? 2.f : 0.f);
        const auto hand = gesvd_run<false>(d, ha, m, n, batch);
        EXPECT_EQ(std::vector<float>(hand.end() - batch, hand.end()), std::vector<float>(batch, 0.f)) << m << "x" << n << ": info";
        EXPECT_TRUE(same_bits(hand, gesvd_run<true>(d, ha, m, n, batch))) << m << "x" << n;
    }
}

// ---- the tiers every routine lists, whatever the argument order ----------------------------------
// The tiers tried are those both routines list, so the choice is the same in either order: potrf
// and syev share only Blocked<32>, which both orders now run (before, potrf first asked syev about
// Reg<8> and failed to compile inside syev.hh; syev first ran on Blocked<32>).
template <class... R> using Common = typename dv::detail::multi_tiers<F, void, R...>::type;
using Potrf = rt::potrf<Uplo::Lower>;
using Syev = rt::syev<JobType::EigenVectors, Uplo::Lower>;
static_assert(std::is_same_v<Common<Potrf, Syev>, Common<Syev, Potrf>> && std::is_same_v<Common<Potrf, Syev>, dv::tier::list<Blocked<32>>>);
static_assert(std::is_same_v<Common<rt::getrf, Potrf>, Common<Potrf, rt::getrf>> && !dv::detail::tiers_empty_v<Common<rt::getrf, Potrf>>);

TEST(EasyFrameSized, MixedRoutinesPickTheSameTierInEitherOrder) {
    Dev d;
    if (!d.ctx) GTEST_SKIP() << "no SYCL device";
    const int n = 5, batch = 9, ld = n;
    const auto host = spd<float>(n, ld, batch);
    auto run = [&](bool getrf_first) {
        float* a = d.up(host);
        float* c = d.up(host);
        int* p = d.alloc<int>(std::size_t(n) * batch, -1);
        const long st = long(ld) * n;
        const auto body = [=](const auto& k) {
            k.run(rt::getrf{}, dv::mat(a + k.b * st, n, n, ld), dv::vec(p + k.b * n, n));
            k.run(Potrf{}, dv::mat(c + k.b * st, n, n, ld));
        };
        const auto ran = getrf_first ? dv::for_each_matrix<float>(d.q(), batch, n, dv::sized<rt::getrf>(n), dv::sized<Potrf>(n), body)
                                     : dv::for_each_matrix<float>(d.q(), batch, n, dv::sized<Potrf>(n), dv::sized<rt::getrf>(n), body);
        auto out = d.down(a, host.size());
        for (const float x : d.down(c, host.size())) out.push_back(x);
        return std::pair{std::string(ran.tier), out};
    };
    const auto [t1, o1] = run(true);
    const auto [t2, o2] = run(false);
    EXPECT_EQ(t1, t2);
    EXPECT_TRUE(same_bits(o1, o2)) << t1 << " vs " << t2;
}

// ---- a caller-owned GlobalWorkspace: grown on demand, reused, the launch not waited for ----------
TEST(EasyFrameHost, CallerOwnedWorkspaceGrowsReusesAndMatchesTheBlockingForm) {
    Dev d;
    if (!d.ctx) GTEST_SKIP() << "no SYCL device";
    dv::GlobalWorkspace ws;
    EXPECT_EQ(ws.get(), nullptr);
    ws.reserve(d.q(), dv::WorkspaceSize{0, 64, 16}, 4);
    std::byte* const p = ws.get();
    ws.reserve(d.q(), dv::WorkspaceSize{0, 32, 16}, 4);  // smaller: kept
    EXPECT_EQ(ws.get(), p);
    EXPECT_EQ(ws.bytes(), 256u);
    for (auto [m, n] : {std::pair{40, 40}, std::pair{75, 40}, std::pair{40, 30}}) {
        const int batch = 5, lda = m + 1;
        std::vector<float> ha(std::size_t(lda) * n * batch, -99.f);
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i) ha[(std::size_t(b) * n + j) * lda + i] = val<float>(std::uint64_t(b) * 7919 + j * 101 + i) + (i == j ? 2.f : 0.f);
        auto once = [&](bool reuse) {
            float* a = d.up(ha);
            float* tau = d.alloc<float>(std::size_t(n) * batch, -9.f);
            const long sa = long(lda) * n;
            const auto body = [=](const auto& k) { k.run(dv::mat(a + k.b * sa, m, n, lda), dv::vec(tau + k.b * n, n)); };
            if (reuse) {
                const auto ran = dv::for_each_matrix<float>(d.q(), ws, batch, n, dv::sized<rt::geqrf>(m, n), body);  // event is mutable
                EXPECT_GE(ws.bytes(), ran.workspace.global_bytes * batch);
                ran.event.wait_and_throw();
            } else dv::for_each_matrix<float>(d.q(), batch, n, dv::sized<rt::geqrf>(m, n), body);
            auto out = d.down(a, ha.size());
            for (const float x : d.down(tau, std::size_t(n) * batch)) out.push_back(x);
            return out;
        };
        EXPECT_TRUE(same_bits(once(false), once(true))) << m << "x" << n;
    }
    EXPECT_GT(ws.bytes(), 256u);  // grown for 75 x 40
}

}  // namespace
