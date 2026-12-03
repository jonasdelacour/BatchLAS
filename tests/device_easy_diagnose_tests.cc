// SPDX-License-Identifier: MIT
// device_easy_diagnose_tests: diagnose.hh (tier_name, explain_tier, describe_info, check_info).
// Guards (agent-guide section 8): explain_tier picks with_tier's tier, or reports with_tier's
// exact message, for every routine tag with a tier list, every scalar, n straddling every tier
// bound, on the real device and on hand-filled 4090, Metal-like and sub-group-16 limits, and its
// copy of with_tier's predicate agrees with tier_fits on every tier it reaches; each rejection
// reason alone on a mock routine, local memory straddled at the byte; describe_info per family
// numbering rule, and on infos real kernels return (potrf non-SPD -> k, Reg<8> at n = 10 -> -2,
// getrf singular -> k, geqrf short tau -> -2, sytrf short LDA -> -4, sytrs short B -> -7).
// Red set (each break made once, this suite failed): check_tier without its fp64 test (the
// agreement case, through TierReject::Unexplained); describe_info with Rule::FirstMatrix's text
// for Rule::Executor; check_info keeping the last negative instead of the first.
#include <tests/device_core_common.hh>

#include <batchlas/device/diagnose.hh>
#include <batchlas/device/lapack.hh>
#include <batchlas/device/sparse.hh>

#include <string>
#include <string_view>
#include <vector>

using namespace device_core_test;

namespace diagmock {
struct mock {
    static constexpr const char* name = "mockroutine";
};
}  // namespace diagmock

namespace batchlas::device {
template <class T> struct tiers<diagmock::mock, T> {
    using type = tier::list<tier::Reg<16>, tier::Cta<64>, tier::Blocked<32>>;
};
template <class T> struct tier_info<diagmock::mock, tier::Reg<16>, T> {
    static constexpr int wg_size = 32, sg_size = 32, per_group = 2;
    using executor = Partition<16>;
    static constexpr bool admits(int n) { return n >= 1; }
    static constexpr WorkspaceSize buffer_size(int) { return {}; }
};
template <class T> struct tier_info<diagmock::mock, tier::Cta<64>, T> {
    static constexpr int wg_size = 128, sg_size = 32, per_group = 1;
    using executor = WorkGroup<wg_size, sg_size>;
    static constexpr bool admits(int n) { return n >= 0; }
    static constexpr WorkspaceSize buffer_size(int n) {
        Plan p;
        p.take<T>(WsSpace::Local, std::size_t(n) * n);
        return p.size();
    }
};
template <class T> struct tier_info<diagmock::mock, tier::Blocked<32>, T> {
    static constexpr int wg_size = 256, sg_size = 16, per_group = 1;
    using executor = WorkGroup<wg_size, sg_size>;
    static constexpr bool admits(int n) { return n >= 1; }
    static constexpr WorkspaceSize buffer_size(int n) {
        Plan p;
        p.take<T>(WsSpace::Local, 32 * 32);
        p.take<T>(WsSpace::Global, std::size_t(n) * 32);
        return p.size();
    }
};
}  // namespace batchlas::device

namespace {

namespace dr = device::routine;
namespace tier = device::tier;
using device::TierCheck;
using device::TierReject;

static_assert(std::string_view(device::tier_name<tier::Reg<8>>()) == "Reg<8>");
static_assert(std::string_view(device::tier_name<tier::Reg<32, true>>()) == "Reg<32, true>");
static_assert(std::string_view(device::tier_name<tier::Cta<4096>>()) == "Cta<4096>");
static_assert(std::string_view(device::tier_name<tier::Blocked<1>>()) == "Blocked<1>");
static_assert(std::string_view(device::tier_name<tier::Blocked<32, device::alg::LeftLooking>>()) == "Blocked<32, alg::LeftLooking>");
static_assert(std::string_view(device::tier_name<tier::upto<17>>()) == "upto<17>");
static_assert(std::string_view(device::tier_kind<tier::Cta<8>>()) == "Cta");
static_assert(std::string_view(device::tier_kind<tier::Blocked<16>>()) == "Blocked");
static_assert(std::string_view(device::tier_kind<tier::Reg<16>>()) == "Reg");

device::DeviceLimits big() { return {std::size_t(100) << 10, {16, 32}, 1024, true, 0}; }

template <class T> std::string via_with_tier(const device::DeviceLimits& lim, int n) {
    std::string got;
    try {
        device::with_tier<diagmock::mock, T>(lim, n, [&]<class Tier>(Tier) { got = device::tier_name<Tier>(); });
    } catch (const batchlas::invalid_argument& e) {
        got = std::string("throw:") + e.what();
    }
    return got;
}
template <class T> std::string via_explain(const device::TierChoice& c) { return c.ok ? std::string(c.tier) : "throw:" + c.error; }

TEST(DeviceEasyDiagnoseHost, TierNameWorksInsideWithTier) {
    const char* tier = "";
    device::with_tier<diagmock::mock, float>(big(), 17, [&]<class Tier>(Tier) { tier = device::tier_name<Tier>(); });
    EXPECT_STREQ(tier, "Cta<64>");
}

TEST(DeviceEasyDiagnoseHost, EachRejectionReasonAloneOnTheMock) {
    auto lim = big();
    auto c = device::explain_tier<diagmock::mock, float>(lim, 0);  // Reg admits n >= 1 only
    ASSERT_TRUE(c.ok);
    EXPECT_STREQ(c.tier, "Cta<64>");
    ASSERT_EQ(c.tiers.size(), 3u);
    EXPECT_EQ(c.tiers[0].reasons, unsigned(TierReject::Admits));
    EXPECT_EQ(c.tiers[1].status, TierCheck::Status::Chosen);
    EXPECT_EQ(c.tiers[2].status, TierCheck::Status::NotTried);
    EXPECT_EQ(c.tiers[0].executor, "Partition<16>");
    EXPECT_EQ(c.executor, "WorkGroup<128, 32>");

    c = device::explain_tier<diagmock::mock, float>(lim, 17);
    EXPECT_EQ(c.tiers[0].reasons, unsigned(TierReject::Bound));
    EXPECT_EQ(c.tiers[0].why, "n=17 is above the tier's bound 16");
    EXPECT_EQ(c.tiers[1].why, "");

    // Cta<64> double at n = 64: 32768 B; fits at 32 KB exactly, not at 32 KB - 1 (Metal scratch on).
    lim.local_scratch_per_item = 8;
    lim.local_mem_bytes = (32 << 10) + 8 * 128;
    c = device::explain_tier<diagmock::mock, double>(lim, 64);
    EXPECT_STREQ(c.tier, "Cta<64>");
    EXPECT_EQ(c.tiers[1].local_needed, 32768u);
    EXPECT_EQ(c.tiers[1].local_limit, 32768u);
    lim.local_mem_bytes -= 1;
    c = device::explain_tier<diagmock::mock, double>(lim, 64);
    EXPECT_STREQ(c.tier, "Blocked<32>");
    EXPECT_EQ(c.tiers[1].reasons, unsigned(TierReject::LocalMem));
    EXPECT_EQ(c.tiers[1].local_limit, 32767u);
    EXPECT_EQ(via_explain<double>(c), via_with_tier<double>(lim, 64));

    lim = big();
    lim.fp64 = false;
    c = device::explain_tier<diagmock::mock, std::complex<double>>(lim, 10);
    EXPECT_FALSE(c.ok);
    for (const auto& t : c.tiers) EXPECT_TRUE(t.has(TierReject::Fp64)) << t.tier;
    EXPECT_EQ(c.error, "mockroutine: no device tier admits n=10");
    EXPECT_EQ(via_explain<std::complex<double>>(c), via_with_tier<std::complex<double>>(lim, 10));
    EXPECT_TRUE((device::explain_tier<diagmock::mock, float>(lim, 10).ok));

    lim = big();
    lim.sub_group_sizes = {32};
    c = device::explain_tier<diagmock::mock, float>(lim, 100);
    EXPECT_FALSE(c.ok);
    EXPECT_EQ(c.tiers[2].reasons, unsigned(TierReject::SubGroup));
    EXPECT_EQ(c.tiers[1].reasons, unsigned(TierReject::Bound));

    lim = big();
    lim.max_work_group_size = 64;
    c = device::explain_tier<diagmock::mock, float>(lim, 17);
    EXPECT_FALSE(c.ok);
    EXPECT_EQ(c.tiers[1].reasons, unsigned(TierReject::WorkGroup));
    EXPECT_EQ(c.tiers[2].reasons, unsigned(TierReject::WorkGroup));
    EXPECT_EQ(via_explain<float>(c), via_with_tier<float>(lim, 17));
}

TEST(DeviceEasyDiagnoseHost, WorkspaceFollowsTheExtentsAndThePrintoutReadsBack) {
    auto c = device::explain_tier<diagmock::mock, float>(big(), 100);
    EXPECT_EQ(c.workspace, (device::tier_info<diagmock::mock, tier::Blocked<32>, float>::buffer_size(100)));
    c = device::explain_tier<diagmock::mock, float>(big(), 100, 333);
    EXPECT_EQ(c.workspace.global_bytes, 333u * 32u * 4u);
    EXPECT_EQ(c.wg_size, 256);
    EXPECT_EQ(c.sg_size, 16);
    const std::string s = device::to_string(device::explain_tier<diagmock::mock, float>(big(), 17));
    EXPECT_EQ(s.rfind("mockroutine<float> at n=17: Cta<64> on WorkGroup<128, 32>\n", 0), 0u) << s;
    EXPECT_NE(s.find("  Reg<16>      rejected: n=17 is above the tier's bound 16\n"), std::string::npos) << s;
    EXPECT_NE(s.find("  Cta<64>      chosen: WorkGroup<128, 32>, wg 128, sg 32, 1 matrix per work-group"), std::string::npos) << s;
    EXPECT_NE(s.find("  Blocked<32>  not tried\n"), std::string::npos) << s;
    auto none = big();
    none.sub_group_sizes = {8};
    EXPECT_NE(device::to_string(device::explain_tier<diagmock::mock, float>(none, 77)).find("no tier (mockroutine: no device tier admits n=77)"),
              std::string::npos);
}

template <class... R> struct rl {};
using Tagged = rl<dr::potrf<Uplo::Lower>, dr::potrf<Uplo::Upper>, dr::potrs<Uplo::Lower>, dr::posv<Uplo::Lower>, dr::potri<Uplo::Lower>,
                  dr::trtri<Uplo::Lower, Diag::NonUnit>, dr::lauum<Uplo::Lower>, dr::getrf, dr::getrs<Transpose::NoTrans>, dr::gesv,
                  dr::getri, dr::inv, dr::sytrf<Uplo::Lower>, dr::sytrs<Uplo::Lower>, dr::sysv<Uplo::Lower>, dr::geqrf, dr::orgqr,
                  dr::ormqr<Side::Left, Transpose::NoTrans>, dr::gebrd, dr::ormbr<device::Vect::Q, Side::Left, Transpose::NoTrans>,
                  dr::syev<JobType::EigenVectors, Uplo::Lower>, dr::syev<JobType::NoEigenVectors, Uplo::Lower>, dr::sytrd<Uplo::Lower>,
                  dr::sytrd<Uplo::Upper>, dr::steqr<JobType::EigenVectors>, dr::steqr<JobType::NoEigenVectors>,
                  dr::stedc<JobType::EigenVectors>, dr::stebz, dr::stein, dr::sygst<device::Itype::AinvB, Uplo::Lower>,
                  dr::sy2sb<Uplo::Lower, 32>, dr::sb2st<Uplo::Lower, 32>, dr::gesvd<SvdVectors::All, SvdVectors::All>, dr::bdsqr,
                  dr::bdsdc, dr::spmm<Transpose::NoTrans, Transpose::NoTrans>, dr::iluk_apply, dr::iluk_factorize>;
template <class R> constexpr bool real_only =
    std::is_same_v<R, dr::stedc<JobType::EigenVectors>> || std::is_same_v<R, dr::stebz> || std::is_same_v<R, dr::stein> ||
    std::is_same_v<R, dr::bdsqr> || std::is_same_v<R, dr::bdsdc> || std::is_same_v<R, dr::steqr<JobType::EigenVectors>> ||
    std::is_same_v<R, dr::steqr<JobType::NoEigenVectors>>;

struct Tally {
    long cases = 0, with_tier = 0;
    std::vector<std::string> bad;
};
template <class R, class T> void agree_one(const device::DeviceLimits& lim, int n, Tally& t) {
    std::string via;
    try {
        device::with_tier<R, T>(lim, n, [&]<class Tier>(Tier) { via = device::tier_name<Tier>(); });
    } catch (const batchlas::invalid_argument& e) {
        via = std::string("throw:") + e.what();
    }
    const auto c = device::explain_tier<R, T>(lim, n);
    bool drift = false;
    for (const auto& k : c.tiers) drift = drift || k.has(TierReject::Unexplained);
    ++t.cases;
    t.with_tier += c.ok;
    const std::string got = c.ok ? std::string(c.tier) : "throw:" + c.error;
    if ((got != via || drift) && t.bad.size() < 20)
        t.bad.push_back(std::string(R::name) + "<" + c.scalar + "> n=" + std::to_string(n) + ": with_tier " + via + ", explain " + got +
                        (drift ? " (a tier's reasons disagree with tier_fits)" : ""));
}
template <class T, class... R> void agree_all(const device::DeviceLimits& lim, Tally& t, rl<R...>) {
    static const std::vector<int> ns = [] {
        std::vector<int> v;
        for (int n = -1; n <= 140; ++n) v.push_back(n);
        for (int n : {255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 4095, 4096, 4097, 5000}) v.push_back(n);
        return v;
    }();
    auto each = [&]<class X>() {
        if constexpr (!(device::Arith<T>::is_complex && real_only<X>))
            for (int n : ns) agree_one<X, T>(lim, n, t);
    };
    (each.template operator()<R>(), ...);
}

TEST(DeviceEasyDiagnoseHost, ExplainTierAgreesWithWithTierForEveryRoutine) {
    Tally t;
    const device::DeviceLimits rtx4090{101376, {32}, 1024, true, 0};  // DPC++/CUDA's view, opt-in local memory
    const device::DeviceLimits metal{32768, {32}, 1024, false, 8};
    const device::DeviceLimits sg16{65536, {8, 16}, 512, true, 0};
    agree_all<float>(rtx4090, t, Tagged{});
    agree_all<double>(rtx4090, t, Tagged{});
    agree_all<std::complex<float>>(rtx4090, t, Tagged{});
    agree_all<std::complex<double>>(rtx4090, t, Tagged{});
    agree_all<float>(metal, t, Tagged{});
    agree_all<std::complex<float>>(metal, t, Tagged{});
    agree_all<double>(metal, t, Tagged{});  // no fp64: every double tier filtered
    agree_all<std::complex<double>>(metal, t, Tagged{});
    agree_all<double>(sg16, t, Tagged{});
    Dev d;
    if (d.ctx) {
        const auto real = device::DeviceLimits::of(d.q().get_device());
        agree_all<float>(real, t, Tagged{});
        agree_all<std::complex<float>>(real, t, Tagged{});
        if (real.fp64) agree_all<double>(real, t, Tagged{});
    }
    for (const auto& b : t.bad) ADD_FAILURE() << b;
    EXPECT_GT(t.with_tier, t.cases / 2);
    EXPECT_LT(t.with_tier, t.cases);  // the none branch is reached too
}

TEST(DeviceEasyDiagnoseHost, DescribeInfoFollowsEachFamilysNumbering) {
    using device::describe_info;
    EXPECT_EQ(describe_info<dr::potrf<Uplo::Lower>>(0), "potrf: success (info 0)");
    EXPECT_EQ(describe_info<dr::potrf<Uplo::Lower>>(3), "potrf: the leading minor of order 3 is not positive definite: a pivot <= 0 or NaN (info 3)");
    EXPECT_EQ(describe_info<dr::potrf<Uplo::Upper>>(-2),
              "potrf: argument 2 (A) is invalid: not square, or n above the tier's bound (arguments counted from the executor: ex is 1)");
    EXPECT_EQ(describe_info<dr::posv<Uplo::Lower>>(-4).rfind("posv: argument 4 (ws) is invalid", 0), 0u);
    using Sygst = dr::sygst<device::Itype::AinvB, Uplo::Lower>;
    using Sb2st = dr::sb2st<Uplo::Lower, 32>;
    EXPECT_EQ(describe_info<Sygst>(-3).rfind("sygst: argument 3 (B) is invalid", 0), 0u);
    EXPECT_EQ(describe_info<dr::geqrf>(-2), "geqrf: argument 2 (tau) is invalid: shorter than min(m, n); nothing written "
                                            "(arguments counted from the first matrix, not the executor)");
    EXPECT_EQ(describe_info<dr::orgqr>(-1).rfind("orgqr: argument 1 (A) is invalid: m < n", 0), 0u);
    EXPECT_EQ(describe_info<Sb2st>(-5).rfind("sb2st: argument 5 (kd) is invalid: kd < 0", 0), 0u);
    EXPECT_EQ(describe_info<dr::sytrs<Uplo::Lower>>(-7), "sytrs: argument 7 (B) is invalid: B does not have n rows "
                                                       "(LAPACK's ?SYTRF/?SYTRS/?SYSV argument numbers, not positions in this call)");
    EXPECT_EQ(describe_info<dr::sytrf<Uplo::Lower>>(-4).rfind("sytrf: argument 4 (LDA) is invalid", 0), 0u);
    EXPECT_EQ(describe_info<dr::sysv<Uplo::Lower>>(-5).rfind("sysv: argument 5 (LDA) is invalid", 0), 0u);
    EXPECT_EQ(describe_info<dr::getrf>(-2), "getrf: info -2 is not a value getrf returns (getrf checks no arguments)");
    EXPECT_EQ(describe_info<dr::getrs<Transpose::NoTrans>>(1), "getrs: info 1 is not a value getrs returns (it reports no failure of its own)");
    EXPECT_EQ(describe_info<dr::getrf>(4), "getrf: U(4, 4) is exactly zero: the factorization is complete, but U is singular (info 4)");
    EXPECT_EQ(describe_info<dr::potrf<Uplo::Lower>>(-6).rfind("potrf: argument 6 is invalid, though potrf documents no info -6", 0), 0u);
    using Syev = dr::syev<JobType::EigenVectors, Uplo::Lower>;
    EXPECT_NE((describe_info<Syev, tier::Cta<16>>(1)).find("tier::Cta reports 1"), std::string::npos);
    EXPECT_NE((describe_info<Syev, tier::Blocked<32>>(5)).find("5 off-diagonal entries are still nonzero"), std::string::npos);
    EXPECT_EQ(describe_info("mything", 2).rfind("mything: info 2", 0), 0u);
    EXPECT_NE(describe_info("mything", -3).find("argument 3 is invalid (no table entry here"), std::string::npos);
    for (const char* name : {"potrf", "potrs", "posv", "potri", "trtri", "lauum", "getrf", "getrs", "gesv", "getri", "inv", "sytrf",
                             "sytrs", "sysv", "geqrf", "orgqr", "ormqr", "gebrd", "ormbr", "ortho", "syev", "sytrd", "steqr", "stedc",
                             "stebz", "stein", "sygst", "sy2sb", "sb2st", "ritz_values", "gesvd", "bdsqr", "bdsdc", "spmm",
                             "iluk_apply", "iluk_factorize"})
        for (int info : {1, -1, -2}) {
            const std::string s = describe_info(name, info);
            EXPECT_EQ(s.find("no table entry"), std::string::npos) << s;
            EXPECT_EQ(s.rfind(std::string(name) + ": ", 0), 0u) << s;
        }
}

TEST(DeviceEasyDiagnoseHost, CheckInfoFindsTheFirstFailureAndThrowsTheRightType) {
    using P = dr::potrf<Uplo::Lower>;
    const std::vector<int> good(5, 0);
    EXPECT_TRUE(device::check_info<P>(good).ok);
    EXPECT_NO_THROW(device::check_info_or_throw<P>(good.data(), 5));
    EXPECT_TRUE(device::check_info<P>(std::span<const int>{}).ok);
    const std::vector<int> mixed{0, 0, 3, 0, -2, 5, -3};
    const auto r = device::check_info<P>(mixed.data(), int(mixed.size()));
    EXPECT_FALSE(r);
    EXPECT_EQ(r.failures, 4);
    EXPECT_EQ(r.first, 2);
    EXPECT_EQ(r.info, 3);
    EXPECT_EQ(r.first_negative, 4);
    EXPECT_EQ(r.negative_info, -2);
    try {
        device::check_info_or_throw<P>(mixed);
        ADD_FAILURE() << "no throw";
    } catch (const batchlas::invalid_argument& e) {
        EXPECT_EQ(std::string(e.what()).rfind("potrf: argument 2 (A) is invalid", 0), 0u) << e.what();
        EXPECT_NE(std::string(e.what()).find("[matrix 4; 4 of 7 matrices failed]"), std::string::npos) << e.what();
    }
    const std::vector<int> pos{0, 0, 7};
    try {
        device::check_info_or_throw<P>(pos);
        ADD_FAILURE() << "no throw";
    } catch (const batchlas::convergence_error& e) {
        EXPECT_EQ(std::string(e.what()), "potrf: the leading minor of order 7 is not positive definite: a pivot <= 0 or NaN (info 7) "
                                         "[matrix 2; 1 of 3 matrices failed]");
    }
}

// Real kernels: one launch per routine, infos read back and decoded.
template <class L, class F> std::vector<int> run_infos(Dev& d, int batch, const device::WorkspaceSize& sz, F f) {
    int* out = d.alloc<int>(batch, -999);
    std::byte* gws = sz.global_bytes ? d.alloc<std::byte>(sz.global_bytes * batch, std::byte{0}) : nullptr;
    d.q().submit([&](sycl::handler& h) {
         auto slm = device::local_workspace<L>(h, sz);
         h.parallel_for(L::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(L::sg_size) {
             const auto ex = L::exec(it);
             const auto s = L::slot(it, batch);
             const int info = f(ex, s, L::workspace(it, slm, gws, sz));
             if (s.live && ex.leader()) out[s.b] = info;
         });
     }).wait_and_throw();
    return d.down(out, batch);
}

using DeviceEasyDiagnose = DeviceCoreTest<float>;

TEST_F(DeviceEasyDiagnose, PotrfInfosDecode) {
    using R = dr::potrf<Uplo::Lower>;
    for (int n : {6, 12, 40}) {  // Reg<8> packed 4 per work-group (a dead slot), Reg<16>, Cta<64>
        const int batch = 5, ld = n + 2;
        const long st = long(ld) * n;
        std::vector<float> h(std::size_t(st) * batch, 0.5f);  // off-diagonal poison
        const std::vector<int> bad_at{0, 1, 3, n - 1, 0};  // 0: SPD; else the order of the first non-PD minor
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < n; ++i) h[b * st + j * ld + i] = i == j ? (j + 1 == bad_at[b] ? -1.f : 1.f) : (i < j ? 0.5f : 0.f);
        float* a = dev.up(h);
        std::vector<int> got;
        device::with_tier<R, float>(dev.q().get_device(), n, [&]<class Tier>(Tier) {
            using L = device::launch<R, Tier, float>;
            got = run_infos<L>(dev, batch, L::buffer_size(n), [=](const auto& ex, auto s, const auto& ws) {
                return L::run(ex, device::mat(a + s.b * st, n, n, ld), ws, s.live);
            });
        });
        EXPECT_EQ(got, bad_at) << "n=" << n;
        const auto r = device::check_info<R>(got);
        EXPECT_EQ(r.failures, 3);
        EXPECT_EQ(r.first, 1);
        EXPECT_EQ(device::describe_info<R>(got[2]).rfind("potrf: the leading minor of order 3 is not positive definite", 0), 0u);
    }
    // Reg<8> forced at n = 10: the tier's bound, -2, A untouched.
    using L = device::launch<R, tier::Reg<8>, float>;
    const int n = 10;
    float* a = dev.alloc<float>(n * n * 3, 1.f);
    const auto got = run_infos<L>(dev, 3, L::buffer_size(n), [=](const auto& ex, auto s, const auto& ws) {
        return L::run(ex, device::mat(a + s.b * n * n, n, n, n), ws, s.live);
    });
    EXPECT_EQ(got, std::vector<int>(3, -2));
    EXPECT_EQ(device::describe_info<R>(got[0]).rfind("potrf: argument 2 (A) is invalid: not square, or n above the tier's bound", 0), 0u);
}

TEST_F(DeviceEasyDiagnose, GetrfGeqrfSytrfSytrsInfosDecode) {
    {  // getrf: column k - 1 zero -> U(k, k) == 0, info k
        using R = dr::getrf;
        using L = device::launch<R, tier::Reg<8>, float>;
        const int n = 6, batch = 3;
        const std::vector<int> zero_col{-1, 2, 5};
        std::vector<float> h(std::size_t(n) * n * batch, 0.f);
        for (int b = 0; b < batch; ++b)
            for (int j = 0; j < n; ++j)
                if (j != zero_col[b]) h[b * n * n + j * n + j] = 2.f, h[b * n * n + j * n + (j + 1) % n] = 0.25f;
        float* a = dev.up(h);
        int* piv = dev.alloc<int>(n * batch, 0);
        const auto got = run_infos<L>(dev, batch, L::buffer_size(n), [=](const auto& ex, auto s, const auto& ws) {
            return L::run(ex, device::mat(a + s.b * n * n, n, n, n), device::vec(piv + s.b * n, n), ws, s.live);
        });
        EXPECT_EQ(got, (std::vector<int>{0, 3, 6}));
        EXPECT_EQ(device::describe_info<R>(got[1]).rfind("getrf: U(3, 3) is exactly zero", 0), 0u);
    }
    {  // geqrf: tau shorter than min(m, n) -> -2 (counted from A)
        using R = dr::geqrf;
        device::with_tier<R, float>(dev.q().get_device(), 8, [&]<class Tier>(Tier) {
            using L = device::launch<R, Tier, float>;
            const int m = 9, n = 8;
            float* a = dev.alloc<float>(m * n * 2, 1.f);
            float* tau = dev.alloc<float>(n * 2, 0.f);
            const auto got = run_infos<L>(dev, 2, L::buffer_size(m, n), [=](const auto& ex, auto s, const auto& ws) {
                return L::run(ex, device::mat(a + s.b * m * n, m, n, m), device::vec(tau + s.b * n, n - 1 - s.b), ws);
            });
            EXPECT_EQ(got, (std::vector<int>{-2, -2}));
            EXPECT_EQ(device::describe_info<R>(got[0]).rfind("geqrf: argument 2 (tau) is invalid", 0), 0u);
        });
    }
    {  // sytrf Cta<32>: lda < n -> -4; sytrs: B with n - 1 rows -> -7 (LAPACK's numbers)
        using Rf = dr::sytrf<Uplo::Lower>;
        using Rs = dr::sytrs<Uplo::Lower>;
        using Lf = device::launch<Rf, tier::Cta<32>, float>;
        using Ls = device::launch<Rs, tier::Cta<32>, float>;
        const int n = 8;
        float* a = dev.alloc<float>(n * n, 1.f);
        float* bm = dev.alloc<float>(n * 2, 1.f);
        int* piv = dev.alloc<int>(n, 1);
        const auto f = run_infos<Lf>(dev, 1, Lf::buffer_size(n), [=](const auto& ex, auto, const auto& ws) {
            return Lf::run(ex, device::mat(a, n, n, n - 1), device::vec(piv, n), ws);
        });
        EXPECT_EQ(f, std::vector<int>{-4});
        const auto s = run_infos<Ls>(dev, 1, Ls::buffer_size(n, 1), [=](const auto& ex, auto, const auto& ws) {
            return Ls::run(ex, device::mat(a, n, n, n), device::vec(piv, n), device::mat(bm, n - 1, 1, n), ws);
        });
        EXPECT_EQ(s, std::vector<int>{-7});
        EXPECT_EQ(device::describe_info<Rf>(f[0]).rfind("sytrf: argument 4 (LDA) is invalid", 0), 0u);
        EXPECT_EQ(device::describe_info<Rs>(s[0]).rfind("sytrs: argument 7 (B) is invalid", 0), 0u);
    }
}

}  // namespace
