// SPDX-License-Identifier: MIT
// src/select/select.hh on a synthetic choice variant and its own orders (no GPU, no kernel),
// then the batch policy every public entry point shares, on a real queue.
// docs/design/flat-kernel-selection.md §5 and §8.5.

#include <gtest/gtest.h>

#include <batchlas/blas/functions.hh>
#include <batchlas/error.hh>
#include <batchlas/settings.hh>
#include <batchlas/util/env.hh>

#include <src/ops/gemm/choice.hh>
#include <src/ops/gemv/choice.hh>
#include <src/ops/geqrf/choice.hh>
#include <src/ops/gesv/choice.hh>
#include <src/ops/gesvd/choice.hh>
#include <src/ops/getrf/choice.hh>
#include <src/ops/getri/choice.hh>
#include <src/ops/getrs/choice.hh>
#include <src/ops/hemm/choice.hh>
#include <src/ops/her2k/choice.hh>
#include <src/ops/herk/choice.hh>
#include <src/ops/orgqr/choice.hh>
#include <src/ops/ormqr/choice.hh>
#include <src/ops/posv/choice.hh>
#include <src/ops/potrf/choice.hh>
#include <src/ops/spmm/choice.hh>
#include <src/ops/syev/choice.hh>
#include <src/ops/symm/choice.hh>
#include <src/ops/syr2k/choice.hh>
#include <src/ops/syrk/choice.hh>
#include <src/ops/trmm/choice.hh>
#include <src/ops/trsm/choice.hh>
#include <src/select/coverage.hh>
#include <src/select/select.hh>
#include <tests/masked_contract.hh>
#include <tests/test_utils.hh>

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unistd.h>
#include <utility>
#include <variant>
#include <vector>

namespace sel = batchlas::select;
using batchlas::ScopedEnvVar;

namespace {

struct Tiny : sel::NoFields<"tiny"> {};
struct Cta : sel::NoFields<"cta"> {};
struct Blocked : sel::NoFields<"blocked"> {};
struct Vendor : sel::NoFields<"vendor"> {};
struct Lpanel {
    int panel = 8;
    static constexpr std::string_view name = "lpanel";
    static constexpr std::array<std::string_view, 1> fields{"panel"};
    std::array<int, 1> values() const { return {panel}; }
    static Lpanel from(std::array<int, 1> v) { return {v[0]}; }
    bool operator==(const Lpanel&) const = default;
};
struct Wide {  // two fields, never a candidate
    int a = 0, b = 0;
    static constexpr std::string_view name = "wide";
    static constexpr std::array<std::string_view, 2> fields{"a", "b"};
    std::array<int, 2> values() const { return {a, b}; }
    static Wide from(std::array<int, 2> v) { return {v[0], v[1]}; }
    bool operator==(const Wide&) const = default;
};

using C = std::variant<Tiny, Cta, Lpanel, Wide, Blocked, Vendor>;
const std::array<C, 6> kCands{Tiny{}, Cta{}, Lpanel{8}, Lpanel{16}, Blocked{}, Vendor{}};
const std::array<C, 4> kNoVendor{Tiny{}, Cta{}, Lpanel{8}, Blocked{}};
constexpr std::array<std::string_view, 2> kLastResort{"blocked", "vendor"};
const sel::Rules kRules{kLastResort};

using Pred = std::function<bool(const C&)>;
const Pred kAll = [](const C&) { return true; };
Pred only(std::set<std::string> allowed) {
    return [allowed](const C& c) { return allowed.count(sel::to_string(c)) > 0; };
}
Pred all_but(std::set<std::string> banned) {
    return [banned](const C& c) { return banned.count(sel::to_string(c)) == 0; };
}

sel::Key key(const char* uplo, std::int64_t n, std::int64_t batch) {
    return {{"uplo", uplo}, {"n", n}, {"batch", batch}};
}

/// The op's order for every key, best first.
void rank(const std::string& op, std::vector<std::string> best_first) {
    sel::testing::set_order(op, [best_first](std::string_view, const sel::Key&) { return best_first; });
}

C choose(const std::string& device, const sel::Key& k, const Pred& ok = kAll, const std::string& op = "synth") {
    return sel::choose(op, "float", sel::device_from_key(device), k, kCands, ok, kRules);
}

std::string S(const C& c) { return sel::to_string(c); }

batchlas::coverage::Shape shape(std::int64_t n, std::int64_t batch) {
    return {.scalar = batchlas::ScalarKind::F32, .backend = batchlas::Backend::CUDA, .m = n, .n = n, .k = n,
            .batch = batch};
}

class Select : public ::testing::Test {
protected:
    void SetUp() override { sel::testing::reset_warnings(); }
    void TearDown() override { sel::testing::clear_orders(); }
};

// ---- spelling -------------------------------------------------------------------------

TEST(SelectSpelling, LongFormRoundTrips) {
    EXPECT_EQ(S(Tiny{}), "tiny");
    EXPECT_EQ(S(Lpanel{8}), "lpanel:panel=8");
    EXPECT_EQ(S(Wide{3, -4}), "wide:a=3:b=-4");
    std::vector<C> all(kCands.begin(), kCands.end());
    all.push_back(Wide{3, -4});
    for (const C& c : all) {
        const auto back = sel::parse<C>(S(c));
        ASSERT_TRUE(back) << S(c);
        EXPECT_EQ(*back, c) << S(c);
    }
    EXPECT_NE(*sel::parse<C>("lpanel:panel=16"), C{Lpanel{8}});
}

TEST(SelectSpelling, PositionalAndNamedFields) {
    EXPECT_EQ(*sel::parse<C>("lpanel:16"), C{Lpanel{16}});
    EXPECT_EQ(*sel::parse<C>("wide:3:4"), (C{Wide{3, 4}}));
    EXPECT_EQ(*sel::parse<C>("wide:b=4:a=3"), (C{Wide{3, 4}}));
    EXPECT_EQ(*sel::parse<C>("wide:3:b=4"), (C{Wide{3, 4}}));
}

TEST(SelectSpelling, EveryRejection) {
    const std::vector<std::pair<std::string, std::string>> bad{
        {"", "unknown family"},          {"huge", "unknown family"},
        {"LPANEL:8", "unknown family"},  {" tiny", "unknown family"},
        {"lpanel:size=8", "unknown field 'size'"},
        {"lpanel", "takes 1 field(s), got 0"}, {"lpanel:8:9", "takes 1 field(s), got 2"},
        {"tiny:1", "takes 0 field(s), got 1"}, {"lpanel:8:", "takes 1 field(s), got 2"},
        {"lpanel:eight", "not an integer"},    {"lpanel:8x", "not an integer"},
        {"lpanel:8 ", "not an integer"},       {"lpanel:panel=", "not an integer"},
        {"lpanel:", "not an integer"},         {"wide:a=1:a=2", "given twice"},
        {"wide:b=4:3", "given twice"},
    };
    for (const auto& [text, why] : bad) {
        std::string err;
        EXPECT_FALSE(sel::parse<C>(text, &err)) << "'" << text << "'";
        EXPECT_NE(err.find(why), std::string::npos) << "'" << text << "' -> " << err;
    }
}

// ---- the ranked walk and the last resort -------------------------------------------------

TEST_F(Select, RankedWalkSkipsUnrunnableAndNonCandidates) {
    rank("synth", {"lpanel:panel=32", "lpanel:8", "vendor", "cta"});
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024))), "lpanel:panel=8");
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), all_but({"lpanel:panel=8"}))), "vendor");
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), all_but({"lpanel:panel=8", "vendor"}))), "cta");
}

TEST_F(Select, AnOrderWithABadSpellingFailsLoudly) {
    rank("synth", {"lpanel:x", "vendor"});
    EXPECT_THROW(choose("sm_120", key("L", 64, 1024)), batchlas::internal_error);
}

// Without rules, and past rules none of whose kernels run, the trace says so.
TEST_F(Select, LastResortIsTagged) {
    ScopedEnvVar trace("BATCHLAS_SELECT_TRACE", "1");
    auto traced = [](const Pred& ok) {
        ::testing::internal::CaptureStderr();
        {
            const C c = choose("cpu", key("L", 64, 1024), ok);
            sel::TraceScope ts("synth", c, shape(64, 1024));
        }
        return ::testing::internal::GetCapturedStderr();
    };
    EXPECT_EQ(traced(kAll), "synth float n=64 batch=1024 -> blocked  [last resort]\n");
    rank("synth", {"vendor"});
    EXPECT_EQ(traced(all_but({"vendor"})), "synth float n=64 batch=1024 -> blocked  [last resort]\n");
}

// An Apple GPU is keyed by its chip, from the device name.
TEST(SelectDevice, AppleKeyIsTheChipName) {
    EXPECT_EQ(sel::apple_device_key("Apple M5 Max"), "apple_m5_max");
    EXPECT_EQ(sel::apple_device_key("Apple M2 Ultra"), "apple_m2_ultra");
    EXPECT_EQ(sel::apple_device_key("  Apple   M4 "), "apple_m4");
    EXPECT_EQ(sel::apple_device_key("M3 Pro"), "apple_m3_pro");
    const sel::Device d = sel::device_from_key("apple_m5_max");
    EXPECT_EQ(d.family, "apple");
}

// describe() on a real Apple GPU: the chip key, not the generic "gpu" it had before.
TEST(SelectDevice, DescribeKeysAnAppleGpuByItsName) {
    const auto gpus = batchlas::Device::get_devices(batchlas::DeviceType::GPU);
    if (gpus.empty() || gpus.front().get_vendor() != batchlas::Vendor::APPLE) GTEST_SKIP() << "no Apple GPU";
    const sel::Device& d = sel::describe(gpus.front(), batchlas::Backend::SYCL, false);
    EXPECT_EQ(d.key, sel::apple_device_key(gpus.front().get_name()));
    EXPECT_EQ(d.key.rfind("apple_m", 0), 0u) << d.key;
    EXPECT_EQ(d.family, "apple");
    EXPECT_EQ(d.slm_per_item, 8);
}

TEST_F(Select, LastResortOrderThenThrow) {
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024))), "blocked");
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), only({"cta", "vendor"}))), "vendor");
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), only({"lpanel:panel=16", "cta"}))), "cta");
    rank("synth", {"tiny"});
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), all_but({"tiny"}))), "blocked");
    try {
        choose("sm_120", key("L", 64, 1024), [](const C&) { return false; });
        ADD_FAILURE() << "no throw";
    } catch (const batchlas::unsupported& e) {
        EXPECT_STREQ(e.what(), "synth: no runnable kernel on sm_120");
    }
}

// ---- pins -------------------------------------------------------------------------------

const std::vector<std::string> kPinOrder{"vendor", "lpanel:8", "cta"};

std::string pin_error(const std::string& pin, const Pred& ok = kAll) {
    sel::ScopedPin<C> p("synth", pin);
    try {
        choose("sm_120", key("L", 64, 1024), ok);
    } catch (const batchlas::invalid_argument& e) {
        return e.what();
    }
    return "<no throw>";
}

TEST_F(Select, BadPinsThrow) {
    rank("synth", kPinOrder);
    EXPECT_NE(pin_error("huge").find("synth: ScopedPin=\"huge\" is not a valid choice"), std::string::npos);
    EXPECT_NE(pin_error("lpanel:32").find("lpanel:panel=32 is not a compiled synth float candidate"),
              std::string::npos);
    EXPECT_NE(pin_error("wide:1:2").find("not a compiled"), std::string::npos);
    EXPECT_NE(pin_error("cta", all_but({"cta"})).find("cta cannot run this shape on sm_120"), std::string::npos);
    EXPECT_EQ(pin_error("vendor", all_but({"vendor"})), "<no throw>");  // a class word, like native
    // There are no aliases: origin:algorithm spellings are not choices.
    for (const char* old : {"native:tiny", "native:lpanel", "vendor:auto", "auto:auto", "netlib"})
        EXPECT_NE(pin_error(old).find("is not a valid choice: '" + std::string(old) + "'"),
                  std::string::npos)
            << old;
    EXPECT_EQ(pin_error("cta"), "<no throw>");
}

// Bare `vendor` is a class word (§12): with no runnable vendor candidate -- none compiled, or
// a vendor-free build -- it warns once per op and runs the automatic choice instead of throwing.
TEST_F(Select, VendorPinWithNoRunnableVendorFallsBackToAutoAndWarnsOnce) {
    rank("synth", kPinOrder);
    rank("synth2", kPinOrder);
    sel::ScopedPin<C> p("synth", "vendor");
    sel::ScopedPin<C> p2("synth2", "vendor");
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024))), "vendor");
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), only({"tiny", "vendor"}))), "vendor");  // pinned over the order
    ::testing::internal::CaptureStderr();
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), all_but({"vendor"}))), "lpanel:panel=8");
    EXPECT_EQ(S(sel::choose("synth", "float", sel::device_from_key("sm_120"), key("L", 64, 1024), kNoVendor, kAll,
                            kRules)),
              "lpanel:panel=8");
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), all_but({"vendor"}), "synth2")), "lpanel:panel=8");
    const std::string err = ::testing::internal::GetCapturedStderr();
    EXPECT_EQ(err, "batchlas: synth pinned \"vendor\", but no vendor candidate can run this shape on sm_120; "
                   "using the automatic choice\n"
                   "batchlas: synth2 pinned \"vendor\", but no vendor candidate can run this shape on sm_120; "
                   "using the automatic choice\n");
}

// A strict class word that cannot serve the shape throws instead of running Auto.
TEST_F(Select, StrictClassWordPinThrowsInsteadOfFallingBack) {
    rank("synth", kPinOrder);
    auto strict_error = [](const std::string& pin, const Pred& ok) -> std::string {
        sel::ScopedPin<C> p("synth", pin, sel::StrictPin{});
        try {
            return S(choose("sm_120", key("L", 64, 1024), ok));
        } catch (const batchlas::invalid_argument& e) {
            return e.what();
        }
    };
    EXPECT_EQ(strict_error("vendor", kAll), "vendor");
    EXPECT_EQ(strict_error("native", kAll), "lpanel:panel=8");
    EXPECT_EQ(strict_error("cta", kAll), "cta");
    EXPECT_EQ(strict_error("vendor", all_but({"vendor"})),
              "synth: ScopedPin=\"vendor\" (strict): no vendor candidate can run this shape on sm_120");
    EXPECT_EQ(strict_error("native", only({"vendor"})),
              "synth: ScopedPin=\"native\" (strict): no native candidate can run this shape on sm_120");
    EXPECT_EQ(pin_error("vendor", all_but({"vendor"})), "<no throw>") << "an ordinary pin still falls back";
    {
        sel::ScopedPin<C> outer("synth", "vendor", sel::StrictPin{});
        sel::ScopedPin<C> inner("synth", "vendor");
        EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), all_but({"vendor"}))), "lpanel:panel=8")
            << "strictness belongs to the innermost pin";
    }
}

TEST_F(Select, ConcretePinsAndNormalisation) {
    rank("synth", kPinOrder);
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024))), "vendor");
    const std::vector<std::pair<std::string, std::string>> pins{
        {"tiny", "tiny"}, {"lpanel:16", "lpanel:panel=16"}, {"  LPanel:Panel=16 ", "lpanel:panel=16"},
        {"Blocked", "blocked"}, {"blocked", "blocked"}};
    for (const auto& [pin, want] : pins) {
        sel::ScopedPin<C> p("synth", pin);
        EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024))), want) << pin;
    }
    sel::ScopedPin<C> p("synth", C{Lpanel{16}});
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024))), "lpanel:panel=16");
}

TEST_F(Select, NativePinTakesBestRunnableNonVendor) {
    rank("synth", kPinOrder);
    sel::ScopedPin<C> p("synth", "native");
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024))), "lpanel:panel=8");
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), all_but({"lpanel:panel=8"}))), "cta");
    // Nothing native in the order runs: the last resort, still skipping vendor.
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), all_but({"lpanel:panel=8", "cta"}))), "blocked");
}

TEST_F(Select, NativePinWithNoRunnableNativeFallsBackToAutoAndWarnsOnce) {
    rank("synth", {"lpanel:8", "vendor"});
    sel::ScopedPin<C> p("synth", "native");
    ::testing::internal::CaptureStderr();
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), only({"vendor"}))), "vendor");
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024), only({"vendor"}))), "vendor");
    const std::string err = ::testing::internal::GetCapturedStderr();
    EXPECT_EQ(err, "batchlas: synth pinned \"native\", but no native candidate can run this shape on sm_120; "
                   "using the automatic choice\n");
}

TEST_F(Select, ScopedPinNestsRestoresAndIsPerOp) {
    rank("synth", kPinOrder);
    {
        sel::ScopedPin<C> outer("synth", C{Tiny{}});
        {
            sel::ScopedPin<C> inner("synth", C{Cta{}});
            sel::ScopedPin<C> other("other_op", C{Blocked{}});
            EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024))), "cta");
        }
        EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024))), "tiny");
    }
    EXPECT_EQ(S(choose("sm_120", key("L", 64, 1024))), "vendor");
}

TEST_F(Select, EnvPinIsReadOnEveryCallAndScopedPinBeatsIt) {
    rank("potrf", kPinOrder);
    auto pick = [] { return S(choose("sm_120", key("L", 64, 1024), kAll, "potrf")); };
    ScopedEnvVar clear("BATCHLAS_POTRF_ROUTE", nullptr);
    EXPECT_EQ(pick(), "vendor");
    {
        ScopedEnvVar a("BATCHLAS_POTRF_ROUTE", "cta");
        EXPECT_EQ(pick(), "cta");
        {
            ScopedEnvVar b("BATCHLAS_POTRF_ROUTE", "native");
            EXPECT_EQ(pick(), "lpanel:panel=8");
        }
        EXPECT_EQ(pick(), "cta");
        {
            sel::ScopedPin<C> p("potrf", C{Tiny{}});
            EXPECT_EQ(pick(), "tiny");
        }
        {
            sel::ScopedPin<C> p("potrf", "auto");
            EXPECT_EQ(pick(), "vendor");
        }
        ScopedEnvVar bad("BATCHLAS_POTRF_ROUTE", "regsiter_tiled");
        try {
            pick();
            ADD_FAILURE() << "no throw";
        } catch (const batchlas::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("BATCHLAS_POTRF_ROUTE=\"regsiter_tiled\""), std::string::npos);
        }
    }
    EXPECT_EQ(pick(), "vendor");
}

TEST(SelectNativeFacts, OverTheCandidateList) {
    const auto f = sel::native_facts(kCands, only({"vendor"}));
    EXPECT_TRUE(f.existed);
    EXPECT_EQ(f.supported, 0);
    EXPECT_EQ(sel::native_facts(kCands, only({"lpanel:panel=16"})).supported, 1);
    const std::array<C, 1> vendor_only{Vendor{}};
    EXPECT_FALSE(sel::native_facts(vendor_only, kAll).existed);
}

// ---- trace ------------------------------------------------------------------------------

TEST_F(Select, TraceLinesAndIndentation) {
    rank("synth", {"lpanel:8", "cta", "vendor"});
    rank("child", {"cta"});
    ScopedEnvVar trace("BATCHLAS_SELECT_TRACE", "1");
    ::testing::internal::CaptureStderr();
    {
        const C c = choose("sm_120", key("L", 64, 1024), all_but({"cta"}));
        sel::TraceScope ts("synth", c, shape(64, 1024));
        {
            const C k = choose("sm_120", key("L", 64, 1024), kAll, "child");
            sel::TraceScope tk("child", k, shape(64, 1024));
            const C g = choose("sm_120", key("L", 64, 1024), kAll, "child");
            sel::TraceScope tg("child", g, shape(64, 1024));
        }
    }
    {
        sel::ScopedPin<C> p("synth", C{Tiny{}});
        const C c = choose("sm_120", key("L", 64, 1024));
        sel::TraceScope ts("synth", c, shape(64, 1024));
    }
    {
        const C c = choose("sm_120", key("L", 64, 1024), only({"tiny", "blocked"}));
        sel::TraceScope ts("synth", c, shape(64, 1024));
    }
    sel::TraceScope stray("synth", C{Cta{}}, shape(8, 8));
    const std::string err = ::testing::internal::GetCapturedStderr();
    EXPECT_EQ(err,
              "synth float n=64 batch=1024 -> lpanel:panel=8  [rules]\n"
              "  child float n=64 batch=1024 -> cta  [rules]\n"
              "    child float n=64 batch=1024 -> cta  [rules]\n"
              "synth float n=64 batch=1024 -> tiny  [pinned]\n"
              "synth float n=64 batch=1024 -> blocked  [last resort]\n"
              "synth float n=8 batch=8 -> cta  [untraced]\n");
}

// describe() keys its memo on the vendor flag, and device_of fills it from the asking op's
// library group: each group's own compile-time predicate, none for an op without a vendor.
TEST(SelectDevice, VendorFlagIsTheOpsLibraryGroupAndPartOfTheMemoKey) {
    const batchlas::Device dev = batchlas::Device::default_device();
#if BATCHLAS_HAS_SYCL_BACKEND && !BATCHLAS_HAS_CUDA_BACKEND
    constexpr auto B = batchlas::Backend::SYCL;  // the Metal build's only GPU backend
#else
    constexpr auto B = batchlas::Backend::CUDA;
#endif
    const sel::Device& without = sel::describe(dev, B, false);
    const sel::Device& with = sel::describe(dev, B, true);
    EXPECT_FALSE(without.has_vendor);
    EXPECT_TRUE(with.has_vendor);
    EXPECT_EQ(&sel::describe(dev, B, true), &with);  // memoized
    batchlas::Queue q(dev, B);
    EXPECT_FALSE(sel::device_of<B>(q).has_vendor);
    EXPECT_EQ(sel::device_of<B>(q, sel::Lib::level3).has_vendor, sel::level3_vendor_available<B>);
    EXPECT_EQ(sel::device_of<B>(q, sel::Lib::factorization).has_vendor, sel::factorization_vendor_available<B>);
    EXPECT_EQ(sel::device_of<B>(q, sel::Lib::solver).has_vendor, sel::solver_vendor_available<B>);
    EXPECT_EQ(sel::device_of<B>(q, sel::Lib::sparse).has_vendor, sel::sparse_vendor_available<B>);
}

// A field-less op's candidates<T>() is all_of: declaration order is its tie-break order.
TEST(SelectDevice, AllOfListsTheVariantInDeclarationOrder) {
    const auto all = sel::all_of<C>();
    ASSERT_EQ(all.size(), std::variant_size_v<C>);
    EXPECT_EQ(S(all.front()), "tiny");
    EXPECT_EQ(S(all.back()), "vendor");
}

// The capture mode of run_factor_grid.sh / route_diff.sh: coverage on, trace off, so no
// decision is noted and the row's scalar/backend/uplo must come from the shape alone.
// threadsafe: the child re-executes the binary instead of forking a process whose SYCL runtime
// already started threads (an AdaptiveCpp child hangs). It re-runs this body, so the path is fixed.
struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& name) : path(std::filesystem::temp_directory_path() / name) {
        std::filesystem::create_directories(path);
    }
    ~TempDir() { std::filesystem::remove_all(path); }
};

TEST(SelectCoverageDeathTest, RowCarriesScalarBackendAndUploWithTraceOff) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    std::filesystem::remove_all(std::filesystem::temp_directory_path() / "select_tests.coverage");
    TempDir dir("select_tests.coverage");
    const std::string out = (dir.path / "cov").string();
    auto child = [&] {
        ScopedEnvVar trace("BATCHLAS_SELECT_TRACE", nullptr);
        ScopedEnvVar cov("BATCHLAS_COVERAGE_OUT", out.c_str());
        batchlas::coverage::g_dynamic_enabled = true;  // latched at static init
        const batchlas::coverage::Shape s{.scalar = batchlas::ScalarKind::C64, .backend = batchlas::Backend::CUDA,
                                          .m = 64, .n = 64, .k = 64, .batch = 1024, .uplo = batchlas::Uplo::Upper};
        { sel::TraceScope ts("potrf", C{Cta{}}, s, sel::NativeFacts{true, 0}); }
        std::exit(0);  // emit() runs from atexit
    };
    EXPECT_EXIT(child(), ::testing::ExitedWithCode(0), "");
    std::vector<std::string> row;
    for (const auto& ent : std::filesystem::directory_iterator(dir.path)) {
        std::ifstream in(ent.path());
        for (std::string line; std::getline(in, line);)
            if (line.rfind("reached,potrf,", 0) == 0) {
                ASSERT_TRUE(row.empty()) << "second potrf row: " << line;
                for (auto f : sel::detail::split(line, ',')) row.emplace_back(f);
            }
    }
    ASSERT_GE(row.size(), 16u);
    EXPECT_EQ(row[2], "complex<double>");
    EXPECT_EQ(row[3], "CUDA");
    EXPECT_EQ(row[6], "64");
    EXPECT_EQ(row[8], "1024");
    EXPECT_EQ(row[9], "native");
    EXPECT_EQ(row[10], "cta");
    EXPECT_EQ(row[12], "1");  // native_route_existed, from the NativeFacts passed in
    EXPECT_EQ(row[13], "0");  // native_route_supported: 0, not the old constant -1
    EXPECT_EQ(row[15], std::to_string(static_cast<int>(batchlas::Uplo::Upper)));
}

TEST_F(Select, TraceIsSilentWhenOff) {
    rank("synth", {"tiny"});
    ScopedEnvVar trace("BATCHLAS_SELECT_TRACE", nullptr);
    ::testing::internal::CaptureStderr();
    {
        const C c = choose("sm_120", key("L", 64, 1024));
        sel::TraceScope ts("synth", c, shape(64, 1024));
    }
    EXPECT_EQ(::testing::internal::GetCapturedStderr(), "");
}

}  // namespace

// One batch policy across every public entry point (WP3): an empty batch is a no-op, and a
// heterogeneous batch never reaches a family that reads one (n, ld, stride) for the whole batch.
// These run real calls on a real queue, unlike the synthetic tests above.
namespace {

using batchlas::Backend;
using batchlas::MatrixFormat;
template <typename Scalar>
using Dense = batchlas::MatrixView<Scalar, MatrixFormat::Dense>;
template <typename Scalar>
using RealOf = typename batchlas::base_type<Scalar>::type;

template <typename Scalar, Backend B>
struct PolicyConfig {
    using ScalarType = Scalar;
    static constexpr Backend BackendVal = B;
};
using PolicyTuple = decltype(std::tuple_cat(
#if BATCHLAS_HAS_HOST_BACKEND && BATCHLAS_HAS_CPU_TARGET
    std::tuple<PolicyConfig<float, Backend::NETLIB>, PolicyConfig<std::complex<double>, Backend::NETLIB>>{},
#endif
#if BATCHLAS_HAS_CUDA_BACKEND
    std::tuple<PolicyConfig<float, Backend::CUDA>, PolicyConfig<std::complex<double>, Backend::CUDA>>{},
#endif
#if BATCHLAS_HAS_ROCM_BACKEND
    std::tuple<PolicyConfig<float, Backend::ROCM>, PolicyConfig<std::complex<double>, Backend::ROCM>>{},
#endif
    std::tuple<>{}));
using PolicyTypes = test_utils::tuple_to_types<PolicyTuple>::type;

template <typename Config>
class BatchPolicy : public test_utils::BatchLASTest<Config> {};
TYPED_TEST_SUITE(BatchPolicy, PolicyTypes);

// Every op once, by name, on `batch` items of order n at a padded ld, a stride that is not
// ld * n and inc 2; with `het`, A, B and C carry active orders {n, n-3, n, n-5, ...}. Every
// buffer starts as a large finite sentinel, so a write anywhere shows.
template <typename Scalar, Backend B>
struct OpBattery {
    static constexpr int n = 8, ld = 11, stride = 11 * 8 + 5;
    batchlas::Queue& q;
    int batch;
    batchlas::Span<std::byte> ws;
    batchlas::UnifiedVector<Scalar> a, b, c, vx, vy, vals, tau;
    batchlas::UnifiedVector<RealOf<Scalar>> w;
    batchlas::UnifiedVector<std::int64_t> piv;
    batchlas::UnifiedVector<std::int32_t> info;
    batchlas::UnifiedVector<int> act, ro, ci;
    batchlas::UnifiedVector<Scalar*> pa, pb, pc;  // the per-item pointer arrays a vendor batched call fills
    batchlas::Span<const std::uint8_t> mask, mask_a;  // every view's batch mask; A and the CSR take mask_a if set
    // Every route's pivots are 1-based int64.
    static constexpr std::size_t piv_bytes = sizeof(std::int64_t);

    static Scalar sentinel() { return Dense<Scalar>::make(RealOf<Scalar>(-999), RealOf<Scalar>(777)); }
    std::size_t items() const { return std::size_t(std::max(batch, 1)); }
    std::size_t len() const { return std::size_t(stride) * items() + 64; }
    OpBattery(batchlas::Queue& queue, int nbatch, batchlas::Span<std::byte> work)
        : q(queue), batch(nbatch), ws(work), a(len(), sentinel()), b(len(), sentinel()), c(len(), sentinel()),
          vx(len(), sentinel()), vy(len(), sentinel()), vals(len(), sentinel()), tau(len(), sentinel()),
          w(len(), RealOf<Scalar>(-999)), piv(len(), -999), info(len(), -999), act(items(), n), ro(len(), 0),
          ci(len(), 0), pa(items(), nullptr), pb(items(), nullptr), pc(items(), nullptr) {
        constexpr int drop[4] = {0, 3, 0, 5};
        for (std::size_t i = 0; i < items(); ++i) act[i] = n - drop[i % 4];
        for (int i = 0; i <= n; ++i) ro[i] = i;
        for (int i = 0; i < n; ++i) ci[i] = (i + 3) % n;
    }
    Dense<Scalar> view(batchlas::UnifiedVector<Scalar>& buf, bool het) {
        Scalar** ptrs = &buf == &a ? pa.data() : (&buf == &b ? pb.data() : pc.data());
        Dense<Scalar> v(buf.data(), n, n, ld, stride, batch, ptrs);
        if (het) v = v.with_active_dims(act.to_span(), act.to_span());
        const auto m = &buf == &a && !mask_a.empty() ? mask_a : mask;
        return m.empty() ? v : v.with_batch_mask(m);
    }
    batchlas::VectorView<Scalar> vec(batchlas::UnifiedVector<Scalar>& buf) {
        const batchlas::VectorView<Scalar> v{buf.data(), n, batch, 2, 2 * n + 3};
        return mask.empty() ? v : v.with_batch_mask(mask);
    }
    batchlas::MatrixView<Scalar, MatrixFormat::CSR> csr() {
        const batchlas::MatrixView<Scalar, MatrixFormat::CSR> v{vals.data(), ro.data(), ci.data(), n, n,
                                                           batchlas::NonZeros{n}, n + 2, 0, batch};
        const auto m = mask_a.empty() ? mask : mask_a;
        return m.empty() ? v : v.with_batch_mask(m);
    }
    // Well-posed inputs: each item's n x n block of A, B and C Hermitian and diagonally dominant
    // (item-dependent), identity pivots, tau 1/2. The padding keeps the sentinel.
    void prime() {
        for (auto* buf : {&a, &b, &c})
            for (std::size_t it = 0; it < items(); ++it)
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < n; ++i) {
                        const RealOf<Scalar> re = i == j ? RealOf<Scalar>(2 * n + it) : RealOf<Scalar>(0.25) * RealOf<Scalar>(i + j + 1);
                        const RealOf<Scalar> im = i == j ? RealOf<Scalar>(0) : RealOf<Scalar>(0.125) * RealOf<Scalar>(i > j ? i - j : j - i);
                        (*buf)[it * stride + std::size_t(j) * ld + i] = Dense<Scalar>::make(re, i > j ? im : -im);
                    }
        for (std::size_t k = 0; k < std::size_t(n) * items(); ++k) {
            const std::int64_t p = std::int64_t(k % n) + 1;
            std::memcpy(reinterpret_cast<std::byte*>(piv.data()) + k * piv_bytes, &p, piv_bytes);  // little-endian
        }
        for (std::size_t k = 0; k < tau.size(); ++k) tau[k] = Scalar(0.5);
    }
    // Every per-item output region, for the masked policy checks.
    std::vector<masked_contract::Output> outputs() {
        const auto sv = [](const char* name, const auto& v, std::size_t per) {
            const std::size_t bytes = per * sizeof(*v.data());
            return masked_contract::Output{name, reinterpret_cast<const std::byte*>(v.data()), bytes, bytes};
        };
        return {sv("A", a, stride),     sv("B", b, stride),       sv("C", c, stride), sv("x", vx, 2 * n + 3),
                sv("y", vy, 2 * n + 3), sv("vals", vals, n + 2), sv("w", w, n),      sv("tau", tau, n),
                {"piv", reinterpret_cast<const std::byte*>(piv.data()), n * piv_bytes, n * piv_bytes},
                sv("info", info, 1)};
    }
    batchlas::Span<RealOf<Scalar>> wspan() { return {w.data(), std::size_t(n) * items()}; }
    batchlas::Span<Scalar> tspan() { return {tau.data(), std::size_t(n) * items()}; }
    batchlas::Span<std::int64_t> pspan() { return {piv.data(), std::size_t(n) * items()}; }
    batchlas::Span<std::int32_t> ispan() { return {info.data(), items()}; }

    using Calls = std::vector<std::pair<std::string, std::function<void()>>>;
    Calls calls(bool het) {
        using namespace batchlas;
        const Scalar one = Scalar(1), half = Scalar(0.5);
        const auto A = view(a, het), Bv = view(b, het), Cv = view(c, het);
        const auto L = Uplo::Lower;
        const auto N = Transpose::NoTrans;
        Calls out = {
            {"gemm", [=, this] { gemm<B, Scalar>(q, A, Bv, Cv, one, half, N, N); }},
            {"gemv", [=, this] { gemv<B, Scalar>(q, A, vec(vx), vec(vy), one, half, N); }},
            {"trsm", [=, this] { trsm<B, Scalar>(q, A, Bv, one, Side::Left, L, N, Diag::NonUnit); }},
            {"trmm", [=, this] { trmm<B, Scalar>(q, A, Bv, Cv, one, Side::Left, L, N, Diag::NonUnit); }},
            {"potrf", [=, this] { potrf<B, Scalar>(q, A, L, ws, ispan()); }},
            {"getrf", [=, this] { getrf<B, Scalar>(q, A, pspan(), ws, ispan()); }},
            {"getrs", [=, this] { getrs<B, Scalar>(q, A, Bv, N, pspan(), ws); }},
            {"getri", [=, this] { getri<B, Scalar>(q, A, Cv, pspan(), ws, ispan()); }},
            {"geqrf", [=, this] { geqrf<B, Scalar>(q, A, tspan(), ws); }},
            {"orgqr", [=, this] { orgqr<B, Scalar>(q, A, tspan(), ws); }},
            {"ormqr", [=, this] { ormqr<B, Scalar>(q, A, Cv, Side::Left, N, tspan(), ws); }},
            {"syev", [=, this] { syev<B, Scalar>(q, A, wspan(), JobType::EigenVectors, L, ws, ispan()); }},
            {"gesvd", [=, this] { gesvd<B, Scalar>(q, A, wspan(), Bv, Cv, SvdVectors::All, SvdVectors::All, ws,
                                                   ispan()); }},
            {"gesv", [=, this] { gesv<B, Scalar>(q, A, Bv, pspan(), ws, ispan()); }},
            {"posv", [=, this] { posv<B, Scalar>(q, A, Bv, L, ws, ispan()); }},
            {"spmm", [=, this] { spmm<B, Scalar, MatrixFormat::CSR>(q, csr(), Bv, Cv, one, half, N, N, ws); }},
        };
        if constexpr (is_std_complex_v<Scalar>) {
            out.emplace_back("hemm", [=, this] { hemm<B, Scalar>(q, A, Bv, Cv, one, half, Side::Left, L); });
            out.emplace_back("herk",
                             [=, this] { herk<B, Scalar>(q, A, Cv, RealOf<Scalar>(1), RealOf<Scalar>(0.5), L, N); });
            out.emplace_back("her2k", [=, this] { her2k<B, Scalar>(q, A, Bv, Cv, one, RealOf<Scalar>(0.5), L, N); });
        } else {
            out.emplace_back("symm", [=, this] { symm<B, Scalar>(q, A, Bv, Cv, one, half, Side::Left, L); });
            out.emplace_back("syrk", [=, this] { syrk<B, Scalar>(q, A, Cv, one, half, L, N); });
            out.emplace_back("syr2k", [=, this] { syr2k<B, Scalar>(q, A, Bv, Cv, one, half, L, N); });
        }
        return out;
    }
    std::vector<std::pair<std::string, std::function<std::size_t()>>> sizes() {
        using namespace batchlas;
        const auto A = view(a, false), Bv = view(b, false), Cv = view(c, false);
        const auto N = Transpose::NoTrans;
        return {
            {"potrf", [=, this] { return potrf_buffer_size<B, Scalar>(q, A, Uplo::Lower); }},
            {"getrf", [=, this] { return getrf_buffer_size<B, Scalar>(q, A); }},
            {"getrs", [=, this] { return getrs_buffer_size<B, Scalar>(q, A, Bv, N); }},
            {"getri", [=, this] { return getri_buffer_size<B, Scalar>(q, A); }},
            {"geqrf", [=, this] { return geqrf_buffer_size<B, Scalar>(q, A, tspan()); }},
            {"orgqr", [=, this] { return orgqr_buffer_size<B, Scalar>(q, A, tspan()); }},
            {"ormqr", [=, this] { return ormqr_buffer_size<B, Scalar>(q, A, Cv, Side::Left, N, tspan()); }},
            {"syev", [=, this] { return syev_buffer_size<B, Scalar>(q, A, wspan(), JobType::EigenVectors,
                                                                    Uplo::Lower); }},
            {"gesvd", [=, this] { return gesvd_buffer_size<B, Scalar>(q, A, wspan(), Bv, Cv, SvdVectors::All, SvdVectors::All); }},
            {"gesv", [=, this] { return gesv_buffer_size<B, Scalar>(q, A, Bv); }},
            {"posv", [=, this] { return posv_buffer_size<B, Scalar>(q, A, Bv, Uplo::Lower); }},
            {"spmm", [=, this] { return spmm_buffer_size<B, Scalar, MatrixFormat::CSR>(q, csr(), Bv, Cv, Scalar(1), Scalar(0.5), N, N); }},
        };
    }
    template <typename U>
    static int changed(const batchlas::UnifiedVector<U>& v, U s) {
        return int(std::count_if(v.data(), v.data() + v.size(), [&](const U& x) { return !(x == s); }));
    }
    int touched() const {
        const Scalar s = sentinel();
        return changed(a, s) + changed(b, s) + changed(c, s) + changed(vx, s) + changed(vy, s) + changed(vals, s) +
               changed(tau, s) + changed(w, RealOf<Scalar>(-999)) + changed(piv, std::int64_t(-999)) +
               changed(info, std::int32_t(-999));
    }
};

// Batch 0 through every public entry point and every *_buffer_size, with a 0-byte workspace:
// no throw (vendor-free too: an empty call never reaches selection), 0 bytes, nothing written,
// and no coverage `miss` row.
TYPED_TEST(BatchPolicy, EmptyBatchIsANoOpForEveryOp) {
    using T = typename TestFixture::ScalarType;
    constexpr Backend B = TestFixture::BackendType;
    OpBattery<T, B> ops(*this->ctx, 0, {});
    for (const auto& [name, size] : ops.sizes()) {
        try {
            EXPECT_EQ(size(), 0u) << name << "_buffer_size";
        } catch (const std::exception& e) {
            ADD_FAILURE() << name << "_buffer_size threw on an empty batch: " << e.what();
        }
    }
    for (const auto& [name, call] : ops.calls(false)) {
        try {
            call();
        } catch (const std::exception& e) {
            ADD_FAILURE() << name << " threw on an empty batch: " << e.what();
        }
    }
    this->ctx->wait();
    EXPECT_EQ(ops.touched(), 0);

    // threadsafe: the child re-executes the binary, so the SYCL runtime starts fresh.
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    const auto dir = std::filesystem::temp_directory_path() /
                     ("select_tests.empty." + std::string(sel::dtype_name<T>()) + "." + std::to_string(int(B)));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string out = (dir / "cov").string();
    auto child = [&] {
        ScopedEnvVar cov("BATCHLAS_COVERAGE_OUT", out.c_str());
        batchlas::coverage::g_dynamic_enabled = true;
        for (const auto& [name, call] : ops.calls(false)) {
            try {
                call();
            } catch (...) {
            }
        }
        this->ctx->wait();
        std::exit(0);
    };
    EXPECT_EXIT(child(), ::testing::ExitedWithCode(0), "");
    int lines = 0;
    for (const auto& ent : std::filesystem::directory_iterator(dir)) {
        std::ifstream in(ent.path());
        for (std::string line; std::getline(in, line); ++lines)
            EXPECT_NE(line.rfind("miss,", 0), 0u) << "an empty call recorded a routing miss: " << line;
    }
    EXPECT_GT(lines, 0) << "the coverage file was never written, so the miss check saw nothing";
    std::filesystem::remove_all(dir);
}

// gemm with k = 0 is C := beta C in every build (no family takes it; vendor-free it had no
// route): beta 0 writes zeros over a NaN, beta 1 writes nothing, and the padding is never touched.
TYPED_TEST(BatchPolicy, GemmWithZeroInnerExtentScalesC) {
    using T = typename TestFixture::ScalarType;
    constexpr Backend B = TestFixture::BackendType;
    constexpr int m = 7, n = 5, ldc = 9, sc = 9 * 5 + 4, batch = 3;
    const T poison = Dense<T>::make(RealOf<T>(-999), RealOf<T>(777));
    batchlas::UnifiedVector<T> a(64, poison), b(64, poison), c(std::size_t(sc) * batch);
    const Dense<T> A(a.data(), m, 0, m, m, batch), Bv(b.data(), 0, n, 1, 1, batch);
    const Dense<T> Cv(c.data(), m, n, ldc, sc, batch);
    for (const T beta : {T(0), T(1), Dense<T>::make(RealOf<T>(-0.5), RealOf<T>(0.25))}) {
        for (std::size_t e = 0; e < c.size(); ++e) c[e] = Dense<T>::make(RealOf<T>(e % 13) - 6, RealOf<T>(e % 5));
        c[std::size_t(sc) + 2 * ldc + 3] = T(std::numeric_limits<RealOf<T>>::quiet_NaN());
        const std::vector<T> c0(c.data(), c.data() + c.size());
        const auto call = [&] {
            batchlas::gemm<B, T>(*this->ctx, A, Bv, Cv, T(2), beta, batchlas::Transpose::NoTrans,
                                 batchlas::Transpose::NoTrans);
        };
        ASSERT_NO_THROW(call()) << "beta " << beta;
        this->ctx->wait();
        int wrong = 0;
        for (std::size_t e = 0; e < c.size(); ++e) {
            const std::size_t r = e % sc;
            const bool inside = e / sc < std::size_t(batch) && r % ldc < std::size_t(m) && r / ldc < std::size_t(n);
            const T want = !inside || beta == T(1) ? c0[e] : (beta == T(0) ? T(0) : c0[e] * beta);
            const bool same = std::memcmp(&c[e], &want, sizeof(T)) == 0;
            wrong += !same && !(want != want && c[e] != c[e]);
        }
        EXPECT_EQ(wrong, 0) << "beta " << beta;
    }
}

// A batch of 4 with active orders {n, n-3, n, n-5}: every family of these ops launches one
// (n, ld, stride) for the whole batch, so the call must find no route (gesv/posv refuse it before
// selection: an argument error), never return a padded answer. gemm has a per-item loop.
// In a vendor build "no route" is select's "no runnable kernel"; vendor-free it is NoRouteError.
TYPED_TEST(BatchPolicy, HeterogeneousBatchNeverRunsAFamilyThatIgnoresIt) {
    using T = typename TestFixture::ScalarType;
    constexpr Backend B = TestFixture::BackendType;
    batchlas::UnifiedVector<std::byte> work(std::size_t(1) << 24);
    OpBattery<T, B> ops(*this->ctx, 4, {work.data(), work.size()});
    ASSERT_TRUE(ops.view(ops.a, true).is_heterogeneous());
    for (const auto& [name, call] : ops.calls(true)) {
        if (name == "gemm") continue;
        // A pre-selection refusal (gesv/posv): an argument error.
        const bool refused_upfront =
            name == "gesv" || name == "posv";
        try {
            call();
            this->ctx->wait();
            ADD_FAILURE() << name << " ran a heterogeneous batch";
        } catch (const batchlas::NoRouteError&) {
            EXPECT_FALSE(refused_upfront) << name;
        } catch (const std::exception& e) {
            const std::string what = e.what();
            EXPECT_NE(what.find(refused_upfront ? "heterogeneous batch" : "no runnable kernel"), std::string::npos)
                << name << ": " << what;
            EXPECT_TRUE(refused_upfront || dynamic_cast<const batchlas::unsupported*>(&e)) << name << ": " << what;
        }
    }
}

// The batch mask: the pins a test walks per op, "auto" first, then every compiled candidate's
// spelling. evidence: docs/design/masked-batches.md#masked-batches-refusal-policy
template <typename Choice, std::size_t N>
std::vector<std::string> spellings(const std::array<Choice, N>& cs) {
    std::vector<std::string> out{"auto"};
    for (const Choice& c : cs) out.push_back(sel::to_string(c));
    return out;
}

template <typename Scalar>
std::vector<std::string> pins_of(const std::string& op) {
    namespace o = batchlas::ops;
    const std::map<std::string, std::function<std::vector<std::string>()>> by_op = {
        {"gemm", [] { return spellings(o::gemm::candidates<Scalar>()); }},
        {"gemv", [] { return spellings(o::gemv::candidates<Scalar>()); }},
        {"trsm", [] { return spellings(o::trsm::candidates<Scalar>()); }},
        {"trmm", [] { return spellings(o::trmm::candidates<Scalar>()); }},
        {"potrf", [] { return spellings(o::potrf::candidates<Scalar>()); }},
        {"getrf", [] { return spellings(o::getrf::candidates<Scalar>()); }},
        {"getrs", [] { return spellings(o::getrs::candidates<Scalar>()); }},
        {"getri", [] { return spellings(o::getri::candidates<Scalar>()); }},
        {"geqrf", [] { return spellings(o::geqrf::candidates<Scalar>()); }},
        {"orgqr", [] { return spellings(o::orgqr::candidates<Scalar>()); }},
        {"ormqr", [] { return spellings(o::ormqr::candidates<Scalar>()); }},
        {"syev", [] { return spellings(o::syev::candidates<Scalar>()); }},
        {"gesvd", [] { return spellings(o::gesvd::candidates<Scalar>()); }},
        {"gesv", [] { return spellings(o::gesv::candidates<Scalar>()); }},
        {"posv", [] { return spellings(o::posv::candidates<Scalar>()); }},
        {"spmm", [] { return spellings(o::spmm::candidates<Scalar>()); }},
        {"hemm", [] { return spellings(o::hemm::candidates<Scalar>()); }},
        {"herk", [] { return spellings(o::herk::candidates<Scalar>()); }},
        {"her2k", [] { return spellings(o::her2k::candidates<Scalar>()); }},
        {"symm", [] { return spellings(o::symm::candidates<Scalar>()); }},
        {"syrk", [] { return spellings(o::syrk::candidates<Scalar>()); }},
        {"syr2k", [] { return spellings(o::syr2k::candidates<Scalar>()); }},
    };
    const auto it = by_op.find(op);
    if (it == by_op.end()) {
        ADD_FAILURE() << op << ": no pin list; add its candidates here";
        return {"auto"};
    }
    return it->second();
}

// A masked call that did not run: a selection refusal (no family takes a masked view, or the
// pinned one, or no candidate of a strict class word, can run it), never another error.
bool is_mask_refusal(const std::exception& e) {
    if (dynamic_cast<const batchlas::unsupported*>(&e)) return true;
    const std::string what = e.what();
    return dynamic_cast<const batchlas::invalid_argument*>(&e) &&
           (what.find("cannot run this shape") != std::string::npos || what.find("(strict): no ") != std::string::npos);
}

template <typename Scalar, Backend B>
void run_op(OpBattery<Scalar, B>& ops, const std::string& name) {
    for (const auto& [n, call] : ops.calls(false))
        if (n == name) {
            call();
            ops.q.wait();
            return;
        }
    FAIL() << name << ": not in the battery";
}

// items 0 and 2 inactive: the first item and an interior hole.
const masked_contract::Pattern& alternating4() {
    static const masked_contract::Pattern p = masked_contract::by_rule("alternating", 4, [](int b) { return b % 2 == 1; });
    return p;
}

// Every op on every pin the backend runs unmasked (shape refusals are filtered first, so they
// cannot pass as mask refusals), with a device-only mask {0, 1, 0, 1}: the call is refused, or
// it leaves every output of items 0 and 2 bit-identical. Red under a family that ignores the mask.
// A migrated op's non-vendor pin must run wherever natives run (W1a, W1b: a device backend, or the
// vendor-free host), so a family cannot pass by refusing again; with a host BLAS the natives yield to it.
TYPED_TEST(BatchPolicy, MaskedBatchNeverRunsAFamilyThatIgnoresIt) {
    const std::set<std::string> migrated{"gemm",  "trsm", "trmm",  "symm", "hemm",
                                         "syrk",  "herk", "syr2k", "her2k", "spmm"};  // W1a, W1b
    using T = typename TestFixture::ScalarType;
    constexpr Backend B = TestFixture::BackendType;
    batchlas::UnifiedVector<std::byte> work(std::size_t(1) << 24);
    const batchlas::Span<std::byte> ws{work.data(), work.size()};
    const auto& pat = alternating4();
    const masked_contract::DeviceMask mask(*this->ctx, pat.bytes);
    std::vector<std::string> names;
    for (const auto& entry : OpBattery<T, B>(*this->ctx, 4, ws).calls(false)) names.push_back(entry.first);
    for (const std::string& name : names) {
        int runnable = 0;
        for (const std::string& pin : pins_of<T>(name)) {
            SCOPED_TRACE(name + " pinned " + pin);
            const sel::ScopedPin<std::monostate> scoped(name, pin, sel::StrictPin{});
            try {
                OpBattery<T, B> plain(*this->ctx, 4, ws);
                plain.prime();
                run_op(plain, name);
            } catch (const std::exception&) {
                continue;
            }
            ++runnable;
            OpBattery<T, B> ops(*this->ctx, 4, ws);
            ops.prime();
            ops.mask = mask.span();
            const auto outs = ops.outputs();
            const auto before = masked_contract::detail::snapshot(outs, 4);
            std::string refused;
            try {
                run_op(ops, name);
            } catch (const std::exception& e) {
                refused = e.what();
                EXPECT_TRUE(is_mask_refusal(e)) << "a masked call threw something other than a refusal: " << refused;
                EXPECT_FALSE(migrated.count(name) && pin != "vendor" && (B != Backend::NETLIB || sel::kHostNative))
                    << "a migrated family refused: " << refused;
            }
            const auto after = masked_contract::detail::snapshot(outs, 4);
            for (std::size_t o = 0; o < outs.size(); ++o)
                for (int b = 0; b < 4; ++b)
                    if (!pat.active(b))
                        EXPECT_TRUE(masked_contract::detail::item_equal(after[o], before[o], outs[o], b))
                            << (refused.empty() ? "ran a masked batch and wrote " : "refused after writing ")
                            << outs[o].name << " of inactive item " << b;
        }
        EXPECT_GT(runnable, 0) << name << ": no pin ran unmasked, so the masked check saw nothing";
    }
}

// A and the CSR carry one mask, every other operand another span with the same bytes: the call
// throws before writing anything. An op that accepts one shared mask must name the disagreement.
TYPED_TEST(BatchPolicy, MaskedOperandsMustAgree) {
    using T = typename TestFixture::ScalarType;
    constexpr Backend B = TestFixture::BackendType;
    batchlas::UnifiedVector<std::byte> work(std::size_t(1) << 24);
    const batchlas::Span<std::byte> ws{work.data(), work.size()};
    const masked_contract::DeviceMask m1(*this->ctx, alternating4().bytes), m2(*this->ctx, alternating4().bytes);
    const std::set<std::string> one_operand{"potrf", "getrf", "geqrf", "orgqr", "syev"};
    std::vector<std::string> names;
    for (const auto& entry : OpBattery<T, B>(*this->ctx, 4, ws).calls(false)) names.push_back(entry.first);
    for (const std::string& name : names) {
        if (one_operand.count(name)) continue;
        SCOPED_TRACE(name);
        bool honours = false;
        try {
            OpBattery<T, B> shared(*this->ctx, 4, ws);
            shared.prime();
            shared.mask = m1.span();
            run_op(shared, name);
            honours = true;
        } catch (const std::exception&) {
        }
        OpBattery<T, B> ops(*this->ctx, 4, ws);
        ops.prime();
        ops.mask_a = m1.span();
        ops.mask = m2.span();
        const auto outs = ops.outputs();
        const auto before = masked_contract::detail::snapshot(outs, 4);
        try {
            run_op(ops, name);
            ADD_FAILURE() << name << " ran operands that carry two different masks";
        } catch (const std::exception& e) {
            if (honours)
                EXPECT_NE(std::string(e.what()).find("operands carry different batch masks"), std::string::npos) << e.what();
        }
        EXPECT_TRUE(masked_contract::detail::snapshot(outs, 4) == before) << name << " wrote before refusing";
    }
}

// with_batch_mask() checks the length only (a device-only span is never read): batch - 1 and
// batch + 1 throw on every view kind, the batch's length binds, an empty span clears.
TYPED_TEST(BatchPolicy, MaskLengthIsChecked) {
    using T = typename TestFixture::ScalarType;
    constexpr Backend B = TestFixture::BackendType;
    OpBattery<T, B> ops(*this->ctx, 4, {});
    const masked_contract::DeviceMask m3(*this->ctx, std::vector<std::uint8_t>(3, 1)),
        m4(*this->ctx, alternating4().bytes), m5(*this->ctx, std::vector<std::uint8_t>(5, 1));
    const auto length_error = [](const auto& attach) {
        try {
            attach();
        } catch (const batchlas::invalid_argument& e) {
            return std::string(e.what()).find("with_batch_mask") != std::string::npos;
        }
        return false;
    };
    const auto check = [&](const auto& v, const char* kind) {
        SCOPED_TRACE(kind);
        EXPECT_TRUE(length_error([&] { (void)v.with_batch_mask(m3.span()); }));
        EXPECT_TRUE(length_error([&] { (void)v.with_batch_mask(m5.span()); }));
        const auto masked = v.with_batch_mask(m4.span());
        EXPECT_TRUE(masked.has_batch_mask());
        EXPECT_EQ(masked.batch_mask().data(), m4.span().data());
        EXPECT_EQ(masked.batch_mask().size(), 4u);
        EXPECT_FALSE(masked.with_batch_mask(batchlas::Span<const std::uint8_t>{}).has_batch_mask());
    };
    check(ops.view(ops.a, false), "dense");
    check(ops.view(ops.a, true), "heterogeneous dense");
    check(ops.vec(ops.vx), "vector");
    check(ops.csr(), "csr");
    batchlas::Matrix<T> owned(OpBattery<T, B>::n, OpBattery<T, B>::n, 4);
    check(owned, "matrix");
    EXPECT_EQ(owned.enable_batch_mask().size(), 4u);
    EXPECT_EQ(owned.view().batch_mask().size(), 4u);
    EXPECT_EQ(ops.view(ops.a, false).with_batch_mask(m4.span()).batch_range(1, 2).batch_mask().data(),
              m4.span().data() + 1);
}

}  // namespace
