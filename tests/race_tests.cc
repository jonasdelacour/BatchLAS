// SPDX-License-Identifier: MIT
// Rules and race (docs/design/rules-and-race.md): the shipped rules, the race on
// synthetic arms, its cache file, and select::run / workspace_of around it. No GPU, no kernel.

#include <gtest/gtest.h>

#include <batchlas/blas/functions.hh>
#include <batchlas/error.hh>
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
#include <src/ops/potri/choice.hh>
#include <src/ops/potrs/choice.hh>
#include <src/ops/spmm/choice.hh>
#include <src/ops/syev/choice.hh>
#include <src/ops/sygst/choice.hh>
#include <src/ops/sygvd/choice.hh>
#include <src/ops/symm/choice.hh>
#include <src/ops/syr2k/choice.hh>
#include <src/ops/syrk/choice.hh>
#include <src/ops/sysv/choice.hh>
#include <src/ops/sytrf/choice.hh>
#include <src/ops/sytrs/choice.hh>
#include <src/ops/trmm/choice.hh>
#include <src/ops/trsm/choice.hh>
#include <src/select/race.hh>
#include <src/select/select.hh>

#include <algorithm>
#include <array>
#include <chrono>
#include <complex>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace sel = batchlas::select;
namespace race = batchlas::select::race;
using batchlas::ScopedEnvVar;

namespace {

sel::Key syev_key(int n, int batch, std::string_view jobz = "V") {
    return {{"jobz", jobz}, {"n", n}, {"batch", batch}};
}

// Spins, so a stalled scheduler can only make an arm look slower, as a real kernel would.
void work(double ms) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double, std::milli>(ms);
    while (std::chrono::steady_clock::now() < end) {}
}

class RaceTest : public ::testing::Test {
protected:
    RaceTest()
        : path_(std::filesystem::temp_directory_path() / ("batchlas_race_" + std::to_string(::getpid()) + ".tsv")),
          cache_("BATCHLAS_RACE_CACHE", path_.c_str()), mode_("BATCHLAS_SELECT", "race") {
        std::filesystem::remove(path_);
        race::reset();
    }
    ~RaceTest() override {
        std::filesystem::remove(path_);
        race::reset();
    }

    // One call: enter, "run" the arm for its cost, stop. Returns the arm; counts timed calls.
    std::string call(const sel::Key& key, const std::map<std::string, double>& cost, std::string_view dev = "gpu") {
        auto t = race::enter(*race::rules_of("syev"), dev, "float", key,
                             [&](const std::string& s) { return cost.count(s) > 0; });
        if (!t.timed()) return t.spelling;
        ++timed_;
        t.start();
        work(cost.at(t.spelling));
        t.stop();
        return t.spelling;
    }
    // Calls until one is not timed; the settled arm.
    std::string settle(const sel::Key& key, const std::map<std::string, double>& cost, std::string_view dev = "gpu") {
        for (int i = 0; i < 64; ++i) {
            const int before = timed_;
            const std::string s = call(key, cost, dev);
            if (timed_ == before) return s;
        }
        return "never settled";
    }

    std::filesystem::path path_;
    ScopedEnvVar cache_, mode_;
    int timed_ = 0;
};

// A key with these fields: `words` hold "x", `numbers` 100.
sel::Key any_key(const std::string& words, const std::string& numbers) {
    sel::Key key;
    std::istringstream w(words), n(numbers);
    for (std::string f; w >> f;) key.emplace_back(f, "x");
    for (std::string f; n >> f;) key.emplace_back(f, 100);
    return key;
}

sel::Key with_batch(sel::Key key, int batch) {
    std::replace_if(
        key.begin(), key.end(), [](const sel::KeyField& f) { return f.name == "batch"; }, sel::KeyField("batch", batch));
    return key;
}

// A kernel may be compiled for real or for complex only: `real` and `candidates` hold both.
template <typename Choice, std::size_t R, std::size_t N>
void expect_rules_name_candidates(std::string_view op, const std::array<Choice, R>& real,
                                  const std::array<Choice, N>& candidates, const sel::Key& key) {
    const race::RuleSet* set = race::rules_of(op);
    ASSERT_NE(set, nullptr) << op;
    ASSERT_TRUE(set->rules.back().when.empty()) << op << ": the last rule must always hold";
    EXPECT_NE(set->weights.find("batch:1"), std::string_view::npos) << op;
    for (const race::Rule& r : set->rules) {
        EXPECT_NO_THROW(race::holds(r.when, "float", key)) << op << ": " << r.when;
        const race::Rule always{"", r.order};
        for (const std::string& s : race::ranked({op, "", 8, std::span(&always, 1)}, "float", key)) {
            const auto c = sel::parse<Choice>(s);
            ASSERT_TRUE(c) << op << ": " << s;
            EXPECT_TRUE(sel::detail::is_candidate(*c, real) || sel::detail::is_candidate(*c, candidates))
                << op << ": " << s;
        }
    }
    // Few enough to race them all: then a rule list may order the kernels badly but not hide one.
    if (N <= set->arms) {
        const auto all = race::ranked(*set, "float", with_batch(key, 4)); // a per-item vendor loop needs a tiny batch
        for (const Choice& c : candidates)
            EXPECT_NE(std::find(all.begin(), all.end(), sel::to_string(c)), all.end())
                << op << ": " << sel::to_string(c);
    }
}

TEST(RaceRules, EveryOpHasRulesThatParseAndNameCandidates) {
// The fields of each op's key_of: words, then numbers.
#define CHECK_OP(op, words, numbers)                                                     \
    expect_rules_name_candidates(#op, batchlas::ops::op::candidates<float>(),            \
                                 batchlas::ops::op::candidates<std::complex<float>>(),   \
                                 any_key(words, numbers));
    // clang-format off
    CHECK_OP(gemm, "ta tb layout", "m n k batch")
    CHECK_OP(gemv, "trans", "out red batch")
    CHECK_OP(geqrf, "form", "n aspect batch")
    CHECK_OP(gesv, "", "n nrhs batch")
    CHECK_OP(gesvd, "herm vec", "m n batch")
    CHECK_OP(getrf, "", "n batch")
    CHECK_OP(getri, "", "n batch")
    CHECK_OP(getrs, "", "n nrhs batch")
    CHECK_OP(hemm, "", "m n batch")
    CHECK_OP(her2k, "", "n k batch")
    CHECK_OP(herk, "trans", "n k batch")
    CHECK_OP(orgqr, "", "m n batch")
    CHECK_OP(ormqr, "side trans", "m k q batch")
    CHECK_OP(posv, "uplo", "n nrhs batch")
    CHECK_OP(potrf, "uplo", "n batch")
    CHECK_OP(potri, "", "n batch")
    CHECK_OP(potrs, "uplo", "n nrhs batch")
    CHECK_OP(spmm, "transA transB", "m nrhs batch")
    CHECK_OP(syev, "jobz", "n batch")
    CHECK_OP(sygst, "itype uplo", "n batch")
    CHECK_OP(sygvd, "jobz", "n batch")
    CHECK_OP(symm, "form", "m n batch")
    CHECK_OP(syr2k, "", "n k batch")
    CHECK_OP(syrk, "form trans", "n k batch")
    CHECK_OP(sysv, "", "n nrhs batch")
    CHECK_OP(sytrf, "", "n batch")
    CHECK_OP(sytrs, "", "n nrhs batch")
    CHECK_OP(trmm, "side", "order q batch")
    CHECK_OP(trsm, "side trans", "order q batch")
    // clang-format on
#undef CHECK_OP
    EXPECT_EQ(race::rules_of("iluk"), nullptr);
}

// A CPU queue has rules for gemv, potri, spmm and sygst; every other op takes its last resort there.
TEST(RaceRules, CpuQueuesHaveRulesForFourOpsOnly) {
    const race::RuleSet* gemv = race::rules_of("gemv", false);
    ASSERT_NE(gemv, nullptr);
    const auto gemv_first = [&](int out, int red, int batch, const char* dtype) {
        return race::ranked(*gemv, dtype, {{"trans", "N"}, {"out", out}, {"red", red}, {"batch", batch}})[0];
    };
    EXPECT_EQ(gemv_first(100, 20, 100, "float"), "vendor");  // 200000 elements
    EXPECT_EQ(gemv_first(100, 20, 101, "float"), "direct");
    EXPECT_EQ(gemv_first(2, 2, 256, "cfloat"), "vendor");
    EXPECT_EQ(gemv_first(2, 2, 257, "cfloat"), "direct");
    EXPECT_EQ(gemv_first(65, 63, 5, "cfloat"), "vendor");  // 4095 elements per matrix
    EXPECT_EQ(gemv_first(64, 64, 5, "cfloat"), "direct");
    EXPECT_EQ(gemv_first(64, 64, 5, "double"), "vendor");
    EXPECT_EQ(gemv_first(625, 8, 4, "cfloat"), "vendor");  // 20000 elements in all
    EXPECT_EQ(gemv_first(5001, 1, 4, "cfloat"), "direct");
    EXPECT_EQ(gemv_first(2000, 2000, 1, "cfloat"), "vendor");

    const race::RuleSet* potri = race::rules_of("potri", false);
    ASSERT_NE(potri, nullptr);
    const auto potri_order = [&](int n, int batch, const char* dtype) {
        return race::ranked(*potri, dtype, {{"n", n}, {"batch", batch}});
    };
    const std::vector<std::string> alone{"vendor"}, raced{"vendor", "cta"};
    EXPECT_EQ(potri_order(10, 100, "float"), alone);
    EXPECT_EQ(potri_order(10, 101, "float"), raced);
    EXPECT_EQ(potri_order(32, 1024, "double"), raced);
    EXPECT_EQ(potri_order(33, 1024, "double"), alone);
    EXPECT_EQ(potri_order(128, 1024, "cfloat"), raced);
    EXPECT_EQ(potri_order(129, 1024, "cfloat"), alone);

    const race::RuleSet* sygst = race::rules_of("sygst", false);
    ASSERT_NE(sygst, nullptr);
    const auto sygst_order = [&](int n) { return race::ranked(*sygst, "float", {{"itype", 1}, {"uplo", "L"}, {"n", n}, {"batch", 9}}); };
    EXPECT_EQ(sygst_order(2), alone);
    EXPECT_EQ(sygst_order(3), (std::vector<std::string>{"twosided", "vendor"}));
    EXPECT_EQ(sygst_order(256).front(), "twosided");
    EXPECT_EQ(sygst_order(257), alone);

    const race::RuleSet* set = race::rules_of("spmm", false);
    ASSERT_NE(set, nullptr);
    const auto first = [&](const char* ta, const char* tb, const char* dtype) {
        return race::ranked(*set, dtype, {{"transA", ta}, {"transB", tb}, {"m", 100}, {"nrhs", 100}, {"batch", 100}})[0];
    };
    EXPECT_EQ(first("N", "N", "float"), "direct");
    EXPECT_EQ(first("N", "T", "cfloat"), "vendor");
    EXPECT_EQ(first("N", "T", "cdouble"), "direct");
    EXPECT_EQ(first("T", "N", "double"), "vendor");
    for (const char* op : {"gemm", "syev", "trsm", "iluk"}) EXPECT_EQ(race::rules_of(op, false), nullptr) << op;

    // One shape on both devices, CPU first: the memo must not hand the GPU queue the CPU's order.
    const sel::Key key{{"transA", "T"}, {"transB", "N"}, {"m", 300}, {"nrhs", 2}, {"batch", 200}};
    EXPECT_EQ(race::shipped_order(*set, "float", key)->front(), "vendor");
    EXPECT_EQ(race::shipped_order(*race::rules_of("spmm"), "float", key)->front(), "direct");
}

TEST(RaceRules, ConditionsAreBoundedOnTheRightSide) {
    const auto key = syev_key(32, 128);
    EXPECT_TRUE(race::holds("n<=32 batch>127 jobz=V jobz!=N bytes<=4 real", "float", key));
    EXPECT_FALSE(race::holds("n<=31", "float", key));
    EXPECT_FALSE(race::holds("n>32", "float", key));
    EXPECT_TRUE(race::holds("n*batch<=4096", "float", key));
    EXPECT_FALSE(race::holds("n*batch<=4095", "float", key));
    EXPECT_TRUE(race::holds("n*batch*n>131071", "float", key));
    EXPECT_FALSE(race::holds("jobz=N", "float", key));
    EXPECT_FALSE(race::holds("jobz!=V", "float", key));
    EXPECT_FALSE(race::holds("bytes<=8", "cdouble", key));
    EXPECT_FALSE(race::holds("real", "cfloat", key));
    EXPECT_TRUE(race::holds("complex", "cdouble", key));
    for (const char* bad : {"m<=3", "n<3", "n!3", "n<=", "n", "n*m<=3"})
        EXPECT_THROW((void)race::holds(bad, "float", key), batchlas::internal_error) << bad;
}

TEST(RaceRules, PerItemVendorLoopsRaceOnlyAtTinyBatches) {
    const std::map<std::string, sel::Key> keys{{"orgqr", {{"m", 80}, {"n", 80}, {"batch", 0}}},
                                               {"sygvd", {{"jobz", "V"}, {"n", 80}, {"batch", 0}}},
                                               {"sytrf", {{"n", 80}, {"batch", 0}}}};
    for (const auto& [op, key] : keys)
        for (const int batch : {1, 4, 5, 3000}) {
            const auto all = race::ranked(*race::rules_of(op), "float", with_batch(key, batch));
            EXPECT_EQ(std::count(all.begin(), all.end(), "vendor"), batch <= 4) << op << " batch " << batch;
        }
}

TEST(RaceRules, LaterMatchesFollowTheFirst) {
    const race::Rule rules[]{{"n<=8", "a b"}, {"n<=16", "b c"}, {"", "d a"}};
    const race::RuleSet set{"x", "n:1", 4, rules};
    EXPECT_EQ(race::ranked(set, "float", {{"n", 8}}), (std::vector<std::string>{"a", "b", "c", "d"}));
    EXPECT_EQ(race::ranked(set, "float", {{"n", 9}}), (std::vector<std::string>{"b", "c", "d", "a"}));
    EXPECT_EQ(race::ranked(set, "float", {{"n", 17}}), (std::vector<std::string>{"d", "a"}));
}

TEST_F(RaceTest, StartsWithTheRuleAndSettlesOnTheFastest) {
    // n = 100: the rules say blocked, cta_fused, vendor, cta; vendor is the fastest here.
    const std::map<std::string, double> cost{{"blocked", 1.2}, {"cta_fused", 3.0}, {"vendor", 1.0}, {"cta", 12.0}};
    EXPECT_EQ(call(syev_key(100, 64), cost), "blocked");
    EXPECT_EQ(settle(syev_key(100, 64), cost), "vendor");
    EXPECT_EQ(timed_, 3 + 3 + 3 + 2) << "only the arm beyond kHopeless stops after its first timed run";
}

// An idle GPU runs a kernel several times slower: one such run must not cost the fastest arm its place.
TEST_F(RaceTest, OneSlowRunDoesNotDropTheFastestArm) {
    const auto key = syev_key(100, 64);
    const std::map<std::string, double> idle{{"blocked", 30.0}, {"vendor", 10.0}},
        busy{{"blocked", 1.0}, {"vendor", 10.0}};
    for (int i = 0; i < 4; ++i) call(key, idle);
    EXPECT_EQ(settle(key, busy), "blocked");
}

// A first launch may compile its kernel: the race waits until calls of the leader have paid for it.
TEST_F(RaceTest, ACostlyFirstLaunchIsPaidForBeforeTheNextArm) {
    const auto key = syev_key(100, 64);
    const std::map<std::string, double> cost{{"blocked", 20.0}, {"cta_fused", 60.0}, {"vendor", 5.0}};
    std::set<std::string> launched;
    double lost = 0.0, useful = 0.0;  // ms; a loss is what a call takes beyond the fastest arm so far
    std::vector<std::string> order;
    for (int i = 0; i < 400 && race::winner(*race::rules_of("syev"), "gpu", "float", key).empty(); ++i) {
        auto t = race::enter(*race::rules_of("syev"), "gpu", "float", key,
                             [&](const std::string& s) { return cost.count(s) > 0; });
        const bool first = launched.insert(t.spelling).second;
        double best = 1e9;
        for (const std::string& s : launched) best = std::min(best, cost.at(s));
        if (first && launched.size() > 1) {
            EXPECT_LE(lost, useful + 1e3 * race::kFreeLoss + 1.0) << t.spelling << " came too early, at call " << i;
            order.push_back(t.spelling);
        }
        const double ms = cost.at(t.spelling) + (first ? 400.0 : 0.0);
        useful += best;
        lost += ms - best;
        if (!t.timed()) continue;  // the leader, whose time is known
        t.start();
        work(ms);
        t.stop();
    }
    EXPECT_EQ(order, (std::vector<std::string>{"cta_fused", "vendor"}));
    EXPECT_EQ(race::winner(*race::rules_of("syev"), "gpu", "float", key), "vendor") << "it still finds the fastest";
}

// The small ops inside one syev are dozens of keys: each may have kernels to compile, but one budget pays.
TEST_F(RaceTest, AllKeysPayForFirstLaunchesTogether) {
    const auto& set = *race::rules_of("syev");
    const auto two = [](const std::string& s) { return s == "blocked" || s == "vendor"; };
    std::set<int> compiled;  // keys whose second kernel was launched
    const auto parent = [&](int keys) {
        auto t = race::enter(set, "gpu", "float", syev_key(2000, 64), two);
        if (t.timed()) t.start();
        for (int k = 0; k < keys; ++k) {
            auto c = race::enter(set, "gpu", "float", syev_key(100, 1 << (k + 8)), two);
            if (!c.timed()) continue;
            c.start();
            if (c.spelling == "vendor" && compiled.insert(k).second) work(300.0);
            work(1.0);
            c.stop();
        }
        if (t.timed()) t.stop();
    };
    for (int i = 0; i < 10; ++i) parent(6);
    EXPECT_EQ(compiled.size(), 1u) << "60 ms of calls cannot pay for a second one";
    for (int i = 0; i < 300 && compiled.size() < 2; ++i) parent(6);
    EXPECT_EQ(compiled.size(), 2u) << "but enough calls can";
}

// On a CPU a kernel's first calls can be faster than its later ones: they must not win the race.
TEST_F(RaceTest, OnACpuEarlyTimesDoNotDecide) {
    const auto& set = *race::rules_of("gemv", false);
    const sel::Key key{{"trans", "N"}, {"out", 300}, {"red", 300}, {"batch", 100}};
    std::map<std::string, int> runs;
    int calls = 0;
    for (; calls < 64; ++calls) {
        auto t = race::enter(set, "cpu", "float", key, [](const std::string&) { return true; });
        if (!t.timed()) break;
        const int run = ++runs[t.spelling];
        t.start();
        // A slow first launch, as when the kernel is loaded, must not hold up the other arm.
        work(run == 1 ? 250.0 : t.spelling == "vendor" ? 0.5 : run <= race::kSettlingRuns ? 0.4 : 0.7);
        t.stop();
    }
    EXPECT_EQ(race::winner(set, "cpu", "float", key), "vendor");
    EXPECT_EQ(calls, 2 * (race::kSettlingRuns + race::kTimedRuns)) << "neither arm waited, and the race ended";
}

TEST_F(RaceTest, AnOrderThatStandsAloneIsNotRaced) {
    const auto& set = *race::rules_of("gemv", false);
    const auto any = [](const std::string&) { return true; };
    const auto key = [](int batch) { return sel::Key{{"trans", "N"}, {"out", 40}, {"red", 40}, {"batch", batch}}; };
    for (int i = 0; i < 32; ++i) {  // a settled neighbour that prefers the other kernel
        auto t = race::enter(set, "cpu", "float", key(13), any);
        if (!t.timed()) break;
        t.start();
        work(t.spelling == "direct" ? 0.02 : 2.0);
        t.stop();
    }
    ASSERT_EQ(race::winner(set, "cpu", "float", key(13)), "direct");
    for (const int batch : {1, 12}) {
        const auto t = race::enter(set, "cpu", "float", key(batch), any);
        EXPECT_FALSE(t.timed()) << batch;
        EXPECT_EQ(t.spelling, "vendor") << batch;
        EXPECT_EQ(race::arms(set, "cpu", "float", key(batch), any), std::vector<std::string>{"vendor"});
    }
    EXPECT_EQ(race::enter(set, "cpu", "float", key(1), [](const std::string& s) { return s == "direct"; }).spelling, "")
        << "a vendor-free build: the caller falls back to its last resort";
}

TEST_F(RaceTest, OnlyRunnableArmsAndAtMostFourRace) {
    std::set<std::string> seen;
    const std::map<std::string, double> cost{{"blocked", .1}, {"cta_fused", .1}, {"vendor", .1},
                                             {"cta", .1},     {"jacobi", .1},    {"two_stage", .1}};
    for (int i = 0; i < 40; ++i) seen.insert(call(syev_key(100, 64), cost));
    EXPECT_EQ(seen, (std::set<std::string>{"blocked", "cta_fused", "vendor", "cta"}));
    timed_ = 0;
    EXPECT_EQ(call(syev_key(100, 65), {{"two_stage", .1}}), "two_stage");
    EXPECT_EQ(timed_, 0) << "a single arm has nothing to time";
    EXPECT_EQ(call(syev_key(100, 66), {}), "") << "no arm can run: the caller falls back";
}

TEST_F(RaceTest, AnArmThatStopsRunningLeavesTheRace) {
    // Same key, but can_run also reads strides: vendor could run only the first two calls.
    const std::map<std::string, double> all{{"blocked", .2}, {"cta_fused", .3}, {"vendor", .1}};
    EXPECT_EQ(call(syev_key(100, 64), all), "blocked");
    EXPECT_EQ(call(syev_key(100, 64), all), "cta_fused");
    const std::map<std::string, double> without{{"blocked", .2}, {"cta_fused", .3}};
    EXPECT_EQ(settle(syev_key(100, 64), without), "blocked");
    EXPECT_EQ(race::open_races(), 0u);
}

// One key, two kinds of call that share no arm: the race must close, not stay open for good.
TEST_F(RaceTest, ARaceWithNoArmLeftCloses) {
    const auto key = syev_key(100, 64);
    call(key, {{"blocked", 2.0}, {"vendor", .5}});
    ASSERT_EQ(race::open_races(), 1u);
    EXPECT_EQ(call(key, {{"jacobi", .5}}), "") << "the caller falls back to the rules";
    EXPECT_EQ(race::open_races(), 0u);
}

TEST_F(RaceTest, ANearSettledShapeLeadsAndAFarOneDoesNot) {
    const std::map<std::string, double> cost{{"blocked", 2.0}, {"cta_fused", 2.0}, {"vendor", .5}, {"cta", 2.0}};
    ASSERT_EQ(settle(syev_key(100, 64), cost), "vendor");
    EXPECT_EQ(call(syev_key(110, 64), cost), "vendor");
    EXPECT_EQ(call(syev_key(300, 64), cost), "blocked") << "weight 3 on n: a ratio of 3 is out of reach";
    EXPECT_EQ(call(syev_key(110, 64, "N"), cost), "blocked") << "exact keys must match";
    EXPECT_EQ(call(syev_key(110, 64), cost, "other gpu"), "blocked") << "devices do not share winners";
}

TEST_F(RaceTest, TheCacheFileCarriesWinnersAndSkipsDamage) {
    const std::map<std::string, double> cost{{"blocked", 2.0}, {"vendor", .5}};
    ASSERT_EQ(settle(syev_key(100, 64), cost), "vendor");
    std::ofstream(path_, std::ios::app) << "gpu\tsyev\tfloat\n\ngpu\tnosuchop\tfloat\tn=1\tvendor\n";
    race::reset();
    timed_ = 0;
    EXPECT_EQ(call(syev_key(100, 64), cost), "vendor");
    EXPECT_EQ(timed_, 0) << "a cached shape is not raced again";
    race::reset();
    std::filesystem::remove(path_);
    EXPECT_EQ(call(syev_key(100, 64), cost), "blocked");
    EXPECT_EQ(timed_, 1);
}

TEST_F(RaceTest, OffKeepsNoFile) {
    ScopedEnvVar off("BATCHLAS_RACE_CACHE", "off");
    ASSERT_EQ(settle(syev_key(100, 64), {{"blocked", 1.0}, {"vendor", .3}}), "vendor");
    EXPECT_FALSE(std::filesystem::exists(path_));
    EXPECT_FALSE(std::filesystem::exists("off"));
}

TEST_F(RaceTest, ANestedRaceSpoilsItsParentsTimeOnly) {
    const auto& set = *race::rules_of("syev");
    const auto two = [](const std::string& s) { return s == "blocked" || s == "vendor"; };
    // Every parent call holds a child that is still racing: the parent gets past its untimed runs only.
    for (int i = 0; i < 12; ++i) {
        auto parent = race::enter(set, "gpu", "float", syev_key(100, 64), two);
        ASSERT_TRUE(parent.timed());
        parent.start();
        auto child = race::enter(set, "gpu", "float", syev_key(100, 1 << (i + 8)), two);
        ASSERT_TRUE(child.timed()) << i;
        child.start();
        child.stop();
        parent.stop();
    }
    EXPECT_EQ(settle(syev_key(100, 64), {{"blocked", 2.0}, {"vendor", .5}}), "vendor");
    EXPECT_EQ(timed_, 4) << "both arms twice: every spoiled time was discarded";
}

// posv's workspace holds potrf's, so sizing posv's arms inside enter() asks for potrf's.
TEST_F(RaceTest, SizingAnArmMayAskForTheArmsOfAnotherOp) {
    const sel::Key inner{{"uplo", "L"}, {"n", 64}, {"batch", 8}};
    const auto any = [](const std::string&) { return true; };
    const auto runnable = [&](const std::string&) {
        return race::arms(*race::rules_of("potrf"), "gpu", "float", inner, any).size() == 4;
    };
    const auto& set = *race::rules_of("syev");
    EXPECT_FALSE(race::enter(set, "gpu", "float", syev_key(100, 64), runnable).spelling.empty());
    EXPECT_FALSE(race::arms(set, "gpu", "float", syev_key(100, 64), runnable).empty());
    EXPECT_EQ(race::open_races(), 0u) << "nothing ran, so sizing alone begins no race";
}

TEST_F(RaceTest, AnotherThreadRunsUntimedWhileOneTimes) {
    const auto& set = *race::rules_of("syev");
    const auto two = [](const std::string& s) { return s == "blocked" || s == "vendor"; };
    auto mine = race::enter(set, "gpu", "float", syev_key(100, 64), two);
    auto later = race::enter(set, "gpu", "float", syev_key(100, 64), two);
    mine.start();
    std::thread([&] {
        EXPECT_FALSE(race::enter(set, "gpu", "float", syev_key(100, 64), two).timed());
        later.start();  // entered before `mine` started: gives up its timing here
        later.stop();
    }).join();
    EXPECT_FALSE(later.timed());
    mine.stop();
}

TEST_F(RaceTest, AThrowingArmReleasesTheClock) {
    const auto& set = *race::rules_of("syev");
    const auto any = [](const std::string&) { return true; };
    try {
        auto t = race::enter(set, "gpu", "float", syev_key(100, 64), any);
        t.start();
        throw 1;
    } catch (int) {}
    std::thread([&] { EXPECT_TRUE(race::enter(set, "gpu", "float", syev_key(100, 64), any).timed()); }).join();
}

TEST(RaceMode, UnsetRacesOnGpusAndThreeOpsOnCpus) {
    ScopedEnvVar unset("BATCHLAS_SELECT", nullptr);
    EXPECT_EQ(race::mode("syev", true), race::Mode::race);
    EXPECT_EQ(race::mode("syev", false), race::Mode::rules);
    EXPECT_EQ(race::mode("gemv", false), race::Mode::race) << "a CPU queue races the ops with more than one arm";
    EXPECT_EQ(race::mode("potri", false), race::Mode::race);
    EXPECT_EQ(race::mode("sygst", false), race::Mode::race);
    EXPECT_EQ(race::mode("spmm", false), race::Mode::rules) << "one arm";
    EXPECT_EQ(race::race_rules("gemv", false), race::rules_of("gemv", false));
    EXPECT_EQ(race::race_rules("syev", false), race::rules_of("syev"));
    for (const auto& [word, want] : {std::pair{"race", race::Mode::race}, std::pair{"rules", race::Mode::rules}}) {
        ScopedEnvVar asked("BATCHLAS_SELECT", word);
        for (bool gpu : {true, false}) EXPECT_EQ(race::mode("syev", gpu), want) << word;
    }
    ScopedEnvVar gone("BATCHLAS_SELECT", "tables");
    EXPECT_THROW(race::mode("syev", true), batchlas::invalid_argument);
}

TEST(RaceMode, ATunedDirIsIgnoredWithOneWarning) {
    ScopedEnvVar unset("BATCHLAS_SELECT", nullptr), dir("BATCHLAS_TUNED_DIR", "/nonexistent");
    sel::testing::reset_warnings();
    ::testing::internal::CaptureStderr();
    EXPECT_EQ(race::mode("syev", true), race::Mode::race);
    EXPECT_EQ(race::mode("syev", true), race::Mode::race);
    EXPECT_EQ(::testing::internal::GetCapturedStderr(),
              "batchlas: BATCHLAS_TUNED_DIR is ignored: there are no tuned tables any more\n");
}

// Two parts of one batch whose sizes settled on different arms.
TEST_F(RaceTest, LaterPartsKeepTheWinnerOfTheFirst) {
    const sel::Key part = syev_key(100, 512), rest = syev_key(100, 700);
    ASSERT_EQ(settle(part, {{"blocked", .5}, {"vendor", 4}}), "blocked");
    ASSERT_EQ(settle(rest, {{"blocked", 4}, {"vendor", .5}}), "vendor");
    const std::map<std::string, double> both{{"blocked", .1}, {"vendor", .1}};
    {
        const race::Parts parts(true);
        EXPECT_EQ(call(part, both), "blocked");
        EXPECT_EQ(call(rest, both), "blocked");
        EXPECT_EQ(call(rest, {{"vendor", .1}}), "vendor") << "an arm that cannot run is not forced";
        const race::Parts inner(true);
        EXPECT_EQ(call(rest, both), "blocked") << "the outer split decides";
    }
    EXPECT_EQ(call(rest, both), "vendor") << "forgotten after the call";
    const race::Parts whole(false);
    EXPECT_EQ(call(part, both), "blocked");
    EXPECT_EQ(call(rest, both), "vendor");
}

TEST(RaceMode, AnUnknownWordThrows) {
    ScopedEnvVar bad("BATCHLAS_SELECT", "fast");
    EXPECT_THROW((void)race::mode("syev", true), batchlas::invalid_argument);
}

// select::run and workspace_of on a real queue, with syev's vocabulary and launches that only spin.
class RaceRunTest : public RaceTest {
protected:
    using Choice = batchlas::ops::syev::SyevChoice;
    static constexpr auto B = batchlas::Backend::NETLIB;

    static bool can_run(const Choice& c, const sel::Device&) {
        const std::string s = sel::to_string(c);
        return s == "blocked" || s == "vendor";
    }
    std::string run(int n) {
        std::string ran;
        (void)sel::run<B, float>(
            batchlas::ops::syev::spec, q_, syev_key(n, 64), batchlas::ops::syev::candidates<float>(), can_run,
            {.m = n, .n = n, .k = n, .batch = 64}, {}, [&](const Choice& c) {
                ran = sel::to_string(c);
                work(ran == "vendor" ? .5 : 2.0);
                if (inner_ > 0) nested(inner_);
                return q_.create_event_after_external_work();
            },
            [&](const Choice& c) { return need(c, 100) <= space_; });
        return ran;
    }
    // A gemm inside the launch above; every candidate counts as runnable.
    void nested(int n) {
        const sel::Key key{{"ta", "N"}, {"tb", "N"}, {"layout", "packed"}, {"m", n}, {"n", n}, {"k", n}, {"batch", 64}};
        (void)sel::run<B, float>(
            batchlas::ops::gemm::spec, q_, key, batchlas::ops::gemm::candidates<float>(),
            [](const auto&, const sel::Device&) { return true; }, {.m = n, .n = n, .k = n, .batch = 64}, {},
            [&](const auto&) { return q_.create_event_after_external_work(); });
    }
    static std::size_t need(const Choice& c, std::size_t vendor) { return sel::to_string(c) == "vendor" ? vendor : 7; }
    std::size_t size(int n, std::size_t vendor = 100) {
        return sel::workspace_of<B, float>(
            batchlas::ops::syev::spec, q_, syev_key(n, 64), batchlas::ops::syev::candidates<float>(), can_run,
            [&](const Choice& c) { return need(c, vendor); });
    }
    batchlas::Queue q_{"cpu"};
    std::size_t space_ = 100;
    int inner_ = 0;
};

TEST_F(RaceRunTest, RunSettlesAndAPinWins) {
    EXPECT_EQ(run(100), "blocked");
    for (int i = 0; i < 8; ++i) run(100);
    EXPECT_EQ(run(100), "vendor");
    sel::ScopedPin<Choice> pin("syev", std::string_view("blocked"));
    EXPECT_EQ(run(100), "blocked");
}

TEST_F(RaceRunTest, ASizeTakenAtAnyMomentCoversEveryArm) {
    EXPECT_EQ(size(100), 100u) << "before the first call: the larger arm, though the rules lead with the smaller";
    for (int i = 0; i < 8; ++i) run(100);
    EXPECT_EQ(size(100), 100u);
    ScopedEnvVar rules("BATCHLAS_SELECT", "rules");
    EXPECT_EQ(size(100), 7u);
    EXPECT_EQ(run(100), "blocked");
}

TEST_F(RaceRunTest, ASettledShapeSizesItsWinnerOnly) {
    int asked = 0;
    const auto count = [&] {
        asked = 0;
        (void)sel::workspace_of<B, float>(batchlas::ops::syev::spec, q_, syev_key(100, 64),
                                          batchlas::ops::syev::candidates<float>(), can_run,
                                          [&](const Choice& c) { return ++asked, need(c, 100); });
        return asked;
    };
    EXPECT_GT(count(), 1);
    for (int i = 0; i < 8; ++i) run(100);
    ASSERT_EQ(run(100), "vendor");
    EXPECT_EQ(count(), 1) << "a losing arm's size can cost more than the call: spmm's walks host memory";
}

TEST_F(RaceTest, AnOpWithOneArmDoesNotRace) {
    const auto& spmm = *race::rules_of("spmm");
    const sel::Key key{{"transA", "N"}, {"transB", "N"}, {"m", 64}, {"nrhs", 4}, {"batch", 64}};
    const auto any = [](const std::string&) { return true; };
    EXPECT_FALSE(race::enter(spmm, "gpu", "float", key, any).timed());
    EXPECT_TRUE(race::enter(spmm, "gpu", "float", key, any).spelling.empty()) << "the caller takes the rules";
    EXPECT_TRUE(race::arms(spmm, "gpu", "float", key, any).empty());
}

TEST_F(RaceRunTest, AnArmAboveTheScratchBudgetIsNotSizedFor) {
    const auto budget = static_cast<std::size_t>(sel::describe(q_.device(), B, false).scratch_budget);
    ASSERT_GT(budget, 100u);
    EXPECT_EQ(size(100, budget), budget);
    EXPECT_EQ(size(101, budget + 1), 7u);
}

TEST_F(RaceRunTest, AnArmThatDoesNotFitTheWorkspaceNeverRuns) {
    space_ = 7;
    for (int i = 0; i < 8; ++i) EXPECT_EQ(run(100), "blocked");
    space_ = 100;
    EXPECT_EQ(run(101), "blocked");
    EXPECT_EQ(run(101), "vendor") << "with room, the second call runs the second arm";
}

// potri runs a plain and a transposed trmm of one size: sharing a race, they compared unlike work.
TEST_F(RaceRunTest, CallsThatDoDifferentWorkRaceApart) {
    using namespace batchlas;
    using C32 = std::complex<float>;
    using Mat = Matrix<C32, MatrixFormat::Dense>;
    constexpr int n = 4, batch = 3;
    Mat A = Mat::Identity(n, batch), X = Mat::Identity(n, batch), Y = Mat::Identity(n, batch);
    UnifiedVector<std::int64_t> piv(n * batch);
    for (std::size_t i = 0; i < piv.size(); ++i) piv[i] = std::int64_t(i % n) + 1;
    const auto a = A.view(), x = X.view(), y = Y.view();
    const C32 one(1), zero(0);
    const std::map<std::string, std::function<void(bool)>> ops{
        {"trmm", [&](bool f) { trmm<B>(q_, a, x, y, one, Side::Left, Uplo::Lower,
                                       f ? Transpose::ConjTrans : Transpose::NoTrans, Diag::NonUnit); }},
        {"getrs", [&](bool f) {
             getrs(q_, a, x, piv.to_span(), {.trans = f ? Transpose::ConjTrans : Transpose::NoTrans});
         }},
        {"syr2k", [&](bool f) { syr2k<B>(q_, a, x, y, one, zero, Uplo::Lower,
                                         f ? Transpose::Trans : Transpose::NoTrans); }},
        {"her2k", [&](bool f) { her2k<B>(q_, a, x, y, one, 0.0f, Uplo::Lower,
                                         f ? Transpose::ConjTrans : Transpose::NoTrans); }},
        {"symm", [&](bool f) { symm<B>(q_, a, x, y, one, zero, f ? Side::Right : Side::Left, Uplo::Lower); }},
        {"hemm", [&](bool f) { hemm<B>(q_, a, x, y, one, zero, f ? Side::Right : Side::Left, Uplo::Lower); }},
    };
    const ScopedEnvVar trace("BATCHLAS_SELECT_TRACE", "1");
    for (const auto& [op, call] : ops) {
        std::array<std::string, 2> key;
        for (int i : {0, 1}) {
            ::testing::internal::CaptureStderr();
            call(i == 1);
            q_.wait();
            const std::string err = ::testing::internal::GetCapturedStderr();
            const auto at = err.find(op);
            ASSERT_NE(at, std::string::npos) << op << ": " << err;
            key[std::size_t(i)] = err.substr(at, err.find("->", at) - at);
        }
        EXPECT_NE(key[0], key[1]) << op;
    }
}

TEST_F(RaceRunTest, NothingRacesInsideAPinnedCall) {
    inner_ = 50;
    {
        sel::ScopedPin<batchlas::ops::trsm::TrsmChoice> other("trsm", std::string_view("blocked"));
        run(100);
        EXPECT_EQ(race::open_races(), 2u) << "a pin on another op changes nothing here";
    }
    race::reset();
    ScopedEnvVar pin("BATCHLAS_SYEV_ROUTE", "blocked");
    for (int i = 0; i < 4; ++i) run(100);
    EXPECT_EQ(race::open_races(), 0u);
}

// The run of a pinned call takes the rules inside, so its size must not count on a race's winner.
TEST_F(RaceRunTest, APinnedCallIsSizedForTheRulesItRunsWith) {
    for (int i = 0; i < 8; ++i) run(100);
    ASSERT_EQ(run(100), "vendor");
    const sel::Key key{{"ta", "N"}, {"tb", "N"}, {"layout", "packed"}, {"m", 9}, {"n", 9}, {"k", 9}, {"batch", 64}};
    const auto outer = [&] {
        return sel::workspace_of<B, float>(batchlas::ops::gemm::spec, q_, key, batchlas::ops::gemm::candidates<float>(),
                                           [](const auto&, const sel::Device&) { return true; },
                                           [&](const auto&) { return size(100); });
    };
    EXPECT_EQ(outer(), 100u);
    ScopedEnvVar pin("BATCHLAS_GEMM_ROUTE", "direct");
    EXPECT_EQ(outer(), 7u) << "blocked leads the rules";
    EXPECT_EQ(size(100), 100u);
}

}  // namespace
