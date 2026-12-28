// SPDX-License-Identifier: MIT
// Every spmm candidate, pinned: docs/design/flat-kernel-selection.md §8 and
// docs/design/flat-kernel-selection.md#phase-5-spmm. Which kernel ran is read back from the select trace or a
// bit-for-bit comparison with the direct driver, never assumed from the pin being accepted.
#include <gtest/gtest.h>
#include <batchlas/verify/tolerance.hh>

#include <batchlas/blas/functions/spmm.hh>
#include <src/select/coverage.hh>
#include <batchlas/no_route.hh>
#include <src/select/vendor.hh>
#include <batchlas/util/env.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>
#include <batchlas/util/sycl-vector.hh>

#include <tests/test_utils.hh>
#include <tests/shipped_table_pick.hh>
#include <tests/test_support/coverage_rows.hh>
#include <tests/test_support/storage.hh>

#include <src/ops/spmm/choice.hh>
#include <src/ops/spmm/spmm_native.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

using namespace batchlas;

namespace {

namespace sp = batchlas::ops::spmm;
using C = sp::SpmmChoice;
using Pin = select::ScopedPin<C>;
template <typename Scalar>
using Dense = MatrixView<Scalar, MatrixFormat::Dense>;
template <typename Scalar>
using Csr = MatrixView<Scalar, MatrixFormat::CSR>;

template <typename Scalar>
using RealOf = typename batchlas::base_type<Scalar>::type;
template <typename Scalar>
constexpr bool kCx = test_utils::is_complex<Scalar>::value;

using test_support::same_bits;

const char* tr_s(Transpose t) { return t == Transpose::NoTrans ? "N" : (t == Transpose::Trans ? "T" : "C"); }
constexpr Transpose kAllTrans[3] = {Transpose::NoTrans, Transpose::Trans, Transpose::ConjTrans};

struct Spec {
    int m = 7, k = 5, nrhs = 3, batch = 3;
    Transpose ta = Transpose::NoTrans, tb = Transpose::NoTrans;
    int nnz_row = 3;  // rows hold 0 .. 2*nnz_row entries, differently per item
    int period = 0;   // > 0: item b repeats item b % period
    unsigned seed = 1;
};

std::string label(const Spec& s) {
    return std::string(tr_s(s.ta)) + tr_s(s.tb) + " m=" + std::to_string(s.m) + " k=" + std::to_string(s.k) +
           " nrhs=" + std::to_string(s.nrhs) + " batch=" + std::to_string(s.batch);
}
std::string name(const C& c, const Spec& s) { return select::to_string(c) + " " + label(s); }

// A batched CSR A with item-local offsets, an offset stride above m + 1 and a value stride above
// the capacity; B and C share one buffer of a large finite poison at padded lds and strides that
// are not ld * cols. Slots above an item's nnz hold the poison with an in-range column index.
template <typename Scalar>
struct Problem {
    Spec s;
    Scalar alpha{}, beta{};
    int out_rows = 0, red_rows = 0, b_rows = 0, b_cols = 0;
    int ldb = 1, ldc = 1, sb = 1, sc = 1, cap = 1, vstride = 1, ostride = 1;
    std::size_t boff = 0, coff = 0;
    UnifiedVector<Scalar> val, mem;
    UnifiedVector<int> ro, ci;
    UnifiedVector<Scalar> mem0;

    Csr<Scalar> A() { return {val.data(), ro.data(), ci.data(), s.m, s.k, NonZeros{cap}, vstride, ostride, s.batch}; }
    Dense<Scalar> B() { return {mem.data() + boff, b_rows, b_cols, ldb, sb, s.batch}; }
    Dense<Scalar> Cv() { return {mem.data() + coff, out_rows, s.nrhs, ldc, sc, s.batch}; }
    std::size_t bi(int b, int i, int j) const { return boff + std::size_t(b) * sb + std::size_t(j) * ldb + i; }
    std::size_t cidx(int b, int i, int j) const { return coff + std::size_t(b) * sc + std::size_t(j) * ldc + i; }
};

template <typename Scalar>
Scalar poison() {
    return Dense<Scalar>::make(RealOf<Scalar>(-999), RealOf<Scalar>(777));
}

template <typename Scalar>
Problem<Scalar> make(const Spec& s) {
    using R = RealOf<Scalar>;
    Problem<Scalar> p;
    p.s = s;
    p.alpha = Dense<Scalar>::make(R(1.25), R(-0.5));
    p.beta = Dense<Scalar>::make(R(-0.75), R(0.25));
    const bool an = s.ta == Transpose::NoTrans, bn = s.tb == Transpose::NoTrans;
    p.out_rows = an ? s.m : s.k;
    p.red_rows = an ? s.k : s.m;
    p.b_rows = bn ? p.red_rows : s.nrhs;
    p.b_cols = bn ? s.nrhs : p.red_rows;
    p.ldb = std::max(1, p.b_rows) + 3;
    p.ldc = std::max(1, p.out_rows) + 2;
    p.sb = p.ldb * std::max(1, p.b_cols) + 7;
    p.sc = p.ldc * std::max(1, s.nrhs) + 5;
    p.ostride = s.m + 3;
    std::mt19937 gen(s.seed);
    std::uniform_real_distribution<R> u(R(-1), R(1));
    const int reps = s.period > 0 ? std::min(s.period, s.batch) : s.batch;
    std::vector<std::vector<int>> rows(reps), cols(reps);
    for (int b = 0; b < reps; ++b) {
        rows[b].push_back(0);
        // Distinct, unsorted columns: cuSPARSE refuses nnz > rows * cols (duplicates: spmm_tests).
        std::vector<int> pool(s.k);
        for (int i = 0; i < s.m; ++i) {
            const int cnt = int(gen() % unsigned(std::min(2 * s.nnz_row, s.k) + 1));
            for (int j = 0; j < s.k; ++j) pool[j] = j;
            std::shuffle(pool.begin(), pool.end(), gen);
            cols[b].insert(cols[b].end(), pool.begin(), pool.begin() + cnt);
            rows[b].push_back(int(cols[b].size()));
        }
    }
    p.cap = 0;
    for (int b = 0; b < reps; ++b) p.cap = std::max(p.cap, int(cols[b].size()));
    p.vstride = p.cap + 2;
    p.val.resize(std::size_t(p.vstride) * std::max(1, s.batch));
    p.ci.resize(p.val.size());
    p.ro.resize(std::size_t(p.ostride) * std::max(1, s.batch));
    std::vector<Scalar> vals_rep(std::size_t(p.vstride) * reps);
    for (auto& v : vals_rep) {
        const auto re = u(gen), im = u(gen);
        v = Dense<Scalar>::make(re, im);
    }
    for (int b = 0; b < s.batch; ++b) {
        const int r = b % reps;
        const int nnz = int(cols[r].size());
        for (int i = 0; i < p.ostride; ++i) p.ro[std::size_t(b) * p.ostride + i] = i <= s.m ? rows[r][i] : p.cap;
        for (int q = 0; q < p.vstride; ++q) {
            const std::size_t at = std::size_t(b) * p.vstride + q;
            p.val[at] = q < nnz ? vals_rep[std::size_t(r) * p.vstride + q] : Dense<Scalar>::make(R(1e6), R(-1e6));
            p.ci[at] = q < nnz ? cols[r][q] : 0;
        }
    }
    p.boff = 5;
    p.coff = p.boff + std::size_t(p.sb) * std::max(1, s.batch) + 11;
    p.mem.resize(p.coff + std::size_t(p.sc) * std::max(1, s.batch) + 13);
    for (std::size_t e = 0; e < p.mem.size(); ++e) p.mem[e] = poison<Scalar>();
    std::vector<Scalar> brep(std::size_t(std::max(1, p.b_rows)) * std::max(1, p.b_cols) * reps),
        crep(std::size_t(std::max(1, p.out_rows)) * std::max(1, s.nrhs) * reps);
    for (auto& v : brep) {
        const auto re = u(gen), im = u(gen);
        v = Dense<Scalar>::make(re, im);
    }
    for (auto& v : crep) {
        const auto re = u(gen), im = u(gen);
        v = Dense<Scalar>::make(re, im);
    }
    for (int b = 0; b < s.batch; ++b) {
        const std::size_t r = std::size_t(b % reps);
        for (int j = 0; j < p.b_cols; ++j)
            for (int i = 0; i < p.b_rows; ++i)
                p.mem[p.bi(b, i, j)] = brep[(r * std::max(1, p.b_cols) + j) * std::max(1, p.b_rows) + i];
        for (int j = 0; j < s.nrhs; ++j)
            for (int i = 0; i < p.out_rows; ++i)
                p.mem[p.cidx(b, i, j)] = crep[(r * std::max(1, s.nrhs) + j) * std::max(1, p.out_rows) + i];
    }
    p.mem0 = p.mem;
    return p;
}

// C = alpha op(A) op(B) + beta C judged componentwise by the library (duplicate columns sum, slots
// above an item's nnz are unread), on every item; every other element of the shared buffer bit for bit.
template <typename Scalar>
void expect_correct(Queue& ctx, const Problem<Scalar>& p, const std::string& what) {
    const Spec& s = p.s;
    {
        Problem<Scalar>& q = const_cast<Problem<Scalar>&>(p);
        const Dense<Scalar> B0(q.mem0.data() + p.boff, p.b_rows, p.b_cols, p.ldb, p.sb, s.batch);
        const Dense<Scalar> C0(q.mem0.data() + p.coff, p.out_rows, s.nrhs, p.ldc, p.sc, s.batch);
        const Dense<Scalar> C1(q.mem.data() + p.coff, p.out_rows, s.nrhs, p.ldc, p.sc, s.batch);
        const double err = Dense<Scalar>::spmm_backward_error(ctx, q.A(), s.ta, B0, s.tb, C0, C1,
                                                              Dense<Scalar>::up(p.alpha),
                                                              Dense<Scalar>::up(p.beta), C1.all_items());
        if (!batchlas::verify::pass<Scalar>(batchlas::verify::Check::blas, p.red_rows, err))
            ADD_FAILURE() << what << ": backward error " << err << " exceeds "
                          << batchlas::verify::bound<Scalar>(batchlas::verify::Check::blas, p.red_rows);
    }
    std::vector<char> in_c(p.mem.size(), 0);
    for (int b = 0; b < s.batch; ++b)
        for (int c = 0; c < s.nrhs; ++c)
            for (int i = 0; i < p.out_rows; ++i) in_c[p.cidx(b, i, c)] = 1;
    for (std::size_t e = 0; e < p.mem.size(); ++e)
        if (!in_c[e] && !same_bits(p.mem[e], p.mem0[e])) {
            ADD_FAILURE() << what << ": element " << e << " outside C was written";
            return;
        }
}

// The outermost spmm trace line for whatever `run` calls (a throw after the line is kept).
template <typename F>
std::string traced_line(F&& run, std::string* all = nullptr, bool* threw = nullptr) {
    const ScopedEnvVar trace("BATCHLAS_SELECT_TRACE", "1");
    ::testing::internal::CaptureStderr();
    bool t = false;
    try {
        run();
    } catch (...) {
        t = true;
        if (!threw) {
            (void)::testing::internal::GetCapturedStderr();
            throw;
        }
    }
    if (threw) *threw = t;
    const std::string err = ::testing::internal::GetCapturedStderr();
    if (all) *all = err;
    std::istringstream in(err);
    for (std::string line; std::getline(in, line);)
        if (line.rfind("spmm ", 0) == 0 && line.find(" -> ") != std::string::npos) return line;
    return "<no spmm trace line in: " + err + ">";
}
template <typename F>
std::string traced_choice(F&& run, std::string* all = nullptr, bool* threw = nullptr) {
    const std::string line = traced_line(std::forward<F>(run), all, threw);
    const auto arrow = line.find(" -> ");
    if (arrow == std::string::npos) return line;
    const std::string tail = line.substr(arrow + 4);
    return tail.substr(0, tail.find(' '));
}

using test_support::TableGuard;

template <typename Scalar, Backend B>
struct Cfg {
    using ScalarType = Scalar;
    static constexpr Backend BackendVal = B;
};
using Types = typename test_utils::backend_types<Cfg>::type;

constexpr std::size_t kGuard = 256;

template <typename Config>
class SpmmCandidates : public test_utils::BatchLASTest<Config> {
protected:
    using T = typename Config::ScalarType;
    static constexpr Backend B = Config::BackendVal;
    static constexpr bool kVendor = batchlas::select::sparse_vendor_available<B>;

    void SetUp() override {
        test_utils::BatchLASTest<Config>::SetUp();
        if (this->HasFatalFailure() || ::testing::Test::IsSkipped()) return;
        if (!this->ctx) GTEST_SKIP() << "no queue";
    }

    // ---- the limit oracle: what the driver needs, written out here, not spmm.cc's can_run ----
    // cuSPARSE: a conjugated single-row B is an error status the vendor arm never checked.
    static bool vendor_conj_row(const Spec& s) {
        return B == Backend::CUDA && kCx<T> && s.tb == Transpose::ConjTrans && s.nrhs == 1;
    }
    // netlib: its host loop throws `unsupported` on any transpose, once per (non-empty) batch.
    static bool vendor_netlib_trans(const Spec& s) {
        return B == Backend::NETLIB && s.batch > 0 && (s.ta != Transpose::NoTrans || s.tb != Transpose::NoTrans);
    }
    static bool vendor_refused(const Spec& s) {
        return vendor_conj_row(s) || vendor_netlib_trans(s);
    }
    static bool expect_runs(const C& c, const Spec& s) {
        return std::holds_alternative<sp::Direct>(c) || (kVendor && !vendor_refused(s));
    }
    // `vendor` is also the class word: a vendor pin nothing can serve warns and runs Auto (§5.3).
    static bool vendor_word_falls_back(const C& c, const Spec& s) {
        return std::holds_alternative<sp::Vendor>(c) && !expect_runs(c, s);
    }

    // Sizes under the current pins, then runs in an arena of exactly that size whose guard
    // bytes past the end must survive (§8.3).
    void run(Problem<T>& p) {
        Queue& q = *this->ctx;
        const std::size_t need = spmm_buffer_size<B, T>(q, p.A(), p.B(), p.Cv(), p.alpha, p.beta, p.s.ta, p.s.tb);
        UnifiedVector<std::byte> arena(need + kGuard, std::byte{0xA5});
        (void)spmm<B, T>(q, p.A(), p.B(), p.Cv(), p.alpha, p.beta, p.s.ta, p.s.tb,
                         Span<std::byte>(arena.data(), need));
        q.wait();
        for (std::size_t e = need; e < arena.size(); ++e)
            ASSERT_EQ(arena[e], std::byte{0xA5}) << "workspace overrun at byte " << e << " of " << need;
    }
    void run_pinned(const C& c, Problem<T>& p) {
        const Pin pin("spmm", c);
        run(p);
    }
    bool pin_accepted(const C& c, Problem<T>& p) {
        try {
            run_pinned(c, p);
            return true;
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("cannot run this shape"), std::string::npos) << e.what();
            return false;
        }
    }
    std::string auto_choice(Problem<T>& p, bool* threw = nullptr) {
        const ScopedEnvVar clear("BATCHLAS_SPMM_ROUTE", nullptr);
        return traced_choice([&] { run(p); }, nullptr, threw);
    }
    // The family's own driver, called directly.
    void direct(const C& c, Problem<T>& p) {
        Queue& q = *this->ctx;
        if (std::holds_alternative<sp::Direct>(c)) {
            (void)ops::spmm::spmm_native_csr<T>(q, p.A(), p.B(), p.Cv(), p.alpha, p.beta, p.s.ta, p.s.tb);
        } else if constexpr (kVendor) {
            const std::size_t need =
                backend::spmm_vendor_buffer_size<B, T>(q, p.A(), p.B(), p.Cv(), p.alpha, p.beta, p.s.ta, p.s.tb);
            UnifiedVector<std::byte> ws(std::max<std::size_t>(need, 1));
            (void)backend::spmm_vendor<B, T>(q, p.A(), p.B(), p.Cv(), p.alpha, p.beta, p.s.ta, p.s.tb,
                                             Span<std::byte>(ws.data(), need));
            q.wait();
        }
        q.wait();
    }
};

TYPED_TEST_SUITE(SpmmCandidates, Types);

// §8.1: each candidate on all nine (transA,
// transB) spellings, rectangular both ways, nrhs straddling the gather's 2-column block, distinct
// per-item patterns with heterogeneous nnz, complex alpha/beta, beta != 0.
TYPED_TEST(SpmmCandidates, PinnedCandidatesRunEveryTransposeCombination) {
    using T = typename TestFixture::T;
    int ran = 0;
    for (const C& c : sp::candidates<T>())
        for (Transpose ta : kAllTrans)
            for (Transpose tb : kAllTrans)
                for (auto [m, k] : {std::pair{9, 4}, std::pair{4, 11}})
                    for (int nrhs : {1, 2, 3, 17}) {
                        Spec s{m, k, nrhs, 3, ta, tb};
                        s.seed = 100u + 7u * m + 3u * nrhs + unsigned(ta) * 11u + unsigned(tb);
                        auto p = make<T>(s);
                        const std::string what = name(c, s);
                        if (TestFixture::vendor_word_falls_back(c, s)) {
                            auto q = make<T>(s);
                            const std::string want = this->auto_choice(q);
                            EXPECT_EQ(want, "direct") << what << ": Auto took a vendor can_run refuses";
                            EXPECT_EQ(traced_choice([&] { this->run_pinned(c, p); }), want) << what;
                            expect_correct(*this->ctx, p, what + " (refused vendor pin: Auto)");
                            continue;
                        }
                        ASSERT_TRUE(this->pin_accepted(c, p)) << what << " was refused";
                        expect_correct(*this->ctx, p, what);
                        ++ran;
                        if (::testing::Test::HasFatalFailure()) return;
                    }
    EXPECT_GT(ran, 0);
}

// The pinned facade runs exactly that family's driver: bit-identical to the direct call. Only the
// gather (transA == N) is deterministic; the scatter's atomics reorder sums run to run. Long rows
// make the two families' roundings differ, so a swapped launch arm shows. cuSPARSE's default
// algorithm is not bit-reproducible run to run (measured on CUDA), so a pinned vendor run that
// matches neither of two direct vendor runs is identified by the trace line and by not carrying
// the gather's exact bits.
TYPED_TEST(SpmmCandidates, PinnedRunIsTheDirectKernelBitForBit) {
    using T = typename TestFixture::T;
    int compared = 0;
    for (const C& c : sp::candidates<T>()) {
        for (Transpose tb : kAllTrans)
            for (int nrhs : {2, 9}) {
                Spec s{40, 33, nrhs, 3, Transpose::NoTrans, tb, 12};
                s.seed = 4242u + nrhs + unsigned(tb);
                if (!TestFixture::expect_runs(c, s)) continue;
                auto pinned = make<T>(s);
                auto direct = make<T>(s);
                const std::string what = name(c, s);
                EXPECT_EQ(traced_choice([&] { this->run_pinned(c, pinned); }), select::to_string(c)) << what;
                this->direct(c, direct);
                expect_correct(*this->ctx, pinned, what);
                if (std::holds_alternative<sp::Vendor>(c)) {
                    auto again = make<T>(s);
                    this->direct(c, again);
                    auto equal = [](const Problem<T>& x, const Problem<T>& y) {
                        for (std::size_t e = 0; e < x.mem.size(); ++e)
                            if (!same_bits(x.mem[e], y.mem[e])) return false;
                        return true;
                    };
                    if (!equal(pinned, direct) && !equal(pinned, again)) {
                        // Two agreeing vendor runs do not prove a third agrees; the
                        // deterministic gather's exact bits would mean Direct ran.
                        auto gather = make<T>(s);
                        this->direct(C{sp::Direct{}}, gather);
                        EXPECT_FALSE(equal(gather, pinned)) << what << ": the pinned vendor produced the gather's bits";
                    } else {
                        ++compared;
                    }
                    continue;
                }
                for (std::size_t e = 0; e < pinned.mem.size(); ++e)
                    ASSERT_TRUE(same_bits(pinned.mem[e], direct.mem[e]))
                        << what << ": the pinned facade did not run this family's driver; element " << e;
                ++compared;
            }
    }
    EXPECT_GT(compared, 0);
}

// A saturating batch: 1024 items repeating 5 distinct problems; every item correct, and on the
// deterministic gather each item bit-identical to its representative (not cuSPARSE: see above).
TYPED_TEST(SpmmCandidates, SaturatingBatchIsBitIdenticalToItsRepresentative) {
    using T = typename TestFixture::T;
    constexpr int kBatch = 1024, kPeriod = 5;
    for (const C& c : sp::candidates<T>())
        for (Transpose ta : {Transpose::NoTrans, Transpose::ConjTrans})
            for (Transpose tb : {Transpose::NoTrans, Transpose::Trans}) {
                Spec s{24, 19, 5, kBatch, ta, tb, 4, kPeriod, 777u};
                if (!TestFixture::expect_runs(c, s)) continue;
                auto p = make<T>(s);
                const std::string what = name(c, s);
                this->run_pinned(c, p);
                expect_correct(*this->ctx, p, what);
                if (ta != Transpose::NoTrans || std::holds_alternative<sp::Vendor>(c)) continue;
                for (int b = kPeriod; b < kBatch; ++b)
                    for (int j = 0; j < s.nrhs; ++j)
                        for (int i = 0; i < p.out_rows; ++i)
                            ASSERT_TRUE(same_bits(p.mem[p.cidx(b, i, j)], p.mem[p.cidx(b % kPeriod, i, j)]))
                                << what << ": item " << b << " differs from item " << b % kPeriod;
            }
}

// An m, k or nrhs of 0 is a legal call that
// every candidate accepts (Direct quick-returns on the host); C stays C = beta C where it exists.
TYPED_TEST(SpmmCandidates, ZeroExtentsAreAccepted) {
    using T = typename TestFixture::T;
    for (const C& c : sp::candidates<T>())
        for (Transpose ta : {Transpose::NoTrans, Transpose::Trans})
            for (auto [m, k, nrhs] : {std::tuple{0, 6, 3}, std::tuple{6, 0, 3}, std::tuple{6, 5, 0}}) {
                Spec s{m, k, nrhs, 2, ta, Transpose::NoTrans};
                if (!TestFixture::expect_runs(c, s)) continue;
                auto p = make<T>(s);
                const std::string what = name(c, s);
                ASSERT_TRUE(this->pin_accepted(c, p)) << what;
                expect_correct(*this->ctx, p, what);
            }
}

// Views that do not describe one product are refused on every route, by the call and by its size
// query, with C untouched. No driver or vendor checks them, so a call that got through would read or
// write out of bounds. A is 8 x 6 and nrhs 3, so no two extents agree by accident.
TYPED_TEST(SpmmCandidates, MismatchedViewsThrowOnEveryRoute) {
    using T = typename TestFixture::T;
    static constexpr Backend B = TestFixture::B;
    const ScopedEnvVar clear("BATCHLAS_SPMM_ROUTE", nullptr);
    struct Bad { const char* what; int dk, dbn, dm, dcn, dbb, dcb, ostride; const char* says; };
    const char* const dims = "spmm: incompatible dimensions";
    const Bad cases[] = {{"op(B) rows short", -1, 0, 0, 0, 0, 0, 11, dims}, {"op(B) rows long", 1, 0, 0, 0, 0, 0, 11, dims},
                         {"op(B) cols", 0, -1, 0, 0, 0, 0, 11, dims},       {"C rows short", 0, 0, -1, 0, 0, 0, 11, dims},
                         {"C rows long", 0, 0, 1, 0, 0, 0, 11, dims},       {"C cols", 0, 0, 0, -1, 0, 0, 11, dims},
                         {"B batch", 0, 0, 0, 0, -1, 0, 11, dims},          {"C batch", 0, 0, 0, 0, 0, -1, 11, dims},
                         {"offset stride m", 0, 0, 0, 0, 0, 0, 8, "spmm: A needs an offset stride"}};
    for (Transpose ta : kAllTrans)
        for (Transpose tb : kAllTrans) {
            const Spec s{8, 6, 3, 3, ta, tb};
            auto p = make<T>(s);
            const bool an = ta == Transpose::NoTrans, bn = tb == Transpose::NoTrans;
            for (const auto& k : cases) {
                const Csr<T> A(p.val.data(), p.ro.data(), p.ci.data(), s.m, s.k, NonZeros{p.cap}, p.vstride, k.ostride,
                               s.batch);
                const int kb = (an ? s.k : s.m) + k.dk, nb = s.nrhs + k.dbn;
                const Dense<T> Bm(p.mem.data() + p.boff, bn ? kb : nb, bn ? nb : kb, p.ldb, p.sb, s.batch + k.dbb);
                const Dense<T> Cm(p.mem.data() + p.coff, (an ? s.m : s.k) + k.dm, s.nrhs + k.dcn, p.ldc, p.sc,
                                  s.batch + k.dcb);
                auto refused = [&](const std::string& route) {
                    const std::string what = std::string(k.what) + " " + route + " " + label(s);
                    auto expect = [&](const char* fn, auto&& call) {
                        try {
                            call();
                            this->ctx->wait();
                            ADD_FAILURE() << what << ": " << fn << " accepted it";
                        } catch (const batchlas::invalid_argument& e) {
                            EXPECT_NE(std::string(e.what()).find(k.says), std::string::npos)
                                << what << " " << fn << ": " << e.what();
                        }
                    };
                    expect("spmm_buffer_size", [&] {
                        (void)spmm_buffer_size<B, T>(*this->ctx, A, Bm, Cm, p.alpha, p.beta, ta, tb);
                    });
                    expect("spmm", [&] {
                        UnifiedVector<std::byte> ws(1 << 16);
                        (void)spmm<B, T>(*this->ctx, A, Bm, Cm, p.alpha, p.beta, ta, tb, ws.to_span());
                    });
                };
                refused("auto");
                for (const C& c : sp::candidates<T>()) {
                    const Pin pin("spmm", c);
                    refused(select::to_string(c));
                }
            }
            for (std::size_t e = 0; e < p.mem.size(); ++e)
                ASSERT_TRUE(same_bits(p.mem[e], p.mem0[e])) << label(s) << ": a refused call wrote element " << e;
        }
}

// R5: a Direct-routed call sizes exactly 0 bytes and never consults the vendor sizer (whose plan
// walks the row offsets on the host), on both bodies; the Vendor pin still sizes what the vendor
// says, so a Direct arm returning the vendor's size shows wherever that size is nonzero.
TYPED_TEST(SpmmCandidates, DirectSizesNoWorkspace) {
    using T = typename TestFixture::T;
    static constexpr Backend B = TestFixture::B;
    for (Transpose ta : kAllTrans)
        for (Transpose tb : {Transpose::NoTrans, Transpose::Trans}) {
            Spec s{40, 33, 9, 3, ta, tb, 12};
            auto p = make<T>(s);
            Queue& q = *this->ctx;
            {
                const Pin pin("spmm", C{sp::Direct{}});
                const std::size_t got = spmm_buffer_size<B, T>(q, p.A(), p.B(), p.Cv(), p.alpha, p.beta, ta, tb);
                EXPECT_EQ(got, 0u) << label(s);
            }
            if constexpr (TestFixture::kVendor) {
                if (!TestFixture::expect_runs(C{sp::Vendor{}}, s)) continue;
                const Pin pin("spmm", C{sp::Vendor{}});
                const std::size_t got = spmm_buffer_size<B, T>(q, p.A(), p.B(), p.Cv(), p.alpha, p.beta, ta, tb);
                const std::size_t want =
                    backend::spmm_vendor_buffer_size<B, T>(q, p.A(), p.B(), p.Cv(), p.alpha, p.beta, ta, tb);
                EXPECT_EQ(got, want) << label(s);
            }
        }
}

// The Vendor terms (R3): cuSPARSE refuses a ConjTrans single-row B ("opB ==
// OPERATION_CONJUGATE_TRANSPOSE is unsupported when B is a single row"), the vendor arm drops the
// status and C is never written; netlib throws on any transpose. complex<double> N/N with one
// column runs on the vendor (it segfaulted before defect 13's fix). Straddled on nrhs 1/2,
// transA N/T and transB N/T/C; Auto then runs Direct where the vendor is refused.
TYPED_TEST(SpmmCandidates, VendorRefusesAConjugatedSingleRowB) {
    using T = typename TestFixture::T;
    if (!TestFixture::kVendor) GTEST_SKIP() << "no vendor in this build";
    for (Transpose ta : {Transpose::NoTrans, Transpose::Trans})
        for (Transpose tb : kAllTrans)
            for (int nrhs : {1, 2}) {
                Spec s{5, 7, nrhs, 3, ta, tb};
                const bool refused = TestFixture::vendor_refused(s);
                auto p = make<T>(s);
                const std::string what = name(C{sp::Vendor{}}, s);
                // A refused `vendor` pin is the class word's fallback to Auto, not an error (§5.3).
                EXPECT_EQ(traced_choice([&] { this->run_pinned(C{sp::Vendor{}}, p); }), refused ? "direct" : "vendor")
                    << what;
                expect_correct(*this->ctx, p, what);
                auto q = make<T>(s);
                const std::string got = this->auto_choice(q);
                if (refused) EXPECT_EQ(got, "direct") << label(s);
                expect_correct(*this->ctx, q, "auto " + label(s));
            }
}

// A heterogeneous B or C has no native route (one
// launch has one ld/stride per dense operand), nor a vendor route (no vendor reads per-item
// dense extents). Auto finds no runnable kernel; vendor-free, NoRouteError.
TYPED_TEST(SpmmCandidates, HeterogeneousDenseBatchHasNoNativeRoute) {
    using T = typename TestFixture::T;
    static constexpr Backend B = TestFixture::B;
    Spec s{8, 6, 3, 4};
    auto p = make<T>(s);
    UnifiedVector<int> rows(s.batch), cols(s.batch), crow(s.batch), ccol(s.batch);
    for (int b = 0; b < s.batch; ++b) rows[b] = 6 - (b % 2), cols[b] = 3, crow[b] = 8 - (b % 2), ccol[b] = 3;
    const auto hetB = p.B().with_active_dims(rows.to_span(), cols.to_span());
    ASSERT_TRUE(hetB.is_heterogeneous());
    for (bool on_c : {false, true}) {
        auto q = make<T>(s);
        const auto hb = on_c ? q.B() : q.B().with_active_dims(rows.to_span(), cols.to_span());
        const auto hc = on_c ? q.Cv().with_active_dims(crow.to_span(), ccol.to_span()) : q.Cv();
        ASSERT_TRUE(hb.is_heterogeneous() || hc.is_heterogeneous());
        const Pin pin("spmm", C{sp::Direct{}});
        EXPECT_THROW(((void)spmm<B, T>(*this->ctx, q.A(), hb, hc, q.alpha, q.beta, Transpose::NoTrans,
                                       Transpose::NoTrans, Span<std::byte>())),
                     std::invalid_argument)
            << (on_c ? "C" : "B") << " heterogeneous";
        for (std::size_t e = 0; e < q.mem.size(); ++e)
            ASSERT_TRUE(same_bits(q.mem[e], q.mem0[e])) << "a refused call wrote element " << e;
    }
    const ScopedEnvVar clear("BATCHLAS_SPMM_ROUTE", nullptr);
    auto call = [&] {
        UnifiedVector<std::byte> ws(1 << 20);
        (void)spmm<B, T>(*this->ctx, p.A(), hetB, p.Cv(), p.alpha, p.beta, Transpose::NoTrans, Transpose::NoTrans,
                         ws.to_span());
        this->ctx->wait();
    };
    if constexpr (TestFixture::kVendor) EXPECT_NO_RUNNABLE_KERNEL(call());
    else EXPECT_THROW(call(), batchlas::NoRouteError);
}

// R6: a spelling that names nothing compiled throws instead of meaning Auto (`cta` and
// `blocked` have no spmm body).
TYPED_TEST(SpmmCandidates, UnknownPinsThrow) {
    using T = typename TestFixture::T;
    for (const char* word : {"bogus", "cta", "blocked", "native:cta", "direct:1", "native:vendor", "gather",
                             "native:direct:2",
                             // removed aliases (phase 5): each must stay an error
                             "native:direct"}) {
        auto p = make<T>(Spec{});
        const Pin pin("spmm", std::string_view(word));
        EXPECT_THROW(this->run(p), std::invalid_argument) << word;
    }
    const ScopedEnvVar env("BATCHLAS_SPMM_ROUTE", "not-a-route");
    auto p = make<T>(Spec{});
    EXPECT_THROW(this->run(p), std::invalid_argument) << "an environment typo must throw, not mean Auto";
}

// §5.3:
// spellings (case-folded) and class words via ScopedPin and the environment, on a transposed A
// (outside the transcribed preferred window) so `native` must reach the scatter.
TYPED_TEST(SpmmCandidates, ClassWordsAndSpellings) {
    using T = typename TestFixture::T;
    for (Transpose ta : {Transpose::NoTrans, Transpose::ConjTrans}) {
        const Spec s{9, 7, 4, 3, ta, Transpose::Trans};
        std::string auto_pick;
        {
            auto p = make<T>(s);
            bool threw = false;
            auto_pick = this->auto_choice(p, &threw);
        }
        ASSERT_TRUE(auto_pick == "direct" || auto_pick == "vendor") << auto_pick;
        const bool vendor_ok = TestFixture::expect_runs(C{sp::Vendor{}}, s);
        const std::string vendor_pick = vendor_ok ? "vendor" : auto_pick;
        const std::pair<const char*, std::string> expect[] = {
            {"DIRECT", "direct"}, {"direct", "direct"}, {"Direct", "direct"},
            {"native", "direct"},        {"vendor", vendor_pick},     {"auto", auto_pick}};
        for (const auto& [word, spelling] : expect)
            for (bool via_env : {false, true}) {
                auto p = make<T>(s);
                select::testing::reset_warnings();
                std::string err;
                bool threw = false;
                const std::string got = traced_choice(
                    [&] {
                        const ScopedEnvVar env("BATCHLAS_SPMM_ROUTE", via_env ? word : nullptr);
                        std::optional<Pin> pin;
                        if (!via_env) pin.emplace("spmm", std::string_view(word));
                        this->run(p);
                    },
                    &err, &threw);
                const std::string what = std::string(word) + (via_env ? " via env" : " via ScopedPin") + " " + label(s);
                EXPECT_EQ(got, spelling) << what;
                const bool warns = std::string(word) == "vendor" && !vendor_ok;
                EXPECT_EQ(err.find("spmm pinned \"vendor\", but no vendor candidate") != std::string::npos, warns)
                    << what << ": " << err;
                EXPECT_FALSE(threw) << what;
                expect_correct(*this->ctx, p, what);
            }
    }
}

// §5.3: a ScopedPin wins over BATCHLAS_SPMM_ROUTE, and nested pins restore the outer one.
TYPED_TEST(SpmmCandidates, ScopedPinBeatsTheEnvironment) {
    using T = typename TestFixture::T;
    if (!TestFixture::kVendor) GTEST_SKIP() << "needs two runnable candidates";
    const Spec s{6, 6, 2, 2};
    const ScopedEnvVar env("BATCHLAS_SPMM_ROUTE", "cta");
    {
        auto p = make<T>(s);
        EXPECT_THROW(this->run(p), std::invalid_argument) << "the environment pin was not read";
    }
    auto p = make<T>(s);
    EXPECT_EQ(traced_choice([&] {
                  const Pin pin("spmm", C{sp::Vendor{}});
                  this->run(p);
              }),
              "vendor");
    expect_correct(*this->ctx, p, "vendor over env cta");
    const Pin outer("spmm", C{sp::Direct{}});
    {
        const Pin inner("spmm", C{sp::Vendor{}});
        auto r = make<T>(s);
        EXPECT_EQ(traced_choice([&] { this->run(r); }), "vendor");
    }
    auto r = make<T>(s);
    EXPECT_EQ(traced_choice([&] { this->run(r); }), "direct") << "the inner pin did not restore the outer";
    expect_correct(*this->ctx, r, "outer direct");
}

// Auto against the shipped table of this device (shipped_table_pick.hh): every trans
// pair at grid
// and off-grid sizes, and on the CPU queue its own cpu table. Direct everywhere once the vendor is
// gone.
TYPED_TEST(SpmmCandidates, AutoReadsTheShippedTables) {
    using T = typename TestFixture::T;
    const auto& d = select::device_of<TestFixture::B>(*this->ctx);
    const auto tables = select::tables_in_borrow_order("spmm", select::dtype_name<T>(), d);
    ASSERT_FALSE(tables.empty()) << "no spmm table for " << d.key;
    struct Size { int m, k, nrhs, batch; };
    const Size sizes[] = {{1, 3, 1, 1}, {37, 21, 3, 5}, {300, 260, 2, 200}, {16, 16, 17, 1024}};
    for (const Size& z : sizes)
        for (Transpose ta : kAllTrans)
            for (Transpose tb : kAllTrans) {
                Spec s{z.m, z.k, z.nrhs, z.batch, ta, tb};
                s.seed = 31u + z.m;
                const select::Key key{{"transA", ta == Transpose::NoTrans ? "N" : "T"},
                                      {"transB", tb == Transpose::NoTrans ? "N" : "T"},
                                      {"m", z.m}, {"nrhs", z.nrhs}, {"batch", z.batch}};
                const std::string want = test_utils::shipped_table_pick<C>("spmm", select::dtype_name<T>(), d, key, [&] {
                    auto q = make<T>(s);
                    this->run(q);
                });
                ASSERT_NE(want, test_utils::kNoTableEntryRuns) << label(s);
                if (!TestFixture::kVendor) EXPECT_EQ(want, "direct") << label(s);
                auto p = make<T>(s);
                bool threw = false;
                EXPECT_EQ(this->auto_choice(p, &threw), want) << label(s) << " on " << tables.front()->file;
                EXPECT_FALSE(threw) << label(s);
                expect_correct(*this->ctx, p, "auto " + label(s));
            }
}

// key_of's every field reaches choose(): a synthetic table for this device whose winner changes
// with transA, transB (ConjTrans folding to T), m (A.rows, not the output extent), nrhs and batch.
TYPED_TEST(SpmmCandidates, AutoReadsEveryKeyField) {
    using T = typename TestFixture::T;
    if (!TestFixture::kVendor) GTEST_SKIP() << "the vendor-free build has one runnable candidate";
    const ScopedEnvVar clear("BATCHLAS_SPMM_ROUTE", nullptr);
    const std::string dtype(select::dtype_name<T>());
    const std::string dev = select::device_of<TestFixture::B>(*this->ctx).key;
    std::vector<std::pair<std::string, std::string>> files;
    for (const auto& t : select::embedded_tables())
        if (t.name.rfind("spmm.", 0) != 0) files.emplace_back(std::string(t.name), std::string(t.text));
    files.emplace_back("spmm." + dtype + "." + dev + ".txt",
                       "# op=spmm dtype=" + dtype + " device=" + dev + " kernels=unknown\n"
                       "# keys: transA:exact transB:exact m:log nrhs:log batch:log\n"
                       "transA=N transB=N m=16 nrhs=4 batch=8 | vendor 1 | direct 2\n"
                       "transA=N transB=N m=16 nrhs=4 batch=4096 | direct 1 | vendor 2\n"
                       "transA=N transB=N m=16 nrhs=64 batch=8 | direct 1 | vendor 2\n"
                       "transA=N transB=N m=1024 nrhs=4 batch=8 | direct 1 | vendor 2\n"
                       "transA=N transB=T m=16 nrhs=4 batch=8 | direct 1 | vendor 2\n"
                       "transA=T transB=N m=16 nrhs=4 batch=8 | direct 1 | vendor 2\n"
                       "transA=T transB=N m=1024 nrhs=4 batch=8 | vendor 1 | direct 2\n");
    const TableGuard restore;
    select::testing::set_builtin_tables(test_utils::dtype_keyed(std::move(files)));
    struct Probe { Transpose ta, tb; int m, k, nrhs, batch; const char* expect; const char* field; };
    const Probe probes[] = {
        {Transpose::NoTrans, Transpose::NoTrans, 16, 16, 4, 8, "vendor", "base"},
        {Transpose::NoTrans, Transpose::NoTrans, 16, 16, 4, 4096, "direct", "batch"},
        {Transpose::NoTrans, Transpose::NoTrans, 16, 16, 64, 8, "direct", "nrhs"},
        {Transpose::NoTrans, Transpose::NoTrans, 1024, 16, 4, 8, "direct", "m"},
        {Transpose::NoTrans, Transpose::Trans, 16, 16, 4, 8, "direct", "transB"},
        {Transpose::NoTrans, Transpose::ConjTrans, 16, 16, 4, 8, "direct", "transB (C folds to T)"},
        {Transpose::Trans, Transpose::NoTrans, 16, 16, 4, 8, "direct", "transA"},
        {Transpose::ConjTrans, Transpose::NoTrans, 16, 16, 4, 8, "direct", "transA (C folds to T)"},
        {Transpose::Trans, Transpose::NoTrans, 1024, 16, 4, 8, "vendor", "m is A.rows under transA=T"}};
    for (const auto& k : probes) {
        Spec s{k.m, k.k, k.nrhs, k.batch, k.ta, k.tb};
        s.seed = 43u;
        auto p = make<T>(s);
        bool threw = false;
        // netlib cannot take a transpose, so there the transposed rows are read on CUDA/ROCm only.
        const std::string want = TestFixture::vendor_refused(s) ? "direct" : k.expect;
        EXPECT_EQ(traced_choice([&] { this->run(p); }, nullptr, &threw), want) << "the " << k.field << " row";
    }
}

// The trace line prints key_of itself: m is A.rows as stored (not the output extent), ConjTrans
// prints as T (the key never spells out_rows).
TYPED_TEST(SpmmCandidates, TraceKeyIsKeyOf) {
    using T = typename TestFixture::T;
    const Pin pin("spmm", C{sp::Direct{}});
    for (Transpose ta : {Transpose::NoTrans, Transpose::ConjTrans}) {
        Spec s{13, 37, 5, 2, ta, Transpose::ConjTrans};
        auto p = make<T>(s);
        const std::string line = traced_line([&] { this->run(p); });
        const std::string want = std::string("transA=") + (ta == Transpose::NoTrans ? "N" : "T") +
                                 " transB=T m=13 nrhs=5 batch=2 -> direct";
        EXPECT_NE(line.find(want), std::string::npos) << line;
        expect_correct(*this->ctx, p, line);
    }
}

// On a CPU queue Direct runs all nine spellings, and Auto
// on a NoTrans CPU spmm is Direct even with netlib present.
TYPED_TEST(SpmmCandidates, DirectHasNoGpuGate) {
    using T = typename TestFixture::T;
    if (this->ctx->device().type == DeviceType::GPU) GTEST_SKIP() << "a GPU queue";
    for (Transpose ta : kAllTrans)
        for (Transpose tb : kAllTrans) {
            Spec s{12, 10, 2, 8, ta, tb};
            auto p = make<T>(s);
            ASSERT_TRUE(this->pin_accepted(C{sp::Direct{}}, p)) << label(s);
            expect_correct(*this->ctx, p, "cpu direct " + label(s));
        }
    auto p = make<T>(Spec{12, 10, 2, 8});
    EXPECT_EQ(this->auto_choice(p), "direct");
}

// The coverage row (§5.6): the real backend, m = A.rows, n = nrhs, k = A.cols, transA and transB
// as passed (not folded), the chosen spelling and origin, and the native flags.
// Captured
// in-process (test_support::coverage_lines).
TYPED_TEST(SpmmCandidates, CoverageRowCarriesBackendKeyAndNativeFlags) {
    using T = typename TestFixture::T;
    static constexpr Backend B = TestFixture::B;
    const Spec lo{17, 9, 3, 2, Transpose::NoTrans, Transpose::NoTrans};
    const Spec hi{40, 23, 5, 2, Transpose::ConjTrans, Transpose::Trans};
    const auto lines = test_support::coverage_lines([&] {
        const ScopedEnvVar clear("BATCHLAS_SPMM_ROUTE", nullptr);
        const Pin pin("spmm", C{sp::Direct{}});
        auto a = make<T>(lo);
        this->run(a);
        auto b = make<T>(hi);
        this->run(b);
    });
    std::map<std::string, std::vector<std::string>> rows;  // "m n k" -> fields
    for (const std::string& line : lines) {
        if (line.rfind("reached,spmm,", 0) != 0) continue;
        const auto f = test_support::csv_fields(line.substr(0, line.size() - 1));
        ASSERT_GE(f.size(), 20u) << line;
        rows[f[5] + " " + f[6] + " " + f[7]] = f;
    }
    ASSERT_EQ(rows.size(), 2u);
    const std::string backend = B == Backend::CUDA   ? "CUDA"
                                : B == Backend::ROCM ? "ROCM"
                                : B == Backend::SYCL ? "SYCL"
                                                     : "NETLIB";
    auto as_int = [](auto e) { return std::to_string(static_cast<int>(e)); };
    for (const Spec& s : {lo, hi}) {
        const std::string key = std::to_string(s.m) + " " + std::to_string(s.nrhs) + " " + std::to_string(s.k);
        ASSERT_TRUE(rows.count(key)) << "no row " << key;
        const auto& f = rows[key];
        EXPECT_EQ(f[3], backend) << key;
        EXPECT_EQ(f[9], "native") << key;
        EXPECT_EQ(f[10], "direct") << key;
        EXPECT_EQ(f[12], "1") << key;
        EXPECT_EQ(f[13], "1") << key;
        EXPECT_EQ(f[18], as_int(s.ta)) << key;
        EXPECT_EQ(f[19], as_int(s.tb)) << key;
    }
}

// The sm_89 and cpu transcribed rows, read with Table::nearest directly so every build checks
// them: the old clause at grid and off-grid sizes (no size term, so any size reads the same).
// sm_120 is deep-measured since 2026-10-09 (tuned_tables_tests checks its provenance).
TEST(SpmmTranscribedTable, RowsHoldTheTranscribedPreference) {
    test_utils::TranscribedRowsHeld held;
    for (const char* dev : {"sm_89", "cpu"})
        for (const char* dtype : {"float", "double", "cfloat", "cdouble"})
            for (const char* ta : {"N", "T"})
                for (const char* tb : {"N", "T"})
                    for (auto [m, nrhs, batch] : {std::tuple{1, 1, 1}, std::tuple{3000, 7, 300},
                                                  std::tuple{1 << 20, 1000, 100000}}) {
                        const auto tables = select::tables_in_borrow_order("spmm", dtype, select::device_from_key(dev));
                        ASSERT_FALSE(tables.empty()) << dtype << " " << dev;
                        const select::Table& t = *tables.front();
                        ASSERT_EQ(t.device, dev) << dtype;
                        const select::Key key{{"transA", ta}, {"transB", tb}, {"m", m}, {"nrhs", nrhs}, {"batch", batch}};
                        const select::TableRow* row = t.nearest(key);
                        ASSERT_NE(row, nullptr) << t.file;
                        // A measured (timed) row ranks by the tuner, not by the transcription: nothing to hold it to.
                        if (held.skip(row->timed)) continue;
                        const std::string what = t.file + ":" + std::to_string(row->line);
                        const bool window = std::string(ta) == "N" && !(std::string(dtype) == "cfloat" && std::string(tb) == "T");
                        ASSERT_EQ(row->ranked.size(), 2u) << what;
                        EXPECT_EQ(row->ranked[0].spelling, window ? "direct" : "vendor") << what;
                        EXPECT_EQ(row->ranked[1].spelling, window ? "vendor" : "direct") << what;
                    }
    SKIP_IF_NO_TRANSCRIBED_ROWS(held);
}

}  // namespace
