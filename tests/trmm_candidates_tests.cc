// SPDX-License-Identifier: MIT
// Every trmm candidate, pinned: docs/design/flat-kernel-selection.md §8 and
// docs/design/flat-kernel-selection.md §12. The limit oracle reads the kernels' own predicates and
// capacities; which kernel ran is read back from the select trace or a bit-for-bit comparison
// with the direct launch, never assumed from the pin being accepted.
#include <gtest/gtest.h>

#include <batchlas/blas/functions/gemm.hh>
#include <batchlas/blas/functions/trmm.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/no_route.hh>
#include <batchlas/sycl_interop.hh>
#include <batchlas/util/env.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>
#include <batchlas/util/sycl-vector.hh>
#include <src/select/coverage.hh>
#include <src/select/vendor.hh>

#include <tests/test_utils.hh>
#include <batchlas/verify/tolerance.hh>
#include <tests/shipped_table_pick.hh>
#include <tests/usm_bulk_copy.hh>
#include <tests/test_support/coverage_rows.hh>
#include <tests/test_support/storage.hh>

#include <src/kernels/common/triangular_expand.hh>
#include <src/ops/trmm/kernels/trmm_triangular_tiles.hh>
#include <src/expansion_budget.hh>
#include <src/ops/trmm/choice.hh>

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
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

using namespace batchlas;

namespace {

namespace tm = batchlas::ops::trmm;
namespace ub = test_utils::usm_bulk;
using C = tm::TrmmChoice;
using Pin = select::ScopedPin<C>;
template <typename Scalar>
using MVof = MatrixView<Scalar, MatrixFormat::Dense>;
template <typename Scalar>
using RealOf = typename batchlas::base_type<Scalar>::type;
template <typename Scalar>
constexpr bool kCx = test_utils::is_complex<Scalar>::value;

using test_support::same_bits;

const char* side_s(Side s) { return s == Side::Left ? "L" : "R"; }
const char* uplo_s(Uplo u) { return u == Uplo::Lower ? "L" : "U"; }
const char* trans_s(Transpose t) { return t == Transpose::NoTrans ? "N" : (t == Transpose::Trans ? "T" : "C"); }
const char* diag_s(Diag d) { return d == Diag::Unit ? "U" : "N"; }

struct Region {
    std::size_t off = 0;
    int rows = 0, cols = 0, ld = 0, stride = 0;
};

struct Spec {
    Side side = Side::Left;
    Uplo uplo = Uplo::Lower;
    Transpose trans = Transpose::NoTrans;
    Diag diag = Diag::NonUnit;
    int n = 8, q = 4, batch = 3;  // n: A's order; q: B's other extent
    int period = 0;               // > 0: item it repeats item it % period
    unsigned seed = 1;
};

// A, B and C in one buffer of a large finite poison, at padded lds and strides that are not
// ld * cols. A's other triangle, a Unit diagonal, the pads and gaps hold the poison; C starts as
// poison too, since trmm overwrites it (beta = 0).
template <typename Scalar>
struct Prob {
    Spec s;
    Scalar alpha{};
    Region a, b, c;
    UnifiedVector<Scalar> mem;
    ub::Pristine<Scalar> pristine;  // mem's initial contents: the reps on the host and the device

    MVof<Scalar> A() { return {mem.data() + a.off, s.n, s.n, a.ld, a.stride, s.batch}; }
    MVof<Scalar> B() { return {mem.data() + b.off, b.rows, b.cols, b.ld, b.stride, s.batch}; }
    MVof<Scalar> Cm() { return {mem.data() + c.off, c.rows, c.cols, c.ld, c.stride, s.batch}; }
    std::size_t ai(int it, int i, int j) const { return a.off + std::size_t(it) * a.stride + std::size_t(j) * a.ld + i; }
    std::size_t bi(int it, int i, int j) const { return b.off + std::size_t(it) * b.stride + std::size_t(j) * b.ld + i; }
    std::size_t ci(int it, int i, int j) const { return c.off + std::size_t(it) * c.stride + std::size_t(j) * c.ld + i; }
    bool owned(int i, int j) const { return s.uplo == Uplo::Lower ? i > j : i < j; }
    // The first element of mem not bit-identical to its initial contents (a device check), C's
    // footprint skipped when skip_c. The second: with skip_c, the first C element of an item at
    // or past the representatives that differs from its representative's.
    std::pair<std::optional<std::size_t>, std::optional<std::size_t>> changes(bool skip_c) const {
        using H = typename ub::Pristine<Scalar>::Hole;
        std::optional<H> hole;
        if (skip_c) hole = H{c.off, std::size_t(c.ld), std::size_t(c.rows), std::size_t(c.cols)};
        return pristine.first_change_on_device(mem.data(), hole);
    }
    std::optional<std::size_t> first_change() const { return changes(false).first; }
    // mem back to its initial contents, so one problem serves every candidate of a shape.
    void restore() { pristine.write(mem.data()); }
    // A view of region g's representatives as first written (batch reps), on the device.
    MatrixView<Scalar, MatrixFormat::Dense> initial(const Region& g) const {
        return {pristine.rep(g.off), g.rows, g.cols, g.ld, g.stride, int(pristine.reps)};
    }
};

template <typename Scalar>
Scalar poison() {
    return MatrixView<Scalar, MatrixFormat::Dense>::make(RealOf<Scalar>(-999), RealOf<Scalar>(777));
}

template <typename Scalar>
Prob<Scalar> make_prob(const Spec& s) {
    using R = RealOf<Scalar>;
    Prob<Scalar> p;
    p.s = s;
    p.alpha = MatrixView<Scalar, MatrixFormat::Dense>::make(R(1.5), R(-0.5));
    const int br = s.side == Side::Left ? s.n : s.q, bc = s.side == Side::Left ? s.q : s.n;
    p.a = {0, s.n, s.n, s.n + 3, (s.n + 3) * s.n + 5};
    p.b = {std::size_t(p.a.stride) * s.batch + 11, br, bc, br + 2, (br + 2) * bc + 7};
    p.c = {p.b.off + std::size_t(p.b.stride) * s.batch + 13, br, bc, br + 1, (br + 1) * bc + 3};
    const std::size_t total = p.c.off + std::size_t(p.c.stride) * s.batch + 17;
    std::mt19937 gen(s.seed);
    std::uniform_real_distribution<R> u(R(-1), R(1));
    const int reps = s.period > 0 ? std::min(s.period, s.batch) : s.batch;
    // Only the representatives draw (the order of one pass over the batch); the rest are copies.
    p.pristine = ub::Pristine<Scalar>(total, std::size_t(s.batch), std::size_t(reps), poison<Scalar>(),
                                      {{p.a.off, std::size_t(p.a.stride)}, {p.b.off, std::size_t(p.b.stride)},
                                       {p.c.off, std::size_t(p.c.stride)}});
    // Named locals: the two draws of a complex entry in a fixed order on every compiler.
    auto draw = [&] {
        const auto re = u(gen), im = u(gen);
        return MatrixView<Scalar, MatrixFormat::Dense>::make(re, im);
    };
    for (int it = 0; it < reps; ++it) {
        for (int j = 0; j < s.n; ++j)
            for (int i = 0; i < s.n; ++i)
                if ((i == j && s.diag == Diag::NonUnit) || p.owned(i, j)) p.pristine.at(p.ai(it, i, j)) = draw();
        for (int j = 0; j < bc; ++j)
            for (int i = 0; i < br; ++i) p.pristine.at(p.bi(it, i, j)) = draw();
    }
    p.mem = UnifiedVector<Scalar>(total);
    p.pristine.write(p.mem.data());
    return p;
}

// Worst componentwise backward error of C = alpha op(A) B (Right: B op(A)) over `items` (all below
// the representatives) through the library; A is read as its triangle (Unit: no diagonal), operands
// from the pristine representatives.
template <typename Scalar>
double residual(Queue& ctx, const Prob<Scalar>& p, std::span<const int> items) {
    using MV = MatrixView<Scalar, MatrixFormat::Dense>;
    const Spec& s = p.s;
    const int reps = int(p.pristine.reps);
    // The reps live in device memory and gemm_backward_error reads on the host: stage them.
    Matrix<Scalar, MatrixFormat::Dense> A0(p.a.rows, p.a.cols, reps), B0(p.b.rows, p.b.cols, reps),
        C0(p.c.rows, p.c.cols, reps);
    MV::copy(ctx, B0, p.initial(p.b)).wait();
    MV::copy(ctx, C0, p.initial(p.c)).wait();
    const MV C(p.mem.data() + p.c.off, p.c.rows, p.c.cols, p.c.ld, p.c.stride, reps);
    MV::copy(ctx, A0, p.initial(p.a)).wait();
    A0.triangularize(ctx, s.uplo, s.diag).wait();
    if (s.side == Side::Left)
        return MV::gemm_backward_error(ctx, A0, s.trans, B0, Transpose::NoTrans, C0, C, MV::up(p.alpha), MV::up(Scalar(0)), items);
    return MV::gemm_backward_error(ctx, B0, Transpose::NoTrans, A0, s.trans, C0, C, MV::up(p.alpha), MV::up(Scalar(0)), items);
}

// Residuals of the checked items, every element outside C bit for bit (A's poison included),
// and, for a repeating batch, every item's C bit-identical to its representative's.
template <typename T>
void expect_trmm(Queue& ctx, const Prob<T>& p, const std::string& what) {
    const Spec& s = p.s;
    std::vector<int> items;
    if (s.period > 0)
        for (int it = 0; it < std::min(s.period, s.batch); ++it) items.push_back(it);
    else if (s.batch <= 8)
        for (int it = 0; it < s.batch; ++it) items.push_back(it);
    else
        items = {0, 1, s.batch / 2, s.batch - 1};
    const double r = residual(ctx, p, items);
    ASSERT_TRUE(batchlas::verify::pass<T>(batchlas::verify::Check::blas, s.n, r))
        << what << " worst backward error over " << items.size() << " items " << r << " exceeds "
        << batchlas::verify::bound<T>(batchlas::verify::Check::blas, s.n);
    const auto [moved, unlike] = p.changes(true);
    ASSERT_FALSE(moved.has_value()) << what << ": wrote outside C at element " << moved.value_or(0);
    if (unlike) {
        const std::size_t rel = *unlike - p.c.off, at = rel % std::size_t(p.c.stride);
        FAIL() << what << ": item " << rel / std::size_t(p.c.stride) << " differs from its representative at ("
               << at % std::size_t(p.c.ld) << "," << at / std::size_t(p.c.ld) << ")";
    }
}

std::string label(const Spec& s) {
    return std::string(side_s(s.side)) + uplo_s(s.uplo) + trans_s(s.trans) + diag_s(s.diag) +
           " order=" + std::to_string(s.n) + " q=" + std::to_string(s.q) + " batch=" + std::to_string(s.batch);
}
std::string name(const C& c, const Spec& s) { return select::to_string(c) + " " + label(s); }

template <typename F>
std::string traced_line(F&& run, std::string* all = nullptr) {
    return test_support::traced_line("trmm", std::forward<F>(run), all);
}
template <typename F>
std::string traced_choice(F&& run, std::string* all = nullptr) {
    return test_support::traced_choice("trmm", std::forward<F>(run), all);
}

using test_support::TableGuard;

// A heterogeneous operand has no route on any backend: one native launch has one order (the
// expansion's gemm throws), and every vendor loop runs each item at the top-level (m, n), so the
// vendor is refused too. Every pin throws (the vendor class word falls back to Auto), and Auto
// throws runtime_error, or NoRouteError without a vendor library.
template <Backend B, typename Scalar>
void expect_heterogeneous_has_no_route(Queue& ctx) {
    using R = RealOf<Scalar>;
    const int n = 16, q = 3, batch = 4;
    Matrix<Scalar, MatrixFormat::Dense> A(n, n, batch), Bm(n, q, batch), Cm(n, q, batch);
    A.fill(MatrixView<Scalar, MatrixFormat::Dense>::make(R(0.5), R(0)));
    Bm.fill(MatrixView<Scalar, MatrixFormat::Dense>::make(R(1), R(0.5)));
    UnifiedVector<int> act(batch), cols(batch);
    for (int b = 0; b < batch; ++b) act[b] = n - b, cols[b] = q - (b % 2);
    const auto hetA = A.with_active_dims(act.to_span(), act.to_span());
    const auto hetB = Bm.with_active_dims(act.to_span(), cols.to_span());
    const auto hetC = Cm.with_active_dims(act.to_span(), cols.to_span());
    ASSERT_TRUE(hetA.is_heterogeneous());
    auto call = [&] {
        (void)trmm<B, Scalar>(ctx, hetA, hetB, hetC, Scalar(1), Side::Left, Uplo::Upper, Transpose::NoTrans,
                              Diag::NonUnit);
        ctx.wait();
    };
    auto expect_no_route = [&](const std::string& what) {
        if constexpr (select::level3_vendor_available<B>) EXPECT_THROW(call(), std::runtime_error) << what;
        else EXPECT_THROW(call(), batchlas::NoRouteError) << what;
    };
    for (const C& c : tm::candidates<Scalar>()) {
        const Pin pin("trmm", c);
        if (std::holds_alternative<tm::Vendor>(c)) expect_no_route("vendor pin");
        else EXPECT_THROW(call(), std::invalid_argument) << select::to_string(c);
    }
    const ScopedEnvVar clear("BATCHLAS_TRMM_ROUTE", nullptr);
    expect_no_route("auto");
}

template <typename Scalar, Backend B>
struct Cfg {
    using ScalarType = Scalar;
    static constexpr Backend BackendVal = B;
};
using Types = typename test_utils::backend_types<Cfg>::type;

template <typename Config>
class TrmmCandidates : public test_utils::BatchLASTest<Config> {
protected:
    using T = typename Config::ScalarType;
    using MV = MVof<T>;
    static constexpr Backend B = Config::BackendVal;
    static constexpr bool kVendor = batchlas::select::level3_vendor_available<B>;

    void SetUp() override {
        test_utils::BatchLASTest<Config>::SetUp();
        if (this->HasFatalFailure() || ::testing::Test::IsSkipped()) return;
        if (!this->ctx) GTEST_SKIP() << "no queue";
        if (this->ctx->device().type != DeviceType::GPU) GTEST_SKIP() << "the native families are GPU kernels";
        if constexpr (B != Backend::CUDA && B != Backend::SYCL)
            GTEST_SKIP() << "the native families are wired for CUDA and SYCL only";
        ub::attach(this->ctx.get());
    }
    void TearDown() override {
        ub::detach();
        test_utils::BatchLASTest<Config>::TearDown();
    }

    std::size_t expand_bytes(int order, int batch) {
        return backend::detail::expanded_workspace_bytes<T>(*this->ctx, order, batch);
    }

    // The limit oracle: the tile kernel's own predicate (Left, homogeneous), the grid-z ceiling,
    // the expansion's fit (BATCHLAS_EXPAND_MAX_BYTES included), the vendor's presence.
    std::int64_t grid_yz() const { return test_utils::expected_grid_yz(select::device_of<B>(*this->ctx).family); }
    bool expect_runs(const C& c, const Spec& s) {
        if (std::holds_alternative<tm::Triangular>(c)) return s.side == Side::Left;  // the batch is chunked
        if (std::holds_alternative<tm::Expand>(c))  // chunked: one item's scratch must fit
            return backend::detail::expansion_fits<T>(*this->ctx, s.n, 1, expand_bytes(s.n, 1), grid_yz());
        return kVendor;
    }
    static bool vendor_word_falls_back(const C& c) { return std::holds_alternative<tm::Vendor>(c) && !kVendor; }

    void run(Prob<T>& p) {
        (void)trmm<B, T>(*this->ctx, p.A(), p.B(), p.Cm(), p.alpha, p.s.side, p.s.uplo, p.s.trans, p.s.diag);
        this->ctx->wait();
    }
    void run_pinned(const C& c, Prob<T>& p) {
        const Pin pin("trmm", c);
        run(p);
    }
    bool pin_accepted(const C& c, Prob<T>& p) {
        const Pin pin("trmm", c);
        try {
            run(p);
            return true;
        } catch (const std::invalid_argument& e) {
            if (std::string(e.what()).find("cannot run this shape") == std::string::npos) throw;
            return false;
        }
    }
    std::string auto_choice(const Spec& s) {
        auto p = make_prob<T>(s);
        return auto_choice(p);
    }
    std::string auto_choice(Prob<T>& p) {
        const ScopedEnvVar clear("BATCHLAS_TRMM_ROUTE", nullptr);
        return traced_choice([&] { run(p); });
    }
    // What Auto (or, native_only, the class word `native`) must pick, from the shipped tables; each
    // probe runs on `p` restored, and p is left consumed.
    std::string table_pick(Prob<T>& p, bool native_only = false) {
        const Spec& s = p.s;
        const select::Key key{{"side", s.side == Side::Left ? "L" : "R"}, {"order", s.n}, {"q", s.q},
                              {"batch", s.batch}};
        return test_utils::shipped_table_pick<C>("trmm", select::dtype_name<T>(), select::device_of<B>(*this->ctx),
                                                 key, [&] {
                                                     p.restore();
                                                     run(p);
                                                 }, native_only);
    }
    std::string table_pick(const Spec& s, bool native_only = false) {
        auto p = make_prob<T>(s);
        return table_pick(p, native_only);
    }
    // This device's trmm table replaced by one row per side (other tables kept), so a test of
    // can_run's fallthrough does not hang on what the shipped table ranks first. Pair with TableGuard.
    void rank_trmm(const std::string& left, const std::string& right) {
        const std::string dtype(select::dtype_name<T>());
        const std::string dev = select::device_of<B>(*this->ctx).key;
        std::vector<std::pair<std::string, std::string>> files;
        for (const auto& t : select::embedded_tables())
            if (t.name.rfind("trmm.", 0) != 0) files.emplace_back(std::string(t.name), std::string(t.text));
        files.emplace_back("trmm." + dtype + "." + dev + ".txt",
                           "# op=trmm dtype=" + dtype + " device=" + dev + " kernels=unknown\n"
                           "# keys: side:exact order:log:2 q:log batch:log\n"
                           "side=L order=8 q=8 batch=8 | " + left + "\n"
                           "side=R order=8 q=8 batch=8 | " + right + "\n");
        select::testing::set_builtin_tables(test_utils::dtype_keyed(std::move(files)));
    }

    // Each family's own launch: the tile kernel (it takes no side, so it cannot serve Right), the
    // expansion plus the public gemm, the vendor library.
    bool direct(const C& c, Prob<T>& p, std::string* why = nullptr) {
        Queue& q = *this->ctx;
        const MV A = p.A(), Bm = p.B(), Cm = p.Cm();
        const Spec& s = p.s;
        try {
            if (std::holds_alternative<tm::Triangular>(c)) {
                if (s.side != Side::Left) {
                    if (why) *why = "the tile kernel has no Side::Right";
                    return false;
                }
                (void)backend::detail::trmm_triangular_tiles<T>(q, A, Bm, Cm, p.alpha, s.uplo, s.trans, s.diag);
            } else if (std::holds_alternative<tm::Expand>(c)) {
                const int k = s.n, ld = backend::detail::expanded_ld<T>(k);
                UnifiedVector<T> scratch(std::size_t(ld) * k * std::max(s.batch, 1));
                const MV E(scratch.data(), k, k, ld, ld * k, s.batch);
                backend::detail::expand_triangular<T>(q, E, A, s.uplo, s.diag).wait();
                if (s.side == Side::Left)
                    (void)gemm<B, T>(q, E, Bm, Cm, p.alpha, T(0), s.trans, Transpose::NoTrans, ComputePrecision::Default);
                else
                    (void)gemm<B, T>(q, Bm, E, Cm, p.alpha, T(0), Transpose::NoTrans, s.trans, ComputePrecision::Default);
            } else {
                if constexpr (kVendor) {
                    (void)backend::trmm_vendor<B, T>(q, A, Bm, Cm, p.alpha, s.side, s.uplo, s.trans, s.diag);
                } else {
                    if (why) *why = "no vendor BLAS in this build";
                    return false;
                }
            }
            q.wait();
            return true;
        } catch (const std::exception& e) {
            if (why) *why = e.what();
            return false;
        }
    }
};

TYPED_TEST_SUITE(TrmmCandidates, Types);

// §8.1: every candidate on both sides, orders across the tile kernel's row tiles (16/32/64/128
// by dtype) and the expansion's packet padding, rhs counts across the 128-wide column tile.
TYPED_TEST(TrmmCandidates, PinnedCandidatesStraddleTheirLimits) {
    using T = typename TestFixture::T;
    int ran = 0, refused = 0;
    // One problem per shape, restored before each candidate.
    for (Side side : {Side::Left, Side::Right})
        for (int n : {1, 16, 17, 33, 65, 129})
            for (int q : {1, 5, 130}) {
                Spec s{side, n % 2 ? Uplo::Lower : Uplo::Upper, Transpose::NoTrans, Diag::NonUnit, n, q, 3};
                s.seed = 1000u + 31u * n + q;
                auto p = make_prob<T>(s);
                bool used = false;
                for (const C& c : tm::candidates<T>()) {
                    if (std::exchange(used, true)) p.restore();
                    const std::string what = name(c, s);
                    if (TestFixture::vendor_word_falls_back(c)) {
                        const std::string pinned = traced_choice([&] { this->run_pinned(c, p); });
                        expect_trmm(*this->ctx, p, what + " (vendor-free: Auto)");
                        p.restore();
                        EXPECT_EQ(pinned, this->auto_choice(p)) << what;
                        continue;
                    }
                    if (!this->expect_runs(c, s)) {
                        EXPECT_FALSE(this->pin_accepted(c, p)) << what << " was accepted";
                        ++refused;
                        continue;
                    }
                    ASSERT_TRUE(this->pin_accepted(c, p)) << what << " was refused";
                    expect_trmm(*this->ctx, p, what);
                    ++ran;
                }
            }
    EXPECT_GT(ran, 0);
    EXPECT_GT(refused, 0);
}

// The expansion's fit term (R3), straddled with BATCHLAS_EXPAND_MAX_BYTES: one item's exact
// scratch runs (one item per chunk), one byte less is refused, and Auto, under a table ranking
// expand first, then takes the next route (triangular on the Left, the vendor on the Right).
TYPED_TEST(TrmmCandidates, ExpandFitStraddlesTheScratchBudget) {
    using T = typename TestFixture::T;
    const TableGuard restore;
    this->rank_trmm("expand 1 | triangular 2 | vendor 3", "expand 1 | vendor 2");
    for (Side side : {Side::Left, Side::Right}) {
        Spec s{side, Uplo::Upper, Transpose::Trans, Diag::Unit, 37, 6, 4};
        const std::size_t bytes = this->expand_bytes(s.n, 1);
        {
            const ScopedEnvVar cap("BATCHLAS_EXPAND_MAX_BYTES", std::to_string(bytes).c_str());
            auto p = make_prob<T>(s);
            ASSERT_TRUE(this->pin_accepted(C{tm::Expand{}}, p)) << label(s) << " at " << bytes << " bytes";
            expect_trmm(*this->ctx, p, "expand at the exact budget " + label(s));
        }
        const ScopedEnvVar cap("BATCHLAS_EXPAND_MAX_BYTES", std::to_string(bytes - 1).c_str());
        auto p = make_prob<T>(s);
        EXPECT_FALSE(this->pin_accepted(C{tm::Expand{}}, p)) << label(s) << " at " << bytes - 1 << " bytes";
        auto r = make_prob<T>(s);
        const ScopedEnvVar clear("BATCHLAS_TRMM_ROUTE", nullptr);
        if (side == Side::Right && !TestFixture::kVendor) {
            EXPECT_THROW(this->run(r), batchlas::NoRouteError) << label(s);
            continue;
        }
        EXPECT_EQ(traced_choice([&] { this->run(r); }), side == Side::Left ? "triangular" : "vendor") << label(s);
        expect_trmm(*this->ctx, r, "auto over budget " + label(s));
    }
}

// Every (side, uplo, trans, diag) on every candidate, ConjTrans with an imaginary alpha.
TYPED_TEST(TrmmCandidates, EveryCombinationOnEveryCandidate) {
    using T = typename TestFixture::T;
    for (int n : {13, 70})
        for (Side side : {Side::Left, Side::Right})
            for (Uplo uplo : {Uplo::Lower, Uplo::Upper})
                for (Transpose t : {Transpose::NoTrans, Transpose::Trans, Transpose::ConjTrans})
                    for (Diag dg : {Diag::NonUnit, Diag::Unit}) {
                        Spec s{side, uplo, t, dg, n, 9, 3};
                        s.seed = 77u + n;
                        std::optional<Prob<T>> p;
                        for (const C& c : tm::candidates<T>()) {
                            if (!this->expect_runs(c, s)) continue;
                            if (p) p->restore();
                            else p.emplace(make_prob<T>(s));
                            this->run_pinned(c, *p);
                            expect_trmm(*this->ctx, *p, name(c, s));
                            if (::testing::Test::HasFatalFailure()) return;
                        }
                    }
}

// The pinned facade runs exactly that family's launch: bit-identical to the direct call.
TYPED_TEST(TrmmCandidates, PinnedRunIsTheDirectKernelBitForBit) {
    using T = typename TestFixture::T;
    int compared = 0;
    for (const C& c : tm::candidates<T>())
        for (Side side : {Side::Left, Side::Right})
            for (auto [n, q] : {std::pair{13, 7}, std::pair{40, 3}, std::pair{100, 33}}) {
                Spec s{side, Uplo::Lower, Transpose::ConjTrans, Diag::NonUnit, n, q, 3};
                s.seed = 4242u + n;
                if (!this->expect_runs(c, s)) continue;
                auto pinned = make_prob<T>(s);
                auto direct = make_prob<T>(s);
                const std::string what = name(c, s);
                this->run_pinned(c, pinned);
                std::string why;
                ASSERT_TRUE(this->direct(c, direct, &why)) << what << ": " << why;
                expect_trmm(*this->ctx, pinned, what);
                const std::size_t n_el = pinned.mem.size();
                const auto e = ub::first_diff(ub::download(pinned.mem.data(), n_el, 0),
                                              ub::download(direct.mem.data(), n_el, 1), n_el);
                ASSERT_FALSE(e.has_value()) << what << ": the pinned facade did not run this family's launch; element "
                                            << e.value_or(0);
                ++compared;
            }
    EXPECT_GT(compared, 0);
}

// The SLM kernels at a saturating batch: 1024 items repeating 7 distinct problems, every row
// tile of the tile kernel and the expansion's group shapes.
TYPED_TEST(TrmmCandidates, SaturatingBatchIsBitIdenticalToItsRepresentative) {
    using T = typename TestFixture::T;
    constexpr int kBatch = 1024;
    struct Case { C c; Side side; int n, q; };
    const Case cases[] = {{tm::Triangular{}, Side::Left, 16, 40},  {tm::Triangular{}, Side::Left, 48, 9},
                          {tm::Triangular{}, Side::Left, 100, 130}, {tm::Triangular{}, Side::Left, 600, 3},
                          {tm::Expand{}, Side::Left, 33, 5},        {tm::Expand{}, Side::Right, 70, 12}};
    for (const auto& k : cases)
        for (Transpose t : {Transpose::NoTrans, Transpose::ConjTrans}) {
            Spec s{k.side, Uplo::Upper, t, Diag::NonUnit, k.n, k.q, kBatch};
            s.period = 7;
            s.seed = 777u + k.n;
            if (!this->expect_runs(k.c, s)) continue;
            auto p = make_prob<T>(s);
            this->run_pinned(k.c, p);
            expect_trmm(*this->ctx, p, name(k.c, s));
            if (::testing::Test::HasFatalFailure()) return;
        }
}

// §8.2 (R3): on every straddling shape a pin is accepted exactly when the family's own launch runs.
TYPED_TEST(TrmmCandidates, CanRunEqualsLaunch) {
    using T = typename TestFixture::T;
    int disagreements = 0;
    for (Side side : {Side::Left, Side::Right})
        for (int n : {1, 2, 16, 17, 64, 65, 130})
            for (int q : {1, 9}) {
                Spec s{side, Uplo::Lower, Transpose::Trans, Diag::NonUnit, n, q, 2};
                s.seed = 61u + n;
                auto a = make_prob<T>(s);
                auto b = make_prob<T>(s);
                bool used = false;
                for (const C& c : tm::candidates<T>()) {
                    if (TestFixture::vendor_word_falls_back(c)) continue;
                    if (std::exchange(used, true)) a.restore(), b.restore();
                    const bool pin = this->pin_accepted(c, a);
                    std::string why;
                    const bool run = this->direct(c, b, &why);
                    EXPECT_EQ(pin, run) << name(c, s) << ": can_run says " << pin << ", the launch "
                                        << (run ? "runs" : "refuses: " + why);
                    EXPECT_EQ(pin, this->expect_runs(c, s)) << name(c, s) << ": can_run disagrees with the oracle";
                    disagreements += pin != run;
                }
            }
    EXPECT_EQ(disagreements, 0);
}

// Both native launches put the batch in grid z: the direct launch runs at 65535 and throws at
// 65536 on CUDA; the op chunks the batch, so a pin runs both and is right. Metal has no such cap:
// one past it launches directly too.
TYPED_TEST(TrmmCandidates, GridBatchCeiling) {
    using T = typename TestFixture::T;
    const select::Device& dev = select::device_of<TestFixture::B>(*this->ctx);
    ASSERT_EQ(dev.max_groups_yz, this->grid_yz()) << dev.key;
    const int ceiling = int(test_utils::kCudaGridYZ);
    const bool capped = this->grid_yz() <= ceiling;
    for (const C& c : {C{tm::Triangular{}}, C{tm::Expand{}}}) {
        Spec at{Side::Left, Uplo::Lower, Transpose::NoTrans, Diag::NonUnit, 2, 2, ceiling};
        auto p = make_prob<T>(at);
        ASSERT_TRUE(this->pin_accepted(c, p)) << name(c, at);
        expect_trmm(*this->ctx, p, name(c, at));
        Spec past = at;
        past.batch = ceiling + 1;
        auto r = make_prob<T>(past);
        EXPECT_TRUE(this->pin_accepted(c, r)) << name(c, past);
        expect_trmm(*this->ctx, r, name(c, past));
        if (!capped) continue;
        auto d = make_prob<T>(past);
        std::string why;
        EXPECT_FALSE(this->direct(c, d, &why)) << name(c, past) << ": the launch ran past the grid ceiling";
    }
}

// The tile-grid term (AGENTS §8.9): triangular puts ceil(order/tile_m) x ceil(q/128) work-groups
// in grid y, capped at 65535. float's row tile is 32 at order 16 (one row tile) and 64 at order 65
// (two), so the last q that fits is 65535*128 and 32767*128. There the pin launches and writes C's
// last column; one column past it the direct launch throws, the pin is refused and writes nothing,
// and Auto, under a table ranking triangular first, takes expand. B and C live on the device
// (~2.2 GB at order 65). Metal has no such cap: one column past it launches and is checked too.
TYPED_TEST(TrmmCandidates, TriangularTileGridCeiling) {
    static constexpr Backend B = TestFixture::B;
    if constexpr (!std::is_same_v<typename TestFixture::T, float>) {
        GTEST_SKIP() << "one dtype exercises the term; each launch costs GBs";
    } else {
        const ScopedEnvVar tile("BATCHLAS_TRMM_TILE_M", nullptr);
        const TableGuard restore;
        this->rank_trmm("triangular 1 | expand 2 | vendor 3", "expand 1 | vendor 2");
        auto& q = batchlas::sycl_queue(*this->ctx);
        for (const auto [n, row_tiles] : {std::pair{16, 1}, std::pair{65, 2}}) {
            const int last = int(test_utils::kCudaGridYZ / row_tiles) * 128;
            const std::size_t need = 2 * std::size_t(n) * std::size_t(last + 1) * sizeof(float);
            if (q.get_device().template get_info<sycl::info::device::global_mem_size>() < need + (std::size_t(4) << 30))
                GTEST_SKIP() << "needs " << (need >> 30) << " GiB of device memory";
            UnifiedVector<float> a(std::size_t(n) * n, poison<float>());
            for (int j = 0; j < n; ++j)
                for (int i = j; i < n; ++i) a[std::size_t(j) * n + i] = float((i * 7 + j * 3) % 11 - 5) / 4;
            auto want = [&](int i) {  // B is all 1/4: multiples of 1/16, exact in float
                float s = 0;
                for (int t = 0; t <= i; ++t) s += a[std::size_t(t) * n + i] * 0.25f;
                return s;
            };
            for (const int cols : {last, last + 1}) {
                float* b = sycl::malloc_device<float>(std::size_t(n) * cols, q);
                float* c = sycl::malloc_device<float>(std::size_t(n) * cols, q);
                ASSERT_TRUE(b != nullptr && c != nullptr);
                q.fill(b, 0.25f, std::size_t(n) * cols).wait();
                q.fill(c, poison<float>(), std::size_t(n) * cols).wait();
                UnifiedVector<float*> ap(1, nullptr), bp(1, nullptr), cp(1, nullptr);
                const MVof<float> A(a.data(), n, n, n, n * n, 1, ap.data());
                const MVof<float> Bm(b, n, cols, n, n * cols, 1, bp.data());
                const MVof<float> Cm(c, n, cols, n, n * cols, 1, cp.data());
                auto at = [&](int i, int j) {
                    float v = 0;
                    q.memcpy(&v, c + std::size_t(j) * n + i, sizeof v).wait();
                    return v;
                };
                auto call = [&] {
                    (void)trmm<B, float>(*this->ctx, A, Bm, Cm, 1.0f, Side::Left, Uplo::Lower, Transpose::NoTrans,
                                         Diag::NonUnit);
                    this->ctx->wait();
                };
                const std::string what = "order=" + std::to_string(n) + " q=" + std::to_string(cols);
                bool accepted = true;
                try {
                    const Pin pin("trmm", C{tm::Triangular{}});
                    call();
                } catch (const std::invalid_argument& e) {
                    EXPECT_NE(std::string(e.what()).find("cannot run this shape"), std::string::npos) << e.what();
                    accepted = false;
                }
                if (std::int64_t(row_tiles) * ((cols + 127) / 128) <= this->grid_yz()) {
                    EXPECT_TRUE(accepted) << what;
                    for (const auto& [i, j] : std::initializer_list<std::pair<int, int>>{
                             {n - 1, cols - 1}, {0, cols - 1}, {n - 1, 0}, {n / 2, cols - 129}})
                        EXPECT_EQ(at(i, j), want(i)) << what << " C(" << i << "," << j << ")";
                } else {
                    EXPECT_FALSE(accepted) << what;
                    EXPECT_EQ(at(n - 1, cols - 1), poison<float>()) << what << ": a refused pin wrote";
                    try {
                        (void)backend::detail::trmm_triangular_tiles<float>(*this->ctx, A, Bm, Cm, 1.0f, Uplo::Lower,
                                                                            Transpose::NoTrans, Diag::NonUnit);
                        this->ctx->wait();
                        ADD_FAILURE() << "the direct launch past the ceiling ran, " << what;
                    } catch (const std::exception& e) {
                        EXPECT_NE(std::string(e.what()).find("exceed limit"), std::string::npos) << e.what();
                    }
                    const ScopedEnvVar clear("BATCHLAS_TRMM_ROUTE", nullptr);
                    EXPECT_EQ(traced_choice(call), "expand") << what;
                    EXPECT_EQ(at(n - 1, cols - 1), want(n - 1)) << what;
                    EXPECT_EQ(at(0, 0), want(0)) << what;
                }
                sycl::free(b, q);
                sycl::free(c, q);
            }
        }
    }
}

// cublasStrmm fails inside one window of column counts (known defect 25). The strict vendor pin is refused
// there and runs, with the right last column, one step outside it on every side.
TYPED_TEST(TrmmCandidates, CublasColumnWindowIsRefused) {
    static constexpr Backend B = TestFixture::B;
    if constexpr (!std::is_same_v<typename TestFixture::T, float> || B != Backend::CUDA) {
        GTEST_SKIP() << "a cublasStrmm defect";
    } else {
        if (!select::has_library<B>(batchlas::ops::trmm::spec.vendor)) GTEST_SKIP() << "no cuBLAS";
        auto& q = batchlas::sycl_queue(*this->ctx);
        constexpr int lo = 1 << 21, hi = 1 << 22;
        const std::size_t len = std::size_t(64) * hi;
        if (q.get_device().template get_info<sycl::info::device::global_mem_size>() < 2 * len * sizeof(float) + (4ull << 30))
            GTEST_SKIP() << "needs 2 GiB of device memory";
        UnifiedVector<float> a(64 * 64, 1.0f);
        float* b = sycl::malloc_device<float>(len, q);
        float* c = sycl::malloc_device<float>(len, q);
        ASSERT_TRUE(b != nullptr && c != nullptr);
        q.fill(b, 0.25f, len).wait();
        struct Case { Side side; int order, cols; bool runs; };
        for (const auto& [side, order, cols, runs] :
             {Case{Side::Left, 64, lo - 1, true}, Case{Side::Left, 64, lo, false}, Case{Side::Left, 64, hi - 1, false},
              Case{Side::Left, 64, hi, true}, Case{Side::Left, 63, lo, true}, Case{Side::Right, 64, lo, true}}) {
            const std::string what = std::string(side_s(side)) + " order=" + std::to_string(order) + " q=" +
                                     std::to_string(cols);
            const int m = side == Side::Left ? order : cols, n = side == Side::Left ? cols : order;
            q.fill(c, poison<float>(), len).wait();
            UnifiedVector<float*> ap(1, nullptr), bp(1, nullptr), cp(1, nullptr);
            const MVof<float> A(a.data(), order, order, order, order * order, 1, ap.data());
            const MVof<float> Bm(b, m, n, m, m * n, 1, bp.data()), Cm(c, m, n, m, m * n, 1, cp.data());
            bool ran = true;
            try {
                const select::ScopedPin<C> pin("trmm", std::string_view("vendor"), select::StrictPin{});
                (void)trmm<B, float>(*this->ctx, A, Bm, Cm, 1.0f, side, Uplo::Lower, Transpose::NoTrans, Diag::NonUnit);
                this->ctx->wait();
            } catch (const std::exception& e) {
                ran = false;
                EXPECT_EQ(std::string(e.what()).find("CUBLAS"), std::string::npos) << what << ": " << e.what();
            }
            EXPECT_EQ(ran, runs) << what;
            float v = 0;  // C(m-1, n-1): a row of ones times 1/4 on the left, its last entry alone on the right
            q.memcpy(&v, c + std::size_t(m) * n - 1, sizeof v).wait();
            EXPECT_EQ(v, !ran ? poison<float>() : side == Side::Left ? 0.25f * float(order) : 0.25f) << what;
        }
        sycl::free(b, q);
        sycl::free(c, q);
    }
}

// R6: a spelling that names nothing compiled throws instead of meaning Auto: the removed
// level-3 words (cublasdx included), the other ops' families, and malformed spellings.
TYPED_TEST(TrmmCandidates, UnknownPinsThrow) {
    using T = typename TestFixture::T;
    for (const char* word : {"cublasdx", "gram", "tiles", "narrow", "gemm", "custom", "dx", "fused", "diag_full_gemm",
                             "triangular_tiles", "gram_tiles", "expand_gemm", "fused_device", "register_tiled",
                             "native:auto", "vendor:auto", "bogus", "triangular:1", "expand:tile=64", "blocked",
                             "cta", "tiled", "native:triangular", "loop"}) {
        auto p = make_prob<T>(Spec{});
        const Pin pin("trmm", std::string_view(word));
        EXPECT_THROW(this->run(p), std::invalid_argument) << word;
        const auto e = p.first_change();
        ASSERT_FALSE(e.has_value()) << word << ": a refused pin wrote element " << e.value_or(0);
    }
}

// The named can_run-false cases, each with its message: triangular on Side::Right (the tile
// kernel puts the triangle on the row index only), expand over budget.
TYPED_TEST(TrmmCandidates, CanRunFalsePinsThrow) {
    using T = typename TestFixture::T;
    for (int n : {1, 8, 200}) {
        Spec s{Side::Right, Uplo::Lower, Transpose::NoTrans, Diag::NonUnit, n, 4, 2};
        auto p = make_prob<T>(s);
        const Pin pin("trmm", C{tm::Triangular{}});
        try {
            this->run(p);
            ADD_FAILURE() << label(s) << " was accepted";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("cannot run this shape"), std::string::npos) << e.what();
        }
    }
    const ScopedEnvVar cap("BATCHLAS_EXPAND_MAX_BYTES", "0");
    Spec s{Side::Left, Uplo::Lower, Transpose::NoTrans, Diag::NonUnit, 8, 4, 2};
    auto p = make_prob<T>(s);
    const Pin pin("trmm", C{tm::Expand{}});
    EXPECT_THROW(this->run(p), std::invalid_argument) << "expand with no scratch budget";
}

// A batch mismatch or a non-square A throws invalid_argument before choose(), under every pin.
TYPED_TEST(TrmmCandidates, InvalidShapesThrowBeforeChoose) {
    using T = typename TestFixture::T;
    static constexpr Backend B = TestFixture::B;
    auto p = make_prob<T>(Spec{});
    std::vector<std::optional<C>> pins{std::nullopt};
    for (const C& c : tm::candidates<T>()) pins.push_back(c);
    const MVof<T> A2(p.mem.data() + p.a.off, 8, 8, p.a.ld, p.a.stride, 2);
    const MVof<T> Ar(p.mem.data() + p.a.off, 8, 7, p.a.ld, p.a.stride, 3);
    for (const auto& c : pins) {
        std::optional<Pin> pin;
        if (c) pin.emplace("trmm", *c);
        const std::string what = c ? select::to_string(*c) : std::string("auto");
        EXPECT_THROW(((void)trmm<B, T>(*this->ctx, A2, p.B(), p.Cm(), T(1), Side::Left, Uplo::Lower,
                                       Transpose::NoTrans, Diag::NonUnit)), std::invalid_argument) << what;
        EXPECT_THROW(((void)trmm<B, T>(*this->ctx, Ar, p.B(), p.Cm(), T(1), Side::Left, Uplo::Lower,
                                       Transpose::NoTrans, Diag::NonUnit)), std::invalid_argument) << what;
        EXPECT_THROW(((void)trmm<B, T>(*this->ctx, p.A(), p.B(), p.Cm(), T(1), Side::Right, Uplo::Lower,
                                       Transpose::NoTrans, Diag::NonUnit)), std::invalid_argument) << what;
    }
    this->ctx->wait();
    const auto e = p.first_change();
    ASSERT_FALSE(e.has_value()) << "a refused call wrote element " << e.value_or(0);
}

// An empty batch, order or rhs count is a no-op under Auto and every pin, vendor-free too
// (the old native launches threw on an empty batch, and the cuBLAS loop faults on one).
TYPED_TEST(TrmmCandidates, EmptyProblemIsANoOp) {
    using T = typename TestFixture::T;
    static constexpr Backend B = TestFixture::B;
    auto p = make_prob<T>(Spec{Side::Left, Uplo::Lower, Transpose::NoTrans, Diag::NonUnit, 8, 4, 2});
    struct Case { int n, q, batch; Side side; };
    const Case cases[] = {{8, 4, 0, Side::Left}, {8, 4, 0, Side::Right}, {8, 0, 2, Side::Left}, {0, 4, 2, Side::Right}};
    std::vector<std::optional<C>> pins{std::nullopt};
    for (const C& c : tm::candidates<T>()) pins.push_back(c);
    const ScopedEnvVar clear("BATCHLAS_TRMM_ROUTE", nullptr);
    for (const auto& k : cases) {
        const int br = k.side == Side::Left ? k.n : k.q, bc = k.side == Side::Left ? k.q : k.n;
        const MVof<T> A(p.mem.data() + p.a.off, k.n, k.n, p.a.ld, p.a.stride, k.batch);
        const MVof<T> Bm(p.mem.data() + p.b.off, br, bc, std::max(br, 1), p.b.stride, k.batch);
        const MVof<T> Cm(p.mem.data() + p.c.off, br, bc, std::max(br, 1), p.c.stride, k.batch);
        for (const auto& c : pins) {
            std::optional<Pin> pin;
            if (c) pin.emplace("trmm", *c);
            EXPECT_NO_THROW(((void)trmm<B, T>(*this->ctx, A, Bm, Cm, p.alpha, k.side, Uplo::Lower, Transpose::NoTrans,
                                              Diag::NonUnit), this->ctx->wait()))
                << (c ? select::to_string(*c) : std::string("auto")) << " n=" << k.n << " q=" << k.q
                << " batch=" << k.batch;
        }
    }
    const auto e = p.first_change();
    ASSERT_FALSE(e.has_value()) << "an empty problem wrote element " << e.value_or(0);
}

// A heterogeneous operand on CUDA (expect_heterogeneous_has_no_route).
TYPED_TEST(TrmmCandidates, HeterogeneousBatchHasNoRoute) {
    expect_heterogeneous_has_no_route<TestFixture::B, typename TestFixture::T>(*this->ctx);
}

// §5.3: spellings (case-folded) and the class words, via ScopedPin and via the environment.
TYPED_TEST(TrmmCandidates, ClassWordsAndSpellings) {
    using T = typename TestFixture::T;
    const ScopedEnvVar clear("BATCHLAS_TRMM_ROUTE", nullptr);
    for (Side side : {Side::Left, Side::Right}) {
        const Spec s{side, Uplo::Lower, Transpose::NoTrans, Diag::NonUnit, 24, 5, 4};
        const std::string auto_pick = this->auto_choice(s);
        EXPECT_EQ(auto_pick, this->table_pick(s)) << "Auto against the shipped table " << label(s);
        const std::string native_pick = this->table_pick(s, true);  // the row's best runnable non-vendor
        ASSERT_NE(native_pick, test_utils::kNoTableEntryRuns) << label(s);
        const std::string vendor_pick = TestFixture::kVendor ? "vendor" : auto_pick;
        std::vector<std::pair<const char*, std::string>> expect{
            {"Expand", "expand"}, {" EXPAND ", "expand"}, {"vendor", vendor_pick}, {"native", native_pick},
            {"auto", auto_pick}};
        if (side == Side::Left) expect.push_back({"TRIANGULAR", "triangular"});
        for (const auto& [word, spelling] : expect)
            for (bool via_env : {false, true}) {
                auto p = make_prob<T>(s);
                select::testing::reset_warnings();
                std::string err;
                const std::string got = traced_choice([&] {
                    const ScopedEnvVar env("BATCHLAS_TRMM_ROUTE", via_env ? word : nullptr);
                    std::optional<Pin> pin;
                    if (!via_env) pin.emplace("trmm", std::string_view(word));
                    this->run(p);
                }, &err);
                const std::string what = std::string(word) + (via_env ? " via BATCHLAS_TRMM_ROUTE" : " via ScopedPin") +
                                         " " + label(s);
                EXPECT_EQ(got, spelling) << what;
                const bool warns = std::string(word) == "vendor" && !TestFixture::kVendor;
                EXPECT_EQ(err.find("trmm pinned \"vendor\", but no vendor candidate") != std::string::npos, warns)
                    << what << ": " << err;
                expect_trmm(*this->ctx, p, what);
            }
    }
}

// §5.3: a ScopedPin wins over BATCHLAS_TRMM_ROUTE, and nested pins restore the outer one.
TYPED_TEST(TrmmCandidates, ScopedPinBeatsTheEnvironment) {
    using T = typename TestFixture::T;
    const Spec right{Side::Right, Uplo::Upper, Transpose::NoTrans, Diag::Unit, 20, 5, 2};
    const ScopedEnvVar env("BATCHLAS_TRMM_ROUTE", "triangular");
    {
        auto p = make_prob<T>(right);
        EXPECT_THROW(this->run(p), std::invalid_argument) << "the environment pin was not read";
    }
    auto p = make_prob<T>(right);
    EXPECT_EQ(traced_choice([&] {
                  const Pin pin("trmm", C{tm::Expand{}});
                  this->run(p);
              }), "expand");
    expect_trmm(*this->ctx, p, "expand over env triangular");
    const Spec left{Side::Left, Uplo::Upper, Transpose::NoTrans, Diag::Unit, 20, 5, 2};
    const Pin outer("trmm", C{tm::Triangular{}});
    {
        const Pin inner("trmm", C{tm::Expand{}});
        auto r = make_prob<T>(left);
        EXPECT_EQ(traced_choice([&] { this->run(r); }), "expand");
    }
    auto r = make_prob<T>(left);
    EXPECT_EQ(traced_choice([&] { this->run(r); }), "triangular") << "the inner pin did not restore the outer";
    expect_trmm(*this->ctx, r, "outer triangular");
}

// Auto against the shipped table of this device (table_pick), both sides, at grid and off-grid
// cells and in both builds.
TYPED_TEST(TrmmCandidates, AutoReadsTheTranscribedTable) {
    using T = typename TestFixture::T;
    const ScopedEnvVar clear("BATCHLAS_TRMM_ROUTE", nullptr);
    struct Row { int n, q, batch; };
    const Row rows[] = {{1, 1, 1}, {16, 16, 128}, {23, 300, 7}, {128, 1, 1024}, {200, 70, 2}, {700, 3, 1}};
    for (const Row& r : rows)
        for (Side side : {Side::Left, Side::Right})
            for (Transpose t : {Transpose::NoTrans, Transpose::ConjTrans}) {
                Spec s{side, Uplo::Lower, t, Diag::NonUnit, r.n, r.q, r.batch};
                s.seed = 41u + r.n;
                auto p = make_prob<T>(s);
                const std::string want = this->table_pick(p);
                ASSERT_NE(want, test_utils::kNoTableEntryRuns) << label(s);
                p.restore();
                EXPECT_EQ(traced_choice([&] { this->run(p); }), want) << label(s);
                expect_trmm(*this->ctx, p, "auto " + label(s));
            }
}

// key_of's every field reaches choose(): a synthetic table whose winner changes with side,
// order, q on each side, and batch alone. A fixed field in key_of, or q from the wrong extent
// of B, turns exactly its probe(s) red: side=L sends the Right probes to L rows, whose first
// Right-runnable entry is vendor, so only the base Right probe moves; side=R sends the Left
// probes to R rows, which lead with triangular, so only the base Left probe moves. Vendor-free,
// expand is the only family that runs on Right, so the Right probes are blind there; side and
// q on Right are then covered through the trace key by TraceKeyQFollowsSide.
TYPED_TEST(TrmmCandidates, AutoReadsEveryKeyField) {
    using T = typename TestFixture::T;
    const ScopedEnvVar clear("BATCHLAS_TRMM_ROUTE", nullptr);
    const std::string dtype(select::dtype_name<T>());
    const std::string dev = select::device_of<TestFixture::B>(*this->ctx).key;
    std::vector<std::pair<std::string, std::string>> files;
    for (const auto& t : select::embedded_tables())
        if (t.name.rfind("trmm.", 0) != 0) files.emplace_back(std::string(t.name), std::string(t.text));
    files.emplace_back("trmm." + dtype + "." + dev + ".txt",
                       "# op=trmm dtype=" + dtype + " device=" + dev + " kernels=unknown\n"
                       "# keys: side:exact order:log:2 q:log batch:log\n"
                       "side=L order=8 q=8 batch=8 | vendor 1 | expand 2\n"
                       "side=L order=8 q=8 batch=4096 | triangular 1 | expand 2\n"
                       "side=L order=8 q=512 batch=8 | triangular 1 | vendor 2 | expand 3\n"
                       "side=L order=128 q=8 batch=8 | triangular 1 | vendor 2 | expand 3\n"
                       "side=R order=8 q=8 batch=8 | triangular 1 | expand 2\n"
                       "side=R order=8 q=512 batch=8 | triangular 1 | vendor 2 | expand 3\n"
                       "side=R order=128 q=8 batch=8 | triangular 1 | vendor 2 | expand 3\n");
    const TableGuard restore;
    select::testing::set_builtin_tables(test_utils::dtype_keyed(std::move(files)));
    const char* v = TestFixture::kVendor ? "vendor" : "expand";
    struct Probe { Side side; int n, q, batch; const char* expect; const char* field; };
    const Probe probes[] = {{Side::Left, 8, 8, 8, v, "side (Left)"},
                            {Side::Left, 8, 8, 4096, "triangular", "batch"},
                            {Side::Left, 8, 512, 8, "triangular", "q (Left: B.cols)"},
                            {Side::Left, 128, 8, 8, "triangular", "order (Left)"},
                            {Side::Right, 8, 8, 8, "expand", "side (Right)"},
                            {Side::Right, 8, 512, 8, v, "q (Right: B.rows)"},
                            {Side::Right, 128, 8, 8, v, "order (Right: A.rows)"}};
    for (const auto& k : probes) {
        Spec s{k.side, Uplo::Lower, Transpose::NoTrans, Diag::NonUnit, k.n, k.q, k.batch};
        s.seed = 43u;
        auto p = make_prob<T>(s);
        EXPECT_EQ(traced_choice([&] { this->run(p); }), k.expect) << "the " << k.field << " row";
        expect_trmm(*this->ctx, p, std::string("the ") + k.field + " row");
    }
}

// The trace key: order is A's order and q is B.cols on Side::Left, B.rows on Side::Right.
TYPED_TEST(TrmmCandidates, TraceKeyQFollowsSide) {
    using T = typename TestFixture::T;
    for (Side side : {Side::Left, Side::Right}) {
        Spec s{side, Uplo::Upper, Transpose::ConjTrans, Diag::NonUnit, 12, 37, 5};
        auto p = make_prob<T>(s);
        const std::string line = traced_line([&] { this->run(p); });
        const std::string want = std::string("side=") + side_s(side) + " order=12 q=37 batch=5 ->";
        EXPECT_NE(line.find(want), std::string::npos) << line;
        expect_trmm(*this->ctx, p, line);
    }
}

// With a table naming only the vendor, a vendor-free build takes the last resort, expand, on
// both sides (expand leads last_resort: it serves both); a vendor build takes the vendor.
TYPED_TEST(TrmmCandidates, VendorOnlyTableFallsToTheLastResort) {
    using T = typename TestFixture::T;
    const ScopedEnvVar clear("BATCHLAS_TRMM_ROUTE", nullptr);
    const std::string dtype(select::dtype_name<T>());
    const std::string dev = select::device_of<TestFixture::B>(*this->ctx).key;
    std::vector<std::pair<std::string, std::string>> files;
    for (const auto& t : select::embedded_tables())
        if (t.name.rfind("trmm.", 0) != 0) files.emplace_back(std::string(t.name), std::string(t.text));
    files.emplace_back("trmm." + dtype + "." + dev + ".txt",
                       "# op=trmm dtype=" + dtype + " device=" + dev + " kernels=unknown\n"
                       "# keys: side:exact order:log:2 q:log batch:log\n"
                       "side=L order=32 q=32 batch=128 | vendor 1\n"
                       "side=R order=32 q=32 batch=128 | vendor 1\n");
    const TableGuard restore;
    select::testing::set_builtin_tables(test_utils::dtype_keyed(std::move(files)));
    for (Side side : {Side::Left, Side::Right}) {
        Spec s{side, Uplo::Lower, Transpose::NoTrans, Diag::NonUnit, 32, 9, 3};
        auto p = make_prob<T>(s);
        std::string all;
        EXPECT_EQ(traced_choice([&] { this->run(p); }, &all), TestFixture::kVendor ? "vendor" : "expand") << label(s);
        if (!TestFixture::kVendor) EXPECT_NE(all.find("last resort"), std::string::npos) << all;
        expect_trmm(*this->ctx, p, "vendor-only table " + label(s));
    }
}

// The coverage row (§5.6): the real backend and scalar (the old recorder hard-coded CUDA/F32),
// the old key (m = C.rows, n = C.cols, k = A's order, uplo, side, diag, transA), native flags.
// Under a table ranking the natives first, so the native choice spellings are what is recorded.
// Captured
// in-process (test_support::coverage_lines).
TYPED_TEST(TrmmCandidates, CoverageRowCarriesBackendKeyAndNativeFlags) {
    using T = typename TestFixture::T;
    static constexpr Backend B = TestFixture::B;
    const TableGuard restore;
    this->rank_trmm("triangular 1 | expand 2 | vendor 3", "expand 1 | vendor 2");
    const Spec lo{Side::Left, Uplo::Lower, Transpose::NoTrans, Diag::NonUnit, 16, 4, 2};
    const Spec hi{Side::Right, Uplo::Upper, Transpose::ConjTrans, Diag::Unit, 48, 3, 2};
    const auto lines = test_support::coverage_lines([&] {
        const ScopedEnvVar clear("BATCHLAS_TRMM_ROUTE", nullptr);
        auto p = make_prob<T>(lo);
        this->run(p);
        auto r = make_prob<T>(hi);
        this->run(r);
    });
    std::map<std::string, std::vector<std::string>> rows;  // "m n k" -> fields
    for (const std::string& line : lines) {
        if (line.rfind("reached,trmm,", 0) != 0) continue;
        const auto f = test_support::csv_fields(line.substr(0, line.size() - 1));
        ASSERT_GE(f.size(), 19u) << line;
        rows[f[5] + " " + f[6] + " " + f[7]] = f;
    }
    ASSERT_EQ(rows.size(), 2u);
    const std::string klo = "16 4 16", khi = "3 48 48";
    ASSERT_TRUE(rows.count(klo)) << "no Left 16x4 row";
    ASSERT_TRUE(rows.count(khi)) << "no Right 3x48 row";
    auto as_int = [](auto e) { return std::to_string(static_cast<int>(e)); };
    for (const auto& [key, s, algo] : {std::tuple{klo, lo, "triangular"}, std::tuple{khi, hi, "expand"}}) {
        const auto& f = rows[key];
        EXPECT_EQ(f[3], TestFixture::B == Backend::CUDA ? "CUDA" : "SYCL") << key << ": the backend column";
        EXPECT_EQ(f[2], std::string(batchlas::to_string(batchlas::scalar_kind_of<T>))) << key << ": the scalar column";
        EXPECT_EQ(f[9], "native") << key;
        EXPECT_EQ(f[10], algo) << key;
        EXPECT_EQ(f[12], "1") << key;
        EXPECT_EQ(f[13], "1") << key;
        EXPECT_EQ(f[15], as_int(s.uplo)) << key;
        EXPECT_EQ(f[16], as_int(s.side)) << key;
        EXPECT_EQ(f[17], as_int(s.diag)) << key;
        EXPECT_EQ(f[18], as_int(s.trans)) << key;
    }
}

// On a CPU queue (NETLIB) with netlib no native family can run: native pins throw, Auto is the
// vendor. evidence: docs/design/vendor-independence.md#the-host-native-gate
template <typename Config>
class TrmmCandidatesCpu : public test_utils::BatchLASTest<Config> {
protected:
    void SetUp() override {
        test_utils::BatchLASTest<Config>::SetUp();
        if (this->ctx) ub::attach(this->ctx.get());
    }
    void TearDown() override {
        ub::detach();
        test_utils::BatchLASTest<Config>::TearDown();
    }
};
TYPED_TEST_SUITE(TrmmCandidatesCpu, Types);

TYPED_TEST(TrmmCandidatesCpu, CpuQueueRunsNoNativeFamily) {
    using T = typename TypeParam::ScalarType;
    static constexpr Backend B = TypeParam::BackendVal;
    if (!this->ctx) GTEST_SKIP() << "no queue";
    if (this->ctx->device().type == DeviceType::GPU) GTEST_SKIP() << "a GPU queue";
    const ScopedEnvVar clear("BATCHLAS_TRMM_ROUTE", nullptr);
    Spec s{Side::Left, Uplo::Lower, Transpose::NoTrans, Diag::NonUnit, 8, 3, 2};
    // A vendor-free host (select::kHostNative) runs every native family and Auto picks one.
    if constexpr (B == Backend::NETLIB && batchlas::select::kHostNative) {
        for (const C& c : tm::candidates<T>()) {
            if (std::holds_alternative<tm::Vendor>(c)) continue;
            auto p = make_prob<T>(s);
            const Pin pin("trmm", c);
            ASSERT_NO_THROW(((void)trmm<B, T>(*this->ctx, p.A(), p.B(), p.Cm(), p.alpha, s.side, s.uplo, s.trans,
                                              s.diag),
                             this->ctx->wait()))
                << select::to_string(c);
            expect_trmm(*this->ctx, p, "cpu " + select::to_string(c));
        }
        // The CPU borrows no GPU table (select.cc), so Auto walks trmm's last resort, expand first.
        auto p = make_prob<T>(s);
        const std::string line = traced_line([&] {
            (void)trmm<B, T>(*this->ctx, p.A(), p.B(), p.Cm(), p.alpha, s.side, s.uplo, s.trans, s.diag);
            this->ctx->wait();
        });
        EXPECT_NE(line.find(" -> expand  [last resort]"), std::string::npos) << line;
        expect_trmm(*this->ctx, p, "cpu auto");
        return;
    }
    for (const C& c : tm::candidates<T>()) {
        if (std::holds_alternative<tm::Vendor>(c)) continue;
        auto p = make_prob<T>(s);
        const Pin pin("trmm", c);
        EXPECT_THROW(((void)trmm<B, T>(*this->ctx, p.A(), p.B(), p.Cm(), p.alpha, s.side, s.uplo, s.trans, s.diag)),
                     std::invalid_argument)
            << select::to_string(c);
    }
    auto p = make_prob<T>(s);
    auto call = [&] {
        (void)trmm<B, T>(*this->ctx, p.A(), p.B(), p.Cm(), p.alpha, s.side, s.uplo, s.trans, s.diag);
        this->ctx->wait();
    };
    if constexpr (batchlas::select::level3_vendor_available<B>) {
        EXPECT_EQ(traced_choice(call), "vendor");
        expect_trmm(*this->ctx, p, "cpu vendor");
    } else {
        EXPECT_THROW(call(), batchlas::NoRouteError);
    }
}

// The netlib loop shares the vendor loops' single top-level (m, n), so a heterogeneous batch has
// no route on a CPU queue either.
TYPED_TEST(TrmmCandidatesCpu, HeterogeneousBatchHasNoRoute) {
    if (!this->ctx) GTEST_SKIP() << "no queue";
    if (this->ctx->device().type == DeviceType::GPU) GTEST_SKIP() << "a GPU queue";
    expect_heterogeneous_has_no_route<TypeParam::BackendVal, typename TypeParam::ScalarType>(*this->ctx);
}

// The sm_89 transcribed tables (no GPU): every dtype holds exactly choice.hh's grid, names the
// transcribed commit and choice.hh's keys, and reads `triangular | expand | vendor` on Side::Left
// and `expand | vendor` on Side::Right. sm_120 is deep-measured since 2026-10-09.
TEST(TrmmTranscribedTable, RowsHoldTheChoiceGridAndTheTranscribedPreference) {
    test_utils::TranscribedRowsHeld held;
    std::set<std::string> want;
    for (const char* s : {"L", "R"})
        for (int o : tm::grid_order)
            for (int q : tm::grid_q)
                for (int b : tm::grid_batch)
                    want.insert(std::string(s) + " " + std::to_string(o) + " " + std::to_string(q) + " " +
                                std::to_string(b));
    std::string keys = "# keys: dtype:exact";
    for (auto k : tm::key_names) keys += " " + std::string(k);
    for (const char* dt : {"float", "double", "cfloat", "cdouble"}) {
        for (const char* dev : {"sm_89"}) {
            const std::string file = std::string("trmm.") + dev + ".txt";
            const auto& all = select::embedded_tables();
            const auto e = std::find_if(all.begin(), all.end(), [&](const auto& t) { return t.name == file; });
            ASSERT_NE(e, all.end()) << file;
            EXPECT_NE(std::string(e->text).find("\n" + keys + "\n"), std::string::npos) << file;
            const auto parts = select::parse_tables(e->text, e->name);
            const auto part = std::find_if(parts.begin(), parts.end(), [&](const select::Table& x) { return x.dtype == dt; });
            ASSERT_NE(part, parts.end()) << file << " " << dt;
            const select::Table& t = *part;
            std::set<std::string> got;
            for (const auto& row : t.rows) {
                const std::string k = row.keys[0] + " " + row.keys[1] + " " + row.keys[2] + " " + row.keys[3];
                got.insert(k);
                // A measured (timed) row ranks by the tuner, not by the transcription: nothing to hold it to.
                if (held.skip(row.timed)) continue;
                std::string ranked;
                for (const auto& x : row.ranked) ranked += x.spelling + "|";
                EXPECT_EQ(ranked, row.keys[0] == "L" ? "triangular|expand|vendor|" : "expand|vendor|") << file << " " << k;
            }
            EXPECT_EQ(got, want) << file;
            EXPECT_EQ(t.rows.size(), want.size()) << file;
            for (const char* side : {"L", "R"}) {
                const select::Key key{{"side", side}, {"order", 300}, {"q", 7}, {"batch", 50000}};
                const select::TableRow* row = t.nearest(key);
                ASSERT_NE(row, nullptr) << file;
                EXPECT_EQ(row->keys[0], side) << file;
                EXPECT_EQ(row->ranked.front().spelling, std::string(side) == "L" ? "triangular" : "expand") << file;
            }
        }
    }
    SKIP_IF_NO_TRANSCRIBED_ROWS(held);
}

}  // namespace
