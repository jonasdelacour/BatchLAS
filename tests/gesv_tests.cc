// SPDX-License-Identifier: MIT
// P2: the fused factor-and-solve tier for GESV, and the routing that (deliberately)
// does not yet reach it. Every numerical test drives the native dispatch entry point
// DIRECTLY against a host reference; the vendor is never an oracle here, and could not
// be -- there is no batched vendor gesv on any backend.
// evidence: docs/perf/lu.md#the-fused-gesv-tier
#include <gtest/gtest.h>

#include <batchlas/backend_config.h>
#include <batchlas/blas/functions/gesv.hh>
#include <batchlas/blas/functions/getrf.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/env.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-span.hh>
#include <batchlas/util/sycl-vector.hh>

#include <tests/test_utils.hh>

#include <batchlas/verify/tolerance.hh>

#include <src/ops/gesv/gesv_native.hh>
#include <src/ops/getrf/getrf_native.hh>
#include <src/ops/gesv/choice.hh>
#include <src/select/vendor.hh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace batchlas;

namespace {

template <typename Scalar>
using RealOf = typename batchlas::base_type<Scalar>::type;

using verify::Check;

template <typename Scalar>
using MV = MatrixView<Scalar, MatrixFormat::Dense>;

template <typename Scalar, Backend B>
struct GesvConfig {
    using ScalarType = Scalar;
    static constexpr Backend BackendVal = B;
};

// A batch of DISTINCT systems with a PADDED ld and a stride that is NOT ld*cols, the
// pad POISONED. A launcher that lets MatrixView default the stride, or that writes
// `c < N` instead of `c < n`, is falsifiable by construction.
template <typename Scalar>
struct Sys {
    int n = 0, nrhs = 0, batch = 0;
    int lda = 0, stra = 0, ldb = 0, strb = 0;
    UnifiedVector<Scalar> a;          // overwritten by the factor
    UnifiedVector<Scalar> b;          // overwritten by X
    std::vector<Scalar> a0, b0;       // pristine inputs, same ld/stride
    UnifiedVector<Scalar*> aptr, bptr;
    UnifiedVector<int64_t> piv;
    UnifiedVector<int32_t> info;
};

template <typename Scalar>
void reset(Sys<Scalar>& p) {
    std::copy(p.a0.begin(), p.a0.end(), p.a.begin());
    std::copy(p.b0.begin(), p.b0.end(), p.b.begin());
    std::fill(p.piv.begin(), p.piv.end(), int64_t(0x0BADBEEF0BADBEEFLL));
    std::fill(p.info.begin(), p.info.end(), int32_t(-12345));
}

// Strictly column-diagonally-dominant, so cond(A) is O(1) and the residual bound above
// is the right one. The diagonal magnitude is 4n against off-diagonals bounded by 1.
// Rows are shifted cyclically, so every column pivots off the diagonal: an identity
// interchange list would hide a dropped or reversed row swap from every check here.
template <typename Scalar>
Sys<Scalar> make_system(int n, int nrhs, int batch, unsigned seed,
                        int ld_pad = 5, int stride_pad = 11, bool singular_col = false) {
    Sys<Scalar> p;
    p.n = n; p.nrhs = nrhs; p.batch = batch;
    p.lda = n + ld_pad;  p.stra = p.lda * n + stride_pad;
    p.ldb = n + ld_pad;  p.strb = p.ldb * nrhs + stride_pad;

    const Scalar poison = MV<Scalar>::make(-9.75e3, 4.5e3);
    p.a = UnifiedVector<Scalar>(static_cast<size_t>(p.stra) * batch, poison);
    p.b = UnifiedVector<Scalar>(static_cast<size_t>(p.strb) * batch, poison);
    p.aptr = UnifiedVector<Scalar*>(static_cast<size_t>(batch), nullptr);
    p.bptr = UnifiedVector<Scalar*>(static_cast<size_t>(batch), nullptr);
    p.piv = UnifiedVector<int64_t>(static_cast<size_t>(n) * batch, int64_t(0));
    p.info = UnifiedVector<int32_t>(static_cast<size_t>(batch), int32_t(0));

    const Matrix<Scalar> rnd = Matrix<Scalar>::Random(n, n + nrhs, false, batch, seed);  // A, then B; the pad keeps its poison
    for (int bi = 0; bi < batch; ++bi) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const double re = double(std::real(rnd(i, j, bi)));
                Scalar v = rnd(i, j, bi);
                if (i == j) v = MV<Scalar>::make(4.0 * double(n) * (re >= 0 ? 1.0 : -1.0), 0.0);
                // A whole zero COLUMN, not a zero diagonal entry: partial pivoting
                // finds a nonzero pivot for a merely small diagonal, so only a zero
                // column makes U exactly singular at a predictable step.
                if (singular_col && j == (n / 2)) v = Scalar{};
                p.a[size_t(bi) * p.stra + size_t(j) * p.lda + (i + 1) % n] = v;
            }
        }
        for (int k = 0; k < nrhs; ++k)
            for (int i = 0; i < n; ++i)
                p.b[size_t(bi) * p.strb + size_t(k) * p.ldb + i] = rnd(i, n + k, bi);
    }
    p.a0.assign(p.a.begin(), p.a.end());
    p.b0.assign(p.b.begin(), p.b.end());
    reset(p);
    return p;
}

template <typename Scalar>
MatrixView<Scalar, MatrixFormat::Dense> a_view(Sys<Scalar>& p) {
    return MatrixView<Scalar, MatrixFormat::Dense>(p.a.data(), p.n, p.n, p.lda, p.stra, p.batch,
                                                   p.aptr.data());
}
template <typename Scalar>
MatrixView<Scalar, MatrixFormat::Dense> b_view(Sys<Scalar>& p) {
    return MatrixView<Scalar, MatrixFormat::Dense>(p.b.data(), p.n, p.nrhs, p.ldb, p.strb, p.batch,
                                                   p.bptr.data());
}

// ||A x - b||_F / (||A||_F ||x||_F) for ONE batch item, in double.
template <typename Scalar>
double solve_residual(Queue& ctx, const Sys<Scalar>& p, int item) {
    const int items[] = {item};
    return MV<Scalar>::solve_residual(ctx,
                                      MV<Scalar>(const_cast<Scalar*>(p.a0.data()), p.n, p.n, p.lda, p.stra, p.batch),
                                      MV<Scalar>(const_cast<Scalar*>(p.b.data()), p.n, p.nrhs, p.ldb, p.strb, p.batch),
                                      MV<Scalar>(const_cast<Scalar*>(p.b0.data()), p.n, p.nrhs, p.ldb, p.strb, p.batch),
                                      items);
}

// Every element of the working buffer that no correct kernel may touch: the ld pad
// rows, the stride pad, and (for A) nothing else. Returns the first offender.
template <typename Scalar>
bool pad_intact(const UnifiedVector<Scalar>& live, const std::vector<Scalar>& pristine,
                int n, int cols, int ld, int stride, int batch, size_t* where) {
    for (int bi = 0; bi < batch; ++bi) {
        for (size_t o = 0; o < size_t(stride); ++o) {
            const int col = int(o) / ld;
            const int row = int(o) % ld;
            const bool owned = (col < cols) && (row < n) && (int(o) < ld * cols);
            if (owned) continue;
            const size_t idx = size_t(bi) * stride + o;
            if (std::memcmp(&live[idx], &pristine[idx], sizeof(Scalar)) != 0) {
                *where = idx;
                return false;
            }
        }
    }
    return true;
}

template <typename Config>
class GesvTest : public test_utils::BatchLASTest<Config> {
protected:
    using T = typename Config::ScalarType;
    static constexpr Backend BackendType = Config::BackendVal;

    void SetUp() override {
        test_utils::BatchLASTest<Config>::SetUp();
        if (this->HasFatalFailure() || ::testing::Test::IsSkipped()) return;
        if (!this->ctx) GTEST_SKIP() << "no queue";
        if (this->ctx->device().type != DeviceType::GPU &&
            !(BackendType == Backend::NETLIB && batchlas::select::kHostNative))
            GTEST_SKIP() << "the fused gesv tier runs on a GPU or a vendor-free host (gesv.cc can_run)";
        if (!this->ctx->device().supports_sub_group_size(32))
            GTEST_SKIP() << "device does not offer sub-group size 32";
    }

    int cap() const { return ops::gesv::gesv_tiny_max_n<T>(); }

    // Run the tiny tier on one prepared system, waiting for it.
    void run_tiny(Sys<T>& p) {
        auto A = a_view(p);
        auto B = b_view(p);
        const size_t need = ops::gesv::gesv_tiny_buffer_size<T>(*this->ctx, A, B);
        UnifiedVector<std::byte> ws(need > 0 ? need : size_t(1));
        (void)ops::gesv::gesv_tiny_dispatch<T>(*this->ctx, A, B, p.piv.to_span(),
                                         Span<std::byte>(ws.data(), need),
                                         p.info.to_span());
        this->ctx->wait();
    }
};

using GesvTestTypes = typename test_utils::backend_types<GesvConfig>::type;

}  // namespace

TYPED_TEST_SUITE(GesvTest, GesvTestTypes);

// G1. The residual over the whole order ladder including the padded buckets (9, 17,
// 24) and every instantiated nrhs, on items 0 AND batch-1.
// ARMED BREAK (R9): in gesv_tiny_kernel.hh step 6 change `tiny_select(rowid < i, upd, rB[k])`
// to `rowid < i - 1`. EXPECTED RED at every n >= 2, residual of order 1 rather than
// n*eps, with G2 still GREEN -- which is the point of having both.
// ARMED BREAK (R9): skip the store of B's pivot row into the local row (step 3).
// EXPECTED: RED here for float and cfloat.
TYPED_TEST(GesvTest, TinySolveResidualMatchesHostReference) {
    using T = typename TestFixture::T;
    const int cap = this->cap();
    for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 13, 15, 16, 17, 21, 24, 26, 28, 31, 32}) {
        if (n > cap) continue;
        for (int nrhs : {1, 2, 3, 4}) {
            auto p = make_system<T>(n, nrhs, 9, 1234u + unsigned(n * 7 + nrhs));
            this->run_tiny(p);
            for (int item : {0, p.batch - 1}) {
                EXPECT_EQ(p.info[item], 0) << "n=" << n << " nrhs=" << nrhs;
                bool moved = n == 1;
                for (int k = 0; k < n; ++k)
                    moved |= reinterpret_cast<const int*>(p.piv.data())[size_t(item) * n + k] != k + 1;
                EXPECT_TRUE(moved) << "n=" << n << ": identity interchanges, so a dropped row swap would go unseen";
                const double r = solve_residual(*this->ctx, p, item);
                EXPECT_VERIFY(T, Check::solve, n, r)
                    << "n=" << n << " nrhs=" << nrhs << " item=" << item;
            }
        }
    }
}

// G2. THE CONTRACT gesv_native.hh states: gesv leaves behind exactly what getrf
// would, bit-for-bit, because both run the same recurrence in the same order.
// ARMED BREAK (R9): in gesv_tiny_kernel.hh step 5 drop the `if (act)` guard so the pivot
// lane updates its own RHS. EXPECTED: G1 RED, THIS test GREEN -- the pair is what
// pins down which half broke.
TYPED_TEST(GesvTest, TinyFactorAndPivotsAreBitIdenticalToGetrf) {
    using T = typename TestFixture::T;
    const int cap = this->cap();
    for (int n : {4, 8, 9, 16, 17, 32}) {
        if (n > ops::getrf::getrf_tiny_max_n<T>() || n > cap) continue;
        auto p = make_system<T>(n, 2, 5, 777u + unsigned(n));
        auto q = make_system<T>(n, 2, 5, 777u + unsigned(n));   // same seed, same data

        this->run_tiny(p);

        auto Aq = a_view(q);
        const size_t need = ops::getrf::getrf_tiny_buffer_size<T>(*this->ctx, Aq);
        UnifiedVector<std::byte> ws(need > 0 ? need : size_t(1));
        (void)ops::getrf::getrf_tiny_dispatch<T>(*this->ctx, Aq, q.piv.to_span(),
                                           Span<std::byte>(ws.data(), need),
                                           q.info.to_span());
        this->ctx->wait();

        for (size_t i = 0; i < p.a.size(); ++i) {
            ASSERT_EQ(0, std::memcmp(&p.a[i], &q.a[i], sizeof(T)))
                << "factor differs at element " << i << " for n=" << n;
        }
        for (size_t i = 0; i < p.piv.size(); ++i) {
            ASSERT_EQ(p.piv[i], q.piv[i]) << "ipiv differs at " << i << " for n=" << n;
        }
        for (int bi = 0; bi < p.batch; ++bi) ASSERT_EQ(p.info[bi], q.info[bi]);
    }
}

// G3. `info` on an exactly singular U, and the rule that X stays FINITE: LAPACK
// leaves X undefined when info > 0, and this tier writes zeros rather than infinities.
// ARMED BREAK (R9): in gesv_tiny_kernel.hh step 6 replace `tiny_select(zero, D{}, ...)` with
// the bare division. EXPECTED: finiteness RED, info GREEN.
TYPED_TEST(GesvTest, TinyInfoReportsExactSingularityAndLeavesXFinite) {
    using T = typename TestFixture::T;
    const int cap = this->cap();
    for (int n : {4, 8, 16}) {
        if (n > cap) continue;
        auto p = make_system<T>(n, 1, 4, 31u + unsigned(n), 5, 11, /*singular_col=*/true);
        this->run_tiny(p);
        for (int bi = 0; bi < p.batch; ++bi) {
            EXPECT_EQ(p.info[bi], n / 2 + 1)
                << "n=" << n << ": the zero column is " << (n / 2) << ", 1-based " << (n / 2 + 1);
        }
        for (size_t i = 0; i < p.b.size(); ++i) {
            ASSERT_TRUE(MV<T>::finite(p.b[i])) << "X is not finite at element " << i;
        }
    }
}

// G4. The ld pad, the stride pad and the nrhs pad: `ld = n + 5` with a stride that is
// not ld*cols means an off-by-one in either store lands in a poisoned cell.
// ARMED BREAK (R9): in gesv_tiny_kernel.hh's store change the RHS loop's `if (k >= nrhs)` to
// `if (k >= NR)`. EXPECTED RED at nrhs = 3 (it runs in the NR = 4 instantiation) and
// GREEN at 1 and 4, which is why the nrhs = 3 row must be present.
TYPED_TEST(GesvTest, TinyWritesNothingOutsideItsOwnExtents) {
    using T = typename TestFixture::T;
    const int cap = this->cap();
    for (int n : {5, 8, 17}) {
        if (n > cap) continue;
        for (int nrhs : {1, 3, 4}) {
            auto p = make_system<T>(n, nrhs, 6, 55u + unsigned(n * 5 + nrhs));
            this->run_tiny(p);
            size_t where = 0;
            EXPECT_TRUE(pad_intact(p.a, p.a0, n, n, p.lda, p.stra, p.batch, &where))
                << "A pad written at " << where << " (n=" << n << ")";
            EXPECT_TRUE(pad_intact(p.b, p.b0, n, nrhs, p.ldb, p.strb, p.batch, &where))
                << "B pad written at " << where << " (n=" << n << " nrhs=" << nrhs << ")";
        }
    }
}

// G5. PACKED LAUNCHES MUST NOT BLEED: 32/N matrices per sub-group and two sub-groups
// per work-group, so a batch that is not a multiple of the packing exercises the
// clamped tail lanes and the neighbour partitions together.
// ARMED BREAK (R9): drop the `sg_id *` term in tiny_device.hh's tiny_partition_id.
// EXPECTED RED at N = 8, half the batch never touched and its `info` still holding
// the -12345 poison -- which is why this asserts on info and not only the residual.
TYPED_TEST(GesvTest, TinyPackedLaunchCoversEveryBatchItem) {
    using T = typename TestFixture::T;
    const int cap = this->cap();
    for (int n : {8, 16}) {
        if (n > cap) continue;
        for (int batch : {1, 3, 7, 9, 17, 33}) {
            auto p = make_system<T>(n, 1, batch, 909u + unsigned(n * 100 + batch));
            this->run_tiny(p);
            for (int bi = 0; bi < batch; ++bi) {
                ASSERT_EQ(p.info[bi], 0)
                    << "item " << bi << " of " << batch << " was not written (n=" << n << ")";
                EXPECT_VERIFY(T, Check::solve, n, solve_residual(*this->ctx, p, bi))
                    << "item " << bi << " of " << batch;
            }
        }
    }
}

// G6. The launcher re-applies every can_run gate, because there is no vendor to
// fall through to: an unservable shape must throw, never silently solve a leading
// submatrix or a truncated RHS.
// ARMED BREAK (R9): delete the `rbucket < 1` test in gesv_tiny_dispatch. EXPECTED:
// the nrhs = 5 case RED, throwing "no instantiation" instead of `unsupported`.
TYPED_TEST(GesvTest, TinyRefusesShapesAboveItsCeilings) {
    using T = typename TestFixture::T;
    const int cap = this->cap();

    auto wide = make_system<T>(8, 5, 2, 3u);
    auto Aw = a_view(wide);
    auto Bw = b_view(wide);
    UnifiedVector<std::byte> ws(size_t(1024));
    EXPECT_THROW((void)ops::gesv::gesv_tiny_dispatch<T>(*this->ctx, Aw, Bw, wide.piv.to_span(),
                                                  ws.to_span(), wide.info.to_span()),
                 batchlas::unsupported);

    auto big = make_system<T>(cap + 1, 1, 2, 4u);
    auto Ab = a_view(big);
    auto Bb = b_view(big);
    EXPECT_THROW((void)ops::gesv::gesv_tiny_dispatch<T>(*this->ctx, Ab, Bb, big.piv.to_span(),
                                                  ws.to_span(), big.info.to_span()),
                 batchlas::unsupported);
}

// G7 (the old window) and G8 (can_run vs the launcher) moved to gesv_candidates_tests:
// AutoReadsTheShippedTables and CanRunEqualsLaunch.

// G9. THE PUBLIC OP end to end against the same residual bound and the same pivot
// list as the tiny tier on the same data.
//
// THE COMPOSED ARM IS PINNED. Since the window landed, Auto sends float and cfloat at
// these orders to the fused tier, so an unpinned public call would be compared against
// itself -- the guard would still be green with the composition arbitrarily wrong.
// Pinning makes this a COMPOSED-vs-FUSED agreement test, which is what it was for.
TYPED_TEST(GesvTest, PublicGesvSolvesAndMatchesTheTinyTier) {
    using T = typename TestFixture::T;
    constexpr Backend B = TestFixture::BackendType;
    const int cap = this->cap();
    const select::ScopedPin<ops::gesv::GesvChoice> pin("gesv", ops::gesv::GesvChoice{ops::gesv::Blocked{}});

    for (int n : {4, 16, 32}) {
        if (n > cap) continue;
        auto p = make_system<T>(n, 2, 6, 4242u + unsigned(n));
        auto q = make_system<T>(n, 2, 6, 4242u + unsigned(n));

        auto A = a_view(p);
        auto Bv = b_view(p);
        const size_t need = gesv_buffer_size<B, T>(*this->ctx, A, Bv);
        UnifiedVector<std::byte> ws(need > 0 ? need : size_t(1));
        (void)gesv<B, T>(*this->ctx, A, Bv, p.piv.to_span(), Span<std::byte>(ws.data(), need),
                   p.info.to_span());
        this->ctx->wait();

        this->run_tiny(q);

        for (int item : {0, p.batch - 1}) {
            EXPECT_EQ(p.info[item], 0);
            EXPECT_VERIFY(T, Check::solve, n, solve_residual(*this->ctx, p, item)) << "public, n=" << n;
            EXPECT_VERIFY(T, Check::solve, n, solve_residual(*this->ctx, q, item)) << "tiny, n=" << n;
        }
        // The pivot lists must agree exactly: both arms run the same getrf recurrence.
        for (size_t i = 0; i < p.piv.size(); ++i) ASSERT_EQ(p.piv[i], q.piv[i]) << i;
    }
}

// G10. The validator rejects rather than routes: with no vendor arm, a non-conforming
// pair would otherwise surface as "no vendor library for this op".
TYPED_TEST(GesvTest, PublicGesvRejectsNonConformingViews) {
    using T = typename TestFixture::T;
    constexpr Backend B = TestFixture::BackendType;

    auto p = make_system<T>(8, 1, 3, 6u);
    auto A = a_view(p);

    // B with the wrong number of rows.
    UnifiedVector<T> bb(size_t(4 * 1 * 3), T{});
    UnifiedVector<T*> bp(size_t(3), nullptr);
    MatrixView<T, MatrixFormat::Dense> Bad(bb.data(), 4, 1, 4, 4, 3, bp.data());
    EXPECT_THROW((gesv_buffer_size<B, T>(*this->ctx, A, Bad)), batchlas::invalid_argument);

    // A non-square.
    MatrixView<T, MatrixFormat::Dense> NotSq(p.a.data(), 8, 4, p.lda, p.stra, 3, p.aptr.data());
    auto Bv = b_view(p);
    EXPECT_THROW((gesv_buffer_size<B, T>(*this->ctx, NotSq, Bv)), batchlas::invalid_argument);
}

// A heterogeneous batch and an empty n or nrhs are caller errors: invalid_argument, the message
// opening with the op name, on every backend. GesvTest skips off-GPU, hence the NETLIB TEST below.
template <Backend B, typename Scalar>
void expect_unservable_shapes_are_invalid_argument(Queue& q) {
    const int n = 6, nrhs = 2, batch = 3;
    Matrix<Scalar, MatrixFormat::Dense> A(n, n, batch), Bm(n, nrhs, batch);
    UnifiedVector<int> act(batch), cols(batch);
    for (int b = 0; b < batch; ++b) act[b] = n - b, cols[b] = nrhs - (b % 2);
    Matrix<Scalar, MatrixFormat::Dense> A0(0, 0, 1), B0(0, 1, 1), A4(4, 4, 1), B4(4, 0, 1);
    struct Case { const char* what; MatrixView<Scalar, MatrixFormat::Dense> a, b; };
    const Case cases[] = {{"A heterogeneous", A.with_active_dims(act.to_span(), act.to_span()), Bm.view()},
                          {"B heterogeneous", A.view(), Bm.with_active_dims(act.to_span(), cols.to_span())},
                          {"n = 0", A0.view(), B0.view()},
                          {"nrhs = 0", A4.view(), B4.view()}};
    UnifiedVector<int64_t> piv(size_t(n) * batch);
    UnifiedVector<std::byte> ws(1 << 16);
    UnifiedVector<int32_t> info(batch);
    for (const auto& k : cases) {
        for (bool sizing : {true, false}) {
            try {
                if (sizing) (void)gesv_buffer_size<B, Scalar>(q, k.a, k.b);
                else (void)gesv<B, Scalar>(q, k.a, k.b, piv.to_span(), ws.to_span(), info.to_span());
                ADD_FAILURE() << k.what << ": no throw";
            } catch (const batchlas::invalid_argument& e) {
                EXPECT_EQ(std::string(e.what()).rfind("gesv", 0), 0u) << k.what << ": " << e.what();
            } catch (const std::exception& e) {
                ADD_FAILURE() << k.what << (sizing ? " gesv_buffer_size" : " gesv") << ": threw " << e.what()
                              << ", not invalid_argument";
            }
        }
    }
    q.wait();
}

TYPED_TEST(GesvTest, UnservableShapesAreInvalidArgument) {
    expect_unservable_shapes_are_invalid_argument<TestFixture::BackendType, typename TestFixture::T>(*this->ctx);
}

#if BATCHLAS_HAS_HOST_BACKEND
TEST(GesvNetlib, UnservableShapesAreInvalidArgument) {
    Queue q(Device("cpu"), Backend::NETLIB);
    expect_unservable_shapes_are_invalid_argument<Backend::NETLIB, double>(q);
    expect_unservable_shapes_are_invalid_argument<Backend::NETLIB, std::complex<double>>(q);
}
#endif
