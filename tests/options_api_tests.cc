// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <batchlas/backend_config.h>
#include <batchlas/blas/extensions.hh>
#include <batchlas/blas/functions.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/blas/queue-dispatch.hh>
#include <batchlas/util/mempool.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-vector.hh>

#include <tests/test_utils.hh>

#include <complex>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace batchlas;

namespace {

Matrix<float, MatrixFormat::Dense> filled(int n, int batch, float scale) {
    Matrix<float, MatrixFormat::Dense> m(n, n, batch);
    auto v = m.view();
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                v.data_ptr()[b * v.stride() + j * v.ld() + i] =
                    scale * static_cast<float>((i * 5 + j * 3 + b * 7) % 13) / 13.0f;
    return m;
}

Matrix<float, MatrixFormat::Dense> spd(int n, int batch) {
    Matrix<float, MatrixFormat::Dense> m(n, n, batch);
    auto v = m.view();
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                v.data_ptr()[b * v.stride() + j * v.ld() + i] =
                    (i == j) ? float(n + b + 2)
                             : 1.0f / (1.0f + static_cast<float>((i > j ? i - j : j - i)));
    return m;
}

void expect_same(const MatrixView<float, MatrixFormat::Dense>& a,
                 const MatrixView<float, MatrixFormat::Dense>& b,
                 int n, int batch, const char* what) {
    for (int k = 0; k < batch; ++k)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const auto ia = k * a.stride() + j * a.ld() + i;
                const auto ib = k * b.stride() + j * b.ld() + i;
                ASSERT_FLOAT_EQ(a.data_ptr()[ia], b.data_ptr()[ib])
                    << what << " differs at (" << i << "," << j << ") batch " << k;
            }
}

// Overload resolution, pinned at compile time. The constraint on the dispatch
// macro's variadic overload is load-bearing: without it that overload beats these
// option-struct overloads and then fails inside its own body.
// See docs/extending.md#keep-the-requires-clause-on-the-queue-dispatch-overload
namespace resolution {

using M = MatrixView<float, MatrixFormat::Dense>;

static_assert(requires(Queue& q, M A, Span<float> tau) { geqrf(q, A, tau); },
              "geqrf(ctx, A, tau) should lease its workspace from the arena");
static_assert(requires(Queue& q, M A, Span<float> tau, Span<std::byte> w) { geqrf(q, A, tau, w); },
              "geqrf(ctx, A, tau, ws) should still take a caller-managed span");

static_assert(requires(Queue& q, M A, M B, M C) { gemm(q, A, B, C, GemmOptions<float>{}); },
              "gemm should accept an option struct");
static_assert(requires(Queue& q, M A, M B, M C) {
                  gemm(q, A, B, C, 1.0f, 0.0f, Transpose::NoTrans, Transpose::NoTrans);
              },
              "the positional spelling should still deduce its backend from the queue");

// Positive assertions only: with an explicit template argument list a mismatch is a
// hard error rather than something a requires-expression absorbs. The negative
// direction is covered by the fact that this file compiles at all.

// hemm takes real operands too and runs symm on them (RealHermitianNamesRunTheSymmetricOp).
template <typename Scalar>
concept HemmTakesOptions = requires(Queue& q, MatrixView<Scalar, MatrixFormat::Dense> A) {
    hemm(q, A, A, A, HemmOptions<Scalar>{});
};

template <typename Scalar>
concept HemmTakesPositional = requires(Queue& q, MatrixView<Scalar, MatrixFormat::Dense> A) {
    hemm(q, A, A, A, Scalar(1), Scalar(0), Side::Left, Uplo::Lower);
};

static_assert(HemmTakesOptions<std::complex<float>>, "hemm should accept an option struct");
static_assert(HemmTakesPositional<std::complex<float>>,
              "hemm's positional spelling should deduce its backend from the queue");
static_assert(HemmTakesOptions<float>, "hemm should forward real operands to symm");
static_assert(HemmTakesPositional<float>, "hemm should forward real operands to symm");

// herk and her2k keep complex operands but take a real alpha (herk) or real beta
// (both); giving alpha type Scalar compiles and computes something that is not Hermitian.
template <typename Scalar>
concept HerkTakesOptions = requires(Queue& q, MatrixView<Scalar, MatrixFormat::Dense> A) {
    herk(q, A, A, HerkOptions<Scalar>{});
};

template <typename Scalar>
concept HerkTakesRealScalars = requires(Queue& q, MatrixView<Scalar, MatrixFormat::Dense> A,
                                       typename base_type<Scalar>::type r) {
    herk(q, A, A, r, r, Uplo::Lower, Transpose::NoTrans);
};

template <typename Scalar>
concept Her2kTakesOptions = requires(Queue& q, MatrixView<Scalar, MatrixFormat::Dense> A) {
    her2k(q, A, A, A, Her2kOptions<Scalar>{});
};

template <typename Scalar>
concept Her2kTakesComplexAlphaRealBeta = requires(Queue& q, MatrixView<Scalar, MatrixFormat::Dense> A,
                                                  typename base_type<Scalar>::type r) {
    her2k(q, A, A, A, Scalar(1), r, Uplo::Lower, Transpose::NoTrans);
};

static_assert(HerkTakesOptions<std::complex<float>>, "herk should accept an option struct");
static_assert(HerkTakesRealScalars<std::complex<float>>,
              "herk's alpha and beta are real, as in cublas?herk");
static_assert(HerkTakesOptions<float>, "herk should forward real operands to syrk");
static_assert(Her2kTakesOptions<std::complex<float>>, "her2k should accept an option struct");
static_assert(Her2kTakesComplexAlphaRealBeta<std::complex<float>>,
              "her2k's alpha is complex and its beta real, as in cublas?her2k");
static_assert(Her2kTakesOptions<float>, "her2k should forward real operands to syr2k");

}  // namespace resolution

}  // namespace

// Every option struct must default to exactly what the positional call defaults to.
TEST(OptionsApi, DefaultsMatchPositionalDefaults) {
    Queue q;
    const int n = 16, batch = 2;
    auto A = filled(n, batch, 1.0f);
    auto B = filled(n, batch, 0.5f);

    Matrix<float, MatrixFormat::Dense> C_opts(n, n, batch), C_pos(n, n, batch);
    (void)C_opts.fill_zeros(q);
    (void)C_pos.fill_zeros(q);
    q.wait();

    (void)gemm(q, A, B, C_opts, GemmOptions<float>{});
    (void)gemm(q, A, B, C_pos, 1.0f, 0.0f, Transpose::NoTrans,
         Transpose::NoTrans, ComputePrecision::Default);
    q.wait();
    expect_same(C_opts, C_pos, n, batch, "gemm defaults");
}

TEST(OptionsApi, DesignatedInitialisersSetOnlyWhatTheyName) {
    Queue q;
    const int n = 12, batch = 2;
    auto A = filled(n, batch, 1.0f);
    auto B = filled(n, batch, 0.75f);

    Matrix<float, MatrixFormat::Dense> C_opts(n, n, batch), C_pos(n, n, batch);
    (void)C_opts.fill_zeros(q);
    (void)C_pos.fill_zeros(q);
    q.wait();

    (void)gemm(q, A, B, C_opts,
         {.alpha = 2.5f, .transA = Transpose::Trans});
    (void)gemm(q, A, B, C_pos, 2.5f, 0.0f, Transpose::Trans,
         Transpose::NoTrans, ComputePrecision::Default);
    q.wait();
    expect_same(C_opts, C_pos, n, batch, "gemm with designated initialisers");
}

TEST(OptionsApi, Blas3OptionsMatchPositional) {
    Queue q;
    const int n = 10, batch = 2;
    auto A = filled(n, batch, 1.0f);
    auto B = filled(n, batch, 0.6f);

    {   // symm
        Matrix<float, MatrixFormat::Dense> Co(n, n, batch), Cp(n, n, batch);
        (void)Co.fill_zeros(q); (void)Cp.fill_zeros(q); q.wait();
        (void)symm(q, A, B, Co, {.alpha = 1.5f, .side = Side::Right, .uplo = Uplo::Upper});
        (void)symm(q, A, B, Cp, 1.5f, 0.0f, Side::Right, Uplo::Upper);
        q.wait();
        expect_same(Co, Cp, n, batch, "symm");
    }
    {   // syrk
        Matrix<float, MatrixFormat::Dense> Co(n, n, batch), Cp(n, n, batch);
        (void)Co.fill_zeros(q); (void)Cp.fill_zeros(q); q.wait();
        (void)syrk(q, A, Co, {.alpha = 0.5f, .uplo = Uplo::Upper});
        (void)syrk(q, A, Cp, 0.5f, 0.0f, Uplo::Upper, Transpose::NoTrans);
        q.wait();
        expect_same(Co, Cp, n, batch, "syrk");
    }
    {   // syr2k
        Matrix<float, MatrixFormat::Dense> Co(n, n, batch), Cp(n, n, batch);
        (void)Co.fill_zeros(q); (void)Cp.fill_zeros(q); q.wait();
        (void)syr2k(q, A, B, Co, {.alpha = 0.25f});
        (void)syr2k(q, A, B, Cp, 0.25f, 0.0f, Uplo::Lower, Transpose::NoTrans);
        q.wait();
        expect_same(Co, Cp, n, batch, "syr2k");
    }
    {   // trmm
        auto Bo = filled(n, batch, 0.6f);
        auto Bp = filled(n, batch, 0.6f);
        Matrix<float, MatrixFormat::Dense> Co(n, n, batch), Cp(n, n, batch);
        (void)Co.fill_zeros(q); (void)Cp.fill_zeros(q); q.wait();
        (void)trmm(q, A, Bo, Co, {.alpha = 2.0f, .diag = Diag::Unit});
        (void)trmm(q, A, Bp, Cp, 2.0f, Side::Left, Uplo::Lower,
             Transpose::NoTrans, Diag::Unit);
        q.wait();
        expect_same(Co, Cp, n, batch, "trmm");
    }
    {   // trsm writes into B, so give each call its own copy
        auto Bo = filled(n, batch, 0.6f);
        auto Bp = filled(n, batch, 0.6f);
        auto Tri = spd(n, batch);
        (void)trsm(q, Tri, Bo, {.alpha = 1.0f, .diag = Diag::NonUnit});
        (void)trsm(q, Tri, Bp, 1.0f, Side::Left, Uplo::Lower, Transpose::NoTrans,
             Diag::NonUnit);
        q.wait();
        expect_same(Bo, Bp, n, batch, "trsm");
    }
}

TEST(OptionsApi, OmittedWorkspaceMatchesExplicitWorkspace) {
    Queue q;
    const int n = 24, batch = 3;

    {   // potrf
        auto Ao = spd(n, batch);
        auto Ap = spd(n, batch);
        (void)potrf(q, Ao, {.uplo = Uplo::Lower});
        auto ws = q.workspace(potrf_buffer_size(q, Ap, Uplo::Lower));
        (void)potrf(q, Ap, {.uplo = Uplo::Lower}, ws.span());
        q.wait();
        expect_same(Ao, Ap, n, batch, "potrf");
    }
    {   // geqrf
        auto Ao = filled(n, batch, 1.0f);
        auto Ap = filled(n, batch, 1.0f);
        UnifiedVector<float> tau_o(n * batch), tau_p(n * batch);
        (void)geqrf(q, Ao, tau_o.to_span());
        auto ws = q.workspace(geqrf_buffer_size(q, Ap, tau_p.to_span()));
        (void)geqrf(q, Ap, tau_p.to_span(), ws.span());  // positional: caller-managed
        q.wait();
        expect_same(Ao, Ap, n, batch, "geqrf");
        for (size_t i = 0; i < tau_o.size(); ++i)
            ASSERT_FLOAT_EQ(tau_o[i], tau_p[i]) << "geqrf tau at " << i;
    }
    {   // syev
        auto Ao = spd(n, batch);
        auto Ap = spd(n, batch);
        UnifiedVector<float> Wo(n * batch), Wp(n * batch);
        (void)syev(q, Ao, Wo.to_span(), {.jobz = JobType::NoEigenVectors});
        auto ws = q.workspace(
            syev_buffer_size(q, Ap, Wp.to_span(), JobType::NoEigenVectors, Uplo::Lower));
        (void)syev(q, Ap, Wp.to_span(), {.jobz = JobType::NoEigenVectors}, ws.span());
        q.wait();
        for (size_t i = 0; i < Wo.size(); ++i)
            ASSERT_NEAR(Wo[i], Wp[i], 1e-4f) << "syev eigenvalue at " << i;
    }
}

TEST(OptionsApi, ArenaBackedCallsDoNotLeak) {
    Queue q;
    const int n = 20, batch = 2;
    auto A = spd(n, batch);

    (void)potrf(q, A);
    q.wait();
    const size_t settled = q.workspace_capacity();

    for (int i = 0; i < 24; ++i) {
        auto Ai = spd(n, batch);
        (void)potrf(q, Ai);
        q.wait();
    }
    EXPECT_EQ(q.workspace_capacity(), settled);
}

// The option-struct spelling must not have made the older spellings ambiguous.
TEST(OptionsApi, CoexistsWithPositionalAndExplicitBackendSpellings) {
    Queue q;
    const int n = 8, batch = 1;
    auto A = filled(n, batch, 1.0f);
    auto B = filled(n, batch, 0.5f);
    Matrix<float, MatrixFormat::Dense> C(n, n, batch);
    (void)C.fill_zeros(q);
    q.wait();

    // option struct
    (void)gemm(q, A, B, C, {.alpha = 1.0f});
    // positional, backend from the queue
    (void)gemm(q, A, B, C, 1.0f, 0.0f, Transpose::NoTrans, Transpose::NoTrans);
    // positional, backend named
#if BATCHLAS_HAS_CUDA_BACKEND
    if (q.backend() == Backend::CUDA) {
        (void)gemm<Backend::CUDA>(q, A, B, C, 1.0f, 0.0f,
                            Transpose::NoTrans, Transpose::NoTrans);
    }
#endif
#if BATCHLAS_HAS_SYCL_BACKEND
    if (q.backend() == Backend::SYCL) {
        (void)gemm<Backend::SYCL>(q, A.view(), B.view(), C.view(), 1.0f, 0.0f,
                            Transpose::NoTrans, Transpose::NoTrans);
    }
#endif
    q.wait();
    SUCCEED();
}

// An explicitly passed empty workspace must be forwarded, NOT read as "none given,
// lease one": a BumpAllocator sizing pass legitimately yields empty spans while the
// input matrices stay real, so the old shared body leased memory and really ran the
// factorisation over live data (ortho's Cholesky and SVQB paths; it surfaced only as
// LOBPCG failing to converge). See docs/extending.md#write-two-overloads-not-one-defaulted-empty-span
TEST(OptionsApi, EmptyWorkspaceIsUsedNotReplacedByALease) {
    Queue q;
    const int n = 32, batch = 2;
    auto A = spd(n, batch);

    // The discriminating case is an explicitly passed empty span; the arena's
    // capacity is the observable difference, so assert on that.
    const size_t before = q.workspace_capacity();
    try {
        (void)potrf(q, A, {.uplo = Uplo::Lower}, Span<std::byte>{});
        q.wait();
    } catch (const std::exception&) {
        // A backend is entitled to refuse a zero-sized workspace.
    }
    EXPECT_EQ(q.workspace_capacity(), before)
        << "an explicitly passed empty workspace was silently replaced by an arena lease";

    Queue fresh;
    auto A2 = spd(n, batch);
    const size_t fresh_before = fresh.workspace_capacity();
    (void)potrf(fresh, A2, {.uplo = Uplo::Lower});
    fresh.wait();
    EXPECT_GT(fresh.workspace_capacity(), fresh_before)
        << "omitting the workspace should lease one from the queue's arena";
}

// The positional potrf overload validated nothing: a non-square view reached the
// backend, which factorised A.rows() x A.rows() out of it and read past the columns
// it was given. Both entry points validate now, and they must agree --
// potrf_buffer_size resolves the route a second time.
TEST(OptionsApi, PotrfRejectsANonSquareViewOnEveryEntryPoint) {
    Queue q;
    Matrix<float, MatrixFormat::Dense> oblong(8, 5, 2);

    EXPECT_THROW(potrf_buffer_size(q, oblong, Uplo::Lower),
                 std::invalid_argument)
        << "the buffer-size query reads A.rows()/A.cols() too";

    EXPECT_THROW((void)potrf(q, oblong, Uplo::Lower, Span<std::byte>{},
                       Span<int32_t>{}),
                 std::invalid_argument)
        << "the POSITIONAL overload is the one that had no validation at all";

    // GUARD: the same calls on a square view must NOT throw, or the assertions
    // above could pass for a reason unrelated to squareness.
    auto square = spd(8, 2);
    size_t bytes = 0;
    EXPECT_NO_THROW(bytes = potrf_buffer_size(q, square, Uplo::Lower));
    auto ws = q.workspace(bytes);
    EXPECT_NO_THROW((void)potrf(q, square, Uplo::Lower, ws.span(), Span<int32_t>{}));
    q.wait();
}

// An empty option struct must be written with its type named, never as `{}`.
// `potrf<B>(ctx, A, {}, ws)` has the same arity as the positional overload, so it
// deduces `Uplo{}` == Upper while `PotrfOptions{}.uplo` is Lower: the opposite
// triangle, silently. See docs/extending.md#name-the-option-type-when-you-pass-an-empty-option-struct
TEST(OptionsApi, NamedEmptyOptionsSelectTheOptionOverload) {
    Queue q;
    const int n = 24, batch = 2;

    auto A_named = spd(n, batch);
    auto A_uplo = spd(n, batch);
    auto A_upper = spd(n, batch);

    with_backend(q, [&](auto Back) {
        constexpr Backend B = Back.value;
        auto w1 = q.workspace(potrf_buffer_size<B, float>(q, A_named, Uplo::Lower));
        auto w2 = q.workspace(potrf_buffer_size<B, float>(q, A_uplo, Uplo::Lower));
        auto w3 = q.workspace(potrf_buffer_size<B, float>(q, A_upper, Uplo::Upper));
        (void)potrf<B>(q, A_named, PotrfOptions{}, w1.span());
        (void)potrf<B>(q, A_uplo, Uplo::Lower, w2.span());
        (void)potrf<B>(q, A_upper, Uplo::Upper, w3.span());
    });
    q.wait();

    expect_same(A_named, A_uplo, n, batch, "PotrfOptions{} == Uplo::Lower");

    bool differs = false;
    for (int b = 0; b < batch && !differs; ++b)
        for (int j = 0; j < n && !differs; ++j)
            for (int i = 0; i < n && !differs; ++i) {
                const auto l = A_uplo.view();
                const auto u = A_upper.view();
                if (std::abs(l.data_ptr()[b * l.stride() + j * l.ld() + i] -
                             u.data_ptr()[b * u.stride() + j * u.ld() + i]) > 1e-4f)
                    differs = true;
            }
    EXPECT_TRUE(differs) << "Lower and Upper potrf are indistinguishable here, so this "
                            "test could not detect the wrong triangle being used";
}

// A deleted overload taking a dedicated trap type now makes a bare `{}` ambiguous
// instead of silently selecting the positional overload. Neither legitimate spelling
// may convert to that type, or the fix would break callers.
static_assert(!std::is_convertible_v<PotrfOptions, detail::EmptyBracesAreAmbiguous>,
              "PotrfOptions must not convert to the trap type, or the named "
              "spelling would become ambiguous too");
static_assert(!std::is_convertible_v<Uplo, detail::EmptyBracesAreAmbiguous>,
              "Uplo must not convert to the trap type, or the positional "
              "spelling would become ambiguous too");

// A Matrix is a MatrixView and a Vector a VectorView, so owning arguments reach the view
// primaries by derived-to-base deduction. Compile-time only on purpose: what is at stake
// is overload resolution, and a runtime call could not tell "resolved to the right
// overload" from "resolved at all".
using MDense = Matrix<float, MatrixFormat::Dense>;
using VDense = MatrixView<float, MatrixFormat::Dense>;
static_assert(std::is_base_of_v<VDense, MDense>);
static_assert(std::is_base_of_v<VectorView<float>, Vector<float>>);

// Owning, view and mixed arguments, with the backend explicit or taken from the queue.
static_assert(requires(Queue& q, MDense& A, VDense& V, Span<std::byte> ws) {
    gemm<Backend::CUDA>(q, A, A, A, 1.0f, 0.0f, Transpose::NoTrans, Transpose::NoTrans);
    gemm(q, A, A, A, 1.0f, 0.0f, Transpose::NoTrans, Transpose::NoTrans);
    gemm(q, A, V, A, 1.0f, 0.0f, Transpose::NoTrans, Transpose::NoTrans);
    potrf<Backend::CUDA>(q, A, Uplo::Lower, ws);
});

// Partly explicit template arguments: unreachable for the old owning forwarder.
static_assert(requires(Queue& q, MDense& A, Span<std::byte> ws) {
    potrf<Backend::CUDA, float>(q, A, Uplo::Lower, ws);
});

// Per-item factorisation status (issue #73): potrf, getrf and getri dropped LAPACK's
// `info`, so a batch with one rank-deficient item was indistinguishable from a clean
// one. The batches below are mixed on purpose, and the `info` buffers start at a
// sentinel rather than 0 because 0 is the success value -- an untouched buffer would
// otherwise read "all items factorised". Values are asserted only as zero / non-zero:
// the backends agree on the sign convention but not on which index they name first.
namespace {

// Item 0 is diagonally dominant, so Cholesky succeeds; item 1 is its negative.
Matrix<float, MatrixFormat::Dense> spd_then_negative_definite(int n) {
    Matrix<float, MatrixFormat::Dense> m(n, n, 2);
    auto v = m.view();
    for (int b = 0; b < 2; ++b) {
        const float sign = (b == 0) ? 1.0f : -1.0f;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                v.data_ptr()[b * v.stride() + j * v.ld() + i] =
                    sign * ((i == j) ? float(n + 2) : 0.25f);
    }
    return m;
}

// Item 0 is a well-conditioned diagonal; item 1 is all zeros, so U is singular.
Matrix<float, MatrixFormat::Dense> nonsingular_then_singular(int n) {
    Matrix<float, MatrixFormat::Dense> m(n, n, 2);
    auto v = m.view();
    for (int b = 0; b < 2; ++b)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                v.data_ptr()[b * v.stride() + j * v.ld() + i] =
                    (b == 1) ? 0.0f : ((i == j) ? float(i + 2) : 0.5f);
    return m;
}

constexpr int32_t kNeverWritten = -12345;

}  // namespace

TEST(OptionsApi, FactorisationsReportPerItemStatus) {
    Queue q;
    constexpr int n = 8;
    constexpr int batch = 2;

    {   // potrf: item 1 is not positive definite
        auto A = spd_then_negative_definite(n);
        UnifiedVector<int32_t> info(batch, kNeverWritten);
        (void)potrf(q, A, {.uplo = Uplo::Lower, .info = info.to_span()});
        q.wait();
        EXPECT_EQ(info[0], 0) << "potrf reported failure on a positive definite item";
        EXPECT_NE(info[0], kNeverWritten) << "potrf never wrote info at all";
        EXPECT_GT(info[1], 0) << "potrf did not report the indefinite item";
    }

    {   // getrf: item 1 is singular
        auto A = nonsingular_then_singular(n);
        UnifiedVector<int64_t> pivots(static_cast<size_t>(n) * batch);
        UnifiedVector<int32_t> info(batch, kNeverWritten);
        (void)getrf(q, A, pivots.to_span(), info.to_span());
        q.wait();
        EXPECT_EQ(info[0], 0) << "getrf reported failure on a nonsingular item";
        EXPECT_NE(info[0], kNeverWritten) << "getrf never wrote info at all";
        EXPECT_GT(info[1], 0) << "getrf did not report the singular item";
    }

    {   // getri: same batch, inverted from its own LU
        auto A = nonsingular_then_singular(n);
        Matrix<float, MatrixFormat::Dense> Ainv(n, n, batch);
        UnifiedVector<int64_t> pivots(static_cast<size_t>(n) * batch);
        UnifiedVector<int32_t> info(batch, kNeverWritten);
        (void)getrf(q, A, pivots.to_span());
        (void)getri(q, A, Ainv, pivots.to_span(), info.to_span());
        q.wait();
        EXPECT_EQ(info[0], 0) << "getri reported failure on an invertible item";
        EXPECT_NE(info[0], kNeverWritten) << "getri never wrote info at all";
        EXPECT_GT(info[1], 0) << "getri did not report the singular item";
    }
}

// info is additive: every spelling that existed before must still compile and run.
TEST(OptionsApi, FactorisationsStillWorkWithoutAnInfoSpan) {
    Queue q;
    constexpr int n = 8;
    constexpr int batch = 2;

    auto A = spd(n, batch);
    (void)potrf(q, A, {.uplo = Uplo::Lower});
    auto Aw = spd(n, batch);
    with_backend(q, [&](auto Back) {
        constexpr Backend Bk = Back.value;
        auto ws = q.workspace(potrf_buffer_size<Bk, float>(q, Aw, Uplo::Lower));
        // The four-argument positional spelling: the arity that had to survive.
        (void)potrf<Bk, float>(q, Aw, Uplo::Lower, ws.span());
    });

    auto B = nonsingular_then_singular(n);
    UnifiedVector<int64_t> pivots(static_cast<size_t>(n) * batch);
    (void)getrf(q, B, pivots.to_span());

    Matrix<float, MatrixFormat::Dense> Binv(n, n, batch);
    (void)getri(q, B, Binv, pivots.to_span());
    q.wait();
    SUCCEED();
}

// A short `info` span is rejected up front: a backend handed one falls back to its own
// scratch and writes nothing to the caller's buffer, so the caller would read stale
// zeros -- "every item factorised" -- on the batch it was diagnosing. An empty span
// stays legal; it is the API's spelling for "do not report".
TEST(OptionsApi, ShortInfoSpanIsRejected) {
    Queue q;
    constexpr int n = 8;
    constexpr int batch = 4;

    auto A = spd(n, batch);
    UnifiedVector<int32_t> too_short(batch - 1, 0);
    EXPECT_THROW((void)potrf(q, A, {.uplo = Uplo::Lower, .info = too_short.to_span()}),
                 std::invalid_argument);

    UnifiedVector<int64_t> pivots(static_cast<size_t>(n) * batch);
    EXPECT_THROW((void)getrf(q, A, pivots.to_span(), too_short.to_span()),
                 std::invalid_argument);

    EXPECT_NO_THROW((void)potrf(q, A, {.uplo = Uplo::Lower, .info = Span<int32_t>{}}));
    q.wait();
}

// The ordinary spelling with non-const lvalue arguments resolves to the queue-dispatch
// overload, which forwards to the `f<Backend>` option overload: the shape checks must live
// there too, or a short W/tau/S is written out of bounds. Each short span is a prefix of a
// full-length buffer, so a missing check cannot corrupt memory. Only potrf's option check is
// load-bearing: syev, ormqr, gesvd and getrs also reject these spans in their primaries.
TEST(OptionsShapeChecks, OrdinarySpellingRejectsShortOutputs) {
    Queue q;
    constexpr int n = 8;
    constexpr int batch = 4;
    const size_t nb = static_cast<size_t>(n) * batch;
    auto A = spd(n, batch);
    Matrix<float, MatrixFormat::Dense> C(n, n, batch), U(n, n, batch), Vh(n, n, batch);
    UnifiedVector<float> full(nb, 0.0f);
    UnifiedVector<int32_t> info(batch, 0);
    UnifiedVector<int64_t> pivots(nb, 1);
    UnifiedVector<std::byte> scratch(size_t{1} << 22);
    Span<float> short_out(full.data(), nb - 1);
    Span<int32_t> short_info(info.data(), batch - 1);
    Span<std::byte> ws = scratch.to_span();
    Matrix<float, MatrixFormat::Dense> wide(n, n, batch);
    MatrixView<float, MatrixFormat::Dense> oblong(wide.data_ptr(), n, n - 3, n, n * n, batch);

    EXPECT_THROW((void)syev(q, A, short_out, SyevOptions{}), batchlas::invalid_argument);
    EXPECT_THROW((void)ormqr(q, A, C, short_out, OrmqrOptions{}), batchlas::invalid_argument);
    // Q has order n: C may not have fewer rows (Left) or columns (Right), and orgqr cannot form
    // more columns of Q than Q has.
    MatrixView<float, MatrixFormat::Dense> flat(wide.data_ptr(), n - 3, n, n, n * n, batch);
    EXPECT_THROW((void)ormqr(q, A, flat, full.to_span(), OrmqrOptions{}), batchlas::invalid_argument);
    EXPECT_THROW((void)ormqr(q, A, oblong, full.to_span(), {.side = Side::Right}), batchlas::invalid_argument);
    EXPECT_NO_THROW((void)ormqr(q, A, oblong, full.to_span(), OrmqrOptions{}));
    EXPECT_NO_THROW((void)ormqr(q, A, flat, full.to_span(), {.side = Side::Right}));
    q.wait();
    EXPECT_THROW((void)orgqr(q, flat, full.to_span()), batchlas::invalid_argument);
    EXPECT_THROW((void)gesvd(q, A, short_out, U, Vh, GesvdOptions{}), batchlas::invalid_argument);
    EXPECT_THROW((void)getrs(q, oblong, C, pivots.to_span(), GetrsOptions{}, ws),
                 batchlas::invalid_argument);
    PotrfOptions short_opts{.uplo = Uplo::Lower, .info = short_info};
    EXPECT_THROW((void)potrf(q, A, short_opts, ws), batchlas::invalid_argument);

    // The same calls spelled `f<Backend>`, which is where the dispatch overload lands.
    const auto explicit_backend = [&](auto call) { return with_backend(q, call); };
    EXPECT_THROW((void)explicit_backend([&](auto B) { return syev<B.value>(q, A, short_out, SyevOptions{}); }),
                 batchlas::invalid_argument);
    EXPECT_THROW((void)explicit_backend([&](auto B) { return syev<B.value>(q, A, short_out, SyevOptions{}, ws); }),
                 batchlas::invalid_argument);
    EXPECT_THROW((void)explicit_backend([&](auto B) { return orgqr<B.value>(q, flat, full.to_span()); }),
                 batchlas::invalid_argument);
    EXPECT_THROW(
        (void)explicit_backend([&](auto B) { return ormqr<B.value>(q, A, flat, full.to_span(), OrmqrOptions{}); }),
        batchlas::invalid_argument);
    EXPECT_THROW(
        (void)explicit_backend([&](auto B) { return ormqr<B.value>(q, A, flat, full.to_span(), OrmqrOptions{}, ws); }),
        batchlas::invalid_argument);
    EXPECT_THROW((void)explicit_backend([&](auto B) { return ormqr<B.value>(q, A, C, short_out, OrmqrOptions{}); }),
                 batchlas::invalid_argument);
    EXPECT_THROW(
        (void)explicit_backend([&](auto B) { return ormqr<B.value>(q, A, C, short_out, OrmqrOptions{}, ws); }),
        batchlas::invalid_argument);
    EXPECT_THROW(
        (void)explicit_backend([&](auto B) { return gesvd<B.value>(q, A, short_out, U, Vh, GesvdOptions{}); }),
        batchlas::invalid_argument);
    EXPECT_THROW(
        (void)explicit_backend([&](auto B) { return gesvd<B.value>(q, A, short_out, U, Vh, GesvdOptions{}, ws); }),
        batchlas::invalid_argument);
    EXPECT_THROW((void)explicit_backend(
                     [&](auto B) { return getrs<B.value>(q, oblong, C, pivots.to_span(), GetrsOptions{}, ws); }),
                 batchlas::invalid_argument);
    EXPECT_THROW((void)explicit_backend([&](auto B) { return potrf<B.value>(q, A, short_opts, ws); }),
                 batchlas::invalid_argument);

    // GUARD: full-length arguments pass, so each throw above is the shape check.
    Span<float> out = full.to_span();
    EXPECT_NO_THROW((void)syev(q, A, out, SyevOptions{}));
    q.wait();
    PotrfOptions opts{.uplo = Uplo::Lower, .info = info.to_span()};
    EXPECT_NO_THROW((void)potrf(q, A, opts, ws));
    q.wait();
}

// Host memory handed to a device queue used to reach the device as a wild address and
// abort from inside the SYCL runtime, where no catch block could help.
// contract: docs/cpp-api.md#where-the-memory-has-to-live-the-usm-contract
TEST(OptionsApi, HostPointerToDeviceQueueThrowsInsteadOfAborting) {
    Queue q;
    if (q.device().type == DeviceType::CPU) {
        GTEST_SKIP() << "host memory is legitimately device-accessible on a CPU device";
    }

    const int n = 4;
    std::vector<float> host(n * n, 1.0f);
    MatrixView<float, MatrixFormat::Dense> A(host.data(), n, n);

    EXPECT_FALSE(q.is_device_accessible(host.data()));
    EXPECT_THROW((void)gemm(q, A, A, A, GemmOptions<float>{}), std::invalid_argument);

    // Which labelling appears depends on which overload wins: the variadic dispatch
    // overload forwards an unnamed pack ("argument 1"), the option overload knows "A".
    try {
        (void)gemm(q, A, A, A, GemmOptions<float>{});
        FAIL() << "expected the pointer check to throw";
    } catch (const std::invalid_argument& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("gemm"), std::string::npos) << msg;
        EXPECT_TRUE(msg.find("argument 1") != std::string::npos ||
                    msg.find("gemm: A") != std::string::npos) << msg;
        // and it must say what to do about it, not just what went wrong
        EXPECT_NE(msg.find("malloc_shared"), std::string::npos) << msg;
    }
}

// The check must not reject the allocations that genuinely work.
TEST(OptionsApi, DeviceAccessibleMemoryIsAccepted) {
    Queue q;
    const int n = 4;

    Matrix<float, MatrixFormat::Dense> owned(n, n, 1);
    EXPECT_TRUE(q.is_device_accessible(owned.data_ptr()));
    EXPECT_FALSE(q.is_device_accessible(nullptr));

    Matrix<float, MatrixFormat::Dense> B(n, n, 1), C(n, n, 1);
    auto a = owned.view(), b = B.view(), c = C.view();
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            a.data_ptr()[j * a.ld() + i] = (i == j) ? 2.0f : 0.0f;
            b.data_ptr()[j * b.ld() + i] = (i == j) ? 3.0f : 0.0f;
            c.data_ptr()[j * c.ld() + i] = 0.0f;
        }
    EXPECT_NO_THROW((void)gemm(q, a, b, c, GemmOptions<float>{}));
    q.wait();
    EXPECT_NEAR(c.data_ptr()[0], 6.0f, 1e-5f);
}

// A default-constructed view is how this API spells "this optional matrix is not in
// use", and ~50 call sites here write it. It owns no memory, so the USM check must let
// it through; when it did not, every such call threw "the pointer is null".
TEST(OptionsApi, EmptyViewSentinelIsNotRejected) {
    Queue q;

    MatrixView<float, MatrixFormat::Dense> absent_matrix{};
    VectorView<float> absent_vector{};
    EXPECT_NO_THROW(detail::require_arg_accessible(q, absent_matrix, "syevx: V"));
    EXPECT_NO_THROW(detail::require_arg_accessible(q, absent_vector, "syevx: v"));

    // ...while a view that does address elements is still checked.
    if (q.device().type != DeviceType::CPU) {
        std::vector<float> host(16, 0.0f);
        MatrixView<float, MatrixFormat::Dense> host_backed(host.data(), 4, 4);
        EXPECT_THROW(detail::require_arg_accessible(q, host_backed, "syevx: A"),
                     std::invalid_argument);
    }
}

// Every backend-deducing option overload checks its pointers. The option struct is
// written as a braced initialiser on purpose: Args cannot be deduced from a
// braced-init-list, so the variadic queue-dispatch overload drops out and the call has
// to land on the options.hh overload that carries the check. A missing check does not
// fail cleanly -- the call reaches the device with a wild address and aborts.
TEST(OptionsApi, EveryDeducingOptionOverloadRejectsHostMemory) {
    Queue q;
    if (q.device().type == DeviceType::CPU) {
        GTEST_SKIP() << "host memory is legitimately device-accessible on a CPU device";
    }

    constexpr int n = 4;
    std::vector<float> hf(n * n, 1.0f);
    std::vector<std::complex<float>> hc(n * n, std::complex<float>(1.0f, 0.0f));
    std::vector<int64_t> hpiv(n, 0);
    std::vector<std::byte> hws(4096);

    using DenseF = MatrixView<float, MatrixFormat::Dense>;
    using DenseC = MatrixView<std::complex<float>, MatrixFormat::Dense>;
    DenseF A(hf.data(), n, n), B(hf.data(), n, n), C(hf.data(), n, n);
    DenseC Ac(hc.data(), n, n), Bc(hc.data(), n, n), Cc(hc.data(), n, n);
    VectorView<float> x(hf.data(), n), y(hf.data(), n);
    Span<float> tau(hf.data(), n);
    Span<float> W(hf.data(), n);
    Span<int64_t> pivots(hpiv.data(), hpiv.size());
    Span<std::byte> ws(hws.data(), hws.size());

    // dense BLAS
    EXPECT_THROW((void)gemm(q, A, B, C, {.alpha = 1.0f}), std::invalid_argument);
    EXPECT_THROW((void)gemv(q, A, x, y, {.alpha = 1.0f}), std::invalid_argument);
    EXPECT_THROW((void)symm(q, A, B, C, {.alpha = 1.0f}), std::invalid_argument);
    EXPECT_THROW((void)hemm(q, Ac, Bc, Cc, {.alpha = std::complex<float>(1.0f)}),
                 std::invalid_argument);
    EXPECT_THROW((void)herk(q, Ac, Cc, {.alpha = 1.0f}), std::invalid_argument);
    EXPECT_THROW((void)her2k(q, Ac, Bc, Cc, {.alpha = std::complex<float>(1.0f)}),
                 std::invalid_argument);
    EXPECT_THROW((void)syrk(q, A, C, {.alpha = 1.0f}), std::invalid_argument);
    EXPECT_THROW((void)syr2k(q, A, B, C, {.alpha = 1.0f}), std::invalid_argument);
    EXPECT_THROW((void)trmm(q, A, B, C, {.alpha = 1.0f}), std::invalid_argument);
    EXPECT_THROW((void)trsm(q, A, B, {.alpha = 1.0f}), std::invalid_argument);

    // dense LAPACK, both the arena spelling and the workspace-taking one
    EXPECT_THROW((void)potrf(q, A, {.uplo = Uplo::Lower}), std::invalid_argument);
    EXPECT_THROW((void)potrf(q, A, {.uplo = Uplo::Lower}, ws), std::invalid_argument);
    EXPECT_THROW((void)getrf(q, A, pivots), std::invalid_argument);
    EXPECT_THROW((void)getrs(q, A, B, pivots, {.trans = Transpose::NoTrans}),
                 std::invalid_argument);
    EXPECT_THROW((void)getrs(q, A, B, pivots, {.trans = Transpose::NoTrans}, ws),
                 std::invalid_argument);
    EXPECT_THROW((void)getri(q, A, B, pivots), std::invalid_argument);
    EXPECT_THROW((void)geqrf(q, A, tau), std::invalid_argument);
    EXPECT_THROW((void)orgqr(q, A, tau), std::invalid_argument);
    EXPECT_THROW((void)syev(q, A, W, {.jobz = JobType::EigenVectors}), std::invalid_argument);
    EXPECT_THROW((void)syev(q, A, W, {.jobz = JobType::EigenVectors}, ws), std::invalid_argument);
}

// The behavioural test above can only cover the entry points that exist today. This
// one reads options.hh itself and holds every backend-deducing overload to the rule.
// The Backend-explicit `f<B>(ctx, ...)` overloads are deliberately exempt: they are
// the library's own inner-loop spelling, where a pointer query per argument per call
// is not worth paying.
TEST(OptionsApi, OptionsHeaderKeepsEveryDeducingOverloadChecked) {
#ifndef BATCHLAS_OPTIONS_HH_PATH
    GTEST_SKIP() << "options.hh path not passed in by the build";
#else
    std::ifstream in(BATCHLAS_OPTIONS_HH_PATH);
    ASSERT_TRUE(in.is_open()) << "cannot read " << BATCHLAS_OPTIONS_HH_PATH;

    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) lines.push_back(line);
    ASSERT_FALSE(lines.empty());

    int deducing_overloads = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
        // A definition starts at `inline Event NAME(Queue& ctx`.
        if (lines[i].find("inline Event ") == std::string::npos) continue;
        if (lines[i].find("(Queue& ctx") == std::string::npos) continue;

        // Walk back over the template head; `Backend B` marks the explicit forms.
        bool backend_explicit = false;
        for (size_t k = i; k-- > 0;) {
            if (lines[k].find("template <") != std::string::npos) {
                backend_explicit = lines[k].find("Backend B") != std::string::npos;
                break;
            }
            if (lines[k].empty()) break;
        }
        if (backend_explicit) continue;
        ++deducing_overloads;

        // ...and forward over the body, to the closing brace in column 0.
        bool checked = false;
        for (size_t k = i; k < lines.size(); ++k) {
            if (lines[k].find("BATCHLAS_CHECK_ARGS") != std::string::npos) checked = true;
            if (k > i && !lines[k].empty() && lines[k][0] == '}') break;
        }
        EXPECT_TRUE(checked)
            << "backend-deducing overload at options.hh:" << (i + 1)
            << " has no BATCHLAS_CHECK_ARGS -- a caller can hand it host memory and "
               "the process aborts inside the runtime instead of throwing:\n  "
            << lines[i];
    }
    // Guards the scan itself: if the parse stops matching the file this drops to zero
    // and the loop above silently passes.
    EXPECT_GE(deducing_overloads, 20) << "only found " << deducing_overloads
                                      << " backend-deducing overloads; the scan is stale";
#endif
}

// SyevOptions::info: the option-struct syev reports per-item status, so reading it needs no
// hard-coded Backend. Poisoned with 7, one sentinel past the batch, it must read 0 for a
// converging batch on every overload, leave W bit-identical to a call without it, and a short
// span throws.
TEST(OptionsApi, SyevOptionsInfoReportsPerItemStatus) {
    Queue q;
    constexpr int n = 8;
    constexpr int batch = 4;
    const size_t nb = static_cast<size_t>(n) * batch;
    UnifiedVector<float> W(nb, 0.0f), W_plain(nb, 0.0f);
    UnifiedVector<int32_t> info(batch + 1, 7);
    UnifiedVector<std::byte> scratch(size_t{1} << 22);
    const Span<int32_t> status(info.data(), batch);
    const Span<std::byte> ws = scratch.to_span();
    const auto check = [&](const char* what, auto&& call) {
        SCOPED_TRACE(what);
        auto A = spd(n, batch);
        for (int b = 0; b <= batch; ++b) info[b] = 7;
        (void)call(A);
        q.wait();
        for (int b = 0; b < batch; ++b) EXPECT_EQ(info[b], 0) << "item " << b;
        EXPECT_EQ(info[batch], 7) << "info written past the batch";
    };
    const SyevOptions opts{.uplo = Uplo::Upper, .info = status};
    check("deducing, arena", [&](auto& A) { return syev(q, A, W.to_span(), opts); });
    check("deducing, ws", [&](auto& A) { return syev(q, A, W.to_span(), opts, ws); });
    check("backend, arena", [&](auto& A) {
        return with_backend(q, [&](auto B) { return syev<B.value>(q, A, W.to_span(), opts); });
    });
    check("backend, ws", [&](auto& A) {
        return with_backend(q, [&](auto B) { return syev<B.value>(q, A, W.to_span(), opts, ws); });
    });

    auto A_plain = spd(n, batch);
    (void)syev(q, A_plain, W_plain.to_span(), SyevOptions{.uplo = Uplo::Upper});
    q.wait();
    for (size_t i = 0; i < nb; ++i) EXPECT_EQ(W[i], W_plain[i]) << "W(" << i << ")";

    auto A = spd(n, batch);
    const SyevOptions short_opts{.info = Span<int32_t>(info.data(), batch - 1)};
    EXPECT_THROW((void)syev(q, A, W.to_span(), short_opts), batchlas::invalid_argument);
}

// *_buffer_size reads only shapes, so a view over a null pointer (built to size a workspace before
// the operands exist) must pass the USM check and size exactly as the allocated view does. The
// compute entry point with the same null view must still throw.
TEST(OptionsApi, BufferSizeAcceptsANullDataPointer) {
    Queue q;
    constexpr int n = 40;
    constexpr int batch = 3;
    constexpr int ld = n + 3;
    constexpr int stride = ld * n + 5;
    UnifiedVector<float> a_buf(static_cast<size_t>(stride) * batch, 0.0f);
    UnifiedVector<float> w_buf(static_cast<size_t>(n) * batch, 0.0f);
    using V = MatrixView<float, MatrixFormat::Dense>;
    const V real(a_buf.data(), n, n, ld, stride, batch);
    const V null(static_cast<float*>(nullptr), n, n, ld, stride, batch);
    const Span<float> w_real = w_buf.to_span();
    const Span<float> w_null(static_cast<float*>(nullptr), w_buf.size());

    for (JobType jobz : {JobType::EigenVectors, JobType::NoEigenVectors}) {
        size_t sized = 0;
        EXPECT_NO_THROW(sized = syev_buffer_size(q, null, w_null, jobz, Uplo::Lower));
        EXPECT_EQ(sized, syev_buffer_size(q, real, w_real, jobz, Uplo::Lower));
    }
    size_t sized = 0;
    EXPECT_NO_THROW(sized = potrf_buffer_size(q, null, Uplo::Upper));
    EXPECT_EQ(sized, potrf_buffer_size(q, real, Uplo::Upper));
    EXPECT_NO_THROW(sized = getrf_buffer_size(q, null));
    EXPECT_EQ(sized, getrf_buffer_size(q, real));

    UnifiedVector<std::byte> scratch(size_t{1} << 22);
    EXPECT_THROW((void)syev(q, null, w_null, JobType::EigenVectors, Uplo::Lower, scratch.to_span()),
                 batchlas::invalid_argument);
}

// Every operation has a short call that takes an optional options struct and leases its own
// workspace. The reference is the long spelling, with a caller-owned workspace, on the same input
// and with no option at its default, so a field that is dropped or crossed shows as a difference.
namespace {

template <typename T>
using MV = MatrixView<T, MatrixFormat::Dense>;
template <typename T>
using Real = typename base_type<T>::type;

template <typename T>
class ShortCalls : public ::testing::Test {
protected:
    static constexpr int n = 13, nrhs = 3, batch = 5;
    // Metal has no device fp64: the double cases run on the CPU device there instead.
    Queue q = test_utils::kNativeGpuLacksFp64 && std::is_same_v<Real<T>, double> ? Queue(Device("cpu")) : Queue();

    template <typename Fill>
    Matrix<T> make(int cols, Fill fill) {
        Matrix<T> M(n, cols, batch, n + 3, (n + 3) * cols + 5);
        (void)MV<T>(M.data_ptr(), M.stride() * batch, 1, M.stride() * batch, M.stride() * batch, 1).fill(q, T(7));
        fill(M);
        q.wait();
        return M;
    }
    Matrix<T> spd(unsigned seed) { return make(n, [&](Matrix<T>& M) { (void)M.fill_random_spd(q, seed); }); }
    Matrix<T> general(int cols, unsigned seed) {
        return make(cols, [&](Matrix<T>& M) { (void)M.fill_random(q, false, seed); });
    }
    Matrix<T> pivoted(unsigned seed) { return make(n, [&](Matrix<T>& M) { (void)M.fill_random_pivoted(q, seed); }); }

    // Outputs of one call; both spellings of an op start from equal copies.
    struct Out {
        Matrix<T> A, B;
        UnifiedVector<int64_t> piv{std::size_t(n) * batch, -7};
        UnifiedVector<Real<T>> W{std::size_t(n) * batch, Real<T>(-7)};
        UnifiedVector<int32_t> info{std::size_t(batch), -7};
    };

    template <typename Long, typename Short, typename Defaulted>
    void compare(const char* what, const Matrix<T>& A, const Matrix<T>& B, Long long_call, Short short_call,
                 Defaulted defaulted) {
        Out want{A.clone(), B.clone()}, got{A.clone(), B.clone()}, plain{A.clone(), B.clone()};
        with_backend_for<T>(q, what, [&](auto Back) { long_call(Back, want); });
        q.wait();
        short_call(got);
        q.wait();
        const auto bytes_equal = [](const auto& x, const auto& y) {
            return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(x[0])) == 0;
        };
        EXPECT_TRUE(bytes_equal(want.A.data(), got.A.data())) << what << ": A differs";
        EXPECT_TRUE(bytes_equal(want.B.data(), got.B.data())) << what << ": B differs";
        EXPECT_TRUE(bytes_equal(want.piv, got.piv)) << what << ": pivots differ";
        EXPECT_TRUE(bytes_equal(want.W, got.W)) << what << ": eigenvalues differ";
        EXPECT_TRUE(bytes_equal(want.info, got.info)) << what << ": info differs";
        EXPECT_NO_THROW(defaulted(plain)) << what << " with no options";
        q.wait();
        for (int32_t i : plain.info) EXPECT_EQ(i, -7) << what << ": info was not requested";
    }
};
using ShortCallTypes = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(ShortCalls, ShortCallTypes);

}  // namespace

TYPED_TEST(ShortCalls, FactorisationsAndSolves) {
    using T = TypeParam;
    Queue& q = this->q;
    const auto S = this->spd(1), G = this->pivoted(2), B = this->general(this->nrhs, 3);
    constexpr Uplo U = Uplo::Upper;
    using Out = typename TestFixture::Out;

    this->compare("gesv", G, B,
        [&](auto Back, Out& o) {
            constexpr Backend Bk = Back.value;
            auto ws = q.workspace(gesv_buffer_size<Bk, T>(q, o.A, o.B));
            (void)gesv<Bk, T>(q, o.A, o.B, o.piv.to_span(), ws.span(), o.info.to_span());
        },
        [&](Out& o) { (void)gesv(q, o.A, o.B, o.piv.to_span(), {.info = o.info.to_span()}); },
        [&](Out& o) { (void)gesv(q, o.A, o.B, o.piv.to_span()); });
    this->compare("posv", S, B,
        [&](auto Back, Out& o) {
            constexpr Backend Bk = Back.value;
            auto ws = q.workspace(posv_buffer_size<Bk, T>(q, o.A, o.B, U));
            (void)posv<Bk, T>(q, o.A, o.B, U, ws.span(), o.info.to_span());
        },
        [&](Out& o) { (void)posv(q, o.A, o.B, {.uplo = U, .info = o.info.to_span()}); },
        [&](Out& o) { (void)posv(q, o.A, o.B); });
    this->compare("potrs", S, B,
        [&](auto Back, Out& o) { (void)potrs<Back.value, T>(q, o.A, o.B, U); },
        [&](Out& o) { (void)potrs(q, o.A, o.B, {.uplo = U}); },
        [&](Out& o) { (void)potrs(q, o.A, o.B); });
    this->compare("potri", S, B,
        [&](auto Back, Out& o) {
            constexpr Backend Bk = Back.value;
            auto ws = q.workspace(potri_buffer_size<Bk, T>(q, o.A, U));
            (void)potri<Bk, T>(q, o.A, U, true, ws.span(), o.info.to_span());
        },
        [&](Out& o) { (void)potri(q, o.A, {.uplo = U, .full = true, .info = o.info.to_span()}); },
        [&](Out& o) { (void)potri(q, o.A); });
    this->compare("sytrf and sytrs", S, B,
        [&](auto Back, Out& o) {
            constexpr Backend Bk = Back.value;
            auto ws = q.workspace(sytrf_buffer_size<Bk, T>(q, o.A, U));
            (void)sytrf<Bk, T>(q, o.A, U, o.piv.to_span(), ws.span(), o.info.to_span());
            auto ws2 = q.workspace(sytrs_buffer_size<Bk, T>(q, o.A, o.B, U));
            (void)sytrs<Bk, T>(q, o.A, o.B, U, o.piv.to_span(), ws2.span());
        },
        [&](Out& o) {
            (void)sytrf(q, o.A, o.piv.to_span(), {.uplo = U, .info = o.info.to_span()});
            (void)sytrs(q, o.A, o.B, o.piv.to_span(), {.uplo = U});
        },
        [&](Out& o) {
            (void)sytrf(q, o.A, o.piv.to_span());
            (void)sytrs(q, o.A, o.B, o.piv.to_span());
        });
    this->compare("sysv", S, B,
        [&](auto Back, Out& o) {
            constexpr Backend Bk = Back.value;
            auto ws = q.workspace(sysv_buffer_size<Bk, T>(q, o.A, o.B, U));
            (void)sysv<Bk, T>(q, o.A, o.B, U, o.piv.to_span(), ws.span(), o.info.to_span());
        },
        [&](Out& o) { (void)sysv(q, o.A, o.B, o.piv.to_span(), {.uplo = U, .info = o.info.to_span()}); },
        [&](Out& o) { (void)sysv(q, o.A, o.B, o.piv.to_span()); });
    this->compare("inv", G, G,
        [&](auto Back, Out& o) {
            constexpr Backend Bk = Back.value;
            auto ws = q.workspace(inv_buffer_size<Bk>(q, MV<T>(o.A)));
            (void)inv<Bk>(q, MV<T>(o.A), MV<T>(o.B), ws.span());
        },
        [&](Out& o) { (void)inv(q, o.A, o.B); },
        [&](Out& o) { (void)inv(q, o.A, o.B); });
}

TYPED_TEST(ShortCalls, Eigenproblems) {
    using T = TypeParam;
    Queue& q = this->q;
    const auto S = this->spd(1), M = this->spd(2), G = this->general(this->n, 3);
    constexpr Uplo U = Uplo::Upper;
    constexpr int neigs = 4;
    using Out = typename TestFixture::Out;

    this->compare("sygst", S, M,
        [&](auto Back, Out& o) {
            constexpr Backend Bk = Back.value;
            auto ws = q.workspace(sygst_buffer_size<Bk, T>(q, o.A, o.B, 2, U));
            (void)sygst<Bk, T>(q, o.A, o.B, 2, U, ws.span());
        },
        [&](Out& o) { (void)sygst(q, o.A, o.B, {.itype = 2, .uplo = U}); },
        [&](Out& o) { (void)sygst(q, o.A, o.B); });
    this->compare("sygvd", S, M,
        [&](auto Back, Out& o) {
            constexpr Backend Bk = Back.value;
            auto ws = q.workspace(sygvd_buffer_size<Bk, T>(q, o.A, o.B, o.W.to_span(), 2, JobType::NoEigenVectors, U));
            (void)sygvd<Bk, T>(q, o.A, o.B, o.W.to_span(), 2, JobType::NoEigenVectors, U, ws.span(), o.info.to_span());
        },
        [&](Out& o) {
            (void)sygvd(q, o.A, o.B, o.W.to_span(),
                        {.itype = 2, .jobz = JobType::NoEigenVectors, .uplo = U, .info = o.info.to_span()});
        },
        [&](Out& o) { (void)sygvd(q, o.A, o.B, o.W.to_span()); });
    const auto fn = SyfnFunction<Real<T>>::inv_sqrt();
    this->compare("syfn", S, G,
        [&](auto Back, Out& o) {
            constexpr Backend Bk = Back.value;
            auto ws = q.workspace(syfn_buffer_size<Bk, T>(q, o.A, o.B, fn, U));
            (void)syfn<Bk, T>(q, o.A, o.B, fn, U, ws.span(), o.info.to_span());
        },
        [&](Out& o) { (void)syfn(q, o.A, o.B, fn, {.uplo = U, .info = o.info.to_span()}); },
        [&](Out& o) { (void)syfn(q, o.A, o.B, fn); });
    SyevxParams<T> params;
    params.method = SyevxAlgorithm::Direct;
    params.find_largest = true;
    for (bool vectors : {false, true}) {
        const JobType jobz = vectors ? JobType::EigenVectors : JobType::NoEigenVectors;
        const auto V = [&](Out& o) { return vectors ? MV<T>(o.B)(Slice(), Slice(0, neigs)) : MV<T>(); };
        this->compare(vectors ? "syevx with vectors" : "syevx", S, G,
            [&](auto Back, Out& o) {
                constexpr Backend Bk = Back.value;
                auto ws = q.workspace(syevx_buffer_size<Bk>(q, MV<T>(o.A), o.W.to_span(), neigs, jobz, V(o), params));
                (void)syevx<Bk>(q, MV<T>(o.A), o.W.to_span(), neigs, ws.span(), jobz, V(o), params, o.info.to_span());
            },
            [&](Out& o) {
                const SyevxOptions<T> opts{.params = params, .info = o.info.to_span()};
                if (vectors) (void)syevx(q, o.A, o.W.to_span(), neigs, V(o), opts);
                else (void)syevx(q, o.A, o.W.to_span(), neigs, opts);
            },
            [&](Out& o) {
                if (vectors) (void)syevx(q, o.A, o.W.to_span(), neigs, V(o));
                else (void)syevx(q, o.A, o.W.to_span(), neigs);
            });
    }
}

// Omitting a BLAS call's options is the same as passing an empty struct.
TYPED_TEST(ShortCalls, BlasOptionsCanBeOmitted) {
    using T = TypeParam;
    Queue& q = this->q;
    constexpr int n = TestFixture::n;
    const auto A = this->spd(1), B = this->general(n, 2);
    const auto check = [&](const char* what, auto omitted, auto empty) {
        auto C1 = this->general(n, 3), C2 = C1.clone();
        omitted(C1);
        empty(C2);
        q.wait();
        EXPECT_EQ(std::memcmp(C1.data().data(), C2.data().data(), C1.data().size() * sizeof(T)), 0) << what;
        bool wrote = false;
        const auto before = this->general(n, 3);
        for (int b = 0; b < this->batch; ++b) wrote = wrote || C1(n - 1, 0, b) != before(n - 1, 0, b);
        EXPECT_TRUE(wrote) << what << " left C as it was";
    };
    check("gemm", [&](auto& C) { (void)gemm(q, A, B, C); }, [&](auto& C) { (void)gemm(q, A, B, C, GemmOptions<T>{}); });
    check("symm", [&](auto& C) { (void)symm(q, A, B, C); }, [&](auto& C) { (void)symm(q, A, B, C, SymmOptions<T>{}); });
    check("hemm", [&](auto& C) { (void)hemm(q, A, B, C); }, [&](auto& C) { (void)hemm(q, A, B, C, HemmOptions<T>{}); });
    check("syrk", [&](auto& C) { (void)syrk(q, B, C); }, [&](auto& C) { (void)syrk(q, B, C, SyrkOptions<T>{}); });
    check("herk", [&](auto& C) { (void)herk(q, B, C); }, [&](auto& C) { (void)herk(q, B, C, HerkOptions<T>{}); });
    // Without a vendor library, complex syr2k has no kernel on some devices (Metal); both spellings say so.
    bool routed = true;
    try {
        auto C = this->general(n, 3);
        (void)syr2k(q, A, B, C, Syr2kOptions<T>{});
    } catch (const batchlas::NoRouteError&) {
        routed = false;
        auto C = this->general(n, 3);
        EXPECT_TRUE(ComplexScalar<T>) << "real syr2k has a native kernel";
        EXPECT_THROW((void)syr2k(q, A, B, C), batchlas::NoRouteError);
    }
    if (routed) check("syr2k", [&](auto& C) { (void)syr2k(q, A, B, C); }, [&](auto& C) { (void)syr2k(q, A, B, C, Syr2kOptions<T>{}); });
    check("her2k", [&](auto& C) { (void)her2k(q, A, B, C); }, [&](auto& C) { (void)her2k(q, A, B, C, Her2kOptions<T>{}); });
    check("trmm", [&](auto& C) { (void)trmm(q, A, B, C); }, [&](auto& C) { (void)trmm(q, A, B, C, TrmmOptions<T>{}); });
    check("trsm", [&](auto& C) { (void)trsm(q, A, C); }, [&](auto& C) { (void)trsm(q, A, C, TrsmOptions<T>{}); });
}

// spmm's short call, options included, against the dense product.
TYPED_TEST(ShortCalls, SpmmMatchesTheDenseProduct) {
    using T = TypeParam;
    Queue& q = this->q;
    constexpr int n = TestFixture::n, batch = TestFixture::batch;
    const auto D = Matrix<T>::TriDiagToeplitz(n, T(3), T(-1), T(2), batch);
    const auto S = D.template convert_to<MatrixFormat::CSR>();
    const auto B = this->general(this->nrhs, 4);
    for (const bool defaults : {true, false}) {
        auto C = this->general(this->nrhs, 5);
        const auto C0 = C.clone();
        const T alpha = defaults ? T(1) : T(2), beta = defaults ? T(0) : T(-3);
        if (defaults) (void)spmm(q, S, B, C);
        else (void)spmm(q, S, B, C, {.alpha = alpha, .beta = beta, .transA = Transpose::Trans});
        q.wait();
        EXPECT_VERIFY(T, verify::Check::blas, n,
                      MV<T>::gemm_backward_error(q, D, defaults ? Transpose::NoTrans : Transpose::Trans, B,
                                                 Transpose::NoTrans, C0, C, alpha, beta, C.all_items()));
    }
    Matrix<T> wrong(n + 1, this->nrhs, batch);
    EXPECT_THROW((void)spmm(q, S, B, wrong), batchlas::invalid_argument);
}

// On real operands the Hermitian names run the symmetric op, ConjTrans meaning Trans.
TEST(OptionsApi, RealHermitianNamesRunTheSymmetricOp) {
    Queue q;
    constexpr int n = 11, k = 6, batch = 3;
    Matrix<float> A(n, k, batch), At(k, n, batch), B(n, k, batch), S(n, n, batch), C0(n, n, batch), D0(n, k, batch);
    unsigned seed = 1;
    for (auto* M : {&A, &At, &B, &C0, &D0}) (void)M->fill_random(q, false, seed++);
    (void)S.fill_random(q, true, seed);
    q.wait();
    const auto same = [&](const char* what, const Matrix<float>& init, auto hermitian, auto symmetric) {
        auto got = init.clone(), want = init.clone();
        hermitian(got);
        symmetric(want);
        q.wait();
        EXPECT_EQ(std::memcmp(got.data().data(), want.data().data(), got.data().size() * sizeof(float)), 0) << what;
        EXPECT_NE(std::memcmp(got.data().data(), init.data().data(), got.data().size() * sizeof(float)), 0)
            << what << " did nothing";
    };
    same("herk N", C0, [&](auto& C) { (void)herk(q, A, C, {.alpha = 2.0, .beta = -1.0, .uplo = Uplo::Upper}); },
         [&](auto& C) { (void)syrk(q, A, C, {.alpha = 2.0, .beta = -1.0, .uplo = Uplo::Upper}); });
    same("herk C", C0, [&](auto& C) { (void)herk(q, At, C, {.trans = Transpose::ConjTrans}); },
         [&](auto& C) { (void)syrk(q, At, C, {.trans = Transpose::Trans}); });
    same("her2k", C0, [&](auto& C) { (void)her2k(q, A, B, C, {.alpha = 2.0, .beta = 0.5}); },
         [&](auto& C) { (void)syr2k(q, A, B, C, {.alpha = 2.0, .beta = 0.5}); });
    same("hemm", D0, [&](auto& C) { (void)hemm(q, S, B, C, {.alpha = 2.0, .beta = 0.5, .uplo = Uplo::Upper}); },
         [&](auto& C) { (void)symm(q, S, B, C, {.alpha = 2.0, .beta = 0.5, .uplo = Uplo::Upper}); });
}

// n = 0 is a no-op in every operation on square problems, and a requested info reads 0. With
// n > 0 and no right-hand side, the factoring solvers still factor.
TYPED_TEST(ShortCalls, EmptyProblemsAreNoOps) {
    using T = TypeParam;
    Queue& q = this->q;
    constexpr int batch = TestFixture::batch, n = TestFixture::n;
    Matrix<T> A(0, 0, batch), B(0, 2, batch), F(0, 0, batch);
    UnifiedVector<int64_t> piv(batch, -7);
    UnifiedVector<Real<T>> W(batch, Real<T>(-7));
    UnifiedVector<T> tau(batch, T(-7));
    const auto run = [&](const char* what, bool has_info, auto call) {
        UnifiedVector<int32_t> info(batch, 7);
        try {
            call(info.to_span());
            q.wait();
        } catch (const std::exception& e) {
            ADD_FAILURE() << what << ": " << e.what();
        }
        if (has_info)
            for (int b = 0; b < batch; ++b) EXPECT_EQ(info[b], 0) << what << ", item " << b;
    };
    run("gemm", false, [&](auto) { (void)gemm(q, A, B, B.clone()); });
    run("trsm", false, [&](auto) { (void)trsm(q, A, B); });
    run("trmm", false, [&](auto) { (void)trmm(q, A, B, B.clone()); });
    run("symm", false, [&](auto) { (void)symm(q, A, B, B.clone()); });
    run("hemm", false, [&](auto) { (void)hemm(q, A, B, B.clone()); });
    run("syrk", false, [&](auto) { (void)syrk(q, B, A); });
    run("herk", false, [&](auto) { (void)herk(q, B, A); });
    run("syr2k", false, [&](auto) { (void)syr2k(q, B, B, A); });
    run("her2k", false, [&](auto) { (void)her2k(q, B, B, A); });
    run("potrf", true, [&](auto i) { (void)potrf(q, A, {.info = i}); });
    run("potrs", false, [&](auto) { (void)potrs(q, A, B); });
    run("posv", true, [&](auto i) { (void)posv(q, A, B, {.info = i}); });
    run("potri", true, [&](auto i) { (void)potri(q, A, {.info = i}); });
    run("getrf", true, [&](auto i) { (void)getrf(q, A, piv.to_span(), i); });
    run("getrs", false, [&](auto) { (void)getrs(q, A, B, piv.to_span()); });
    run("getri", false, [&](auto) { (void)getri(q, A, F, piv.to_span()); });
    run("gesv", true, [&](auto i) { (void)gesv(q, A, B, piv.to_span(), {.info = i}); });
    run("inv", true, [&](auto i) { (void)inv(q, A, F, i); });
    run("sytrf", true, [&](auto i) { (void)sytrf(q, A, piv.to_span(), {.info = i}); });
    run("sytrs", false, [&](auto) { (void)sytrs(q, A, B, piv.to_span()); });
    run("sysv", true, [&](auto i) { (void)sysv(q, A, B, piv.to_span(), {.info = i}); });
    run("geqrf", false, [&](auto) { (void)geqrf(q, A, tau.to_span()); });
    run("orgqr", false, [&](auto) { (void)orgqr(q, A, tau.to_span()); });
    run("ormqr", false, [&](auto) { (void)ormqr(q, A, B, tau.to_span()); });
    run("syev", true, [&](auto i) { (void)syev(q, A, W.to_span(), {.info = i}); });
    run("sygst", false, [&](auto) { (void)sygst(q, A, F); });
    run("sygvd", true, [&](auto i) { (void)sygvd(q, A, F, W.to_span(), {.info = i}); });
    run("syfn", true, [&](auto i) { (void)syfn(q, A, F, SyfnFunction<Real<T>>::sqrt(), {.info = i}); });
    run("syevx", true, [&](auto i) { (void)syevx(q, A, W.to_span(), 0, {.info = i}); });

    const auto S = this->spd(1), G = this->pivoted(2);
    Matrix<T> none(n, 0, batch);
    const auto same = [&](const char* what, const Matrix<T>& in, auto solve, auto factor) {
        auto got = in.clone(), want = in.clone();
        solve(got);
        factor(want);
        q.wait();
        EXPECT_EQ(std::memcmp(got.data().data(), want.data().data(), got.data().size() * sizeof(T)), 0) << what;
    };
    UnifiedVector<int64_t> p1(std::size_t(n) * batch), p2(std::size_t(n) * batch);
    same("gesv, nrhs = 0", G, [&](auto& M) { (void)gesv(q, M, none, p1.to_span()); },
         [&](auto& M) { (void)getrf(q, M, p2.to_span()); });
    EXPECT_EQ(std::memcmp(p1.data(), p2.data(), p1.size() * sizeof(int64_t)), 0) << "gesv, nrhs = 0: pivots";
    same("posv, nrhs = 0", S, [&](auto& M) { (void)posv(q, M, none); }, [&](auto& M) { (void)potrf(q, M); });
}

// Caller input an operation cannot serve is an invalid_argument, never an internal_error.
TYPED_TEST(ShortCalls, HeterogeneousBatchesAreInvalidArguments) {
    using T = TypeParam;
    Queue& q = this->q;
    constexpr int batch = TestFixture::batch, n = TestFixture::n;
    auto S = this->spd(1), B = this->general(this->nrhs, 2);
    UnifiedVector<int> act(batch);
    for (int b = 0; b < batch; ++b) act[b] = n - b;
    const MV<T> het = MV<T>(S).with_active_dims(act.to_span(), act.to_span());
    UnifiedVector<int64_t> piv(std::size_t(n) * batch);
    const auto before = S.clone();
    EXPECT_THROW((void)gesv(q, het, B, piv.to_span()), batchlas::invalid_argument);
    EXPECT_THROW((void)posv(q, het, B), batchlas::invalid_argument);
    EXPECT_THROW((void)potrs(q, het, B), batchlas::invalid_argument);
    EXPECT_THROW((void)potri(q, het), batchlas::invalid_argument);
    EXPECT_THROW((void)sysv(q, het, B, piv.to_span()), batchlas::invalid_argument);
    q.wait();
    EXPECT_EQ(std::memcmp(S.data().data(), before.data().data(), S.data().size() * sizeof(T)), 0);
}
