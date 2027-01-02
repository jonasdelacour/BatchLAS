// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <batchlas/blas/linalg.hh>
#include <batchlas/util/env.hh>
#include <batchlas/util/sycl-device-queue.hh>

#include <complex>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <src/ops/syr2k/choice.hh>
#include <src/ops/syrk/choice.hh>
#include <src/select/select.hh>
#include <tests/test_utils.hh>

using namespace batchlas;

template <typename Real, Backend B>
struct SyrkConfig {
    using ScalarType = Real;
    static constexpr Backend BackendVal = B;
};

using SyrkTestTypes = typename test_utils::backend_types_filtered<SyrkConfig, false>::type;

template <typename Config>
class SyrkTest : public test_utils::BatchLASTest<Config> {};

TYPED_TEST_SUITE(SyrkTest, SyrkTestTypes);

// The `uplo` triangle of C against alpha op(A) op(A)^T + beta C0 in double, every item (Check::blas, k the
// inner dimension). The other triangle is not the answer; the poison tests check that it is left alone.
template <typename T, typename VA, typename VC0, typename VC>
void expect_syrk_matches(Queue& ctx, const VA& A, const VC0& C0, const VC& C, Uplo uplo, Transpose trans, T alpha, T beta, int k) {
    using MV = MatrixView<T, MatrixFormat::Dense>;
    EXPECT_VERIFY(T, batchlas::verify::Check::blas, k,
                  MV::gemm_backward_error(ctx, A, trans, A, trans == Transpose::NoTrans ? Transpose::Trans : Transpose::NoTrans, C0, C,
                                          MV::up(alpha), MV::up(beta), C.all_items(), uplo))
        << "trans=" << static_cast<int>(trans) << ", uplo=" << static_cast<int>(uplo);
}

TYPED_TEST(SyrkTest, MatchesGemmReference) {
    using T = typename TestFixture::ScalarType;
    using real_t = typename base_type<T>::type;
    constexpr Backend Ba = TestFixture::BackendType;

    const int n = 96;
    const int k = 64;
    const int batch = 3;
    const T alpha = T(0.9);
    const T beta = T(-0.35);

    for (auto transA : {Transpose::NoTrans, Transpose::Trans}) {
        for (auto uplo : {Uplo::Lower, Uplo::Upper}) {
            const int a_rows = transA == Transpose::NoTrans ? n : k;
            const int a_cols = transA == Transpose::NoTrans ? k : n;

            Matrix<T, MatrixFormat::Dense> A = Matrix<T, MatrixFormat::Dense>::Random(a_rows, a_cols, false, batch);
            Matrix<T, MatrixFormat::Dense> C0 = Matrix<T, MatrixFormat::Dense>::Random(n, n, false, batch);
            Matrix<T, MatrixFormat::Dense> C(n, n, batch);

            MatrixView<T, MatrixFormat::Dense>::copy(*(this->ctx), C, C0).wait();

            syrk(*(this->ctx),
                     A,
                     C,
                     {.alpha = alpha, .beta = beta, .uplo = uplo, .trans = transA}).wait();

            expect_syrk_matches(*(this->ctx), A, C0, C, uplo, transA, alpha, beta, k);
        }
    }
}

// MatchesGemmReference above pins one shape, n = 96, which reaches exactly one
// of the narrow kernel's three tile widths. The other two -- and the wider
// range ortho actually asks for, where k is the block size and n is tens of
// vectors -- went unexercised, so the band-split bug that broke n = 96 could
// equally have hidden at n = 32 or 64 with nothing to catch it. Each n here
// selects a different instantiation: 32 and 24 the 32-wide tile, 64 and 48 the
// 64-wide one, 128 and 96 the 128-wide one, with the odd sizes checking the
// masking of a tile the matrix does not fill.
TYPED_TEST(SyrkTest, NarrowShapesMatchGemmReference) {
    using T = typename TestFixture::ScalarType;
    using real_t = typename base_type<T>::type;

    const int k = 200;   // deliberately not a multiple of the k chunk
    const int batch = 3;
    const T alpha = T(0.9);
    const T beta = T(-0.35);

    for (int n : {24, 32, 48, 64, 96, 128}) {
        for (auto transA : {Transpose::NoTrans, Transpose::Trans}) {
            for (auto uplo : {Uplo::Lower, Uplo::Upper}) {
                const int a_rows = transA == Transpose::NoTrans ? n : k;
                const int a_cols = transA == Transpose::NoTrans ? k : n;

                Matrix<T, MatrixFormat::Dense> A =
                    Matrix<T, MatrixFormat::Dense>::Random(a_rows, a_cols, false, batch);
                Matrix<T, MatrixFormat::Dense> C0 =
                    Matrix<T, MatrixFormat::Dense>::Random(n, n, false, batch);
                Matrix<T, MatrixFormat::Dense> C(n, n, batch);

                MatrixView<T, MatrixFormat::Dense>::copy(*(this->ctx), C, C0).wait();

                syrk(*(this->ctx), A, C,
                     {.alpha = alpha, .beta = beta, .uplo = uplo, .trans = transA}).wait();

                SCOPED_TRACE(::testing::Message() << "n=" << n);
                expect_syrk_matches(*(this->ctx), A, C0, C, uplo, transA, alpha, beta, k);
            }
        }
    }
}

// The poison tests further down are CUDA-only: they force a route with
// BATCHLAS_SYRK_ROUTE and skip without a GPU, so no *backend* other than CUDA
// has ever had "syrk leaves the other triangle alone" checked. This one is typed
// over every backend the build has. It is the contract SyrkOptions::uplo names,
// and it is exactly what the generic gemm fallback in the deleted src/extensions/syrk.cc got
// wrong: it aimed one gemm at C, which writes both triangles, with `uplo` an
// unnamed parameter. That fallback is instantiated for Backend::MKL only, so
// this test cannot fail in a build without MKL.
TYPED_TEST(SyrkTest, LeavesTheOtherTriangleUntouched) {
    using T = typename TestFixture::ScalarType;

    const int n = 48;
    const int k = 32;
    const int batch = 3;
    const T alpha = T(0.9);
    const T poison = T(-12345);

    for (auto transA : {Transpose::NoTrans, Transpose::Trans}) {
        for (auto uplo : {Uplo::Lower, Uplo::Upper}) {
            for (auto beta : {T(0), T(0.5)}) {
                const int a_rows = transA == Transpose::NoTrans ? n : k;
                const int a_cols = transA == Transpose::NoTrans ? k : n;

                auto A = Matrix<T, MatrixFormat::Dense>::Random(a_rows, a_cols, false, batch);
                Matrix<T, MatrixFormat::Dense> C(n, n, batch);
                for (int b = 0; b < batch; ++b)
                    for (int j = 0; j < n; ++j)
                        for (int i = 0; i < n; ++i) {
                            const bool referenced =
                                uplo == Uplo::Upper ? (i <= j) : (i >= j);
                            C(i, j, b) = referenced ? T(0.25) * T(i + j) : poison;
                        }

                syrk(*(this->ctx), A, C,
                     {.alpha = alpha, .beta = beta, .uplo = uplo, .trans = transA}).wait();

                for (int b = 0; b < batch; ++b)
                    for (int j = 0; j < n; ++j)
                        for (int i = 0; i < n; ++i) {
                            const bool referenced =
                                uplo == Uplo::Upper ? (i <= j) : (i >= j);
                            if (referenced) continue;
                            ASSERT_EQ(C(i, j, b), poison)
                                << "the half syrk was not given was written: "
                                << "trans=" << static_cast<int>(transA)
                                << ", uplo=" << static_cast<int>(uplo)
                                << ", batch=" << b << ", row=" << i << ", col=" << j;
                        }
            }
        }
    }
}

#if BATCHLAS_HAS_CUDA_BACKEND || BATCHLAS_HAS_SYCL_BACKEND
namespace {

// syrk names one triangle of C, and BLAS forbids the other one from being
// written. Building C symmetric and comparing against gemm cannot see that:
// both halves then hold the same numbers, so a route that computes and stores
// the whole n x n passes anyway. Poisoning the unreferenced half with values
// nothing in the problem could produce makes the difference observable, and
// the values are distinct per element so that writing the transposed position
// is caught too, not merely writing something.
float syrk_poison_value(int row, int col, int batch, int n) {
    return -static_cast<float>(1 + row + n * col + n * n * batch);
}

void poison_unreferenced_triangle(Matrix<float, MatrixFormat::Dense>& C, Uplo uplo) {
    const int n = C.rows();
    for (int b = 0; b < C.batch_size(); ++b) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const bool referenced = uplo == Uplo::Lower ? i >= j : i <= j;
                if (!referenced) {
                    C(i, j, b) = syrk_poison_value(i, j, b, n);
                }
            }
        }
    }
}

void expect_triangle_respected(Queue& ctx,
                               Matrix<float, MatrixFormat::Dense>& A,
                               Matrix<float, MatrixFormat::Dense>& C,
                               Matrix<float, MatrixFormat::Dense>& C0,
                               Uplo uplo,
                               Transpose transA,
                               float alpha,
                               float beta,
                               int k) {
    expect_syrk_matches<float>(ctx, A, C0, C, uplo, transA, alpha, beta, k);
    const int n = C.rows();
    for (int b = 0; b < C.batch_size(); ++b) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const bool referenced = uplo == Uplo::Lower ? i >= j : i <= j;
                if (!referenced) {
                    ASSERT_EQ(C(i, j, b), syrk_poison_value(i, j, b, n))
                        << "wrote outside the requested triangle: n=" << n
                        << ", trans=" << static_cast<int>(transA)
                        << ", uplo=" << static_cast<int>(uplo)
                        << ", batch=" << b << ", row=" << i << ", col=" << j;
                }
            }
        }
    }
}

}  // namespace

TEST(SyrkCudaCustomTest, TriangularTilesLeaveTheOtherHalfUntouched) {
    Queue ctx;
    if (ctx.device().type != DeviceType::GPU) {
        GTEST_SKIP() << "CUDA custom syrk test requires a GPU device";
    }

    struct Shape {
        int n;
        int k;
        int batch;
    };

    // 256x64 is whole 128 tiles with a k the 8-deep staging fills exactly, so
    // it takes the unpredicated path; 200x53 breaks both and takes the
    // predicated one, with a partial tile on the diagonal. 384x8 is the
    // shallowest k that runs, and wide enough to have a tile that is neither on
    // the diagonal nor next to it.
    const Shape shapes[] = {{256, 64, 8}, {200, 53, 5}, {384, 8, 3}};
    const float alpha = 0.9f;
    const float beta = -0.35f;

    for (const auto& shape : shapes) {
        for (auto transA : {Transpose::NoTrans, Transpose::Trans}) {
            const int a_rows = transA == Transpose::NoTrans ? shape.n : shape.k;
            const int a_cols = transA == Transpose::NoTrans ? shape.k : shape.n;
            Matrix<float, MatrixFormat::Dense> A =
                Matrix<float, MatrixFormat::Dense>::Random(a_rows, a_cols, false, shape.batch, 17);

            for (auto uplo : {Uplo::Lower, Uplo::Upper}) {
                Matrix<float, MatrixFormat::Dense> C0 =
                    Matrix<float, MatrixFormat::Dense>::Random(shape.n, shape.n, false, shape.batch, 23);
                poison_unreferenced_triangle(C0, uplo);
                auto C_custom = C0.clone();

                {
                    ScopedEnvVar force_route("BATCHLAS_SYRK_ROUTE", "triangular");
                    syrk(ctx,
                         A,
                         C_custom,
                         {.alpha = alpha, .beta = beta, .uplo = uplo, .trans = transA}).wait();
                }

                expect_triangle_respected(ctx, A, C_custom, C0, uplo, transA, alpha, beta, shape.k);
            }
        }
    }
}

TEST(SyrkCudaCustomTest, AutoAndNativeRoutesLeaveTheOtherHalfUntouched) {
    Queue ctx;
    if (ctx.device().type != DeviceType::GPU) {
        GTEST_SKIP() << "CUDA custom syrk test requires a GPU device";
    }

    struct Shape {
        int n;
        int k;
        int batch;
    };

    // What this guards is the routing, not any one kernel: whichever route a
    // shape picks, the unreferenced half of C belongs to the caller. The
    // shapes are a tall one, two squareish ones and two small enough for gram.
    const Shape shapes[] = {{512, 64, 32}, {512, 512, 4}, {256, 256, 8},
                            {128, 128, 2}, {96, 96, 1}};
    const float alpha = 1.25f;
    const float beta = 0.5f;

    for (const auto& shape : shapes) {
        Matrix<float, MatrixFormat::Dense> A = Matrix<float, MatrixFormat::Dense>::Random(
            shape.n, shape.k, false, shape.batch, 41);

        for (auto uplo : {Uplo::Lower, Uplo::Upper}) {
            Matrix<float, MatrixFormat::Dense> C0 =
                Matrix<float, MatrixFormat::Dense>::Random(shape.n, shape.n, false, shape.batch, 43);
            poison_unreferenced_triangle(C0, uplo);
            auto C_auto = C0.clone();
            auto C_native = C0.clone();

            syrk(ctx,
                 A,
                 C_auto,
                 {.alpha = alpha, .beta = beta, .uplo = uplo, .trans = Transpose::NoTrans}).wait();
            {
                // `native` is a tile kernel, never the both-triangles GEMM it used to reach.
                ScopedEnvVar native_route("BATCHLAS_SYRK_ROUTE", "native");
                syrk(ctx,
                     A,
                     C_native,
                     {.alpha = alpha, .beta = beta, .uplo = uplo, .trans = Transpose::NoTrans}).wait();
            }

            expect_triangle_respected(ctx, A, C_auto, C0, uplo, Transpose::NoTrans, alpha, beta, shape.k);
            expect_triangle_respected(ctx, A, C_native, C0, uplo, Transpose::NoTrans, alpha, beta, shape.k);
        }
    }
}

#endif

// The fold of a complex syrk and syr2k is symmetric: no conjugate anywhere, a complex beta, a diagonal
// that keeps its imaginary part. syr2k's reference is the one product [A B] [B A]^T.
template <typename T>
class SyrkFold : public ::testing::Test {};
#if BATCHLAS_HAS_DEVICE_FP64
using SyrkFoldTypes = ::testing::Types<std::complex<float>, std::complex<double>>;
#else
using SyrkFoldTypes = ::testing::Types<std::complex<float>>;
#endif
TYPED_TEST_SUITE(SyrkFold, SyrkFoldTypes);

TYPED_TEST(SyrkFold, ComplexFoldIsSymmetricNotHermitian) {
    using T = TypeParam;
    using M = Matrix<T, MatrixFormat::Dense>;
    using MV = MatrixView<T, MatrixFormat::Dense>;
    Queue ctx;
    if (ctx.device().type != DeviceType::GPU) GTEST_SKIP() << "fold is a GPU family";
    const int n = 70, k = 19, batch = 3;
    const T alpha(0.75, -0.5), beta(-0.25, 0.5);
    for (auto trans : {Transpose::NoTrans, Transpose::Trans})
        for (auto uplo : {Uplo::Lower, Uplo::Upper}) {
            const bool nt = trans == Transpose::NoTrans;
            const auto other = nt ? Transpose::Trans : Transpose::NoTrans;
            // A and B are the two halves of AB; BA holds them swapped.
            const int rows = nt ? n : 2 * k, cols = nt ? 2 * k : n;
            M AB = M::Random(rows, cols, false, batch, 5), BA(rows, cols, batch);
            for (int b = 0; b < batch; ++b)
                for (int j = 0; j < cols; ++j)
                    for (int i = 0; i < rows; ++i)
                        BA(i, j, b) = nt ? AB(i, (j + k) % (2 * k), b) : AB((i + k) % (2 * k), j, b);
            const MV A(AB.data().data(), nt ? n : k, nt ? k : n, AB.ld(), AB.stride(), batch);
            const MV B(BA.data().data(), nt ? n : k, nt ? k : n, BA.ld(), BA.stride(), batch);
            const M C0 = M::Random(n, n, false, batch, 9);
            auto C1 = C0.clone(), C2 = C0.clone();
            {
                const select::ScopedPin<ops::syrk::SyrkChoice> p1("syrk", ops::syrk::Fold{});
                const select::ScopedPin<ops::syr2k::Syr2kChoice> p2("syr2k", ops::syr2k::Fold{});
                syrk(ctx, A, C1, {.alpha = alpha, .beta = beta, .uplo = uplo, .trans = trans}).wait();
                syr2k(ctx, A, B, C2, {.alpha = alpha, .beta = beta, .uplo = uplo, .trans = trans}).wait();
            }
            expect_syrk_matches(ctx, A, C0, C1, uplo, trans, alpha, beta, k);
            EXPECT_VERIFY(T, batchlas::verify::Check::blas, 2 * k,
                          MV::gemm_backward_error(ctx, AB, trans, BA, other, C0, C2, MV::up(alpha), MV::up(beta),
                                                  C2.all_items(), uplo))
                << "syr2k trans=" << static_cast<int>(trans) << ", uplo=" << static_cast<int>(uplo);
        }
}
