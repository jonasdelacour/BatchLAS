// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>
#include <complex>
#include <cstdint>
#include <batchlas/blas/linalg.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/util/sycl-vector.hh>
#include <batchlas/backend_config.h>
#include <tests/test_utils.hh>

using namespace batchlas;

#if BATCHLAS_HAS_GPU_BACKEND
TEST(InverseTest, InverseIdentityCheck) {
    Queue ctx(Device::default_device());

    Matrix<float, MatrixFormat::Dense> A = Matrix<float, MatrixFormat::Dense>::Random(40, 40, false, 2);
    const Matrix<float, MatrixFormat::Dense> A0 = A;

    Matrix<float, MatrixFormat::Dense> Ainverse(40, 40, 2);
    UnifiedVector<std::byte> ws(inv_buffer_size(ctx, A));
    (void)inv(ctx, A, Ainverse, ws);
    ctx.wait();

    // ||A X - I||_F / (||A||_F ||X||_F): an empty B0 is the identity.
    using MV = MatrixView<float, MatrixFormat::Dense>;
    EXPECT_VERIFY(float, verify::Check::solve, 40,
                  MV::solve_residual(ctx, A0, Ainverse, MV(nullptr, 0, 0, 1), A0.all_items()));
}
#endif // BATCHLAS_HAS_GPU_BACKEND

template <typename T>
class InverseInfo : public ::testing::Test {};
using InfoScalars = ::testing::Types<float, std::complex<float>>;
TYPED_TEST_SUITE(InverseInfo, InfoScalars);

// Item 1 has a zero third column, so U_33 is exactly zero; items 0 and 2 are 2 I.
TYPED_TEST(InverseInfo, SingularItemIsReportedAndOthersInvert) {
    using T = TypeParam;
    Queue ctx(Device::default_device());
    const int n = 6, batch = 3;
    Matrix<T, MatrixFormat::Dense> A(n, n, batch), Ainv(n, n, batch);
    for (int b = 0; b < batch; ++b)
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) A(i, j, b) = i == j && !(b == 1 && j == 2) ? T(2) : T(0);
    UnifiedVector<std::byte> ws(inv_buffer_size(ctx, A));
    UnifiedVector<int32_t> info(batch, -77);
    inv(ctx, A, Ainv, ws.to_span(), info.to_span()).wait();
    EXPECT_EQ(info[0], 0);
    EXPECT_EQ(info[1], 3);
    EXPECT_EQ(info[2], 0);
    for (int b : {0, 2})
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) EXPECT_EQ(Ainv(i, j, b), i == j ? T(0.5) : T(0)) << b << " " << i << " " << j;
    EXPECT_THROW((void)inv(ctx, A, Ainv, ws.to_span(), info.to_span().subspan(0, 2)), batchlas::invalid_argument);

    // The short call reports the same statuses.
    UnifiedVector<int32_t> leased(batch, -77);
    inv(ctx, A, Ainv, leased.to_span()).wait();
    for (int b = 0; b < batch; ++b) EXPECT_EQ(leased[b], info[b]) << b;
}

// getrf and getri take their order from the rows: a tall A was read past its columns.
TYPED_TEST(InverseInfo, NonSquareIsRejected) {
    using T = TypeParam;
    Queue ctx(Device::default_device());
    Matrix<T, MatrixFormat::Dense> tall(6, 4, 2), wide(4, 6, 2);
    UnifiedVector<std::byte> ws(1 << 16);
    for (const auto* A : {&tall, &wide}) {
        EXPECT_THROW((void)inv_buffer_size(ctx, *A), batchlas::invalid_argument);
        EXPECT_THROW((void)inv(ctx, *A), batchlas::invalid_argument);
        EXPECT_THROW((void)inv(ctx, *A, *A, ws.to_span()), batchlas::invalid_argument);
    }
}

// Sizes only, on null views: n * batch passes 2^31 pivots. Every term is linear in the batch, so an
// overflow shows against a multiple of the size at a small one. `fixed` covers the padding that does not
// grow with the batch (93 KB on Metal, 174 KB on CUDA, counted 64 times); a wrapped 32-bit count is short by
// at least 4 GiB.
TEST(InverseTest, BufferSizeAtLargeBatch) {
    Queue ctx(Device::default_device());
    const int n = 64;
    constexpr std::size_t fixed = std::size_t(1) << 30;
    auto bytes = [&](int batch) {
        return inv_buffer_size(ctx, MatrixView<float, MatrixFormat::Dense>(nullptr, n, n, n, n * n, batch));
    };
    EXPECT_GE(bytes(1 << 26) + fixed, 64 * bytes(1 << 20));
}
