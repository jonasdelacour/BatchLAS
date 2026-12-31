// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>
#include <batchlas/blas/linalg.hh>
#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/backend_config.h>
#include <tests/test_utils.hh>
#include <src/ops/potrf/choice.hh>
#include <batchlas/verify/tolerance.hh>
#include <complex>
#include <vector>
#include <algorithm>

using namespace batchlas;

std::string get_test_name(Transpose trans, OrthoAlgorithm algo);
std::string get_against_m_test_name(Transpose transA, Transpose transM, OrthoAlgorithm algo);

template <typename Scalar, Backend B>
struct OrthoConfig {
    using ScalarType = Scalar;
    static constexpr Backend BackendVal = B;
};

using OrthoTestTypes = typename test_utils::backend_types<OrthoConfig>::type;

template <typename Config>
class OrthoTest : public test_utils::BatchLASTest<Config> {
protected:
    using ScalarType = typename Config::ScalarType;
    using MV = MatrixView<ScalarType, MatrixFormat::Dense>;
    static constexpr Backend BackendType = Config::BackendVal;

    // The vectors of Q (its columns for NoTrans, its rows for Trans) as the columns of a host
    // dim x count batch, conjugated for rows, so one orthogonality call checks either orientation.
    static std::vector<ScalarType> vectors_of(const MatrixView<ScalarType, MatrixFormat::Dense>& Q, Transpose transQ, int& dim, int& count) {
        dim = transQ == Transpose::NoTrans ? Q.rows() : Q.cols();
        count = transQ == Transpose::NoTrans ? Q.cols() : Q.rows();
        std::vector<ScalarType> out(static_cast<size_t>(dim) * count * Q.batch_size());
        for (int b = 0; b < Q.batch_size(); ++b)
            for (int v = 0; v < count; ++v)
                for (int i = 0; i < dim; ++i)
                    out[(static_cast<size_t>(b) * count + v) * dim + i] =
                        transQ == Transpose::NoTrans ? Q(i, v, b) : MV::conj(Q(v, i, b));
        return out;
    }

    // ||Q^H Q - I||_F over every item on the host, judged at @p kind with n = the vector length.
    void check_orthonormality(const MatrixView<ScalarType, MatrixFormat::Dense>& Q, Transpose transQ, verify::Check kind) {
        int dim = 0, count = 0;
        const auto q = vectors_of(Q, transQ, dim, count);
        const MV V(const_cast<ScalarType*>(q.data()), dim, count, dim, dim * count, Q.batch_size());
        EXPECT_VERIFY(ScalarType, kind, dim, MV::orthogonality(*this->ctx, V, V.all_items()));
    }

    // A orthonormal and orthogonal to the orthonormal basis M: the columns of [M A] are orthonormal,
    // so its Gram matrix holds M^H A in the off-diagonal block.
    void check_orthogonality_to_M(const MatrixView<ScalarType, MatrixFormat::Dense>& A, const MatrixView<ScalarType, MatrixFormat::Dense>& M,
                                  Transpose transA, Transpose transM, verify::Check kind) {
        int dim = 0, na = 0, dm = 0, nm = 0;
        const auto a = vectors_of(A, transA, dim, na);
        const auto m = vectors_of(M, transM, dm, nm);
        ASSERT_EQ(dim, dm);
        const int batch = A.batch_size(), cols = nm + na;
        std::vector<ScalarType> ma(static_cast<size_t>(dim) * cols * batch);
        for (int b = 0; b < batch; ++b) {
            std::copy_n(m.begin() + static_cast<std::ptrdiff_t>(b) * dim * nm, dim * nm, ma.begin() + static_cast<std::ptrdiff_t>(b) * dim * cols);
            std::copy_n(a.begin() + static_cast<std::ptrdiff_t>(b) * dim * na, dim * na, ma.begin() + static_cast<std::ptrdiff_t>(b) * dim * cols + dim * nm);
        }
        const MV V(ma.data(), dim, cols, dim, dim * cols, batch);
        EXPECT_VERIFY(ScalarType, kind, dim, MV::orthogonality(*this->ctx, V, V.all_items()));
    }
};

// Every algorithm orthogonalizes the input columns directly (reflectors, Cholesky QR, Gram-Schmidt
// or the Gram matrix's eigenbasis, twice where it has a second pass): Householder-grade orthogonality,
// measured c <= 6 at n = 10, 12 (verification.md).
constexpr verify::Check kOrtho = verify::Check::orthogonality;

template <typename Config>
class OrthoMatrixTest : public OrthoTest<Config> {};

template <typename Config>
class OrthoAgainstMTest : public OrthoTest<Config> {};

TYPED_TEST_SUITE(OrthoMatrixTest, OrthoTestTypes);
TYPED_TEST_SUITE(OrthoAgainstMTest, OrthoTestTypes);

// Test implementations
TYPED_TEST(OrthoMatrixTest, OrthogonalizeMatrix) {
    using T = typename TestFixture::ScalarType;
    constexpr Backend BackendType = TestFixture::BackendType;

    const std::vector<Transpose> transposes = {Transpose::NoTrans, test_utils::is_complex<T>() ? Transpose::ConjTrans : Transpose::Trans};
    std::vector<OrthoAlgorithm> algos = {
        OrthoAlgorithm::Chol2,
        OrthoAlgorithm::ShiftChol3,
        OrthoAlgorithm::CGS2,
        OrthoAlgorithm::SVQB,
        OrthoAlgorithm::SVQB2,
        OrthoAlgorithm::Householder
    };
    if constexpr (BackendType == Backend::NETLIB) {
        algos.erase(std::remove(algos.begin(), algos.end(), OrthoAlgorithm::Chol2), algos.end());
        algos.erase(std::remove(algos.begin(), algos.end(), OrthoAlgorithm::ShiftChol3), algos.end());
    }
    if constexpr (std::is_same_v<T, std::complex<double>>) {
        algos.erase(std::remove(algos.begin(), algos.end(), OrthoAlgorithm::Householder), algos.end());
    }

    for (auto transA : transposes) {
        for (auto algo : algos) {
            SCOPED_TRACE(test_utils::backend_to_string(BackendType));
            SCOPED_TRACE(get_test_name(transA, algo));

            const int m = 10, k = 5, batch_size = 2;
            int rows = (transA == Transpose::NoTrans) ? m : k;
            int cols = (transA == Transpose::NoTrans) ? k : m;

            Matrix<T, MatrixFormat::Dense> A = Matrix<T, MatrixFormat::Dense>::Random(rows, cols, false, batch_size);

            size_t buffer_size = ortho_buffer_size(*(this->ctx), A, transA, algo);
            UnifiedVector<std::byte> workspace(buffer_size);

            (void)ortho(*(this->ctx), A, transA, workspace.to_span(), algo);
            this->ctx->wait();

            this->check_orthonormality(A, transA, kOrtho);
        }
    }
}

TYPED_TEST(OrthoAgainstMTest, OrthogonalizeMatrixAgainstM) {
    using T = typename TestFixture::ScalarType;
    constexpr Backend BackendType = TestFixture::BackendType;

    const std::vector<Transpose> transposes = {Transpose::NoTrans, test_utils::is_complex<T>() ? Transpose::ConjTrans : Transpose::Trans};
    std::vector<OrthoAlgorithm> algos = {
        OrthoAlgorithm::Chol2,
        OrthoAlgorithm::ShiftChol3,
        OrthoAlgorithm::CGS2,
        OrthoAlgorithm::SVQB,
        OrthoAlgorithm::SVQB2
    };
    if constexpr (BackendType == Backend::NETLIB) {
        algos.erase(std::remove(algos.begin(), algos.end(), OrthoAlgorithm::Chol2), algos.end());
        algos.erase(std::remove(algos.begin(), algos.end(), OrthoAlgorithm::ShiftChol3), algos.end());
    }

    for (auto transA : transposes) {
        for (auto transM : transposes) {
            for (auto algo : algos) {
                SCOPED_TRACE(test_utils::backend_to_string(BackendType));
                SCOPED_TRACE(get_against_m_test_name(transA, transM, algo));

                const int dim = 12, nA = 3, nM = 2, batch_size = 2;

                int A_rows = (transA == Transpose::NoTrans) ? dim : nA;
                int A_cols = (transA == Transpose::NoTrans) ? nA : dim;
                int M_rows = (transM == Transpose::NoTrans) ? dim : nM;
                int M_cols = (transM == Transpose::NoTrans) ? nM : dim;

                Matrix<T, MatrixFormat::Dense> A = Matrix<T, MatrixFormat::Dense>::Random(A_rows, A_cols, false, batch_size);
                Matrix<T, MatrixFormat::Dense> M = Matrix<T, MatrixFormat::Dense>::Random(M_rows, M_cols, false, batch_size);

                size_t ortho_M_buffer_size = ortho_buffer_size(*(this->ctx), M, transM, algo);
                UnifiedVector<std::byte> workspace_M_ortho(ortho_M_buffer_size);
                (void)ortho(*(this->ctx), M, transM, workspace_M_ortho.to_span(), algo);
                this->ctx->wait();

                this->check_orthonormality(M, transM, kOrtho);

                size_t buffer_size = ortho_buffer_size(*(this->ctx), A, M, transA, transM, algo);
                UnifiedVector<std::byte> workspace(buffer_size);
                const size_t iterations = 2;

                (void)ortho(*(this->ctx), A, M, transA, transM, workspace.to_span(), algo, iterations);
                this->ctx->wait();

                this->check_orthonormality(A, transA, kOrtho);
                this->check_orthogonality_to_M(A, M, transA, transM, kOrtho);
            }
        }
    }
}

// ShiftChol3 on a graded A (top k x k block Hermitian with condition 10^c, c = 4.5 float / 12
// double, so cond(A^H A) is past 1/eps) scaled by 2^-10: the shift must use the real epsilon (the
// complex one is 0) and ||A||^2 (||A|| over-shifts and leaves A's conditioning for the next pass). potrf is pinned to the vendor, which
// fails on an indefinite Gram matrix; the native tiny kernel survives an unshifted one.
TYPED_TEST(OrthoMatrixTest, ShiftChol3IllConditioned) {
    using T = typename TestFixture::ScalarType;
    using Real = typename base_type<T>::type;
    constexpr Backend BackendType = TestFixture::BackendType;
    if constexpr (BackendType == Backend::NETLIB) {
        GTEST_SKIP() << "ShiftChol3 is replaced by Householder on host devices";
    } else {
        const int m = 24, k = 8, batch_size = 32;
        const double log10_cond = std::is_same_v<Real, float> ? 4.5 : 12.0;
        select::ScopedPin<ops::potrf::PotrfChoice> pin("potrf", "vendor");
        Matrix<T, MatrixFormat::Dense> H(k, k, batch_size);
        H.fill_graded_hermitian(*this->ctx, log10_cond, 7u).wait();
        auto A = Matrix<T, MatrixFormat::Dense>::Zeros(m, k, batch_size);
        for (int b = 0; b < batch_size; ++b)
            for (int j = 0; j < k; ++j)
                for (int i = 0; i < k; ++i) A.view()(i, j, b) = H.view()(i, j, b) / Real(1024);
        UnifiedVector<std::byte> workspace(ortho_buffer_size(*(this->ctx), A, Transpose::NoTrans, OrthoAlgorithm::ShiftChol3));
        (void)ortho(*(this->ctx), A, Transpose::NoTrans, workspace.to_span(), OrthoAlgorithm::ShiftChol3);
        this->ctx->wait();
        this->check_orthonormality(A, Transpose::NoTrans, kOrtho);
    }
}

// CGS2 on a view with ld = m + 7: the normalisation must step columns by ld, and the padding rows
// (poisoned with 1e3) must be left alone.
TYPED_TEST(OrthoMatrixTest, Cgs2PaddedLd) {
    using T = typename TestFixture::ScalarType;
    constexpr Backend BackendType = TestFixture::BackendType;
    if constexpr (BackendType == Backend::NETLIB) {
        GTEST_SKIP() << "CGS2 is replaced by Householder on host devices";
    } else {
        const int m = 12, k = 5, ld = m + 7, batch_size = 3;
        auto buf = Matrix<T, MatrixFormat::Dense>::Random(ld, k, false, batch_size, 11u);
        for (int b = 0; b < batch_size; ++b)
            for (int j = 0; j < k; ++j)
                for (int i = m; i < ld; ++i) buf.view()(i, j, b) = T(1e3);
        const MatrixView<T, MatrixFormat::Dense> A(buf.data_ptr(), m, k, ld, ld * k, batch_size);
        UnifiedVector<std::byte> workspace(ortho_buffer_size(*(this->ctx), A, Transpose::NoTrans, OrthoAlgorithm::CGS2));
        (void)ortho(*(this->ctx), A, Transpose::NoTrans, workspace.to_span(), OrthoAlgorithm::CGS2);
        this->ctx->wait();
        Matrix<T, MatrixFormat::Dense> packed(m, k, batch_size);
        MatrixView<T, MatrixFormat::Dense>::copy(*(this->ctx), packed, A).wait();
        this->check_orthonormality(packed, Transpose::NoTrans, kOrtho);
        for (int b = 0; b < batch_size; ++b)
            for (int j = 0; j < k; ++j)
                for (int i = m; i < ld; ++i) ASSERT_EQ(buf.view()(i, j, b), T(1e3)) << "padding row " << i << " col " << j;
    }
}

// Sizes only, on null views: every element count here passes 2^31 (k * k * batch and nM * nA * batch).
TEST(OrthoBufferSize, LargeBatchDoesNotOverflow) {
    Queue ctx(Device::default_device());
    const int m = 1024, k = 256, batch = 32768;
    const MatrixView<float, MatrixFormat::Dense> A(nullptr, m, k, m, m * k, batch);
    const std::size_t gram = std::size_t(k) * k * batch * sizeof(float);
    for (OrthoAlgorithm algo : {OrthoAlgorithm::Chol2, OrthoAlgorithm::SVQB, OrthoAlgorithm::CGS2, OrthoAlgorithm::Householder}) {
        const std::size_t own = ortho_buffer_size(ctx, A, Transpose::NoTrans, algo);
        EXPECT_GE(own, gram);
        // A host queue runs Householder whatever the caller asked for, so it needs no output basis.
        if (algo == OrthoAlgorithm::SVQB && ctx.device().type == DeviceType::GPU)
            EXPECT_GE(own, gram + std::size_t(m) * k * batch * sizeof(float));
        EXPECT_GE(ortho_buffer_size(ctx, A, A, Transpose::NoTrans, Transpose::NoTrans, algo), own + gram);
    }
}

TEST(OrthoArguments, MoreVectorsThanTheirLengthThrow) {
    Queue ctx(Device::default_device());
    Matrix<float> wide(3, 5, 2), tall(5, 3, 2), other(4, 1, 2);
    UnifiedVector<std::byte> ws(1 << 20);
    for (OrthoAlgorithm algo : {OrthoAlgorithm::Chol2, OrthoAlgorithm::CGS2, OrthoAlgorithm::Householder}) {
        EXPECT_THROW((void)ortho(ctx, wide.view(), Transpose::NoTrans, ws.to_span(), algo), batchlas::invalid_argument);
        EXPECT_THROW((void)ortho(ctx, tall.view(), Transpose::Trans, ws.to_span(), algo), batchlas::invalid_argument);
    }
    EXPECT_THROW((void)ortho(ctx, tall.view(), other.view(), Transpose::NoTrans, Transpose::NoTrans, ws.to_span()),
                 batchlas::invalid_argument);
}

// Helper function for test name generation
std::string get_test_name(Transpose trans, OrthoAlgorithm algo) {
    std::string trans_str = (trans == Transpose::NoTrans) ? "NoTrans" : "Trans";
    std::string algo_str;
    switch (algo) {
        case OrthoAlgorithm::Chol2: algo_str = "Chol2"; break;
        case OrthoAlgorithm::ShiftChol3: algo_str = "ShiftChol3"; break;
        case OrthoAlgorithm::SVQB: algo_str = "SVQB"; break;
        case OrthoAlgorithm::SVQB2: algo_str = "SVQB2"; break;
        case OrthoAlgorithm::CGS2: algo_str = "CGS2"; break;
        case OrthoAlgorithm::Householder: algo_str = "Householder"; break;
        default: algo_str = "Unknown"; break;
    }
    return trans_str + "_" + algo_str;
}

std::string get_against_m_test_name(Transpose transA, Transpose transM, OrthoAlgorithm algo) {
    std::string transA_str = (transA == Transpose::NoTrans) ? "NoTrans" : "Trans";
    std::string transM_str = (transM == Transpose::NoTrans) ? "NoTrans" : "Trans";
    std::string algo_str;
    switch (algo) {
        case OrthoAlgorithm::Chol2: algo_str = "Chol2"; break;
        case OrthoAlgorithm::ShiftChol3: algo_str = "ShiftChol3"; break;
        case OrthoAlgorithm::SVQB: algo_str = "SVQB"; break;
        case OrthoAlgorithm::SVQB2: algo_str = "SVQB2"; break;
        case OrthoAlgorithm::CGS2: algo_str = "CGS2"; break;
        case OrthoAlgorithm::Householder: algo_str = "Householder"; break;
        default: algo_str = "Unknown"; break;
    }
    return "A" + transA_str + "_M" + transM_str + "_" + algo_str;
}
