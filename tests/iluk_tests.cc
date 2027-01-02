// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <batchlas/backend_config.h>
#include <batchlas/blas/linalg.hh>
#include <batchlas/blas/functions/syev.hh>
#include <batchlas/util/env.hh>
#include <batchlas/settings.hh>

#include <algorithm>
#include <optional>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <initializer_list>
#include <numeric>
#include <string>
#include <vector>

#include <tests/test_utils.hh>
#include <tests/eigen_verify.hh>

using namespace batchlas;

namespace {

template <typename T>
UnifiedVector<T> make_unified_vector(std::initializer_list<T> values) {
    UnifiedVector<T> out;
    out.reserve(values.size());
    for (const auto& value : values) {
        out.push_back(value);
    }
    return out;
}

struct ConvergenceRun {
        std::string label;
        int iluk_level = -1;
        UnifiedVector<float> W;
        UnifiedVector<float> best_hist;
        UnifiedVector<float> current_hist;
        UnifiedVector<float> rate_hist;
        UnifiedVector<float> ritz_hist;
        UnifiedVector<int32_t> iters_done;

        ConvergenceRun(std::string lbl, int k, size_t history_size, size_t w_size, size_t batch)
                : label(std::move(lbl)),
                    iluk_level(k),
                    W(w_size, 0.0f),
                    best_hist(history_size, std::nanf("")),
                    current_hist(history_size, std::nanf("")),
                    rate_hist(history_size, std::nanf("")),
                    ritz_hist(history_size, std::nanf("")),
                    iters_done(batch, 0) {}
};

struct SweepCase {
        std::string label;
        float density = 0.0f;
        float diagonal_boost = 0.0f;
        unsigned seed = 0;
};

template <typename Scalar>
Matrix<Scalar, MatrixFormat::Dense> make_identity_matrix(int n, int batch = 1) {
    Matrix<Scalar, MatrixFormat::Dense> eye(n, n, batch);
    for (int b = 0; b < batch; ++b) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                eye(i, j, b) = (i == j) ? Scalar(1) : Scalar(0);
            }
        }
    }
    return eye;
}

template <typename Scalar>
double inverse_residual_frobenius(const MatrixView<Scalar, MatrixFormat::CSR>& A,
                                  const MatrixView<Scalar, MatrixFormat::Dense>& approx_inverse) {
    const int n = A.rows();
    const int batch = A.batch_size();
    const auto row_offsets = A.row_offsets();
    const auto col_indices = A.col_indices();
    const auto values = A.data();

    double sum_sq = 0.0;
    for (int b = 0; b < batch; ++b) {
        const int ro_base = b * A.offset_stride();
        const int val_base = b * A.matrix_stride();
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < n; ++row) {
                Scalar product = Scalar(0);
                for (int p = row_offsets[ro_base + row]; p < row_offsets[ro_base + row + 1]; ++p) {
                    const int k = col_indices[val_base + p];
                    product += values[val_base + p] * approx_inverse(k, col, b);
                }
                const Scalar target = (row == col) ? Scalar(1) : Scalar(0);
                const double error = static_cast<double>(std::abs(product - target));
                sum_sq += error * error;
            }
        }
    }
    return std::sqrt(sum_sq);
}

template <typename Scalar>
Scalar csr_entry(const MatrixView<Scalar, MatrixFormat::CSR>& A, int row, int col, int batch = 0) {
    const auto row_offsets = A.row_offsets();
    const auto col_indices = A.col_indices();
    const auto values = A.data();
    const int ro_base = batch * A.offset_stride();
    const int val_base = batch * A.matrix_stride();
    for (int p = row_offsets[ro_base + row]; p < row_offsets[ro_base + row + 1]; ++p) {
        if (col_indices[val_base + p] == col) {
            return values[val_base + p];
        }
    }
    return Scalar(0);
}

// Canonical 5-point 2D Laplacian on an m x m grid: the standard problem class
// ILU preconditioning targets, and one where LOBPCG actually reaches tolerance
// (the random sparse Hermitian matrices used elsewhere here do not).
Matrix<float, MatrixFormat::CSR> make_laplacian_2d(int m, int batch) {
    const int n = m * m;
    std::vector<int> ro(static_cast<std::size_t>(n) + 1, 0);
    std::vector<int> ci;
    std::vector<float> va;
    std::vector<int> diag_slot(static_cast<std::size_t>(n), 0);

    for (int idx = 0; idx < n; ++idx) {
        const int r = idx / m;
        const int c = idx % m;
        if (r > 0)     { ci.push_back(idx - m); va.push_back(-1.0f); }
        if (c > 0)     { ci.push_back(idx - 1); va.push_back(-1.0f); }
        diag_slot[static_cast<std::size_t>(idx)] = static_cast<int>(ci.size());
        ci.push_back(idx); va.push_back(4.0f);
        if (c < m - 1) { ci.push_back(idx + 1); va.push_back(-1.0f); }
        if (r < m - 1) { ci.push_back(idx + m); va.push_back(-1.0f); }
        ro[static_cast<std::size_t>(idx) + 1] = static_cast<int>(ci.size());
    }

    const int nnz = static_cast<int>(ci.size());
    Matrix<float, MatrixFormat::CSR> A(n, n, NonZeros{nnz}, batch);
    auto v = A.view();
    auto Ro = v.row_offsets();
    auto Ci = v.col_indices();
    auto Va = v.data();
    for (int b = 0; b < batch; ++b) {
        const int rb = b * v.offset_stride();
        const int vb = b * v.matrix_stride();
        for (int i = 0; i <= n; ++i) Ro[rb + i] = ro[static_cast<std::size_t>(i)];
        for (int p = 0; p < nnz; ++p) {
            Ci[vb + p] = ci[static_cast<std::size_t>(p)];
            Va[vb + p] = va[static_cast<std::size_t>(p)];
        }
        // Make the batch elements genuinely distinct systems.
        for (int i = 0; i < n; ++i) {
            Va[vb + diag_slot[static_cast<std::size_t>(i)]] += 0.01f * static_cast<float>(b);
        }
    }
    return A;
}

}  // namespace

#if BATCHLAS_HAS_GPU_BACKEND

class ILUKTests : public ::testing::Test {
protected:
    void SetUp() override {
        ctx = std::make_shared<Queue>(Device::default_device());
    }

    std::shared_ptr<Queue> ctx;
};

TEST_F(ILUKTests, FactorApplyDiagonalBatchMultiRHS) {
    constexpr int n = 4;
    constexpr int batch = 2;
    constexpr int nrhs = 2;
    constexpr int nnz = n;

    UnifiedVector<int> row_offsets((n + 1) * batch);
    UnifiedVector<int> col_indices(nnz * batch);
    UnifiedVector<float> values(nnz * batch);

    for (int b = 0; b < batch; ++b) {
        const int ro_base = b * (n + 1);
        const int val_base = b * nnz;
        row_offsets[ro_base + 0] = 0;
        row_offsets[ro_base + 1] = 1;
        row_offsets[ro_base + 2] = 2;
        row_offsets[ro_base + 3] = 3;
        row_offsets[ro_base + 4] = 4;
        for (int i = 0; i < n; ++i) {
            col_indices[val_base + i] = i;
            values[val_base + i] = (b == 0 ? 2.0f : 4.0f) + i;
        }
    }

    MatrixView<float, MatrixFormat::CSR> A(values.data(), row_offsets.data(), col_indices.data(),
                                            n, n, NonZeros{nnz}, nnz, n + 1, batch);

    Matrix<float, MatrixFormat::Dense> rhs(n, nrhs, batch);
    Matrix<float, MatrixFormat::Dense> out(n, nrhs, batch);
    Matrix<float, MatrixFormat::Dense> A_dense(n, n, batch);

    for (int b = 0; b < batch; ++b) {
        for (int c = 0; c < nrhs; ++c) {
            for (int i = 0; i < n; ++i) {
                rhs(i, c, b) = 1.0f + static_cast<float>(b + c + i);
            }
        }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) A_dense(i, j, b) = i == j ? values[b * nnz + i] : 0.0f;
    }

    for (int k : {0, 1, 2}) {
        ILUKParams<float> params;
        params.levels_of_fill = k;
        auto M = iluk_factorize(*ctx, A, params);

        (void)iluk_apply(*ctx, M, rhs, out);
        ctx->wait_and_throw();

        // A diagonal A factors exactly at every fill level, so applying M is solving A X = rhs.
        EXPECT_VERIFY(float, verify::Check::solve, n,
                      (MatrixView<float, MatrixFormat::Dense>::solve_residual(*ctx, A_dense, out, rhs,
                                                                              A_dense.all_items())))
            << "k=" << k;
    }
}

TEST_F(ILUKTests, SymbolicPatternUsesMaxLevelRecurrence) {
    constexpr int n = 5;
    constexpr int batch = 1;
    constexpr int nnz = 9;

    UnifiedVector<int> row_offsets = make_unified_vector<int>({0, 2, 4, 6, 8, 9});
    UnifiedVector<int> col_indices = make_unified_vector<int>({0, 2,
                                                               1, 4,
                                                               1, 2,
                                                               0, 3,
                                                               4});
    UnifiedVector<float> values(nnz, 1.0f);

    MatrixView<float, MatrixFormat::CSR> A(values.data(), row_offsets.data(), col_indices.data(),
                                            n, n, NonZeros{nnz}, nnz, n + 1, batch);

    ILUKParams<float> params;
    params.levels_of_fill = 2;
    auto M = iluk_factorize(*ctx, A, params);

    const auto lu = M.lu.view();
    const auto ro = lu.row_offsets();
    const auto ci = lu.col_indices();

    bool found_fill = false;
    const int row = 3;
    for (int p = ro[row]; p < ro[row + 1]; ++p) {
        if (ci[p] == 4) {
            found_fill = true;
            break;
        }
    }

    EXPECT_TRUE(found_fill)
        << "Expected row 3 to retain column 4 at ILU(2) under the textbook max-level recurrence";
}

TEST_F(ILUKTests, HeterogeneousBatchSparsityThrows) {
    constexpr int n = 3;
    constexpr int batch = 2;
    constexpr int nnz = 4;

    UnifiedVector<int> row_offsets = make_unified_vector<int>({0, 2, 3, 4,
                                                               0, 1, 3, 4});
    UnifiedVector<int> col_indices = make_unified_vector<int>({0, 1, 1, 2,
                                                               0, 1, 2, 2});
    UnifiedVector<float> values(nnz * batch, 1.0f);

    MatrixView<float, MatrixFormat::CSR> A(values.data(), row_offsets.data(), col_indices.data(),
                                            n, n, NonZeros{nnz}, nnz, n + 1, batch);

    EXPECT_THROW((iluk_factorize(*ctx, A, ILUKParams<float>{})), std::invalid_argument);
}

TEST_F(ILUKTests, ZeroShiftZeroPivotFactorizationThrows) {
    constexpr int n = 2;
    constexpr int batch = 1;
    constexpr int nnz = 4;

    UnifiedVector<int> row_offsets = make_unified_vector<int>({0, 2, 4});
    UnifiedVector<int> col_indices = make_unified_vector<int>({0, 1,
                                                               0, 1});
    UnifiedVector<float> values = make_unified_vector<float>({0.0f, 1.0f,
                                                              1.0f, 1.0f});

    MatrixView<float, MatrixFormat::CSR> A(values.data(), row_offsets.data(), col_indices.data(),
                                            n, n, NonZeros{nnz}, nnz, n + 1, batch);

    ILUKParams<float> params;
    params.levels_of_fill = 0;
    params.diagonal_shift = 0.0f;
    params.diag_pivot_threshold = 0.0f;
    EXPECT_THROW((iluk_factorize(*ctx, A, params)), std::runtime_error);
}

TEST_F(ILUKTests, ZeroShiftZeroDiagonalApplyThrows) {
    constexpr int n = 2;
    constexpr int batch = 1;
    constexpr int nnz = 2;

    ILUKPreconditioner<float> M;
    M.lu = Matrix<float, MatrixFormat::CSR>(n, n, NonZeros{nnz}, batch);
    M.diag_positions = make_unified_vector<int>({0, 1});
    M.n = n;
    M.batch_size = batch;
    M.levels_of_fill = 0;
    M.diagonal_shift = 0.0f;

    auto lu = M.lu.view();
    auto ro = lu.row_offsets();
    auto ci = lu.col_indices();
    auto vals = lu.data();
    ro[0] = 0;
    ro[1] = 1;
    ro[2] = 2;
    ci[0] = 0;
    ci[1] = 1;
    vals[0] = 0.0f;
    vals[1] = 2.0f;

    iluk_build_level_schedule(M);

    Matrix<float, MatrixFormat::Dense> rhs(n, 1, batch);
    Matrix<float, MatrixFormat::Dense> out(n, 1, batch);
    rhs(0, 0, 0) = 1.0f;
    rhs(1, 0, 0) = 2.0f;

    EXPECT_THROW(((void)iluk_apply(*ctx, M, rhs, out)), std::runtime_error);
}

TEST_F(ILUKTests, DropToleranceRemovesTinyOffDiagonalEntries) {
    constexpr int n = 3;
    constexpr int batch = 1;
    constexpr int nnz = 4;

    UnifiedVector<int> row_offsets = make_unified_vector<int>({0, 2, 3, 4});
    UnifiedVector<int> col_indices = make_unified_vector<int>({0, 1,
                                                               1,
                                                               2});
    UnifiedVector<float> values = make_unified_vector<float>({4.0f, 1e-6f,
                                                              5.0f,
                                                              6.0f});

    MatrixView<float, MatrixFormat::CSR> A(values.data(), row_offsets.data(), col_indices.data(),
                                           n, n, NonZeros{nnz}, nnz, n + 1, batch);

    ILUKParams<float> params;
    params.levels_of_fill = 0;
    params.drop_tolerance = 1e-3f;
    auto M = iluk_factorize(*ctx, A, params);

    const auto lu = M.lu.view();
    const auto ro = lu.row_offsets();
    const auto ci = lu.col_indices();
    EXPECT_EQ(ro[1] - ro[0], 1);
    EXPECT_EQ(ci[ro[0]], 0);
}

TEST_F(ILUKTests, FillFactorCapsAdditionalFill) {
    constexpr int n = 5;
    constexpr int batch = 1;
    constexpr int nnz = 9;

    UnifiedVector<int> row_offsets = make_unified_vector<int>({0, 2, 4, 6, 8, 9});
    UnifiedVector<int> col_indices = make_unified_vector<int>({0, 2,
                                                               1, 4,
                                                               1, 2,
                                                               0, 3,
                                                               4});
    UnifiedVector<float> values(nnz, 1.0f);

    MatrixView<float, MatrixFormat::CSR> A(values.data(), row_offsets.data(), col_indices.data(),
                                           n, n, NonZeros{nnz}, nnz, n + 1, batch);

    ILUKParams<float> params;
    params.levels_of_fill = 2;
    params.drop_tolerance = 0.0f;
    params.fill_factor = 1.0f;
    auto M = iluk_factorize(*ctx, A, params);

    EXPECT_LE(M.lu.nnz(), nnz);

    const auto lu = M.lu.view();
    const auto ro = lu.row_offsets();
    const auto ci = lu.col_indices();
    bool found_fill = false;
    for (int p = ro[3]; p < ro[4]; ++p) {
        if (ci[p] == 4) {
            found_fill = true;
            break;
        }
    }
    EXPECT_FALSE(found_fill);
}

TEST_F(ILUKTests, PivotThresholdStabilizesTinyDiagonal) {
    constexpr int n = 2;
    constexpr int batch = 1;
    constexpr int nnz = 2;

    UnifiedVector<int> row_offsets = make_unified_vector<int>({0, 1, 2});
    UnifiedVector<int> col_indices = make_unified_vector<int>({0, 1});
    UnifiedVector<float> values = make_unified_vector<float>({1e-8f, 2.0f});

    MatrixView<float, MatrixFormat::CSR> A(values.data(), row_offsets.data(), col_indices.data(),
                                           n, n, NonZeros{nnz}, nnz, n + 1, batch);

    ILUKParams<float> params;
    params.levels_of_fill = 0;
    params.diagonal_shift = 0.0f;
    params.diag_pivot_threshold = 0.25f;
    auto M = iluk_factorize(*ctx, A, params);

    const auto lu = M.lu.view();
    EXPECT_GE(lu.data()[M.diag_positions[0]], 0.25f);
}

TEST_F(ILUKTests, ModifiedIluAccumulatesDroppedMassOnDiagonal) {
    constexpr int n = 2;
    constexpr int batch = 1;
    constexpr int nnz = 3;

    UnifiedVector<int> row_offsets = make_unified_vector<int>({0, 2, 3});
    UnifiedVector<int> col_indices = make_unified_vector<int>({0, 1,
                                                               1});
    UnifiedVector<float> values = make_unified_vector<float>({4.0f, 1e-3f,
                                                              5.0f});

    MatrixView<float, MatrixFormat::CSR> A(values.data(), row_offsets.data(), col_indices.data(),
                                           n, n, NonZeros{nnz}, nnz, n + 1, batch);

    ILUKParams<float> params;
    params.levels_of_fill = 0;
    params.drop_tolerance = 1e-2f;
    params.modified_ilu = true;
    auto M = iluk_factorize(*ctx, A, params);

    const auto lu = M.lu.view();
    EXPECT_NEAR(lu.data()[M.diag_positions[0]], 4.001f, 1e-6f);
}

TEST_F(ILUKTests, InverseResidualIsNearZeroForExactTridiagonalFactorization) {
    constexpr int n = 4;
    constexpr int batch = 1;
    constexpr int nnz = 10;

    UnifiedVector<int> row_offsets = make_unified_vector<int>({0, 2, 5, 8, 10});
    UnifiedVector<int> col_indices = make_unified_vector<int>({0, 1,
                                                               0, 1, 2,
                                                               1, 2, 3,
                                                               2, 3});
    UnifiedVector<float> values = make_unified_vector<float>({4.0f, -1.0f,
                                                              -1.0f, 4.0f, -1.0f,
                                                              -1.0f, 4.0f, -1.0f,
                                                              -1.0f, 4.0f});

    MatrixView<float, MatrixFormat::CSR> A(values.data(), row_offsets.data(), col_indices.data(),
                                           n, n, NonZeros{nnz}, nnz, n + 1, batch);

    ILUKParams<float> params;
    params.levels_of_fill = 0;
    params.drop_tolerance = 0.0f;
    params.fill_factor = 4.0f;
    params.diag_pivot_threshold = 0.0f;
    params.modified_ilu = false;

    auto M = iluk_factorize(*ctx, A, params);
    auto identity = make_identity_matrix<float>(n, batch);
    Matrix<float, MatrixFormat::Dense> approx_inverse(n, n, batch);

    (void)iluk_apply(*ctx, M, identity, approx_inverse);
    ctx->wait_and_throw();

    const double residual = inverse_residual_frobenius(A, approx_inverse);
    EXPECT_LT(residual, 1e-4) << "Expected ILU(0) to reproduce the exact inverse on a tridiagonal system";
}

TEST_F(ILUKTests, HigherFillImprovesApproximateInverseResidualOnLargeSparseMatrix) {
    constexpr int n = 256;
    constexpr int batch = 1;
    constexpr float density = 0.05f;
    constexpr float diagonal_boost = 4.0f;
    constexpr unsigned seed = 20250306u;

    auto A_storage = csr_generators::random_sparse_hermitian_csr<float>(
        n,
        density,
        batch,
        seed,
        diagonal_boost,
        true);
    auto A = A_storage.view();

    auto identity = make_identity_matrix<float>(n, batch);
    Matrix<float, MatrixFormat::Dense> approx_inverse_k0(n, n, batch);
    Matrix<float, MatrixFormat::Dense> approx_inverse_k4(n, n, batch);

    ILUKParams<float> params_k0;
    params_k0.levels_of_fill = 0;
    params_k0.drop_tolerance = 0.0f;
    params_k0.fill_factor = 16.0f;
    params_k0.diag_pivot_threshold = 0.0f;
    params_k0.modified_ilu = false;

    ILUKParams<float> params_k4 = params_k0;
    params_k4.levels_of_fill = 4;

    auto M0 = iluk_factorize(*ctx, A, params_k0);
    auto M4 = iluk_factorize(*ctx, A, params_k4);

    (void)iluk_apply(*ctx, M0, identity, approx_inverse_k0);
    (void)iluk_apply(*ctx, M4, identity, approx_inverse_k4);
    ctx->wait_and_throw();

    const double residual_k0 = inverse_residual_frobenius(A, approx_inverse_k0);
    const double residual_k4 = inverse_residual_frobenius(A, approx_inverse_k4);
    const double normalized_residual_k4 = residual_k4 / std::sqrt(static_cast<double>(n));

    EXPECT_LT(residual_k4, residual_k0)
        << "Higher fill should reduce the inverse residual on a realistic sparse matrix";
    EXPECT_LT(normalized_residual_k4, 1.0)
        << "The approximate inverse residual should be materially below O(sqrt(n)) on the large sparse test case";
}

TEST_F(ILUKTests, RandomSparseHermitianCSRProducesSortedHermitianRows) {
    constexpr int n = 48;
    constexpr int batch = 2;
    constexpr float density = 0.12f;
    constexpr float diagonal_boost = 3.0f;
    constexpr unsigned seed = 20260307u;

    auto csr = Matrix<std::complex<float>, MatrixFormat::CSR>::RandomSparseHermitian(
        n,
        density,
        batch,
        seed,
        diagonal_boost,
        false);
    auto view = csr.view();

    const auto row_offsets = view.row_offsets();
    const auto col_indices = view.col_indices();
    const auto values = view.data();

    for (int b = 0; b < batch; ++b) {
        const int ro_base = b * view.offset_stride();
        const int val_base = b * view.matrix_stride();
        for (int row = 0; row < n; ++row) {
            const int rs = row_offsets[ro_base + row];
            const int re = row_offsets[ro_base + row + 1];
            ASSERT_GT(re, rs);

            bool found_diag = false;
            float offdiag_abs_sum = 0.0f;
            for (int p = rs; p < re; ++p) {
                if (p > rs) {
                    EXPECT_LT(col_indices[val_base + p - 1], col_indices[val_base + p]);
                }
                const int col = col_indices[val_base + p];
                const auto value = values[val_base + p];
                if (col == row) {
                    found_diag = true;
                    EXPECT_FLOAT_EQ(value.imag(), 0.0f);
                } else {
                    offdiag_abs_sum += std::abs(value);
                    EXPECT_NEAR(std::abs(value - std::conj(csr_entry(view, col, row, b))), 0.0f, 1e-5f);
                }
            }

            ASSERT_TRUE(found_diag);
            const auto diag = csr_entry(view, row, row, b);
            EXPECT_GT(diag.real(), offdiag_abs_sum);
        }
    }
}

TEST_F(ILUKTests, SyevxInstrumentationAndPreconditioner) {
    constexpr int n = 256;
    constexpr int batch = 1;
    constexpr int neigs = 5;
    constexpr int extra_dirs = 5;
    constexpr int max_iters = 30;

    const std::vector<SweepCase> sweep_cases = {
        {"d0.02_b0.5_s1234", 0.02f, 0.5f, 1234u},
        {"d0.02_b0.5_s4321", 0.02f, 0.5f, 4321u},
        {"d0.02_b4.0_s1234", 0.02f, 4.0f, 1234u},
        {"d0.02_b4.0_s4321", 0.02f, 4.0f, 4321u},
        {"d0.06_b0.5_s1234", 0.06f, 0.5f, 1234u},
        {"d0.06_b0.5_s4321", 0.06f, 0.5f, 4321u},
        {"d0.06_b4.0_s1234", 0.06f, 4.0f, 1234u},
        {"d0.06_b4.0_s4321", 0.06f, 4.0f, 4321u},
    };

    const size_t history_size = static_cast<size_t>(max_iters) * static_cast<size_t>(batch) * static_cast<size_t>(neigs);
    const size_t w_size = static_cast<size_t>(neigs) * static_cast<size_t>(batch);

    std::vector<ConvergenceRun> runs;
    runs.emplace_back("baseline", -1, history_size, w_size, batch);
    runs.emplace_back("iluk_k2", 2, history_size, w_size, batch);
    runs.emplace_back("iluk_k3", 3, history_size, w_size, batch);
    runs.emplace_back("iluk_k4", 4, history_size, w_size, batch);
    runs.emplace_back("iluk_k5", 5, history_size, w_size, batch);

    auto run_case = [&](ConvergenceRun& run, const MatrixView<float, MatrixFormat::CSR>& csr_view) {
        std::fill(run.best_hist.begin(), run.best_hist.end(), std::nanf(""));
        std::fill(run.current_hist.begin(), run.current_hist.end(), std::nanf(""));
        std::fill(run.rate_hist.begin(), run.rate_hist.end(), std::nanf(""));
        std::fill(run.ritz_hist.begin(), run.ritz_hist.end(), std::nanf(""));
        std::fill(run.iters_done.begin(), run.iters_done.end(), 0);
        std::fill(run.W.begin(), run.W.end(), 0.0f);

        std::optional<ILUKPreconditioner<float>> precond;
        const ILUKPreconditioner<float>* precond_ptr = nullptr;
        if (run.iluk_level >= 0) {
            ILUKParams<float> iluk_params;
            iluk_params.levels_of_fill = run.iluk_level;
            precond = iluk_factorize(*ctx, csr_view, iluk_params);
            precond_ptr = &(*precond);
        }

        SyevxInstrumentation<float> instr;
        instr.best_residual_history = run.best_hist;
        instr.current_residual_history = run.current_hist;
        instr.convergence_rate_history = run.rate_hist;
        instr.ritz_value_history = run.ritz_hist;
        instr.max_iterations = max_iters;
        instr.store_every = 1;
        instr.store_current_residual = true;
        instr.store_convergence_rate = true;
        instr.store_ritz_values = true;
        instr.iterations_done = run.iters_done.data();

        SyevxParams<float> params;
        params.iterations = max_iters;
        params.extra_directions = extra_dirs;
        // ILU(k) approximates A^{-1}, so it only accelerates the smallest eigenpairs.
        params.find_largest = false;
        params.absolute_tolerance = 1e-6f;
        params.relative_tolerance = 1e-6f;
        params.preconditioner = precond_ptr;
        params.instrumentation = &instr;

        UnifiedVector<std::byte> workspace(
            syevx_buffer_size(*ctx, csr_view, run.W, neigs, JobType::NoEigenVectors,
                                                       MatrixView<float, MatrixFormat::Dense>(), params));

        (void)syevx(*ctx, csr_view, run.W, neigs, workspace, JobType::NoEigenVectors,
                                       MatrixView<float, MatrixFormat::Dense>(), params);
        ctx->wait_and_throw();
    };

    auto compute_avg_final_best = [&](const UnifiedVector<float>& hist) {
        float sum = 0.0f;
        int count = 0;
        for (size_t b = 0; b < batch; ++b) {
            for (size_t i = 0; i < neigs; ++i) {
                float last = std::nanf("");
                for (int it = 0; it < max_iters; ++it) {
                    const size_t idx = static_cast<size_t>(it) * batch * neigs + b * neigs + i;
                    const float v = hist[idx];
                    if (std::isfinite(v)) last = v;
                }
                if (std::isfinite(last)) {
                    sum += last;
                    ++count;
                }
            }
        }
        return (count > 0) ? (sum / static_cast<float>(count)) : std::nanf("");
    };

    auto compute_avg_rate = [&](const UnifiedVector<float>& hist) {
        float sum = 0.0f;
        int count = 0;
        for (size_t b = 0; b < batch; ++b) {
            for (size_t i = 0; i < neigs; ++i) {
                for (int it = 1; it < std::min(max_iters, 10); ++it) {
                    const size_t cur_idx = static_cast<size_t>(it) * batch * neigs + b * neigs + i;
                    const size_t prev_idx = static_cast<size_t>(it - 1) * batch * neigs + b * neigs + i;
                    const float cur = hist[cur_idx];
                    const float prev = hist[prev_idx];
                    if (std::isfinite(cur) && std::isfinite(prev) && prev > 0.0f) {
                        sum += (cur / prev);
                        ++count;
                    }
                }
            }
        }
        return (count > 0) ? (sum / static_cast<float>(count)) : std::nanf("");
    };

    struct LevelAggregate {
        float ratio_sum = 0.0f;
        int ratio_count = 0;
        int win_count = 0;
        int lose_count = 0;
    };
    std::vector<LevelAggregate> aggregates(runs.size());

    const float tol = 1e-6f;

    const std::filesystem::path csv_path =
        std::filesystem::temp_directory_path() / "batchlas_iluk" / "iluk_convergence_trace.csv";
    std::filesystem::create_directories(csv_path.parent_path());
    std::ofstream csv(csv_path);
    ASSERT_TRUE(csv.good());
    csv << "case_label,density,diag_boost,seed,level,label,iter,batch,eig,best_res,current_res,rate,ritz,converged\n";

    std::cout << "\n[ILUK sweep summary] n=" << n << ", neigs=" << neigs << ", extra=" << extra_dirs
              << ", cases=" << sweep_cases.size() << "\n";

    for (const auto& sc : sweep_cases) {
        auto csr = csr_generators::random_sparse_hermitian_csr<float>(
            n,
            sc.density,
            batch,
            sc.seed,
            sc.diagonal_boost,
            true);
        ASSERT_GT(csr.nnz(), n * 2);

        for (auto& run : runs) {
            run_case(run, csr.view());
        }

        const float baseline_final = compute_avg_final_best(runs[0].best_hist);
        std::cout << "  case=" << sc.label << " density=" << sc.density
                  << " diag_boost=" << sc.diagonal_boost << " seed=" << sc.seed
                  << " nnz=" << csr.nnz() << "\n";

        for (size_t r = 0; r < runs.size(); ++r) {
            const auto& run = runs[r];
            const float final_best = compute_avg_final_best(run.best_hist);
            const float avg_rate = compute_avg_rate(run.best_hist);
            std::cout << "    " << run.label << ": avg_final_best=" << final_best
                      << ", avg_residual_ratio=" << avg_rate;
            if (run.iluk_level >= 0 && std::isfinite(baseline_final) && baseline_final > 0.0f && std::isfinite(final_best)) {
                const float ratio = final_best / baseline_final;
                aggregates[r].ratio_sum += ratio;
                aggregates[r].ratio_count += 1;
                if (ratio < 1.0f) {
                    aggregates[r].win_count += 1;
                } else {
                    aggregates[r].lose_count += 1;
                }
                std::cout << ", ratio_vs_baseline=" << ratio;
            }
            std::cout << "\n";

            for (int it = 0; it < max_iters; ++it) {
                for (int b = 0; b < batch; ++b) {
                    for (int i = 0; i < neigs; ++i) {
                        const size_t idx = static_cast<size_t>(it) * batch * neigs + static_cast<size_t>(b) * neigs + i;
                        const float best = run.best_hist[idx];
                        const float cur = run.current_hist[idx];
                        const float rate = run.rate_hist[idx];
                        const float ritz = run.ritz_hist[idx];
                        const int conv = (std::isfinite(best) && best <= tol) ? 1 : 0;
                        csv << sc.label << ',' << sc.density << ',' << sc.diagonal_boost << ',' << sc.seed << ','
                            << run.iluk_level << ',' << run.label << ',' << it << ',' << b << ',' << i << ','
                            << best << ',' << cur << ',' << rate << ',' << ritz << ',' << conv << '\n';
                    }
                }
            }
        }

        for (const auto& run : runs) {
            EXPECT_TRUE(std::isfinite(compute_avg_final_best(run.best_hist)));
            EXPECT_TRUE(std::isfinite(compute_avg_rate(run.best_hist)));
        }
    }

    std::cout << "  aggregate ratios vs baseline:\n";
    for (size_t r = 1; r < runs.size(); ++r) {
        const auto& agg = aggregates[r];
        const float avg_ratio = (agg.ratio_count > 0)
                                    ? (agg.ratio_sum / static_cast<float>(agg.ratio_count))
                                    : std::nanf("");
        std::cout << "    " << runs[r].label << ": avg_ratio=" << avg_ratio
                  << ", wins=" << agg.win_count << ", losses=" << agg.lose_count << "\n";

        // The whole point of wiring ILU(k) into LOBPCG is that it must beat running
        // unpreconditioned. Assert it, so a regression here fails the build instead
        // of quietly showing up in the printed summary.
        ASSERT_GT(agg.ratio_count, 0) << runs[r].label << " produced no comparable runs";
        EXPECT_LT(avg_ratio, 1.0f)
            << runs[r].label << " should reach a smaller final residual than the unpreconditioned baseline";
        EXPECT_EQ(agg.lose_count, 0)
            << runs[r].label << " regressed against the unpreconditioned baseline on "
            << agg.lose_count << " of " << agg.ratio_count << " cases";
    }

    csv.close();
    std::cout << "[ILUK trace] wrote " << csv_path << "\n";
}

TEST_F(ILUKTests, SyevxRejectsPreconditionerWhenSearchingForLargestEigenpairs) {
    constexpr int n = 64;
    constexpr int batch = 1;
    constexpr size_t neigs = 2;

    auto csr = csr_generators::random_sparse_hermitian_csr<float>(n, 0.05f, batch, 4242u, 2.0f, true);
    auto view = csr.view();

    auto M = iluk_factorize(*ctx, view, ILUKParams<float>());

    UnifiedVector<float> W(neigs * batch, 0.0f);
    SyevxParams<float> params;
    params.iterations = 5;
    params.preconditioner = &M;
    params.find_largest = false;

    // Sizing the workspace for the legal (smallest-eigenpair) configuration also
    // covers the rejected one, so the throw below is the guard and not an OOM.
    UnifiedVector<std::byte> workspace(
        syevx_buffer_size(*ctx, view, W, neigs, JobType::NoEigenVectors,
                                                   MatrixView<float, MatrixFormat::Dense>(), params));

    params.find_largest = true;
    EXPECT_THROW(
        (void)syevx(*ctx, view, W, neigs, workspace, JobType::NoEigenVectors,
                                       MatrixView<float, MatrixFormat::Dense>(), params),
        std::invalid_argument);

    params.find_largest = false;
    EXPECT_NO_THROW(
        (void)syevx(*ctx, view, W, neigs, workspace, JobType::NoEigenVectors,
                                       MatrixView<float, MatrixFormat::Dense>(), params));
    ctx->wait_and_throw();
}

// The in-solver path must be equivalent to handing syevx a factor the caller
// built: same factorization, same iterates, just allocated from syevx's pool.
TEST_F(ILUKTests, SyevxBuildsPreconditionerFromItsOwnWorkspace) {
    constexpr int m = 24;  // 24x24 grid -> n = 576
    constexpr int batch = 2;
    constexpr size_t neigs = 4;
    const int n = m * m;

    auto csr = make_laplacian_2d(m, batch);
    auto view = csr.view();

    ILUKParams<float> iluk_params;
    iluk_params.levels_of_fill = 1;

    auto run = [&](bool build_in_solver, UnifiedVector<float>& W) {
        SyevxParams<float> params;
        params.iterations = 40;
        params.extra_directions = 4;
        params.find_largest = false;
        params.algorithm = OrthoAlgorithm::Chol2;
        params.iluk_params = iluk_params;

        std::optional<ILUKPreconditioner<float>> external;
        if (build_in_solver) {
            params.build_preconditioner = true;
        } else {
            external = iluk_factorize(*ctx, view, iluk_params);
            params.preconditioner = &*external;
        }

        UnifiedVector<std::byte> workspace(
            syevx_buffer_size(*ctx, view, W, neigs, JobType::NoEigenVectors,
                                                       MatrixView<float, MatrixFormat::Dense>(), params));
        (void)syevx(*ctx, view, W, neigs, workspace, JobType::NoEigenVectors,
                                       MatrixView<float, MatrixFormat::Dense>(), params);
        ctx->wait_and_throw();
    };

    UnifiedVector<float> W_external(neigs * batch, 0.0f);
    UnifiedVector<float> W_internal(neigs * batch, 0.0f);
    run(false, W_external);
    run(true, W_internal);

    // Identical factor and identical iteration sequence, so this is bit-level
    // reproducible up to the nondeterminism syevx already has.
    test_utils::expect_eigenvalues_agree<float>(W_internal, W_external, int(neigs), batch);

    // Sanity check against the analytic 2D Laplacian spectrum: the smallest
    // eigenvalue of the 5-point stencil on an m x m grid is 8 sin^2(pi/(2(m+1))).
    const float pi = 3.14159265358979323846f;
    const float lambda_min = 8.0f * std::pow(std::sin(pi / (2.0f * (m + 1))), 2.0f);
    EXPECT_NEAR(W_internal[0], lambda_min, 0.05f * lambda_min);
    (void)n;
}

TEST_F(ILUKTests, SyevxBuildPreconditionerRejectsIllegalConfigurations) {
    constexpr int n = 64;
    constexpr int batch = 1;
    constexpr size_t neigs = 2;

    auto csr = csr_generators::random_sparse_hermitian_csr<float>(n, 0.05f, batch, 4242u, 2.0f, true);
    auto view = csr.view();
    auto M = iluk_factorize(*ctx, view, ILUKParams<float>());

    UnifiedVector<float> W(neigs * batch, 0.0f);
    SyevxParams<float> params;
    params.iterations = 5;
    params.find_largest = false;
    params.build_preconditioner = true;

    UnifiedVector<std::byte> workspace(
        syevx_buffer_size(*ctx, view, W, neigs, JobType::NoEigenVectors,
                                                   MatrixView<float, MatrixFormat::Dense>(), params));

    // Supplying both a factor and asking for one is ambiguous rather than harmless:
    // the caller clearly disagrees with itself about which factor should be used.
    params.preconditioner = &M;
    EXPECT_THROW(
        (void)syevx(*ctx, view, W, neigs, workspace, JobType::NoEigenVectors,
                                       MatrixView<float, MatrixFormat::Dense>(), params),
        std::invalid_argument);
    params.preconditioner = nullptr;

    params.find_largest = true;
    EXPECT_THROW(
        (void)syevx(*ctx, view, W, neigs, workspace, JobType::NoEigenVectors,
                                       MatrixView<float, MatrixFormat::Dense>(), params),
        std::invalid_argument);
    params.find_largest = false;

    // ILU(k) is only defined for sparse input, so a dense A must be refused rather
    // than silently ignored.
    auto dense = Matrix<float, MatrixFormat::Dense>(n, n, batch);
    auto dense_view = dense.view();
    UnifiedVector<std::byte> dense_ws(1024);
    EXPECT_THROW(
        (void)syevx(*ctx, dense_view, W, neigs, dense_ws, JobType::NoEigenVectors,
                                       MatrixView<float, MatrixFormat::Dense>(), params),
        std::invalid_argument);

    EXPECT_NO_THROW(
        (void)syevx(*ctx, view, W, neigs, workspace, JobType::NoEigenVectors,
                                       MatrixView<float, MatrixFormat::Dense>(), params));
    ctx->wait_and_throw();
}

// Two numeric implementations exist -- host for small batches, device beyond the
// crossover -- so they must not drift apart. Forcing each in turn and comparing the
// factor entry by entry is what keeps them honest.
TEST_F(ILUKTests, HostAndDeviceFactorizationsAgree) {
    struct Case { int m; int batch; int level; float drop; float fill; };
    const std::vector<Case> cases = {
        {8, 1, 0, 1e-4f, 10.0f},
        {8, 3, 1, 1e-4f, 10.0f},
        {12, 5, 2, 1e-4f, 10.0f},
        {8, 4, 1, 1e-2f, 10.0f},   // drop tolerance actually bites
        {8, 4, 2, 0.0f, 1.0f},     // fill quota actually bites
    };

    for (const auto& c : cases) {
        auto csr = make_laplacian_2d(c.m, c.batch);
        auto view = csr.view();
        ILUKParams<float> params;
        params.levels_of_fill = c.level;
        params.drop_tolerance = c.drop;
        params.fill_factor = c.fill;

        // ScopedEnvVar, not a bare ::setenv: batchlas::settings() snapshots the
        // environment once before main(), so a raw setenv here would be read by
        // nothing and both arms below would silently run the host path (every
        // batch here is under the batch_size >= 32 shape default). The guard
        // reloads the snapshot at both ends, which is what makes this A/B real.
        //
        // It also RESTORES any pre-existing BATCHLAS_ILUK_DEVICE on scope exit
        // where the old unsetenv unconditionally cleared it; nothing here depends
        // on the clear, since each arm pins its own value for its own scope.
        auto factor_with = [&](const char* mode) {
            ScopedEnvVar pin("BATCHLAS_ILUK_DEVICE", mode);
            auto M = iluk_factorize(*ctx, view, params);
            ctx->wait_and_throw();
            return M;
        };

        auto host = factor_with("0");
        auto device = factor_with("1");

        const std::string label = "m=" + std::to_string(c.m) + " batch=" + std::to_string(c.batch) +
                                  " level=" + std::to_string(c.level);
        ASSERT_EQ(host.lu.nnz(), device.lu.nnz()) << label << ": compacted patterns differ";
        ASSERT_EQ(host.l_levels, device.l_levels) << label;
        ASSERT_EQ(host.u_levels, device.u_levels) << label;
        EXPECT_EQ(host.u_diagonals_usable, device.u_diagonals_usable) << label;

        auto hv = host.lu.view();
        auto dv = device.lu.view();
        const int n = c.m * c.m;
        for (int b = 0; b < c.batch; ++b) {
            for (int i = 0; i <= n; ++i) {
                ASSERT_EQ(hv.row_offsets()[b * hv.offset_stride() + i],
                          dv.row_offsets()[b * dv.offset_stride() + i]) << label << " row " << i;
            }
            for (int p = 0; p < host.lu.nnz(); ++p) {
                ASSERT_EQ(hv.col_indices()[b * hv.matrix_stride() + p],
                          dv.col_indices()[b * dv.matrix_stride() + p]) << label << " entry " << p;
                const float a = hv.data()[b * hv.matrix_stride() + p];
                const float d = dv.data()[b * dv.matrix_stride() + p];
                EXPECT_NEAR(a, d, 1e-4f * std::max(1.0f, std::abs(a)))
                    << label << " batch " << b << " entry " << p;
            }
            for (int i = 0; i < n; ++i) {
                EXPECT_EQ(host.diag_positions[b * n + i], device.diag_positions[b * n + i]) << label;
            }
        }
    }
}

// The owning factor echoes the parameters it was built with, whichever path built it. Every value
// differs from the ILUKPreconditioner default, so a field left unset fails.
TEST_F(ILUKTests, OwningFactorRecordsItsParametersOnBothPaths) {
    constexpr int m = 5, batch = 3;
    auto csr = make_laplacian_2d(m, batch);
    ILUKParams<float> params;
    params.levels_of_fill = 2;
    params.diagonal_shift = 0.03125f;
    params.drop_tolerance = 0.0625f;
    params.fill_factor = 3.0f;
    params.diag_pivot_threshold = 0.25f;
    params.modified_ilu = false;
    for (const char* mode : {"0", "1"}) {
        SCOPED_TRACE(std::string("BATCHLAS_ILUK_DEVICE=") + mode);
        ScopedEnvVar pin("BATCHLAS_ILUK_DEVICE", mode);
        const auto M = iluk_factorize(*ctx, csr.view(), params);
        EXPECT_EQ(M.n, m * m);
        EXPECT_EQ(M.batch_size, batch);
        EXPECT_EQ(M.levels_of_fill, params.levels_of_fill);
        EXPECT_EQ(M.diagonal_shift, params.diagonal_shift);
        EXPECT_EQ(M.drop_tolerance, params.drop_tolerance);
        EXPECT_EQ(M.fill_factor, params.fill_factor);
        EXPECT_EQ(M.diag_pivot_threshold, params.diag_pivot_threshold);
        EXPECT_EQ(M.modified_ilu, params.modified_ilu);
    }
}

// Dense counterpart of make_laplacian_2d, for timing a full eigendecomposition
// of the same operator that syevx is handed in CSR form.
Matrix<float, MatrixFormat::Dense> make_laplacian_2d_dense(int m, int batch) {
    const int n = m * m;
    Matrix<float, MatrixFormat::Dense> A(n, n, batch);
    auto v = A.view();
    auto data = v.data();
    for (int b = 0; b < batch; ++b) {
        const int64_t base = static_cast<int64_t>(b) * v.stride();
        for (int64_t i = 0; i < static_cast<int64_t>(n) * n; ++i) data[base + i] = 0.0f;
        for (int idx = 0; idx < n; ++idx) {
            const int r = idx / m;
            const int c = idx % m;
            auto put = [&](int row, int col, float val) {
                data[base + static_cast<int64_t>(col) * v.ld() + row] = val;
            };
            // make_laplacian_2d perturbs each batch element's diagonal so the batch is
            // genuinely distinct systems; the dense reference must match it exactly or
            // the cross-check compares two different operators.
            put(idx, idx, 4.0f + 0.01f * static_cast<float>(b));
            if (r > 0)     put(idx, idx - m, -1.0f);
            if (c > 0)     put(idx, idx - 1, -1.0f);
            if (c < m - 1) put(idx, idx + 1, -1.0f);
            if (r < m - 1) put(idx, idx + m, -1.0f);
        }
    }
    return A;
}

// Where does computing k eigenpairs iteratively beat a full dense
// eigendecomposition? syev returns the whole spectrum, syevx only the k smallest,
// so this is the practical question of when to reach for which.
// Run with --gtest_also_run_disabled_tests.
TEST_F(ILUKTests, DISABLED_SyevxVsSyevThreshold) {
    struct Shape { int m; int batch; };
    const std::vector<Shape> shapes = {
        {16, 1}, {16, 64}, {16, 256}, {16, 1024},
        {32, 1}, {32, 64}, {32, 256},
        {64, 1}, {64, 16},
    };
    const std::vector<int> ks = {1, 2, 4, 8, 16, 32};
    constexpr int max_iters = 500;
    // syevx's criterion is ||r|| / (||x|| |lambda|); the smallest Laplacian
    // eigenvalues are O(1e-3), so 1e-6 is below float32 resolution here.
    constexpr float tol = 1e-3f;
    constexpr int level = 1;
    constexpr int reps = 3;

    auto seconds_since = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    std::cout << "\n[syevx vs syev] 2D Laplacian, ILU(" << level << "), tol=" << tol
              << ", max_iters=" << max_iters << ", block width = k\n";
    std::cout << "  n  batch  k  syev_s  lobpcg_s  lobpcg_it  iluk_s  iluk_it  "
                 "speedup_lobpcg  speedup_iluk  max_rel_err  note\n";

    for (const auto& s : shapes) {
        const int n = s.m * s.m;
        auto csr = make_laplacian_2d(s.m, s.batch);
        auto csr_view = csr.view();
        auto dense_ref = make_laplacian_2d_dense(s.m, s.batch);

        // syev overwrites its input, so each timed call gets a fresh copy; the copy is
        // untimed because a caller with a matrix in hand would not pay it.
        Matrix<float, MatrixFormat::Dense> dense_work(n, n, s.batch);
        UnifiedVector<float> W_full(static_cast<std::size_t>(n) * s.batch, 0.0f);

        double syev_s = std::numeric_limits<double>::quiet_NaN();
        std::string shape_note = "";
        bool have_syev = false;
        try {
            UnifiedVector<std::byte> ws(syev_buffer_size(
                *ctx, dense_work, W_full, JobType::NoEigenVectors, Uplo::Lower));
            std::vector<double> samples;
            for (int r = 0; r < reps + 1; ++r) {  // first pass is a discarded warm-up
                (void)MatrixView<float, MatrixFormat::Dense>::copy(*ctx, dense_work, dense_ref);
                ctx->wait_and_throw();
                const auto t0 = std::chrono::steady_clock::now();
                (void)syev(*ctx,
                                              dense_work,
                                              W_full,
                                              {.jobz = JobType::NoEigenVectors},
                                              ws);
                ctx->wait_and_throw();
                if (r > 0) samples.push_back(seconds_since(t0));
            }
            syev_s = median(samples);
            have_syev = true;
        } catch (const std::exception& e) {
            shape_note = std::string("syev_failed:") + e.what();
        }

        auto run_syevx = [&](int k, bool preconditioned, int& iters_out, double& max_rel_err) {
            UnifiedVector<float> W(static_cast<std::size_t>(k) * s.batch, 0.0f);
            UnifiedVector<int32_t> iters(s.batch, 0);
            SyevxInstrumentation<float> instr;
            instr.max_iterations = max_iters;
            instr.iterations_done = iters.data();

            SyevxParams<float> params;
            params.iterations = max_iters;
            params.extra_directions = 0;  // block width == k, i.e. "give me exactly k"
            params.find_largest = false;
            params.absolute_tolerance = tol;
            params.relative_tolerance = tol;
            params.instrumentation = &instr;
            params.build_preconditioner = preconditioned;
            params.iluk_params.levels_of_fill = level;

            UnifiedVector<std::byte> ws(syevx_buffer_size(
                *ctx, csr_view, W, static_cast<size_t>(k), JobType::NoEigenVectors,
                MatrixView<float, MatrixFormat::Dense>(), params));
            std::vector<double> samples;
            for (int r = 0; r < reps + 1; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                (void)syevx(*ctx, csr_view, W, static_cast<size_t>(k), ws,
                                               JobType::NoEigenVectors,
                                               MatrixView<float, MatrixFormat::Dense>(), params);
                ctx->wait_and_throw();
                if (r > 0) samples.push_back(seconds_since(t0));
            }
            iters_out = *std::max_element(iters.begin(), iters.end());

            // Cross-check against syev's spectrum: a speedup only means something if
            // the two agree on the answer. W_full holds all n eigenvalues ascending.
            max_rel_err = 0.0;
            if (have_syev) {
                for (int b = 0; b < s.batch; ++b) {
                    for (int i = 0; i < k; ++i) {
                        const double ref = W_full[static_cast<std::size_t>(b) * n + i];
                        const double got = W[static_cast<std::size_t>(b) * k + i];
                        max_rel_err = std::max(max_rel_err, std::abs(got - ref) / std::max(1e-12, std::abs(ref)));
                    }
                }
            }
            return median(samples);
        };

        for (int k : ks) {
            if (k > n / 4) continue;
            std::string note = shape_note;
            double lob_s = std::numeric_limits<double>::quiet_NaN();
            double ilu_s = std::numeric_limits<double>::quiet_NaN();
            int lob_it = -1, ilu_it = -1;
            double err_lob = 0.0, err_ilu = 0.0;
            try {
                lob_s = run_syevx(k, false, lob_it, err_lob);
            } catch (const std::exception& e) { note += std::string(" lobpcg_failed:") + e.what(); }
            try {
                ilu_s = run_syevx(k, true, ilu_it, err_ilu);
            } catch (const std::exception& e) { note += std::string(" iluk_failed:") + e.what(); }

            if (lob_it >= max_iters || ilu_it >= max_iters) note += " NOT_CONVERGED";

            std::cout << "  " << n << "  " << s.batch << "  " << k
                      << "  " << syev_s
                      << "  " << lob_s << "  " << lob_it
                      << "  " << ilu_s << "  " << ilu_it
                      << "  " << (syev_s / lob_s) << "  " << (syev_s / ilu_s)
                      << "  " << std::max(err_lob, err_ilu)
                      << "  " << (note.empty() ? "-" : note) << "\n";
        }
    }
}

// Not a correctness test: an end-to-end cost model for whether building the
// preconditioner pays for itself. Run with --gtest_also_run_disabled_tests.
TEST_F(ILUKTests, DISABLED_PreconditionerAmortizationBenchmark) {
    struct Shape { int m; int batch; };
    // Batch is swept well past the point where the GPU fills up, so the curve
    // shows where per-solve cost stops falling and the preconditioner's advantage
    // settles rather than just its small-batch behaviour.
    const std::vector<Shape> shapes = {
        {16, 1}, {16, 16}, {16, 64}, {16, 256}, {16, 1024},
        {32, 1}, {32, 16}, {32, 64}, {32, 256},
        {64, 1}, {64, 16}, {64, 64},
    };
    constexpr size_t neigs = 5;
    constexpr size_t extra_dirs = 5;
    // High enough that both configurations actually reach the tolerance: the
    // amortization question is time-to-solution, not cost of a fixed iteration count.
    constexpr int max_iters = 2000;
    // syevx's criterion is ||r|| / (||x|| |lambda|). For the smallest Laplacian
    // eigenvalues |lambda| is O(1e-3), so a 1e-6 relative target sits below float32
    // resolution and neither configuration can ever reach it.
    constexpr float tol = 1e-3f;
    constexpr int level = 1;

    auto seconds_since = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    std::cout << "\n[ILUK amortization] level=" << level << ", neigs=" << neigs
              << ", max_iters=" << max_iters << "\n";
    std::cout << "  n  batch    nnz  factor_s   apply_s  base_s  base_it  prec_s  prec_it  "
                 "solve_speedup  net_speedup  inner_s  inner_it  inner_speedup\n";
    // The host is often shared with other jobs, so single timings are unreliable;
    // report the median of several repetitions.
    constexpr int reps = 5;
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    for (const auto& s : shapes) {
        auto csr = make_laplacian_2d(s.m, s.batch);
        auto view = csr.view();
        const int n = s.m * s.m;

        auto run_syevx = [&](const ILUKPreconditioner<float>* precond, bool build_in_solver, int& iters_out) {
            UnifiedVector<float> W(neigs * s.batch, 0.0f);
            UnifiedVector<int32_t> iters(s.batch, 0);
            SyevxInstrumentation<float> instr;
            instr.max_iterations = max_iters;
            instr.iterations_done = iters.data();

            SyevxParams<float> params;
            params.iterations = max_iters;
            params.extra_directions = extra_dirs;
            params.find_largest = false;
            params.absolute_tolerance = tol;
            params.relative_tolerance = tol;
            params.preconditioner = precond;
            params.build_preconditioner = build_in_solver;
            params.iluk_params.levels_of_fill = level;
            params.instrumentation = &instr;

            UnifiedVector<std::byte> ws(syevx_buffer_size(
                *ctx, view, W, neigs, JobType::NoEigenVectors,
                MatrixView<float, MatrixFormat::Dense>(), params));
            ctx->wait_and_throw();

            // Discarded warm-up: the first launch of each kernel pays JIT and
            // clock ramp, which otherwise lands entirely on whichever run goes first.
            (void)syevx(*ctx, view, W, neigs, ws, JobType::NoEigenVectors,
                                           MatrixView<float, MatrixFormat::Dense>(), params);
            ctx->wait_and_throw();

            const auto t0 = std::chrono::steady_clock::now();
            (void)syevx(*ctx, view, W, neigs, ws, JobType::NoEigenVectors,
                                           MatrixView<float, MatrixFormat::Dense>(), params);
            ctx->wait_and_throw();
            const double elapsed = seconds_since(t0);
            iters_out = *std::max_element(iters.begin(), iters.end());
            return elapsed;
        };

        int base_iters = 0;
        std::vector<double> base_samples;
        for (int r = 0; r < reps; ++r) base_samples.push_back(run_syevx(nullptr, false, base_iters));
        const double base_s = median(base_samples);

        ILUKParams<float> iluk_params;
        iluk_params.levels_of_fill = level;

        std::vector<double> factor_samples;
        for (int r = 0; r < reps; ++r) {
            const auto tf = std::chrono::steady_clock::now();
            auto tmp = iluk_factorize(*ctx, view, iluk_params);
            ctx->wait_and_throw();
            factor_samples.push_back(seconds_since(tf));
        }
        const double factor_s = median(factor_samples);
        auto M = iluk_factorize(*ctx, view, iluk_params);
        ctx->wait_and_throw();

        // Cost of a single preconditioner application at LOBPCG block width.
        const int block = static_cast<int>(neigs + extra_dirs);
        Matrix<float, MatrixFormat::Dense> rhs(n, block, s.batch);
        Matrix<float, MatrixFormat::Dense> out(n, block, s.batch);
        (void)rhs.view().fill(*ctx, 1.0f);
        ctx->wait_and_throw();
        const auto ta = std::chrono::steady_clock::now();
        constexpr int apply_reps = 10;
        for (int r = 0; r < apply_reps; ++r) {
            (void)iluk_apply(*ctx, M, rhs, out);
        }
        ctx->wait_and_throw();
        const double apply_s = seconds_since(ta) / apply_reps;

        int prec_iters = 0;
        std::vector<double> prec_samples;
        for (int r = 0; r < reps; ++r) prec_samples.push_back(run_syevx(&M, false, prec_iters));
        const double prec_s = median(prec_samples);

        // The in-solver path forms the factor from syevx's own workspace, so this
        // one number is the honest end-to-end cost: no separate factorization to
        // add on afterwards, and the allocation is already inside the pool.
        int inner_iters = 0;
        std::vector<double> inner_samples;
        for (int r = 0; r < reps; ++r) inner_samples.push_back(run_syevx(nullptr, true, inner_iters));
        const double inner_s = median(inner_samples);

        const double solve_speedup = base_s / prec_s;
        const double net_speedup = base_s / (prec_s + factor_s);
        const double inner_speedup = base_s / inner_s;

        std::cout << "  " << n << "  " << s.batch << "  " << csr.nnz()
                  << "  " << factor_s << "  " << apply_s
                  << "  " << base_s << "  " << base_iters
                  << "  " << prec_s << "  " << prec_iters
                  << "  " << solve_speedup << "  " << net_speedup
                  << "  " << inner_s << "  " << inner_iters << "  " << inner_speedup << "\n";
    }
}

TEST_F(ILUKTests, DISABLED_FactorLevelStructure) {
    struct Shape { int n; int batch; float density; };
    const std::vector<Shape> shapes = {{256, 1, 0.02f}, {1024, 1, 0.01f}, {4096, 1, 0.003f}};
    for (int level : {0, 1, 2}) {
        for (const auto& s : shapes) {
            auto csr = csr_generators::random_sparse_hermitian_csr<float>(s.n, s.density, s.batch, 1234u, 2.0f, true);
            ILUKParams<float> p; p.levels_of_fill = level;
            auto M = iluk_factorize(*ctx, csr, p);
            auto lu = M.lu.view();
            auto ro = lu.row_offsets(); auto ci = lu.col_indices();
            const int n = s.n;
            // Depth of the unit-lower-triangular forward solve dependency DAG.
            std::vector<int> lvlL(n, 0), lvlU(n, 0);
            for (int i = 0; i < n; ++i)
                for (int q = ro[i]; q < ro[i+1]; ++q) {
                    int j = ci[q];
                    if (j < i) lvlL[i] = std::max(lvlL[i], lvlL[j] + 1);
                }
            for (int i = n-1; i >= 0; --i)
                for (int q = ro[i]; q < ro[i+1]; ++q) {
                    int j = ci[q];
                    if (j > i) lvlU[i] = std::max(lvlU[i], lvlU[j] + 1);
                }
            const int depthL = *std::max_element(lvlL.begin(), lvlL.end()) + 1;
            const int depthU = *std::max_element(lvlU.begin(), lvlU.end()) + 1;
            std::cout << "  level=" << level << " n=" << n << " lu_nnz=" << lu.nnz()
                      << " nnz/row=" << static_cast<double>(lu.nnz())/n
                      << "  L_depth=" << depthL << " (avg " << static_cast<double>(n)/depthL << " rows/level)"
                      << "  U_depth=" << depthU << " (avg " << static_cast<double>(n)/depthU << " rows/level)\n";
        }
    }
}

#endif  // BATCHLAS_HAS_GPU_BACKEND
