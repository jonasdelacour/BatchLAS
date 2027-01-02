// SPDX-License-Identifier: MIT
// How far each BATCHLAS_SELECT mode is from the fastest kernel, on random shapes: every
// candidate pinned, then the three modes, in rotated rounds on the same operands.
//
//   select_pilot_benchmark [shapes=30] [seed=1] [ops=all] [device=gpu] [mib=512]
//
// With "sizes=8,64,512" for shapes, every op runs once per size n on n x n operands (one right-hand side
// for the solves), float, or complex where the op is complex only: the data of docs/pages/speed.csv.
//
// One CSV line per shape, then a summary per op and dtype. Shapes share one race state, as in an
// application; two seeds give two independent races. evidence: docs/design/rules-and-race.md

#include <batchlas/backend_config.h>
#include <batchlas/blas/functions.hh>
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
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

using namespace batchlas;

namespace {

#if defined(BATCHLAS_PILOT_CPU)  // select_pilot_cpu_benchmark (CMakeLists.txt)
constexpr Backend kBackend = Backend::NETLIB;
#elif BATCHLAS_HAS_CUDA_BACKEND
constexpr Backend kBackend = Backend::CUDA;
#elif BATCHLAS_HAS_ROCM_BACKEND
constexpr Backend kBackend = Backend::ROCM;
#elif BATCHLAS_HAS_SYCL_BACKEND
constexpr Backend kBackend = Backend::SYCL;
#else
constexpr Backend kBackend = Backend::NETLIB;
#endif

constexpr int kRounds = 8;
constexpr int kMaxRaceCalls = 200000;  // a race may wait thousands of short calls before it tries the next arm
double g_max_bytes = 512.0 * 1024 * 1024;  // of operands per shape
constexpr double kDropArm = 4.0;  // an arm this far behind after a round is not timed again

// One shape: call() runs the public op once under the current settings and returns its seconds.
struct Problem {
    std::string op, shape;
    std::vector<std::string> arms;
    std::function<double()> call;
};

template <typename F>
double timed(Queue& q, F&& f) {
    q.wait();
    const auto t0 = std::chrono::steady_clock::now();
    f();
    q.wait();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

template <typename Scalar>
constexpr double item_bytes = sizeof(Scalar);

template <typename Candidates>
std::vector<std::string> spellings(const Candidates& cs) {
    std::vector<std::string> out;
    for (const auto& c : cs) out.push_back(select::to_string(c));
    return out;
}

class Shapes {
public:
    explicit Shapes(unsigned seed) : rng_(seed) {}
    void fix(int n) { fixed_ = n; }  // every size is n from here on, and coin() is the plain case
    bool fixed() const { return fixed_ > 0; }
    int log_uniform(int lo, int hi) {
        if (fixed()) return fixed_;
        std::uniform_real_distribution<double> d(std::log(double(lo)), std::log(double(hi) + 1.0));
        return std::clamp(int(std::exp(d(rng_))), lo, hi);
    }
    bool coin() { return fixed() || (rng_() & 1u) != 0; }
    // A batch of 128 to 16384 items that keeps the operands under g_max_bytes.
    int batch(double bytes_per_item) {
        return std::min(fixed() ? 16384 : log_uniform(128, 16384), std::max(1, int(g_max_bytes / bytes_per_item)));
    }

private:
    std::mt19937 rng_;
    int fixed_ = 0;
};

template <typename Scalar>
Problem gemm_problem(Queue& q, Shapes& s) {
    using M = Matrix<Scalar>;
    const int m = s.log_uniform(8, 1024), n = s.log_uniform(8, 1024), k = s.log_uniform(8, 512);
    const int batch = s.batch(item_bytes<Scalar> * (double(m) * k + double(k) * n + double(m) * n));
    const Transpose ta = s.coin() ? Transpose::NoTrans : Transpose::ConjTrans;
    const Transpose tb = s.coin() ? Transpose::NoTrans : Transpose::ConjTrans;
    const bool a_n = ta == Transpose::NoTrans, b_n = tb == Transpose::NoTrans;
    auto A = std::make_shared<M>(M::Random(a_n ? m : k, a_n ? k : m, false, batch, 1));
    auto B = std::make_shared<M>(M::Random(b_n ? k : n, b_n ? n : k, false, batch, 2));
    auto C = std::make_shared<M>(M::Zeros(m, n, batch));
    return {"gemm",
            std::string(a_n ? "N" : "C") + (b_n ? "N" : "C") + " m=" + std::to_string(m) + " n=" + std::to_string(n) +
                " k=" + std::to_string(k) + " batch=" + std::to_string(batch),
            spellings(ops::gemm::candidates<Scalar>()), [=, &q] {
                return timed(q, [&] {
                    (void)gemm<kBackend, Scalar>(q, A->view(), B->view(), C->view(), Scalar(1), Scalar(0), ta, tb,
                                                 ComputePrecision::Default);
                });
            }};
}

template <typename Scalar>
Problem trsm_problem(Queue& q, Shapes& s) {
    using M = Matrix<Scalar>;
    const int order = s.log_uniform(1, 768), rhs = s.log_uniform(1, 1024);
    const int batch = s.batch(item_bytes<Scalar> * (double(order) * order + 2.0 * order * rhs));
    const Side side = s.coin() ? Side::Left : Side::Right;
    const Transpose ta = s.coin() ? Transpose::NoTrans : Transpose::ConjTrans;
    const int rows = side == Side::Left ? order : rhs, cols = side == Side::Left ? rhs : order;
    auto A = std::make_shared<M>(M::RandomTriangular(order, Uplo::Lower, Diag::NonUnit, batch));
    // A strong diagonal: the solution stays finite, so no arm times denormals or NaNs.
    A->view().fill_diagonal(q, Scalar(typename base_type<Scalar>::type(order + 1))).wait();
    auto B0 = std::make_shared<M>(M::Random(rows, cols, false, batch, 2));
    auto X = std::make_shared<M>(M::Zeros(rows, cols, batch));
    return {"trsm",
            std::string(side == Side::Left ? "L" : "R") + (ta == Transpose::NoTrans ? "N" : "C") +
                " order=" + std::to_string(order) + " q=" + std::to_string(rhs) + " batch=" + std::to_string(batch),
            spellings(ops::trsm::candidates<Scalar>()), [=, &q] {
                (void)MatrixView<Scalar>::copy(q, X->view(), B0->view());
                return timed(q, [&] {
                    (void)trsm<kBackend, Scalar>(q, A->view(), X->view(), Scalar(1), side, Uplo::Lower, ta,
                                                 Diag::NonUnit);
                });
            }};
}

template <typename Scalar>
Problem syev_problem(Queue& q, Shapes& s) {
    using M = Matrix<Scalar>;
    using Real = typename base_type<Scalar>::type;
    const int n = s.log_uniform(2, 512);
    const int batch = std::min(s.batch(item_bytes<Scalar> * 8.0 * n * n), n > 128 ? 256 : 16384);
    const JobType jobz = s.coin() ? JobType::EigenVectors : JobType::NoEigenVectors;
    auto A0 = std::make_shared<M>(M::Random(n, n, true, batch, 1));
    auto A = std::make_shared<M>(M::Zeros(n, n, batch));
    auto w = std::make_shared<UnifiedVector<Real>>(std::size_t(n) * batch);
    auto ws = std::make_shared<UnifiedVector<std::byte>>();
    return {"syev",
            std::string(jobz == JobType::EigenVectors ? "V" : "N") + " n=" + std::to_string(n) +
                " batch=" + std::to_string(batch),
            spellings(ops::syev::candidates<Scalar>()), [=, &q] {
                (void)MatrixView<Scalar>::copy(q, A->view(), A0->view());
                const std::size_t need = syev_buffer_size<kBackend, Scalar>(q, A->view(), w->to_span(), jobz,
                                                                          Uplo::Lower);
                if (ws->size() < need) {
                    q.wait();
                    ws->resize(need);
                }
                return timed(q, [&] {
                    (void)syev<kBackend, Scalar>(q, A->view(), w->to_span(), jobz, Uplo::Lower, ws->to_span());
                });
            }};
}

// The operands of the ops below: each call copies A0 to A and B0 to B, then runs on A, B and C.
template <typename Scalar>
struct Operands {
    using M = Matrix<Scalar>;
    using Real = typename base_type<Scalar>::type;
    M A0, A, B0, B, C;
    UnifiedVector<Scalar> tau;
    UnifiedVector<Real> w;
    UnifiedVector<int64_t> pivots;
    UnifiedVector<int32_t> info;
    UnifiedVector<std::byte> ws;
};

template <typename F>
void with_workspace(Queue& q, UnifiedVector<std::byte>& ws, std::size_t need, F&& f) {
    if (ws.size() < need) {
        q.wait();
        ws.resize(need);
    }
    f(ws.to_span());
}

// n x n (A) and n x r (B, C) operands: Hermitian positive definite A, factored first where the op
// takes a factor.
template <typename Scalar>
Problem square_problem(Queue& q, Shapes& s, const std::string& op, std::vector<std::string> arms) {
    using V = MatrixView<Scalar>;
    constexpr Backend B = kBackend;
    const bool wide_range = op == "trmm" || op == "potrs" || op == "getrs" || op == "sytrs";
    const int n = s.log_uniform(2, wide_range ? 768 : 512);
    const int r = s.fixed() && op != "trmm" ? 1 : s.log_uniform(1, 256);
    const bool pencil = op == "sygst" || op == "sygvd"; // B is a second n x n matrix
    const int cols = pencil || op == "getri" ? n : r;
    const int batch = std::min(s.batch(item_bytes<Scalar> * (6.0 * n * n + 3.0 * n * cols)), n > 128 ? 512 : 16384);
    using M = Matrix<Scalar>;
    auto o = std::make_shared<Operands<Scalar>>(Operands<Scalar>{
        M(n, n, batch), M(n, n, batch), M::Random(n, cols, false, batch, 2), M(n, cols, batch), M(n, cols, batch)});
    o->pivots.resize(std::size_t(n) * batch);
    o->w.resize(std::size_t(n) * batch);
    o->info.resize(batch);
    o->A0.view().fill_random_spd(q, 1).wait();
    if (pencil) o->B0.view().fill_random_spd(q, 2).wait();
    const V A0 = o->A0.view(), A = o->A.view(), B0 = o->B0.view(), X = o->B.view(), C = o->C.view();
    const Uplo lo = Uplo::Lower;
    const auto piv = o->pivots.to_span();
    const auto w = o->w.to_span();
    const auto info = o->info.to_span();
    const auto with = [&q, o](std::size_t need, auto f) { with_workspace(q, o->ws, need, f); };
    const auto cholesky = [=, &q](const V& m) {
        with(potrf_buffer_size<B, Scalar>(q, m, lo), [&](auto ws) { potrf<B, Scalar>(q, m, lo, ws, info).wait(); });
    };
    if (op == "potri" || op == "potrs") cholesky(A0);
    if (op == "sygst") cholesky(B0);
    if (op == "getri" || op == "getrs")
        with(getrf_buffer_size<B, Scalar>(q, A0), [&](auto ws) { getrf<B, Scalar>(q, A0, piv, ws, info).wait(); });
    if (op == "sytrs")
        with(sytrf_buffer_size<B, Scalar>(q, A0, lo),
             [&](auto ws) { sytrf<B, Scalar>(q, A0, lo, piv, ws, info).wait(); });
    std::function<std::size_t()> size = [] { return std::size_t(0); };
    std::function<void(Span<std::byte>)> go;
    if (op == "trmm") {
        go = [=, &q](auto) {
            trmm<B, Scalar>(q, A, X, C, Scalar(1), Side::Left, lo, Transpose::NoTrans, Diag::NonUnit);
        };
    } else if (op == "potrs") {
        go = [=, &q](auto) { potrs<B, Scalar>(q, A, X, lo); };
    } else if (op == "getrf") {
        size = [=, &q] { return getrf_buffer_size<B, Scalar>(q, A); };
        go = [=, &q](auto ws) { getrf<B, Scalar>(q, A, piv, ws, info); };
    } else if (op == "getri") {
        size = [=, &q] { return getri_buffer_size<B, Scalar>(q, A); };
        go = [=, &q](auto ws) { getri<B, Scalar>(q, A, C, piv, ws, info); };
    } else if (op == "getrs") {
        size = [=, &q] { return getrs_buffer_size<B, Scalar>(q, A, X, Transpose::NoTrans); };
        go = [=, &q](auto ws) { getrs<B, Scalar>(q, A, X, Transpose::NoTrans, piv, ws); };
    } else if (op == "gesv") {
        size = [=, &q] { return gesv_buffer_size<B, Scalar>(q, A, X); };
        go = [=, &q](auto ws) { gesv<B, Scalar>(q, A, X, piv, ws, info); };
    } else if (op == "posv") {
        size = [=, &q] { return posv_buffer_size<B, Scalar>(q, A, X, lo); };
        go = [=, &q](auto ws) { posv<B, Scalar>(q, A, X, lo, ws, info); };
    } else if (op == "potrf") {
        size = [=, &q] { return potrf_buffer_size<B, Scalar>(q, A, lo); };
        go = [=, &q](auto ws) { potrf<B, Scalar>(q, A, lo, ws, info); };
    } else if (op == "potri") {
        size = [=, &q] { return potri_buffer_size<B, Scalar>(q, A, lo); };
        go = [=, &q](auto ws) { potri<B, Scalar>(q, A, lo, false, ws, info); };
    } else if (op == "sygst") {
        size = [=, &q] { return sygst_buffer_size<B, Scalar>(q, A, X, 1, lo); };
        go = [=, &q](auto ws) { sygst<B, Scalar>(q, A, X, 1, lo, ws); };
    } else if (op == "sygvd") {
        size = [=, &q] { return sygvd_buffer_size<B, Scalar>(q, A, X, w, 1, JobType::EigenVectors, lo); };
        go = [=, &q](auto ws) { sygvd<B, Scalar>(q, A, X, w, 1, JobType::EigenVectors, lo, ws, info); };
    } else if (op == "sytrf") {
        size = [=, &q] { return sytrf_buffer_size<B, Scalar>(q, A, lo); };
        go = [=, &q](auto ws) { sytrf<B, Scalar>(q, A, lo, piv, ws, info); };
    } else if (op == "sytrs") {
        size = [=, &q] { return sytrs_buffer_size<B, Scalar>(q, A, X, lo); };
        go = [=, &q](auto ws) { sytrs<B, Scalar>(q, A, X, lo, piv, ws); };
    } else {
        size = [=, &q] { return sysv_buffer_size<B, Scalar>(q, A, X, lo); };
        go = [=, &q](auto ws) { sysv<B, Scalar>(q, A, X, lo, piv, ws, info); };
    }
    return {op, "n=" + std::to_string(n) + " r=" + std::to_string(r) + " batch=" + std::to_string(batch), arms,
            [=, &q] {
                V::copy(q, A, A0);
                V::copy(q, X, B0);
                double t = 0.0;
                with(size(), [&](auto ws) { t = timed(q, [&] { go(ws); }); });
                return t;
            }};
}

// The rest: products, QR, SVD, gemv and spmm. A is m x n; B and C are what the op needs.
template <typename Scalar>
Problem general_problem(Queue& q, Shapes& s, const std::string& op, std::vector<std::string> arms) {
    using M = Matrix<Scalar>;
    using V = MatrixView<Scalar>;
    using Real = typename base_type<Scalar>::type;
    constexpr Backend B = kBackend;
    constexpr bool kComplex = !std::is_same_v<Scalar, Real>;
    const bool svd = op == "gesvd", qr = op == "geqrf" || op == "orgqr" || op == "ormqr";
    const int top = svd ? 128 : qr ? 512 : 1024;
    int m = s.log_uniform(2, top), n = s.log_uniform(1, top);
    if (qr || svd) {
        if (m < n) std::swap(m, n);
    }
    const bool rank_k = op == "herk" || op == "syrk" || op == "her2k" || op == "syr2k";
    const bool symmetric_a = op == "hemm" || op == "symm";
    const int ar = m, ac = symmetric_a ? m : n; // A
    const int cr = m;                           // C
    const int cc = rank_k || svd || op == "ormqr" ? m : n;
    const int batch = std::min(s.batch(item_bytes<Scalar> * (2.0 * ar * ac + 2.0 * m * n + 2.0 * cr * cc)),
                               (qr || svd) && m > 128 ? 512 : 16384);
    auto o = std::make_shared<Operands<Scalar>>(
        Operands<Scalar>{M::Random(ar, ac, symmetric_a, batch, 1), M(ar, ac, batch),
                         M::Random(m, op == "ormqr" ? m : n, false, batch, 2), M(m, op == "ormqr" ? m : n, batch),
                         M::Zeros(cr, cc, batch)});
    const V A0 = o->A0.view(), A = o->A.view(), B0 = o->B0.view(), X = o->B.view(), C = o->C.view();
    o->tau.resize(std::size_t(n) * batch);
    o->w.resize(std::size_t(n) * batch);
    o->info.resize(batch);
    const auto tau = o->tau.to_span();
    const auto w = o->w.to_span();
    const auto info = o->info.to_span();
    const auto with = [&q, o](std::size_t need, auto f) { with_workspace(q, o->ws, need, f); };
    if (op == "orgqr" || op == "ormqr")
        with(geqrf_buffer_size<B, Scalar>(q, A0, tau), [&](auto ws) { geqrf<B, Scalar>(q, A0, tau, ws).wait(); });
    const Uplo lo = Uplo::Lower;
    const Transpose nt = Transpose::NoTrans;
    std::function<std::size_t()> size = [] { return std::size_t(0); };
    std::function<void(Span<std::byte>)> go;
    if (op == "gemv") {
        const VectorView<Scalar> x(X.data(), n, batch, 1, m * n), y(C.data(), m, batch, 1, m * n);
        go = [=, &q](auto) { gemv<B, Scalar>(q, A, x, y, Scalar(1), Scalar(0), nt); };
    } else if (op == "geqrf") {
        size = [=, &q] { return geqrf_buffer_size<B, Scalar>(q, A, tau); };
        go = [=, &q](auto ws) { geqrf<B, Scalar>(q, A, tau, ws); };
    } else if (op == "orgqr") {
        size = [=, &q] { return orgqr_buffer_size<B, Scalar>(q, A, tau); };
        go = [=, &q](auto ws) { orgqr<B, Scalar>(q, A, tau, ws); };
    } else if (op == "ormqr") {
        const Transpose h = kComplex ? Transpose::ConjTrans : Transpose::Trans;
        size = [=, &q] { return ormqr_buffer_size<B, Scalar>(q, A, X, Side::Left, h, tau, 0); };
        go = [=, &q](auto ws) { ormqr<B, Scalar>(q, A, X, Side::Left, h, tau, ws, 0); };
    } else if (op == "gesvd") {
        const SvdVectors none = SvdVectors::None;
        size = [=, &q] { return gesvd_buffer_size<B, Scalar>(q, A, w, C, X, none, none); };
        go = [=, &q](auto ws) { gesvd<B, Scalar>(q, A, w, C, X, none, none, ws, info); };
    } else if (op == "symm") {
        go = [=, &q](auto) { symm<B, Scalar>(q, A, X, C, Scalar(1), Scalar(0), Side::Left, lo); };
    } else if (op == "syrk") {
        go = [=, &q](auto) { syrk<B, Scalar>(q, A, C, Scalar(1), Scalar(0), lo, nt); };
    } else if (op == "syr2k") {
        go = [=, &q](auto) { syr2k<B, Scalar>(q, A, X, C, Scalar(1), Scalar(0), lo, nt); };
    } else if constexpr (kComplex) {
        if (op == "hemm") go = [=, &q](auto) { hemm<B, Scalar>(q, A, X, C, Scalar(1), Scalar(0), Side::Left, lo); };
        if (op == "herk") go = [=, &q](auto) { herk<B, Scalar>(q, A, C, Real(1), Real(0), lo, nt); };
        if (op == "her2k") go = [=, &q](auto) { her2k<B, Scalar>(q, A, X, C, Scalar(1), Real(0), lo, nt); };
    }
    return {op, "m=" + std::to_string(m) + " n=" + std::to_string(n) + " batch=" + std::to_string(batch), arms,
            [=, &q] {
                V::copy(q, A, A0);
                V::copy(q, X, B0);
                double t = 0.0;
                with(size(), [&](auto ws) { t = timed(q, [&] { go(ws); }); });
                return t;
            }};
}

template <typename Scalar>
Problem spmm_problem(Queue& q, Shapes& s) {
    using Csr = Matrix<Scalar, MatrixFormat::CSR>;
    using M = Matrix<Scalar>;
    const int n = s.log_uniform(16, 1024), r = s.fixed() ? 1 : s.log_uniform(1, 64);
    const int batch = std::min(s.batch(item_bytes<Scalar> * (0.2 * n * n + 2.0 * n * r)), 2048);
    auto A = std::make_shared<Csr>(Csr::RandomSparseHermitian(n, 0.05f, batch));
    auto X = std::make_shared<M>(M::Random(n, r, false, batch, 2));
    auto Y = std::make_shared<M>(M::Zeros(n, r, batch));
    auto ws = std::make_shared<UnifiedVector<std::byte>>();
    const Transpose nt = Transpose::NoTrans;
    return {"spmm", "n=" + std::to_string(n) + " r=" + std::to_string(r) + " batch=" + std::to_string(batch),
            spellings(ops::spmm::candidates<Scalar>()), [=, &q] {
                double t = 0.0;
                with_workspace(
                    q, *ws,
                    spmm_buffer_size<kBackend>(q, A->view(), X->view(), Y->view(), Scalar(1), Scalar(0), nt, nt),
                    [&](auto w) {
                        t = timed(q, [&] {
                            (void)spmm<kBackend>(q, A->view(), X->view(), Y->view(), Scalar(1), Scalar(0), nt, nt, w);
                        });
                    });
                return t;
            }};
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Score {
    double log_sum = 0.0;
    int over_10 = 0, over_50 = 0, count = 0;
    void add(double ratio) {
        log_sum += std::log(ratio);
        over_10 += ratio > 1.1;
        over_50 += ratio > 1.5;
        ++count;
    }
};

#if defined(BATCHLAS_PILOT_CPU)
constexpr bool kRaces = false;  // a CPU queue takes its rules, except for gemv
const std::vector<std::string> kModes{"rules"};
#else
constexpr bool kRaces = true;
const std::vector<std::string> kModes{"rules", "race"};
#endif

// Seconds per mode over the best arm's, appended to `scores` and printed.
// keep_vendor: time the vendor library to the end, however far behind it is.
void measure(const Problem& p, std::string_view dtype, std::vector<Score>& scores, bool keep_vendor) {
    struct Row {
        std::string name;
        bool pinned;
        std::vector<double> s{};
    };
    std::vector<Row> rows;
    for (const std::string& a : p.arms) {
        try {
            select::ScopedPin<ops::syev::SyevChoice> pin(p.op, a, select::StrictPin{});
            (void)p.call();
            rows.push_back({a, true});
        } catch (const batchlas::exception&) {
        } // cannot run this shape
    }
    if (rows.empty()) {
        std::printf("# %s %s %s: no kernel runs here\n", p.op.c_str(), std::string(dtype).c_str(), p.shape.c_str());
        return;
    }
    // Race first: exactly what a caller would live through, warm-up runs included. The races of the
    // ops inside this one count too: an op with one kernel settles at once, before its children do.
    double race_s = 0.0;
    int race_calls = 0;
    if (kRaces) {
        ScopedEnvVar mode("BATCHLAS_SELECT", "race");
        // Not open_races(): a race inside an arm that lost stays open, and no later call runs it.
        std::size_t before = 0;
        do {
            before = select::race::raced_calls();
            race_s += p.call();
            ++race_calls;
        } while (select::race::raced_calls() > before && race_calls < kMaxRaceCalls);
    }
    for (const std::string& m : kModes)
        rows.push_back({m, false});
    for (int r = 0; r < kRounds; ++r) {
        double lead = 0.0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            Row& row = rows[(i + std::size_t(r)) % rows.size()];
            if (row.pinned && row.s.size() < std::size_t(r)) continue; // dropped
            if (row.pinned) {
                select::ScopedPin<ops::syev::SyevChoice> pin(p.op, row.name, select::StrictPin{});
                row.s.push_back(p.call());
            } else {
                ScopedEnvVar mode("BATCHLAS_SELECT", row.name.c_str());
                row.s.push_back(p.call());
            }
        }
        for (const Row& row : rows)
            if (row.s.size() > std::size_t(r) && (lead == 0.0 || row.s.back() < lead)) lead = row.s.back();
        if (r == 0)
            for (Row& row : rows)
                if (row.pinned && row.s.back() > kDropArm * lead && !(keep_vendor && row.name == "vendor"))
                    row.s.clear();
    }
    const Row* best = nullptr;
    for (const Row& row : rows)
        if (row.s.size() == kRounds && (!best || median(row.s) < median(best->s))) best = &row;
    const Row* arm = nullptr;
    for (const Row& row : rows)
        if (row.pinned && row.s.size() == kRounds && (!arm || median(row.s) < median(arm->s))) arm = &row;
    const double b = median(best->s);
    std::printf("%s,%s,%s,%s,%.4f", p.op.c_str(), std::string(dtype).c_str(), p.shape.c_str(),
                arm ? arm->name.c_str() : "-", b * 1e3);
    for (std::size_t m = 0; m < kModes.size(); ++m) {
        const double ratio = median(rows[rows.size() - kModes.size() + m].s) / b;
        scores[m].add(ratio);
        std::printf(",%.3f", ratio);
    }
    // Lost time in calls of the best kernel: what the race cost over always knowing the answer.
    if (kRaces) std::printf(",%d,%.1f", race_calls, race_s / b - race_calls);
    std::printf(",");
    for (const Row& row : rows)
        if (row.name == "vendor" && row.s.size() == kRounds) std::printf("%.4f", median(row.s) * 1e3);
    std::printf("\n");
    std::fflush(stdout);
}

template <typename Scalar>
void run(Queue& q, const std::string& ops, int shapes, unsigned seed, const std::vector<int>& sizes) {
    using Make = std::function<Problem(Queue&, Shapes&)>;
    std::vector<std::pair<std::string, Make>> all{{"gemm", gemm_problem<Scalar>},
                                                  {"trsm", trsm_problem<Scalar>},
                                                  {"syev", syev_problem<Scalar>},
                                                  {"spmm", spmm_problem<Scalar>}};
#define ADD_OP(kind, op) \
    all.emplace_back(#op, [](Queue& ctx, Shapes& s) { \
        return kind##_problem<Scalar>(ctx, s, #op, spellings(ops::op::candidates<Scalar>())); \
    });
    ADD_OP(square, gesv) ADD_OP(square, getrf) ADD_OP(square, getri) ADD_OP(square, getrs)
    ADD_OP(square, posv) ADD_OP(square, potrf) ADD_OP(square, potri) ADD_OP(square, potrs)
    ADD_OP(square, sygst) ADD_OP(square, sygvd) ADD_OP(square, sysv) ADD_OP(square, sytrf)
    ADD_OP(square, sytrs) ADD_OP(square, trmm)
    ADD_OP(general, gemv) ADD_OP(general, geqrf) ADD_OP(general, gesvd) ADD_OP(general, orgqr)
    ADD_OP(general, ormqr) ADD_OP(general, symm) ADD_OP(general, syr2k) ADD_OP(general, syrk)
    if constexpr (!std::is_same_v<Scalar, float>) {
        ADD_OP(general, hemm) ADD_OP(general, her2k) ADD_OP(general, herk)
    }
#undef ADD_OP
    for (const auto& [op, make] : all) {
        if (ops != "all" && ("," + ops + ",").find("," + op + ",") == std::string::npos) continue;
        Shapes s(seed);
        std::vector<Score> scores(kModes.size());
        for (int i = 0; i < shapes; ++i) {
            if (!sizes.empty()) s.fix(sizes[std::size_t(i)]);
            measure(make(q, s), select::dtype_name<Scalar>(), scores, !sizes.empty());
        }
        for (std::size_t m = 0; scores[0].count > 0 && m < kModes.size(); ++m)
            std::printf("# %s %s %-6s geomean %+.1f%%  over 1.1x %d/%d  over 1.5x %d/%d\n", op.c_str(),
                        std::string(select::dtype_name<Scalar>()).c_str(), kModes[m].c_str(),
                        100.0 * (std::exp(scores[m].log_sum / scores[m].count) - 1.0), scores[m].over_10,
                        scores[m].count, scores[m].over_50, scores[m].count);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> sizes;
    if (argc > 1 && std::string(argv[1]).rfind("sizes=", 0) == 0) {
        std::istringstream list(argv[1] + 6);
        for (std::string n; std::getline(list, n, ',');) sizes.push_back(std::stoi(n));
    }
    const int shapes = !sizes.empty() ? int(sizes.size()) : argc > 1 ? std::stoi(argv[1]) : 30;
    const unsigned seed = argc > 2 ? unsigned(std::stoul(argv[2])) : 1u;
    const std::string ops = argc > 3 ? argv[3] : "all";
    if (argc > 5) g_max_bytes = std::stod(argv[5]) * 1024 * 1024;
    ScopedEnvVar cache("BATCHLAS_RACE_CACHE", "off");
    ScopedEnvVar reference("BATCHLAS_SELECT", "rules");  // inside the pinned runs; each mode sets its own
    Queue q(Device(argc > 4 ? argv[4] : kRaces ? "gpu" : "cpu"), kBackend);
    std::printf("# device %s seed %u\nop,dtype,shape,best_arm,best_ms,rules%s,vendor_ms\n",
                q.device().get_name().c_str(), seed, kRaces ? ",race,race_calls,race_lost_calls" : "");
    run<float>(q, ops, shapes, seed, sizes);
    run<std::complex<float>>(q, !sizes.empty() && ops == "all" ? "hemm,herk,her2k" : ops, shapes, seed, sizes);
    return 0;
}
