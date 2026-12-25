// SPDX-License-Identifier: MIT
// How far each BATCHLAS_SELECT mode is from the fastest kernel, on random shapes of gemm, trsm and
// syev: every candidate pinned, then the three modes, in rotated rounds on the same operands.
//
//   select_pilot_benchmark [shapes=30] [seed=1] [ops=gemm,trsm,syev] [device=gpu]
//
// One CSV line per shape, then a summary per op and dtype. Shapes share one race state, as in an
// application; two seeds give two independent races. evidence: docs/design/rules-and-race.md

#include <batchlas/backend_config.h>
#include <batchlas/blas/functions.hh>
#include <batchlas/util/env.hh>

#include <src/ops/gemm/choice.hh>
#include <src/ops/syev/choice.hh>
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
#include <string>
#include <vector>

using namespace batchlas;

namespace {

#if BATCHLAS_HAS_CUDA_BACKEND
constexpr Backend kBackend = Backend::CUDA;
#elif BATCHLAS_HAS_ROCM_BACKEND
constexpr Backend kBackend = Backend::ROCM;
#elif BATCHLAS_HAS_SYCL_BACKEND
constexpr Backend kBackend = Backend::SYCL;
#else
constexpr Backend kBackend = Backend::NETLIB;
#endif

constexpr int kRounds = 8;
constexpr int kMaxRaceCalls = 200;
constexpr double kMaxBytes = 512.0 * 1024 * 1024;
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
    int log_uniform(int lo, int hi) {
        std::uniform_real_distribution<double> d(std::log(double(lo)), std::log(double(hi) + 1.0));
        return std::clamp(int(std::exp(d(rng_))), lo, hi);
    }
    bool coin() { return (rng_() & 1u) != 0; }
    // A batch of 128 to 16384 items that keeps the operands under kMaxBytes.
    int batch(double bytes_per_item) {
        return std::min(log_uniform(128, 16384), std::max(1, int(kMaxBytes / bytes_per_item)));
    }

private:
    std::mt19937 rng_;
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

const std::vector<std::string> kModes{"tables", "rules", "race"};

// Seconds per mode over the best arm's, appended to `scores` and printed.
void measure(const Problem& p, std::string_view dtype, std::vector<Score>& scores) {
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
        } catch (const batchlas::exception&) {}  // cannot run this shape
    }
    // Race first: exactly what a caller would live through, warm-up runs included.
    double race_s = 0.0;
    int race_calls = 0;
    {
        ScopedEnvVar mode("BATCHLAS_SELECT", "race");
        const std::size_t open = select::race::open_races();
        do {
            race_s += p.call();
            ++race_calls;
        } while (select::race::open_races() > open && race_calls < kMaxRaceCalls);
    }
    for (const std::string& m : kModes) rows.push_back({m, false});
    for (int r = 0; r < kRounds; ++r) {
        double lead = 0.0;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            Row& row = rows[(i + std::size_t(r)) % rows.size()];
            if (row.pinned && row.s.size() < std::size_t(r)) continue;  // dropped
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
                if (row.pinned && row.s.back() > kDropArm * lead) row.s.clear();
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
    std::printf(",%d,%.1f\n", race_calls, race_s / b - race_calls);
    std::fflush(stdout);
}

template <typename Scalar>
void run(Queue& q, const std::string& ops, int shapes, unsigned seed) {
    using Make = Problem (*)(Queue&, Shapes&);
    const std::pair<std::string, Make> all[]{{"gemm", gemm_problem<Scalar>},
                                             {"trsm", trsm_problem<Scalar>},
                                             {"syev", syev_problem<Scalar>}};
    for (const auto& [op, make] : all) {
        if (("," + ops + ",").find("," + op + ",") == std::string::npos) continue;
        Shapes s(seed);
        std::vector<Score> scores(kModes.size());
        for (int i = 0; i < shapes; ++i) measure(make(q, s), select::dtype_name<Scalar>(), scores);
        for (std::size_t m = 0; m < kModes.size(); ++m)
            std::printf("# %s %s %-6s geomean %+.1f%%  over 1.1x %d/%d  over 1.5x %d/%d\n", op.c_str(),
                        std::string(select::dtype_name<Scalar>()).c_str(), kModes[m].c_str(),
                        100.0 * (std::exp(scores[m].log_sum / scores[m].count) - 1.0), scores[m].over_10,
                        scores[m].count, scores[m].over_50, scores[m].count);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const int shapes = argc > 1 ? std::stoi(argv[1]) : 30;
    const unsigned seed = argc > 2 ? unsigned(std::stoul(argv[2])) : 1u;
    const std::string ops = argc > 3 ? argv[3] : "gemm,trsm,syev";
    ScopedEnvVar cache("BATCHLAS_RACE_CACHE", "off");
    Queue q(Device(argc > 4 ? argv[4] : "gpu"), kBackend);
    std::printf("# device %s seed %u\nop,dtype,shape,best_arm,best_ms,tables,rules,race,race_calls,race_lost_calls\n",
                q.device().get_name().c_str(), seed);
    run<float>(q, ops, shapes, seed);
    run<std::complex<float>>(q, ops, shapes, seed);
    return 0;
}
