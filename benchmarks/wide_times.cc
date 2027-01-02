// Times every kernel of syrk, syr2k, gemv and gemm on wide shapes. usage: wide_times OP[,OP] [max_batch]
// One line per shape: T,op,dtype,shape,arm=ms,arm=ms,... (median of 9 interleaved rounds).
#include <batchlas/backend_config.h>
#include <batchlas/blas/functions.hh>
#include <batchlas/util/env.hh>
#include <src/ops/gemm/choice.hh>
#include <src/ops/gemv/choice.hh>
#include <src/ops/potrf/choice.hh>
#include <src/ops/syr2k/choice.hh>
#include <src/ops/syrk/choice.hh>
#include <src/select/race.hh>
#include <src/select/select.hh>
#include <algorithm>
#include <chrono>
#include <complex>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>
using namespace batchlas;
constexpr Backend B = Backend::CUDA;
using Clock = std::chrono::steady_clock;

template <class Cs> std::vector<std::string> names(const Cs& cs) {
    std::vector<std::string> v;
    for (const auto& c : cs) v.push_back(select::to_string(c));
    return v;
}

void time_arms(Queue& q, const std::string& op, const char* dt, const std::string& shape,
               const std::vector<std::string>& arms, const std::function<void()>& go,
               const std::function<void()>& prep = [] {}) {
    std::string up = op;
    for (char& c : up) c = char(std::toupper(c));
    const std::string var = "BATCHLAS_" + up + "_ROUTE";
    struct Arm { std::string name; std::vector<double> t; bool on = true; };
    std::vector<Arm> as;
    const auto once = [&](const std::string& a) {
        ScopedEnvVar pin(var.c_str(), a.c_str());
        prep();
        q.wait();
        const auto t0 = Clock::now();
        go();
        q.wait();
        return std::chrono::duration<double>(Clock::now() - t0).count();
    };
    double best = 1e9;
    for (const auto& a : arms) {
        try {
            std::size_t before = 0;
            const auto start = Clock::now();
            int calls = 0;
            do {  // kernels compiled, races inside (fold's gemm) settled
                before = select::race::raced_calls();
                once(a);
                ++calls;
            } while ((select::race::raced_calls() > before || calls < 3) && calls < 3000 &&
                     std::chrono::duration<double>(Clock::now() - start).count() < 4.0);
            const double t = std::min(once(a), once(a));
            as.push_back({a, {}, true});
            best = std::min(best, t);
            as.back().on = t < 4 * best;
        } catch (const std::exception&) {}
    }
    for (int r = 0; r < 9; ++r)
        for (std::size_t i = 0; i < as.size(); ++i) {
            Arm& a = as[(i + r) % as.size()];
            if (!a.on) continue;
            once(a.name);  // discarded: the arm before it left other caches
            const int reps = best < 5e-4 ? 5 : 1;
            for (int k = 0; k < reps; ++k) a.t.push_back(once(a.name));
        }
    std::printf("T,%s,%s,%s", op.c_str(), dt, shape.c_str());
    for (auto& a : as) {
        if (a.t.empty()) continue;
        std::nth_element(a.t.begin(), a.t.begin() + a.t.size() / 2, a.t.end());
        std::printf(",%s=%.5f", a.name.c_str(), a.t[a.t.size() / 2] * 1e3);
    }
    std::printf("\n");
    std::fflush(stdout);
}

template <class T> void run(Queue& q, const std::string& ops, const char* dt, int max_batch) {
    const auto want = [&](const char* op) { return ("," + ops + ",").find(std::string(",") + op + ",") != std::string::npos; };
    const auto N = Transpose::NoTrans, Tr = Transpose::Trans;
    const auto H = std::is_same_v<T, float> ? Transpose::Trans : Transpose::ConjTrans;
    using M = Matrix<T, MatrixFormat::Dense>;
    for (const char* op : {"syrk", "syr2k"}) {
        if (!want(op)) continue;
        const bool two = std::string(op) == "syr2k";
        for (int n : {16, 32, 64, 128, 256, 512, 1024, 2048})
            for (int k : {16, 64, 256, 1024, 4096})
                for (int batch : {1, 4, 32, 256}) {
                    if (batch > max_batch || (2.0 * n * k + 2.0 * n * n) * batch * sizeof(T) > 2e9) continue;
                    if (double(n) * n * k * batch > 3e11) continue;
                    M A = M::Random(n, k, false, batch, 1), O = M::Random(n, k, false, batch, 2), C = M::Zeros(n, n, batch);
                    const std::string shape = "n=" + std::to_string(n) + " k=" + std::to_string(k) + " batch=" + std::to_string(batch);
                    if (two) time_arms(q, op, dt, shape, names(ops::syr2k::candidates<T>()), [&] {
                        syr2k<B, T>(q, A.view(), O.view(), C.view(), T(1), T(0), Uplo::Lower, N); });
                    else time_arms(q, op, dt, shape, names(ops::syrk::candidates<T>()), [&] {
                        syrk<B, T>(q, A.view(), C.view(), T(1), T(0), Uplo::Lower, N); });
                }
    }
    if (want("gemv"))
        for (int m : {8, 32, 64, 256, 1024, 4096})
            for (int n : {16, 64, 256, 1024, 4096})
                for (int batch : {1, 4, 16, 64, 256, 1024}) {
                    if (batch > max_batch || double(m) * n * batch * sizeof(T) > 2e9) continue;
                    M A = M::Random(m, n, false, batch, 1), x = M::Random(n, 1, false, batch, 2), y(m, 1, batch);
                    const VectorView<T> X(x.data().data(), n, batch), Y(y.data().data(), m, batch);
                    time_arms(q, "gemv", dt, "m=" + std::to_string(m) + " n=" + std::to_string(n) + " batch=" + std::to_string(batch),
                              names(ops::gemv::candidates<T>()), [&] { gemv<B, T>(q, A.view(), X, Y, T(1), T(0), N); });
                }
    if (want("potrf"))
        for (int n : {16, 32, 64, 100, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096})
            for (int batch : {1, 4, 16, 64, 256}) {
                if (batch > max_batch || double(n) * n * batch * sizeof(T) > 1e9) continue;
                M A0(n, n, batch), A(n, n, batch);
                A0.view().fill_random_spd(q, 1).wait();
                UnifiedVector<int32_t> info(batch);
                UnifiedVector<std::byte> ws;
                time_arms(q, "potrf", dt, "n=" + std::to_string(n) + " batch=" + std::to_string(batch), names(ops::potrf::candidates<T>()),
                    [&] {
                        const auto need = potrf_buffer_size<B, T>(q, A.view(), Uplo::Lower);
                        if (ws.size() < need) ws.resize(need);
                        potrf<B, T>(q, A.view(), Uplo::Lower, ws.to_span(), info.to_span());
                    },
                    [&] { MatrixView<T, MatrixFormat::Dense>::copy(q, A.view(), A0.view()); });
            }
    if (want("gemm"))
        for (int n : {32, 64, 128, 256, 512})
            for (int k : {256, 512, 1024, 4096})
                for (int batch : {1, 4, 16, 64})
                    for (Transpose tb : {Tr, H}) {
                        if (batch > max_batch || double(n) * k * batch * sizeof(T) * 2 > 2e9) continue;
                        M A = M::Random(n, k, false, batch, 1), O = M::Random(n, k, false, batch, 2), C = M::Zeros(n, n, batch);
                        time_arms(q, "gemm", dt, "n=" + std::to_string(n) + " k=" + std::to_string(k) + " batch=" + std::to_string(batch) +
                                  (tb == Tr ? " tb=T" : " tb=C"), names(ops::gemm::candidates<T>()), [&] {
                            gemm<B, T>(q, A.view(), O.view(), C.view(), T(1), T(0), N, tb); });
                        if (Tr == H) break;  // one transpose for a real type
                    }
}

int main(int argc, char** argv) {
    ScopedEnvVar cache("BATCHLAS_RACE_CACHE", "off");
    Queue q(Device::default_device());
    const std::string ops = argc > 1 ? argv[1] : "syrk,syr2k,gemv,gemm";
    const int mb = argc > 2 ? std::atoi(argv[2]) : 1 << 30;
    run<float>(q, ops, "float", mb);
    run<std::complex<float>>(q, ops, "cfloat", mb);
}
