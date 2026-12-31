// loop vs shared batches, float. Build: g++ -O2 -std=c++20 -I<repo> share_bench.cc <repo>/src/backends/host_batch.cc -llapacke -lcblas|-lblas|-lopenblas -ldl -pthread
#include <src/backends/host_batch.hh>
#include <cblas.h>
#include <lapacke.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
using namespace batchlas::detail; using C = std::chrono::steady_clock;
template <class F> double med(F f) { std::vector<double> t; double tot = 0;
  while (t.size() < 5 || (tot < 100e3 && t.size() < 300)) { auto s = C::now(); f(); double u = std::chrono::duration<double, std::micro>(C::now() - s).count(); t.push_back(u); tot += u; if (tot > 1e6 && t.size() >= 3) break; }
  std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end()); return t[t.size() / 2]; }
template <int OP> void run(const char* name) {
  for (int n : {4, 8, 16, 32, 64, 128, 256}) for (int b : {2, 4, 8, 32, 64, 256, 2048}) {
    if (double(n) * n * b > 3e7 || double(n) * n * n * b * (OP == 4 ? 10 : 1) > 1e10) continue;
    size_t N = size_t(n) * n; std::vector<float> A(N * b), X(N * b), W(size_t(n) * b); std::vector<int> P(size_t(n) * b);
    std::mt19937 g(1); std::normal_distribution<float> d; for (auto& x : A) x = d(g);
    for (int i = 0; i < b; i++) for (int c = 0; c < n; c++) { for (int r = 0; r < c; r++) A[i * N + c * n + r] = A[i * N + r * n + c]; A[i * N + c * n + c] += 2 * n; }
    auto item = [&](int i) { float *a = &A[i * N], *x = &X[i * N];
      if constexpr (OP == 0) cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1, a, n, a, n, 0, x, n);
      else if constexpr (OP == 1) cblas_sgemv(CblasColMajor, CblasNoTrans, n, n, 1, a, n, a, 1, 0, &W[size_t(i) * n], 1);
      else { memcpy(x, a, N * 4); if constexpr (OP == 2) LAPACKE_spotrf(LAPACK_COL_MAJOR, 'L', n, x, n); else if constexpr (OP == 3) LAPACKE_sgetrf(LAPACK_COL_MAJOR, n, n, x, n, &P[size_t(i) * n]); else LAPACKE_ssyev(LAPACK_COL_MAJOR, 'V', 'L', n, x, n, &W[size_t(i) * n]); } };
    const double k = OP == 0 ? 1 : OP == 4 ? 9 : 1.0 / 3; const HostWork w = OP == 1 ? host_product<float>(n, n, 1) : HostWork{k * n * n * n, OP == 0};
    auto f0 = [&] { for (int i = 0; i < b; i++) item(i); }; auto f1 = [&] { for_each_host_item(b, w, item); };
    double o = med(f0), s = med(f1); o = std::min(o, med(f0)); s = std::min(s, med(f1));
    printf("%-6s %4d %5d %11.1f %11.1f %6.2f\n", name, n, b, o, s, s / o); fflush(stdout); } }
int main() { printf("op n batch loop_us shared_us ratio\n"); run<0>("gemm"); run<1>("gemv"); run<2>("potrf"); run<3>("getrf"); run<4>("syev"); }
