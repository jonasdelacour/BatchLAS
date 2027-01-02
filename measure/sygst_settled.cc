// sygst as a caller gets it on a CPU: median of calls 41 to 80 and the sum of the first 40, one line per shape.
#include <batchlas/blas/linalg.hh>
#include <batchlas/blas/functions/sygst.hh>
#include <algorithm>
#include <chrono>
#include <complex>
#include <cstdio>
#include <random>
#include <vector>
using namespace batchlas; using C = std::chrono::steady_clock;
template <class T> void one(Queue& q, const char* name, int itype, int n, int b) {
  Matrix<T> F = Matrix<T>::Identity(n, b), S = F, A = F; std::mt19937 g(1); std::normal_distribution<float> d;
  for (int i = 0; i < b; i++) for (int c = 0; c < n; c++) for (int r = c; r < n; r++) {
    F(r, c, i) = r == c ? T(1.5f) : T(d(g) / n); S(r, c, i) = T(d(g)); S(c, r, i) = S(r, c, i); }
  UnifiedVector<std::byte> ws(std::max<std::size_t>(1, sygst_buffer_size<Backend::NETLIB, T>(q, A.view(), F.view(), itype, Uplo::Lower)));
  std::vector<double> t; double first = 0;
  for (int k = 0; k < 80; k++) {
    MatrixView<T, MatrixFormat::Dense>::copy(q, A.view(), S.view()).wait(); auto s = C::now();
    sygst<Backend::NETLIB, T>(q, A.view(), F.view(), itype, Uplo::Lower, ws.to_span()).wait();
    double u = std::chrono::duration<double, std::milli>(C::now() - s).count(); if (k < 40) first += u; else t.push_back(u); }
  std::nth_element(t.begin(), t.begin() + 20, t.end());
  std::printf("%s itype=%d n=%d b=%d settled_ms %.4f first40_ms %.2f\n", name, itype, n, b, t[20], first); std::fflush(stdout); }
int main() {
  Queue q(Device("cpu"), Backend::NETLIB);
  const int s[][2] = {{3, 201}, {4, 705}, {4, 6483}, {6, 1397}, {8, 11632}, {15, 5127}, {18, 565}, {23, 1565}, {26, 191},
                      {47, 140}, {58, 254}, {94, 210}, {133, 105}, {157, 75}, {200, 40}, {256, 25}};
  for (auto& x : s) { one<float>(q, "float", 1, x[0], x[1]); one<std::complex<float>>(q, "cfloat", 1, x[0], x[1]); }
  for (auto& x : s) if (x[0] == 18 || x[0] == 58 || x[0] == 200) one<float>(q, "float", 2, x[0], x[1]); }
