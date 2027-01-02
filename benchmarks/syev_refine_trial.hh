// SPDX-License-Identifier: MIT
// TRIAL, not library code: double-accuracy eigenvectors from a float solve. Two Ogita-Aishima
// corrections whose matrix products keep every rounding error in a second float, so no FP64 is
// used on the device except to split the input and join the output.
// Method and proofs: https://claude.ai/artifact/LH2oHi2oaSonQ6Bu4GzQSK
#pragma once
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

#pragma clang fp contract(off)

namespace refine_trial {

using F2 = sycl::float2;  // value = x + y, |y| <= ulp(x)/2

inline F2 two_sum(float a, float b) {
    const float s = a + b, z = s - a;
    return {s, (a - (s - z)) + (b - z)};
}
inline F2 fast_two_sum(float a, float b) { const float s = a + b; return {s, b - (s - a)}; }
inline F2 add(F2 a, F2 b) { F2 s = two_sum(a.x(), b.x()); return fast_two_sum(s.x(), s.y() + (a.y() + b.y())); }
inline F2 neg(F2 a) { return {-a.x(), -a.y()}; }
inline F2 mul(F2 a, F2 b) {
    const float p = a.x() * b.x();
    return fast_two_sum(p, sycl::fma(a.x(), b.x(), -p) + (a.x() * b.y() + a.y() * b.x()));
}
inline F2 div(F2 a, F2 b) {
    const float q = a.x() / b.x();
    const F2 r = add(a, neg(mul({q, 0.f}, b)));
    return fast_two_sum(q, r.x() / b.x());
}
// s + l accumulates a b; the rounding errors of both the product and the sum go to l.
inline void fma2(float& s, float& l, F2 a, F2 b) {
    const float p = a.x() * b.x(), e = sycl::fma(a.x(), b.x(), -p);
    const F2 t = two_sum(s, p);
    l += t.y() + sycl::fma(a.y(), b.x(), sycl::fma(a.x(), b.y(), e));
    s = t.x();
}

enum class Mode { NN, TN, TNSym };  // C = A B, A^T B, A^T B known to be symmetric

struct Group { int item, begin, size; };

struct Result { float correction, off; int max_group, info; };  // per item, from the last pass

class Solver {
public:
    // float_gemm(V, E, F): F = V E, all n x n float, batch of them
    using FloatGemm = std::function<void(const float*, const float*, float*)>;
    static constexpr int kMaxGroup = 32;

    Solver(sycl::queue& q, int n, int batch, FloatGemm g) : q_(q), n_(n), batch_(batch), gemm_(std::move(g)) {
        const std::size_t all = std::size_t(n) * n * batch;
        for (F2** p : {&a_, &x_, &y_, &g_, &s_}) *p = dev<F2>(all);
        for (float** p : {&xh_, &e_, &f_}) *p = dev<float>(all);
        lam_ = dev<F2>(std::size_t(n) * batch);
        shift_ = dev<float>(batch);
        close_ = dev<float>(batch);
        groups_ = dev<Group>(std::size_t(n) * batch / 2 + 1);
        count_ = sycl::malloc_shared<int>(2, q_);
        result_ = sycl::malloc_shared<Result>(batch, q_);
        for (int c = 0; c < n; c += N)
            for (int r = 0; r < n; r += M) {
                full_host_.push_back({r, c});
                if (r + M > c) sym_host_.push_back({r, c});
            }
        full_ = dev<sycl::int2>(full_host_.size());
        sym_ = dev<sycl::int2>(sym_host_.size());
        q_.copy(full_host_.data(), full_, full_host_.size()).wait();
        q_.copy(sym_host_.data(), sym_, sym_host_.size()).wait();
    }
    ~Solver() {
        q_.wait();
        for (void* p : owned_) sycl::free(p, q_);
        sycl::free(count_, q_);
        sycl::free(result_, q_);
        if (small_) sycl::free(small_, q_);
    }
    Solver(const Solver&) = delete;

    // Scales A by a power of two to entries below 1, splits it, and writes the float matrix to solve.
    void split(const double* A, float* Af) {
        const int n = n_; const std::size_t one = std::size_t(n) * n;
        F2* a = a_; float* shift = shift_;
        q_.parallel_for(sycl::nd_range<1>(std::size_t(batch_) * W, W), [=](sycl::nd_item<1> it) {
            const std::size_t b = it.get_group(0), off = b * one;
            double big = 0;
            for (std::size_t i = it.get_local_id(0); i < one; i += W) big = sycl::fmax(big, sycl::fabs(A[off + i]));
            big = sycl::reduce_over_group(it.get_group(), big, sycl::maximum<double>());
            int ex = 0;
            if (big > 0) (void)sycl::frexp(big, sycl::private_ptr<int>(&ex));
            const double s = sycl::ldexp(1.0, -ex);
            if (it.get_local_id(0) == 0) shift[b] = float(ex);
            for (std::size_t i = it.get_local_id(0); i < one; i += W) {
                const double v = A[off + i] * s; const float h = float(v);
                a[off + i] = {h, float(v - h)};
                Af[off + i] = h;
            }
        }).wait();
    }

    // V: eigenvectors of the float matrix, ascending. Returns X, W in double; see result() for failures.
    void refine(const float* V, double* X, double* W_out, int passes = 2) {
        passes_ = 0;
        const std::size_t all = std::size_t(n_) * n_ * batch_;
        { F2* x = x_; q_.parallel_for(sycl::range<1>(all), [=](sycl::id<1> i) { x[i] = {V[i], 0.f}; }).wait(); }
        for (int b = 0; b < batch_; ++b) result_[b] = {0, 0, 0, 0};
        for (bool more = true; more; ++passes_) {
            product(Mode::TNSym, x_, x_, g_);
            product(Mode::NN, a_, x_, y_);
            product(Mode::TNSym, x_, y_, s_);
            correction(passes_ == 0);
            apply();
            rotate_groups();
            more = passes_ + 1 < passes;
            if (passes_ + 1 == passes)  // one more for the whole batch when an item needs it
                for (int b = 0; b < batch_; ++b) more = more || (!(result_[b].info & 1) && !accurate(result_[b]));
        }
        polish();
        join(X, W_out);
    }

    const Result* result() const { return result_; }
    int passes() const { return passes_; }

    void product(Mode mode, const F2* A, const F2* B, F2* C) {
        const int n = n_; const std::size_t one = std::size_t(n) * n;
        const bool sym = mode == Mode::TNSym, ta = mode != Mode::NN;
        const sycl::int2* tiles = sym ? sym_ : full_;
        const std::size_t nt = sym ? sym_host_.size() : full_host_.size();
        if (ta) product_impl<true>(n, one, sym, tiles, nt, A, B, C);
        else product_impl<false>(n, one, sym, tiles, nt, A, B, C);
    }

private:
    // What the last correction E leaves: the rounding of fl(X E), and E times what it removed.
    static bool accurate(const Result& r) { return r.correction * (6e-8f + r.off) < 1e-12f; }

    static constexpr int M = 64, N = 32, K = 16, W = 128;

    template <class T> T* dev(std::size_t k) { T* p = sycl::malloc_device<T>(k, q_); owned_.push_back(p); return p; }

    template <bool TA>
    void product_impl(int n, std::size_t one, bool sym, const sycl::int2* tiles, std::size_t nt, const F2* A0, const F2* B0, F2* C0) {
        q_.submit([&](sycl::handler& h) {
            sycl::local_accessor<F2, 1> As(M * K, h), Bs(N * K, h);
            h.parallel_for(sycl::nd_range<1>(nt * batch_ * W, W), [=](sycl::nd_item<1> it) {
#pragma clang fp contract(off)
                const std::size_t id = it.get_group(0), off = id / nt * one;
                const int r0 = tiles[id % nt].x(), c0 = tiles[id % nt].y();
                const F2 *A = A0 + off, *B = B0 + off; F2* C = C0 + off;
                const int t = int(it.get_local_id(0)), tx = (t & 15) * 4, ty = (t >> 4) * 4;
                float S[4][4] = {}, L[4][4] = {};
                for (int k0 = 0; k0 < n; k0 += K) {
                    for (int q = t; q < M * K; q += W) {
                        const int i = r0 + q % M, k = k0 + q / M;
                        As[q] = i < n && k < n ? (TA ? A[k + std::size_t(n) * i] : A[i + std::size_t(n) * k]) : F2(0.f);
                    }
                    for (int q = t; q < N * K; q += W) {
                        const int k = k0 + q % K, j = c0 + q / K;
                        Bs[(q % K) * N + q / K] = j < n && k < n ? B[k + std::size_t(n) * j] : F2(0.f);
                    }
                    sycl::group_barrier(it.get_group());
                    for (int k = 0; k < K; ++k) {
                        F2 a[4], b[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) { a[i] = As[k * M + tx + i]; b[i] = Bs[k * N + ty + i]; }
#pragma unroll
                        for (int j = 0; j < 4; ++j)
#pragma unroll
                            for (int i = 0; i < 4; ++i) fma2(S[j][i], L[j][i], a[i], b[j]);
                    }
                    sycl::group_barrier(it.get_group());
                }
                for (int j = 0; j < 4; ++j)
                    for (int i = 0; i < 4; ++i) {
                        const int r = r0 + tx + i, c = c0 + ty + j;
                        if (r >= n || c >= n || (sym && r < c)) continue;
                        const F2 v = fast_two_sum(S[j][i], L[j][i]);
                        C[r + std::size_t(n) * c] = v;
                        if (sym) C[c + std::size_t(n) * r] = v;
                    }
            });
        }).wait();
    }

    // From G = X^T X and S = X^T A X: eigenvalues, groups of close ones, and the correction E.
    void correction(bool first_pass) {
        const int n = n_; const std::size_t one = std::size_t(n) * n;
        const F2 *G0 = g_, *S0 = s_; F2* L0 = lam_; float *E0 = e_, *close = close_;
        Group* groups = groups_; int* count = count_; Result* res = result_;
        count[0] = count[1] = 0;
        q_.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> v(n, h), w(n, h);
            sycl::local_accessor<int, 1> first(n, h);
            h.parallel_for(sycl::nd_range<1>(std::size_t(batch_) * W, W), [=](sycl::nd_item<1> it) {
#pragma clang fp contract(off)
                const auto grp = it.get_group();
                const std::size_t b = it.get_group(0);
                const int t = int(it.get_local_id(0));
                const F2 *G = G0 + b * one, *S = S0 + b * one; F2* lam = L0 + b * n; float* E = E0 + b * one;
                float top = 0;
                for (int i = t; i < n; i += W) {
                    lam[i] = div(S[i + std::size_t(n) * i], G[i + std::size_t(n) * i]);
                    top = sycl::fmax(top, sycl::fabs(lam[i].x()));
                }
                top = sycl::reduce_over_group(grp, top, sycl::maximum<float>());
                sycl::group_barrier(grp, sycl::memory_scope::work_group);
                sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::work_group);
                // 2-norms of S - diag S and I - G by power iteration
                float nrm[2];
                for (int which = 0; which < 2; ++which) {
                    for (int i = t; i < n; i += W) v[i] = (i * 2654435761u >> 16 & 1) ? 1.f : -1.f;
                    float len = sycl::sqrt(float(n));
                    nrm[which] = 0;
                    for (int step = 0; step < 6; ++step) {
                        sycl::group_barrier(grp);
                        float sum = 0;
                        for (int i = t; i < n; i += W) {
                            float y = 0;
                            for (int j = 0; j < n; ++j) {
                                const F2 m = (which ? G : S)[i + std::size_t(n) * j];  // symmetric: neighbouring lanes read neighbouring rows
                                if (j != i) y += m.x() * v[j];
                                else if (which) y += ((m.x() - 1.f) + m.y()) * v[j];
                            }
                            w[i] = y; sum += y * y;
                        }
                        sum = sycl::sqrt(sycl::reduce_over_group(grp, sum, sycl::plus<float>()));
                        nrm[which] = sum / len;
                        const float inv = sum > 0 ? 1.f / sum : 0.f;
                        len = sum > 0 ? 1.f : 0.f;
                        for (int i = t; i < n; i += W) v[i] = w[i] * inv;
                        if (!(sum > 0)) { nrm[which] = 0; break; }
                    }
                    sycl::group_barrier(grp);
                }
                // Closer than delta = one group. First pass: |E| <= 1/30. Later |E| <= 1e-6 where that
                // needs no wider groups than the first pass had, as fl(X E) is only good to 6e-8 |E|.
                const float noise = nrm[0] + top * nrm[1];
                const float delta = first_pass ? 30.f * noise : sycl::fmax(3.f * noise, sycl::fmin(1e6f * noise, close[b]));
                if (t == 0 && first_pass) close[b] = delta;
                int big = 1, bad = 0;
                if (t == 0) {
                    // a group ends at i when every later eigenvalue is more than delta above every one up to i
                    first[n - 1] = n - 1;
                    for (int i = n - 2; i >= 0; --i)  // first[] holds the index of the suffix minimum for now
                        first[i] = add(lam[i], neg(lam[first[i + 1]])).x() < 0 ? i : first[i + 1];
                    int hi = 0, begin = 0;
                    for (int i = 0; i < n; ++i) {
                        if (add(lam[i], neg(lam[hi])).x() > 0) hi = i;
                        const bool end = i == n - 1 || add(lam[first[i + 1]], neg(lam[hi])).x() > delta;
                        first[i] = begin;
                        if (!end) continue;
                        const int size = i + 1 - begin;
                        big = sycl::max(big, size);
                        if (size > kMaxGroup) bad = 1;
                        else if (size > 1) {
                            const int k = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device>(count[0]).fetch_add(1);
                            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device>(count[1]).fetch_max(size);
                            groups[k] = {int(b), begin, size};
                        }
                        begin = i + 1; hi = sycl::min(i + 1, n - 1);
                    }
                }
                sycl::group_barrier(grp);
                float ee = 0, oo = 0;
                for (std::size_t q = t; q < one; q += W) {
                    const int i = int(q % n), j = int(q / n);
                    const F2 gij = G[q], sij = S[q];
                    float e;
                    if (i == j) e = -((gij.x() - 1.f) + gij.y()) * 0.5f;
                    else if (first[i] == first[j]) e = -gij.x() * 0.5f;
                    else {
                        const float num = sij.x() - lam[j].x() * gij.x();
                        e = num / add(lam[j], neg(lam[i])).x();
                        oo += num * num;
                    }
                    ee += e * e;
                    E[q] = e;
                }
                ee = sycl::sqrt(sycl::reduce_over_group(grp, ee, sycl::plus<float>()));
                oo = sycl::sqrt(sycl::reduce_over_group(grp, oo, sycl::plus<float>()));
                if (t == 0) {
                    Result r = res[b];
                    r.correction = ee; r.off = top > 0 ? oo / top : 0.f;
                    r.max_group = sycl::max(r.max_group, big);
                    if (bad || !sycl::isfinite(ee)) r.info |= 1;
                    res[b] = r;
                }
            });
        }).wait();
    }

    // X += fl(X (E + E^2 / 2)). E is nearly skew, so this keeps X orthogonal up to |E|^4 / 4 instead of |E|^2.
    void apply() {
        const std::size_t all = std::size_t(n_) * n_ * batch_;
        F2* x = x_; float *xh = xh_, *f = f_, *e = e_;
        gemm_(e_, e_, f_);
        q_.parallel_for(sycl::range<1>(all), [=](sycl::id<1> i) { xh[i] = x[i].x(); e[i] += 0.5f * f[i]; }).wait();
        gemm_(xh_, e_, f_);
        q_.parallel_for(sycl::range<1>(all), [=](sycl::id<1> i) { x[i] = add(x[i], F2(f[i], 0.f)); }).wait();
    }

    // Diagonalises S inside each group: float Jacobi on S - mu G (small, so float is enough), the
    // rotation made orthogonal in pairs by one Newton step, and applied to the group's columns in pairs.
    void rotate_groups() {
        const int ng = count_[0], cm = count_[1];
        if (!ng) return;
        const std::size_t need = std::size_t(ng) * cm * cm;
        if (need * 3 > small_size_) {
            if (small_) sycl::free(small_, q_);
            small_ = sycl::malloc_device<F2>(small_size_ = need * 3, q_);
        }
        const int n = n_; const std::size_t one = std::size_t(n) * n, c2 = std::size_t(cm) * cm;
        F2 *Q0 = small_, *P0 = small_ + need, *T0 = small_ + 2 * need; F2 *X0 = x_, *L0 = lam_;
        const F2 *G0 = g_, *S0 = s_; const Group* groups = groups_;
        q_.parallel_for(sycl::range<1>(ng), [=](sycl::id<1> id) {
#pragma clang fp contract(off)
            const std::size_t gi = id[0]; const Group g = groups[gi]; const int c = g.size;
            const F2 *G = G0 + g.item * one, *S = S0 + g.item * one; F2* lam = L0 + std::size_t(g.item) * n + g.begin;
            F2* Q = Q0 + gi * c2; F2* T = T0 + gi * c2; F2* P = P0 + gi * c2;  // P.x(): the matrix, P.y(): float Q
            const F2 mu = lam[0];
            float norm = 0, d0[kMaxGroup], z[kMaxGroup];  // eigenvalue i = lam[i] + z[i]
            for (int j = 0; j < c; ++j)
                for (int i = 0; i < c; ++i) {
                    const std::size_t at = (g.begin + i) + std::size_t(n) * (g.begin + j);
                    const float m = i == j ? add(lam[i], neg(mu)).x() : S[at].x() - mu.x() * G[at].x();
                    P[i + c * j] = {m, i == j ? 1.f : 0.f};
                    norm += m * m;
                    if (i == j) { d0[i] = m; z[i] = 0; }
                }
            for (int sweep = 0; sweep < 12; ++sweep) {
                float off = 0;
                for (int j = 1; j < c; ++j) for (int i = 0; i < j; ++i) off += P[i + c * j].x() * P[i + c * j].x();
                if (!(off > 1e-24f * norm)) break;
                for (int q = 1; q < c; ++q)
                    for (int p = 0; p < q; ++p) {
                        const float apq = P[p + c * q].x();
                        if (apq == 0.f) continue;
                        const float th = (P[q + c * q].x() - P[p + c * p].x()) / (2.f * apq);
                        const float tn = (th < 0 ? -1.f : 1.f) / (sycl::fabs(th) + sycl::hypot(1.f, th));
                        const float cs = 1.f / sycl::sqrt(1.f + tn * tn), sn = tn * cs;
                        for (int k = 0; k < c; ++k) {  // columns of both, then rows of the matrix
                            const F2 a = P[k + c * p], b = P[k + c * q];
                            P[k + c * p] = {cs * a.x() - sn * b.x(), cs * a.y() - sn * b.y()};
                            P[k + c * q] = {sn * a.x() + cs * b.x(), sn * a.y() + cs * b.y()};
                        }
                        for (int k = 0; k < c; ++k) {
                            const float a = P[p + c * k].x(), b = P[q + c * k].x();
                            P[p + c * k].x() = cs * a - sn * b;
                            P[q + c * k].x() = sn * a + cs * b;
                        }
                        z[p] -= tn * apq; z[q] += tn * apq;
                        P[p + c * p].x() = d0[p] + z[p]; P[q + c * q].x() = d0[q] + z[q];
                        P[p + c * q].x() = P[q + c * p].x() = 0.f;
                    }
            }
            int order[kMaxGroup];
            for (int i = 0; i < c; ++i) {
                int k = i;
                for (; k > 0 && P[order[k - 1] * (c + 1)].x() > P[i * (c + 1)].x(); --k) order[k] = order[k - 1];
                order[k] = i;
            }
            F2 old[kMaxGroup];
            for (int j = 0; j < c; ++j) old[j] = lam[j];
            for (int j = 0; j < c; ++j) {
                lam[j] = add(old[order[j]], F2(z[order[j]], 0.f));
                for (int i = 0; i < c; ++i) T[i + c * j] = {P[i + c * order[j]].y(), 0.f};
            }
            for (int j = 0; j < c; ++j)  // P.x() = (I - T^T T) / 2
                for (int i = 0; i < c; ++i) {
                    float s = i == j ? -1.f : 0.f, l = 0;
                    for (int k = 0; k < c; ++k) fma2(s, l, T[k + c * i], T[k + c * j]);
                    P[i + c * j].x() = -0.5f * (s + l);
                }
            for (int j = 0; j < c; ++j)
                for (int i = 0; i < c; ++i) {
                    float d = 0;
                    for (int k = 0; k < c; ++k) d += T[i + c * k].x() * P[k + c * j].x();
                    Q[i + c * j] = two_sum(T[i + c * j].x(), d);
                }
        }).wait();
        q_.parallel_for(sycl::range<2>(ng, n), [=](sycl::id<2> id) {
#pragma clang fp contract(off)
            const Group g = groups[id[0]]; const int c = g.size;
            F2* row = X0 + g.item * one + std::size_t(n) * g.begin + id[1]; const F2* Q = Q0 + id[0] * c2;
            F2 in[kMaxGroup];
            for (int k = 0; k < c; ++k) in[k] = row[std::size_t(n) * k];
            for (int j = 0; j < c; ++j) {
                float s = 0, l = 0;
                for (int k = 0; k < c; ++k) fma2(s, l, in[k], Q[k + c * j]);
                row[std::size_t(n) * j] = fast_two_sum(s, l);
            }
        }).wait();
    }

    // X += X (I - X^T X) / 2
    void polish() {
        product(Mode::TNSym, x_, x_, g_);
        const int n = n_; const std::size_t one = std::size_t(n) * n;
        const F2* g = g_; float* e = e_; Result* res = result_;
        q_.parallel_for(sycl::nd_range<1>(std::size_t(batch_) * W, W), [=](sycl::nd_item<1> it) {
            const std::size_t b = it.get_group(0);
            float sum = 0;
            for (std::size_t q = it.get_local_id(0); q < one; q += W) {
                const F2 v = g[b * one + q];
                const float r = -((q % n == q / n ? v.x() - 1.f : v.x()) + v.y()) * 0.5f;
                e[b * one + q] = r; sum += r * r;
            }
            sum = sycl::sqrt(sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()));
            if (it.get_local_id(0) != 0) return;
            Result r = res[b];
            // what is left after this step: sum^2, and the last correction times what it removed
            if (!(sum * sum < 1e-13f) || !accurate(r)) r.info |= 2;
            res[b] = r;
        }).wait();
        apply();
    }

    void join(double* X, double* Wo) {
        const int n = n_; const std::size_t one = std::size_t(n) * n;
        const F2 *x = x_, *lam = lam_; const float* shift = shift_;
        q_.parallel_for(sycl::range<1>(one * batch_), [=](sycl::id<1> i) { X[i] = double(x[i].x()) + x[i].y(); });
        q_.parallel_for(sycl::range<1>(std::size_t(n) * batch_), [=](sycl::id<1> i) {
            Wo[i] = sycl::ldexp(double(lam[i].x()) + lam[i].y(), int(shift[i[0] / n]));
        });
        q_.wait();
    }

    sycl::queue& q_;
    int n_, batch_;
    FloatGemm gemm_;
    F2 *a_, *x_, *y_, *g_, *s_, *lam_, *small_ = nullptr;
    std::size_t small_size_ = 0;
    float *xh_, *e_, *f_, *shift_, *close_;
    int passes_ = 0;
    Group* groups_;
    int* count_;
    Result* result_;
    std::vector<sycl::int2> full_host_, sym_host_;
    sycl::int2 *full_, *sym_;
    std::vector<void*> owned_;
};

}  // namespace refine_trial
