// SPDX-License-Identifier: MIT
#pragma once

// The eigenvalues of one general matrix by one work-group: LAPACK's ?gebal ('B'), ?gehd2 and ?lahqr
// (job 'E'), with every inner loop split over the lanes. S is the working copy, in local memory when it
// fits. Every branch that decides whether a lane reaches a barrier depends on values all lanes read
// after the same barrier, or on an integer reduction, so the lanes stay together for any input.
// evidence: docs/algorithms/geev.md

#include <batchlas/device/exec.hh>

#include <src/sycl/device_scalar.hh>

#include <cstddef>
#include <cstdint>
#include <limits>

#include <sycl/sycl.hpp>

namespace batchlas::ops::geev {

using sycl_device::Cx;
using sycl_device::dev_conj;
using sycl_device::dev_div;
using sycl_device::dev_from_real;
using sycl_device::dev_is_complex_v;
using sycl_device::dev_isfinite;
using sycl_device::dev_mul;
using sycl_device::dev_mul_real;
using sycl_device::dev_real;
using sycl_device::dev_recip;
using sycl_device::dev_sub;
using sycl_device::fma_acc;

inline float cabs1(float x) { return sycl::fabs(x); }
inline double cabs1(double x) { return sycl::fabs(x); }
template <typename R> R cabs1(Cx<R> x) { return sycl::fabs(x.re) + sycl::fabs(x.im); }
template <typename D> D neg(D x) { return dev_sub(D{}, x); }
template <typename R> R add(R a, R b) { return a + b; }
template <typename R> Cx<R> add(Cx<R> a, Cx<R> b) { return {a.re + b.re, a.im + b.im}; }
template <typename R> R imag(R) { return R(0); }
template <typename R> R imag(Cx<R> x) { return x.im; }

template <typename D, device::Mem Where> struct Hqr {
    using R = decltype(cabs1(D{}));
    static constexpr bool cplx = dev_is_complex_v<D>;
    static constexpr int kBulge = cplx ? 2 : 3;  // rows of one reflector: a single or a double shift
    static constexpr R kUlp = std::numeric_limits<R>::epsilon();
    static constexpr R kTiny = std::numeric_limits<R>::min();

    device::RtGroup<> g;
    int lid, width;
    D* a;
    std::ptrdiff_t ld;
    Cx<R>* w;
    int n;

    BATCHLAS_DEVICE_INLINE D& S(int i, int j) const { return a[i + j * ld]; }
    BATCHLAS_DEVICE_INLINE void sync() const { g.barrier(Where); }
    BATCHLAS_DEVICE_INLINE R max(R x) const { return g.group_reduce(x, sycl::maximum<R>()); }
    BATCHLAS_DEVICE_INLINE int max(int x) const { return g.group_reduce(x, sycl::maximum<int>()); }
    BATCHLAS_DEVICE_INLINE R sum(R x) const { return g.group_reduce(x, sycl::plus<R>()); }
    BATCHLAS_DEVICE_INLINE void put(int i, R re, R im) const { w[i] = Cx<R>{re, im}; }
    BATCHLAS_DEVICE_INLINE void put(int i, D x) const { put(i, dev_real(x), imag(x)); }

    // ---- ?gebal ----------------------------------------------------------------------------------

    void swap(int lo, int hi, int p, int q) const {
        if (p == q) return;
        for (int r = lo + lid; r <= hi; r += width) {
            const D t = S(r, p);
            S(r, p) = S(r, q);
            S(r, q) = t;
        }
        sync();
        for (int c = lo + lid; c <= hi; c += width) {
            const D t = S(p, c);
            S(p, c) = S(q, c);
            S(q, c) = t;
        }
        sync();
    }

    // The highest index in lo..hi whose row (or column) is zero off the diagonal, or -1.
    template <bool Rows> int isolated(int lo, int hi) const {
        int found = -1;
        for (int i = lo + lid; i <= hi; i += width) {
            int j = lo;
            while (j <= hi && (j == i || cabs1(Rows ? S(i, j) : S(j, i)) == R(0))) ++j;
            if (j > hi) found = i;
        }
        return max(found);
    }

    // Moves isolated eigenvalues out of lo..hi and stores them: a triangular matrix ends here, exactly.
    void permute(int& lo, int& hi) const {
        for (int p; lo <= hi && (p = isolated<true>(lo, hi)) >= 0; --hi) {
            swap(lo, hi, p, hi);
            if (lid == 0) put(hi, S(hi, hi));
        }
        for (int p; lo <= hi && (p = isolated<false>(lo, hi)) >= 0; ++lo) {
            swap(lo, hi, p, lo);
            if (lid == 0) put(lo, S(lo, lo));
        }
    }

    // ?gebal's factor for index i, a power of two: 1 if scaling row and column i gains less than 5%.
    R balance_factor(int lo, int hi, int i) const {
        R cm = 0, rm = 0;
        for (int j = lo; j <= hi; ++j) {
            cm = sycl::fmax(cm, cabs1(S(j, i)));
            rm = sycl::fmax(rm, cabs1(S(i, j)));
        }
        if (cm == R(0) || rm == R(0)) return R(1);
        const R ci = R(1) / cm, ri = R(1) / rm;
        R c = 0, r = 0;
        for (int j = lo; j <= hi; ++j) {
            const R x = cabs1(S(j, i)) * ci, y = cabs1(S(i, j)) * ri;
            c += x * x;
            r += y * y;
        }
        c = sycl::sqrt(c) * cm;
        r = sycl::sqrt(r) * rm;
        // Bounds as ?gebal's, so no entry leaves the range where the squares below are safe.
        const R big = R(1) / sycl::sqrt(kTiny), small = sycl::sqrt(kTiny);
        const R s = c + r;
        R f = 1;
        while (c < r / 2 && sycl::fmax(c, cm) < big && sycl::fmin(r, rm) > small && f < big) {
            f *= 2, c *= 2, cm *= 2, r /= 2, rm /= 2;
        }
        while (c / 2 >= r && sycl::fmax(r, rm) < big && sycl::fmin(c, cm) > small && f > small) {
            f /= 2, c /= 2, cm /= 2, r *= 2, rm *= 2;
        }
        return c + r < R(0.95) * s ? f : R(1);
    }

    // ?gebal's sweeps, except that the lanes look for the next index to scale together.
    void scale(int lo, int hi) const {
        int next = lo;
        for (int step = 0; step < 32 * n; ++step) {
            int found = -1;  // the first index from `next` on, cyclically; nearest is largest
            const int m = hi - lo + 1;
            for (int k = lid; k < m && found < 0; k += width) {
                const int i = lo + (next - lo + k) % m;
                if (balance_factor(lo, hi, i) != R(1)) found = m - k;
            }
            found = max(found);
            if (found < 0) return;
            const int i = lo + (next - lo + m - found) % m;
            const R f = balance_factor(lo, hi, i), fi = R(1) / f;
            sync();
            for (int j = lo + lid; j <= hi; j += width) {
                if (j != i) {
                    S(j, i) = dev_mul_real(S(j, i), f);
                    S(i, j) = dev_mul_real(S(i, j), fi);
                }
            }
            sync();
            next = i == hi ? lo : i + 1;
        }
    }

    // ---- reflectors H = I - tau v v^H with v(0) = 1 and H^H (alpha, x) = (beta, 0) ----------------

    struct Reflector {
        D tau, inv;  // inv: x * inv is the rest of v
        R beta;
    };
    static BATCHLAS_DEVICE_INLINE Reflector larfg(D alpha, R xnorm) {
        const R ar = dev_real(alpha), ai = imag(alpha);
        if (xnorm == R(0) && ai == R(0)) return {D{}, D{}, ar};
        const R nrm = cplx ? sycl::sqrt(ar * ar + ai * ai + xnorm * xnorm) : sycl::sqrt(ar * ar + xnorm * xnorm);
        const R beta = ar >= R(0) ? -nrm : nrm;
        const D d = dev_sub(alpha, dev_from_real<D>(beta));
        if constexpr (cplx) return {D{(beta - ar) / beta, -ai / beta}, dev_recip(d), beta};
        else return {(beta - ar) / beta, dev_recip(d), beta};
    }

    // ---- ?gehd2 ----------------------------------------------------------------------------------

    void hessenberg(int lo, int hi) const {
        for (int k = lo; k < hi - 1; ++k) {
            R m = 0;
            for (int i = k + 2 + lid; i <= hi; i += width) m = sycl::fmax(m, cabs1(S(i, k)));
            m = max(m);
            if (m < kTiny) {  // 1 / m would overflow; the error is far below rounding
                sync();
                for (int i = k + 2 + lid; i <= hi; i += width) S(i, k) = D{};
                sync();
                continue;
            }
            const D alpha = S(k + 1, k);
            m = sycl::fmax(m, cabs1(alpha));
            const R mi = R(1) / m;
            R ssq = 0;
            for (int i = k + 2 + lid; i <= hi; i += width) {
                const D x = dev_mul_real(S(i, k), mi);
                ssq += dev_real(x) * dev_real(x) + imag(x) * imag(x);
            }
            const R norm = sycl::sqrt(g.uniform(sum(ssq)));
            const Reflector h = larfg(dev_mul_real(alpha, mi), norm);
            const D inv = dev_mul_real(h.inv, mi);
            sync();
            for (int i = k + 2 + lid; i <= hi; i += width) S(i, k) = dev_mul(S(i, k), inv);
            sync();
            for (int r = lo + lid; r <= hi; r += width) {  // S := S H
                D s = S(r, k + 1);
                for (int j = k + 2; j <= hi; ++j) fma_acc(s, S(r, j), S(j, k));
                s = neg(dev_mul(s, h.tau));
                S(r, k + 1) = add(S(r, k + 1), s);
                for (int j = k + 2; j <= hi; ++j) fma_acc(S(r, j), s, dev_conj(S(j, k)));
            }
            sync();
            for (int c = k + 1 + lid; c <= hi; c += width) {  // S := H^H S
                D s = S(k + 1, c);
                for (int j = k + 2; j <= hi; ++j) fma_acc(s, dev_conj(S(j, k)), S(j, c));
                s = neg(dev_mul(s, dev_conj(h.tau)));
                S(k + 1, c) = add(S(k + 1, c), s);
                for (int j = k + 2; j <= hi; ++j) fma_acc(S(j, c), s, S(j, k));
            }
            sync();
            for (int i = k + 1 + lid; i <= hi; i += width) S(i, k) = i == k + 1 ? dev_from_real<D>(h.beta * m) : D{};
            sync();
        }
    }

    // ---- ?lahqr ----------------------------------------------------------------------------------

    // Ahues and Tisseur's test that S(k, k-1) can be set to zero.
    BATCHLAS_DEVICE_INLINE bool negligible(int k, int lo, int hi, R tiny) const {
        const R sub = cabs1(S(k, k - 1));
        if (sub <= tiny) return true;
        const D d1 = S(k - 1, k - 1), d2 = S(k, k);
        R t = cabs1(d1) + cabs1(d2);
        if (t == R(0)) {
            if (k - 2 >= lo) t += cabs1(S(k - 1, k - 2));
            if (k + 1 <= hi) t += cabs1(S(k + 1, k));
        }
        if (sub > kUlp * t) return false;
        const R sup = cabs1(S(k - 1, k)), a2 = cabs1(d2), dd = cabs1(dev_sub(d1, d2));
        const R ab = sycl::fmax(sub, sup), ba = sycl::fmin(sub, sup);
        const R aa = sycl::fmax(a2, dd), bb = sycl::fmin(a2, dd), s = aa + ab;
        return ba * (ab / s) <= sycl::fmax(tiny, kUlp * (bb * (aa / s)));
    }

    // First column of (S - s1)(S - s2), or of S - s1, for a sweep that starts at row m.
    struct Shift {
        Cx<R> s1, s2;
    };
    struct Start {
        D v[3];
    };

    BATCHLAS_DEVICE_INLINE Shift shifts(int l, int i, int stalled) const {
        // Every tenth sweep without a deflation takes an exceptional shift, from the top or the bottom.
        const bool bottom = stalled % 20 == 0, top = !bottom && stalled % 10 == 0;
        if constexpr (cplx) {
            if (bottom || top) {
                const D d = bottom ? S(i, i) : S(l, l);
                const R s = R(0.75) * cabs1(bottom ? S(i, i - 1) : S(l + 1, l));
                return {{d.re + s, d.im}, {}};
            }
            D t = S(i, i);
            const D u = dev_mul(csqrt(S(i - 1, i)), csqrt(S(i, i - 1)));
            R s = cabs1(u);
            if (s != R(0)) {
                const D x = dev_mul_real(dev_sub(S(i - 1, i - 1), t), R(0.5));
                const R sx = cabs1(x);
                s = sycl::fmax(s, sx);
                const D xs = dev_mul_real(x, R(1) / s), us = dev_mul_real(u, R(1) / s);
                D sq = dev_mul(xs, xs);
                fma_acc(sq, us, us);
                D y = dev_mul_real(csqrt(sq), s);
                if (sx > R(0) && x.re / sx * y.re + x.im / sx * y.im < R(0)) y = neg(y);
                t = dev_sub(t, dev_mul(u, dev_div(u, add(x, y))));
            }
            return {t, {}};
        } else {
            R h11, h21, h12, h22;
            if (bottom || top) {
                const R s = bottom ? sycl::fabs(S(i, i - 1)) + sycl::fabs(S(i - 1, i - 2))
                                   : sycl::fabs(S(l + 1, l)) + sycl::fabs(S(l + 2, l + 1));
                h11 = h22 = R(0.75) * s + (bottom ? S(i, i) : S(l, l));
                h12 = R(-0.4375) * s;
                h21 = s;
            } else {
                h11 = S(i - 1, i - 1), h21 = S(i, i - 1), h12 = S(i - 1, i), h22 = S(i, i);
            }
            const R s = sycl::fabs(h11) + sycl::fabs(h12) + sycl::fabs(h21) + sycl::fabs(h22);
            if (s == R(0)) return {{}, {}};
            h11 /= s, h12 /= s, h21 /= s, h22 /= s;
            const R tr = (h11 + h22) / 2, det = (h11 - tr) * (h22 - tr) - h12 * h21, disc = sycl::sqrt(sycl::fabs(det));
            if (det >= R(0)) return {{tr * s, disc * s}, {tr * s, -disc * s}};
            const R r1 = tr + disc, r2 = tr - disc;
            const R r = (sycl::fabs(r1 - h22) <= sycl::fabs(r2 - h22) ? r1 : r2) * s;
            return {{r, 0}, {r, 0}};
        }
    }

    BATCHLAS_DEVICE_INLINE Start start(int m, const Shift& z) const {
        const D h11 = S(m, m), h21 = S(m + 1, m);
        if constexpr (cplx) {
            const D d = dev_sub(h11, z.s1);
            const R s = cabs1(d) + cabs1(h21);
            if (s == R(0)) return {{D{1, 0}, D{}, D{}}};
            return {{dev_mul_real(d, R(1) / s), dev_mul_real(h21, R(1) / s), D{}}};
        } else {
            const R h12 = S(m, m + 1), h22 = S(m + 1, m + 1), h32 = S(m + 2, m + 1);
            const R s = sycl::fabs(h11 - z.s2.re) + sycl::fabs(z.s2.im) + sycl::fabs(h21);
            if (s == R(0)) return {{R(1), R(0), R(0)}};
            const R t = h21 / s;
            R v1 = t * h12 + (h11 - z.s1.re) * ((h11 - z.s2.re) / s) - z.s1.im * (z.s2.im / s);
            R v2 = t * (h11 + h22 - z.s1.re - z.s2.re), v3 = t * h32;
            const R q = sycl::fabs(v1) + sycl::fabs(v2) + sycl::fabs(v3);
            if (q == R(0)) return {{R(1), R(0), R(0)}};
            return {{v1 / q, v2 / q, v3 / q}};
        }
    }

    // Two consecutive small subdiagonals let a sweep start at m > l.
    BATCHLAS_DEVICE_INLINE bool may_start(int m, const Start& s) const {
        const R d = cabs1(S(m - 1, m - 1)) * (cplx ? R(0) : R(1)) + cabs1(S(m, m)) + cabs1(S(m + 1, m + 1));
        return cabs1(S(m, m - 1)) * (cabs1(s.v[1]) + cabs1(s.v[2])) <= kUlp * cabs1(s.v[0]) * d;
    }

    // One implicit sweep on rows and columns l..i, from row m. Two barriers per reflector.
    BATCHLAS_DEVICE_INLINE void sweep(int l, int m, int i, Start s) const {
        for (int k = m; k < i; ++k) {
            const bool three = kBulge == 3 && k + 2 <= i;
            D x0 = s.v[0], x1 = s.v[1], x2 = s.v[2];  // no ?: between the two memories: Metal rejects the pointer
            if (k > m) x0 = S(k, k - 1), x1 = S(k + 1, k - 1);
            if (k > m && three) x2 = S(k + 2, k - 1);
            if (!three) x2 = D{};
            const R big = sycl::fmax(cabs1(x0), sycl::fmax(cabs1(x1), cabs1(x2)));
            const R sc = big < kTiny ? R(0) : R(1) / big;
            const D y1 = dev_mul_real(x1, sc), y2 = dev_mul_real(x2, sc);
            const R ssq = dev_real(y1) * dev_real(y1) + imag(y1) * imag(y1) + dev_real(y2) * dev_real(y2) + imag(y2) * imag(y2);
            const Reflector h = larfg(dev_mul_real(x0, sc), sycl::sqrt(ssq));
            const D v1 = dev_mul(y1, h.inv), v2 = dev_mul(y2, h.inv);
            const D ct = neg(dev_conj(h.tau)), nt = neg(h.tau), cv1 = dev_conj(v1), cv2 = dev_conj(v2);
            for (int j = k + lid; j <= i; j += width) {  // H^H from the left
                D t = S(k, j);
                fma_acc(t, cv1, S(k + 1, j));
                if (three) fma_acc(t, cv2, S(k + 2, j));
                t = dev_mul(t, ct);
                S(k, j) = add(S(k, j), t);
                fma_acc(S(k + 1, j), t, v1);
                if (three) fma_acc(S(k + 2, j), t, v2);
            }
            sync();
            const int last = sycl::min(k + kBulge, i);
            for (int j = l + lid; j <= last; j += width) {  // H from the right
                D t = S(j, k);
                fma_acc(t, v1, S(j, k + 1));
                if (three) fma_acc(t, v2, S(j, k + 2));
                t = dev_mul(t, nt);
                S(j, k) = add(S(j, k), t);
                fma_acc(S(j, k + 1), t, cv1);
                if (three) fma_acc(S(j, k + 2), t, cv2);
            }
            if (lid == 0) {  // column k - 1: every lane has read it, and the next step does not
                if (k > m) {
                    S(k, k - 1) = dev_from_real<D>(h.beta * big);
                    S(k + 1, k - 1) = D{};
                    if (three) S(k + 2, k - 1) = D{};
                } else if (m > l) {
                    S(k, k - 1) = dev_mul(S(k, k - 1), dev_sub(dev_from_real<D>(R(1)), dev_conj(h.tau)));
                }
            }
            sync();
        }
    }

    // ?lanv2's eigenvalues of the real 2 x 2 block at i - 1, i.
    void block2(int i) const requires(!cplx) {
        R p1, q1, p2, q2;
        eig2(S(i - 1, i - 1), S(i - 1, i), S(i, i - 1), S(i, i), p1, q1, p2, q2);
        put(i - 1, p1, q1);
        put(i, p2, q2);
    }
    static void eig2(R a, R b, R c, R d, R& re1, R& im1, R& re2, R& im2) {
        im1 = im2 = 0;
        const auto sgn = [](R x) { return x < R(0) ? R(-1) : R(1); };
        if (c == R(0) || b == R(0)) {
            re1 = a, re2 = d;
            return;
        }
        const R p = (a - d) / 2, hi = sycl::fmax(sycl::fabs(b), sycl::fabs(c));
        const R lo = sycl::fmin(sycl::fabs(b), sycl::fabs(c)) * sgn(b) * sgn(c);
        const R s = sycl::fmax(sycl::fabs(p), hi), z = p / s * p + hi / s * lo;
        if (z >= 4 * kUlp * s) {  // two real eigenvalues, well apart
            const R q = p + sgn(p) * sycl::sqrt(s) * sycl::sqrt(z);
            re1 = d + q;
            re2 = d - hi / q * lo;
            return;
        }
        // Complex, or real and nearly equal: rotate to equal diagonal entries.
        const R sigma = b + c, t = a - d, tau = sycl::hypot(sigma, t);
        if (tau == R(0)) {
            re1 = re2 = a;
        } else {
            const R cs = sycl::sqrt((R(1) + sycl::fabs(sigma) / tau) / 2), sn = -(p / (tau * cs)) * sgn(sigma);
            const R aa = a * cs + b * sn, bb = -a * sn + b * cs, cc = c * cs + d * sn, dd = -c * sn + d * cs;
            re1 = re2 = ((aa * cs + cc * sn) + (-bb * sn + dd * cs)) / 2;
            b = bb * cs + dd * sn;
            c = -aa * sn + cc * cs;
        }
        const R r = sycl::sqrt(sycl::fabs(b)) * sycl::sqrt(sycl::fabs(c));
        if ((b < R(0)) != (c < R(0))) im1 = r, im2 = -r;
        else re1 += r, re2 -= r;
    }

    // Returns 0, or LAPACK's info: eigenvalues lo + 1..info (from 1) did not converge.
    int iterate(int lo, int hi) const {
        const R tiny = kTiny * (R(hi - lo + 1) / kUlp);
        const int limit = 30 * sycl::max(10, hi - lo + 1);
        for (int i = hi, spent = 0, stalled = 0; i >= lo;) {
            int l = lo;
            for (int k = lo + 1 + lid; k <= i; k += width)
                if (negligible(k, lo, hi, tiny)) l = k;
            l = max(l);
            if (l > lo) {
                if (lid == 0) S(l, l - 1) = D{};
                sync();
            }
            if (l >= i - (cplx ? 0 : 1)) {
                if (lid == 0) {
                    if (l == i) put(i, S(i, i));
                    else if constexpr (!cplx) block2(i);
                }
                i = l - 1;
                stalled = 0;
                continue;
            }
            if (spent++ == limit) return i + 1;
            const Shift z = shifts(l, i, ++stalled);
            int m = l;
            for (int k = l + 1 + lid; k <= i - (kBulge - 1); k += width)
                if (may_start(k, start(k, z))) m = k;
            m = max(m);
            const Start s = start(m, z);
            sync();
            sweep(l, m, i, s);
        }
        return 0;
    }

    static BATCHLAS_DEVICE_INLINE Cx<R> csqrt(Cx<R> z) {
        const R m = sycl::fmax(sycl::fabs(z.re), sycl::fabs(z.im));
        if (m == R(0)) return {};
        const R x = z.re / m, y = z.im / m;
        const R r = sycl::sqrt((sycl::sqrt(x * x + y * y) + sycl::fabs(x)) / 2), q = sycl::fabs(y) / (2 * r);
        const R s = sycl::sqrt(m);
        const R re = (z.re >= R(0) ? r : q) * s, im = (z.re >= R(0) ? q : r) * s;
        return {re, z.im < R(0) ? -im : im};
    }

    // The whole matrix, already in S, with `norm` its largest cabs1 (infinity for a NaN or an infinity).
    int run(R norm) const {
        constexpr R nan = std::numeric_limits<R>::quiet_NaN();
        if (!(norm <= std::numeric_limits<R>::max())) {
            for (int i = lid; i < n; i += width) put(i, nan, nan);
            return n;
        }
        // ?geev's range: outside it the squares in the reflectors could overflow or vanish.
        const R small = sycl::sqrt(kTiny) / kUlp, big = R(1) / small;
        R f = 1;
        if (norm > R(0) && norm < small)
            while (norm * f < small) f *= 2;
        if (norm > big)
            while (norm * f > big) f /= 2;
        if (f != R(1)) {
            for (std::ptrdiff_t k = lid; k < std::ptrdiff_t(n) * n; k += width) {
                D& x = S(static_cast<int>(k % n), static_cast<int>(k / n));
                x = dev_mul_real(x, f);
            }
            sync();
        }
        int lo = 0, hi = n - 1;
        permute(lo, hi);
        int info = 0;
        if (lo <= hi) {
            scale(lo, hi);
            hessenberg(lo, hi);
            info = iterate(lo, hi);
        }
        g.barrier(device::Mem::Global);  // w
        for (int i = lid; i < n; i += width) {
            if (info != 0 && i >= lo && i < info) put(i, nan, nan);
            else if (f != R(1)) put(i, w[i].re / f, w[i].im / f);
        }
        return info;
    }
};

}  // namespace batchlas::ops::geev
