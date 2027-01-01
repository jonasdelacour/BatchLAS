// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @brief The divide-and-conquer tridiagonal eigensolver `stedc` (xSTEDC) inside a kernel: the
/// eigenvalues, ascending, and optionally the eigenvectors of a real symmetric tridiagonal (d, e).
///
/// One matrix per work-group, any n, in one tier, `tier::Blocked<1>`, on a `WorkGroup<256, 32>`,
/// in xLAED0's order: (d, e) scaled by a power of two to unit max-norm, the tree halved down to
/// leaves of at most 32 solved by `steqr<tier::Cta<32>>` (Q in local memory), then the merges
/// level by level. Each merge deflates (`laed2`), solves the secular equation (`laed4`, the
/// roots of a whole level spread over the work-items) and back-transforms with the in-group
/// gemm. The tier needs 32-wide sub-groups. Real types only. The merge kernels are in
/// @ref api_device_lowlevel.
/// @ingroup api_device_lapack_eig
// Design C.7 and the syevd design (2026-12). detail::dc_layout is the workspace plan: the gemm's
// staging in local memory (the leaves' Q share it); per-matrix vectors and two n x n blocks in
// global memory.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <batchlas/blas/enums.hh>
#include <batchlas/device.hh>
#include <batchlas/device/lapack/laed2.hh>
#include <batchlas/device/lapack/laed4.hh>
#include <batchlas/device/lapack/steqr.hh>
#include <batchlas/device/level3/group.hh>
#include <batchlas/device/sg_partition.hh>
#include <batchlas/device/tier.hh>
#include <batchlas/device/workspace.hh>

namespace batchlas::device {

/// @brief Run-time options of `stedc`.
/// @tparam Real  the tridiagonal's real type
/// @ingroup api_device_lapack_eig
template <class Real> struct StedcOptions {
    /// The secular iteration cap per root, >= 1 (the host StedcParams::max_sec_iter); a root that
    /// reaches it makes `info` 1.
    std::int32_t max_sec_iter = 50;
};

namespace detail {

// The executor the tier is written for (the gemm's 16 x 16 items), the leaf cap (one
// steqr<Cta<32>> per sub-group; past 32 the work-group solver is ~14x slower).
// evidence: docs/perf/stedc.md#stedc-the-leaf-cap-at-the-sub-group-width
inline constexpr int wg_size = 256, sg_size = 32, leaf_max = 32;
template <class Real> using gemm_cfg = l3::cfg::RegTiled<Real, 64, 64, 16, 4, 4>;
// One leaf's Q in local memory; the leaves share the gemm's staging, leaf_slots of them at once.
inline constexpr int leaf_elems = leaf_max * leaf_max;
template <class Real> inline constexpr int leaf_slots = l3::smem_elems<gemm_cfg<Real>>() / leaf_elems;
static_assert(leaf_slots<float> >= 1 && leaf_slots<double> >= 1, "stedc: the gemm's staging holds a leaf");

// xLAED0's tree: every node splits at half (left floor(s / 2)) until every leaf is <= leaf_max,
// so all 2^levels leaves sit at one depth.
constexpr int dc_levels(int n) {
    int l = 0;
    while (((n + (1 << l) - 1) >> l) > leaf_max) ++l;
    return l;
}

// The workspace plan (design C.5). Local: the back-transform's staging, which the leaves reuse.
// Global, per matrix: the scaled tridiagonal (ds, es), the poles and weights before (A) and after
// (B) the sort, the roots, |.| scratch, the column maps and deflation scans (n each), the leaf
// table, each merge's kept count, the secular vectors Q' (transposed) and the gathered columns (n x n each,
// every merge in its diagonal block), and Z itself when no vectors are wanted.
template <class Real> struct StedcLayout {
    WsSlot<Real> smem;
    WsSlot<Real> ds, es, d_a, z_a, d_b, z_b, lam, absx;
    WsSlot<std::int32_t> map_a, map_b, keep, perm, plocal, scan_inc, scan_exc, rank, leaf_of, leaf_off, kept;
    WsSlot<Real> qp, tmp, z;
    WorkspaceSize size;
};
template <class Real> constexpr StedcLayout<Real> dc_layout(int n, bool own_z) {
    Plan p;
    const std::size_t un = std::size_t(n), nn = un * un;
    StedcLayout<Real> L{};
    L.smem = p.take<Real>(WsSpace::Local, std::size_t(l3::smem_elems<gemm_cfg<Real>>()));
    for (WsSlot<Real>* s : {&L.ds, &L.es, &L.d_a, &L.z_a, &L.d_b, &L.z_b, &L.lam, &L.absx}) *s = p.take<Real>(WsSpace::Global, un);
    for (WsSlot<std::int32_t>* s : {&L.map_a, &L.map_b, &L.keep, &L.perm, &L.plocal, &L.scan_inc, &L.scan_exc, &L.rank, &L.leaf_of})
        *s = p.take<std::int32_t>(WsSpace::Global, un);
    L.leaf_off = p.take<std::int32_t>(WsSpace::Global, un + 1);
    L.kept = p.take<std::int32_t>(WsSpace::Global, un);
    L.qp = p.take<Real>(WsSpace::Global, nn);
    L.tmp = p.take<Real>(WsSpace::Global, nn);
    L.z = p.take<Real>(WsSpace::Global, own_z ? nn : 0);
    L.size = p.size();
    return L;
}

// rank(i) among x(0..s) by (value, index), NaN last: a stable ascending sort as a gather-free
// scatter. A bijection even for NaN; ranks that collide leave map slots unwritten, and a NaN
// input then gathered columns through stale workspace indices.
template <class Real> BATCHLAS_DEVICE_INLINE int sort_rank(const Real* x, int s, int i) {
    const Real xi = x[i];
    const bool nan_i = sycl::isnan(xi);
    int r = 0;
    for (int j = 0; j < s; ++j) {
        const Real xj = x[j];
        const bool nan_j = sycl::isnan(xj);
        r += (nan_i ? !nan_j || j < i : !nan_j && (xj < xi || (xj == xi && j < i))) ? 1 : 0;
    }
    return r;
}

// The workspace's pointers for one matrix.
template <class Real> struct Ptrs {
    Real *ds, *es, *d_a, *z_a, *d_b, *z_b, *lam, *absx, *qp, *tmp;
    std::int32_t *map_a, *map_b, *keep, *perm, *plocal, *scan_inc, *scan_exc, *rank, *leaf_of, *leaf_off, *kept;
    Workspace smem;
};
template <class Real> BATCHLAS_DEVICE_INLINE Ptrs<Real> ptrs(const Workspace& ws, const StedcLayout<Real>& L) {
    return {carve_global(ws, L.ds),       carve_global(ws, L.es),       carve_global(ws, L.d_a),      carve_global(ws, L.z_a),
            carve_global(ws, L.d_b),      carve_global(ws, L.z_b),      carve_global(ws, L.lam),      carve_global(ws, L.absx),
            carve_global(ws, L.qp),       carve_global(ws, L.tmp),      carve_global(ws, L.map_a),    carve_global(ws, L.map_b),
            carve_global(ws, L.keep),     carve_global(ws, L.perm),     carve_global(ws, L.plocal),   carve_global(ws, L.scan_inc),
            carve_global(ws, L.scan_exc), carve_global(ws, L.rank),     carve_global(ws, L.leaf_of),  carve_global(ws, L.leaf_off),
            carve_global(ws, L.kept),     sub_workspace(ws, L.smem)};
}

// DcNode k of a level spans leaves [k << sh, (k + 1) << sh) (sh = levels - l); its halves meet at
// leaf (2k + 1) << (sh - 1).
struct DcNode {
    int o, m, s;
};
BATCHLAS_DEVICE_INLINE DcNode node_at(const std::int32_t* leaf_off, int sh, int k) {
    const int o = leaf_off[k << sh], mid = leaf_off[((2 * k + 1) << sh) >> 1], end = leaf_off[(k + 1) << sh];
    return {o, mid - o, end - o};
}

// The first of a merge's roots item lid solves: a level's roots are dealt round robin over the
// items, merge after merge (cum roots precede the merge).
BATCHLAS_DEVICE_INLINE int first_root(int lid, int cum) { return ((lid - cum) % wg_size + wg_size) % wg_size; }

// One level's merges at once: node k's rows / columns [o, o + s) of Z hold diag(Q1, Q2) (Q1
// m x m), ds(o..o + s) the halves' eigenvalues, rho the tear es(o + m - 1). On return they hold
// the merged problems', ascending if sorted (a merge sorts its poles itself, not its columns). Element-wise phases run flat over the level, the secular
// roots flat over the items; laed2 and the gemm run merge by merge. Returns this item's
// count of unconverged roots.
template <class Ex, class Real>
BATCHLAS_DEVICE_HELPER int merge_level(const Ex& ex, int n, int levels, int l, const l3::Global<Real>& Z, const Ptrs<Real>& W,
                                    std::int32_t max_iter, bool sorted) {
    const int ld = Z.ld, sh = levels - l, nodes = 1 << l;
    int smax = 0;
    for (int k = 0; k < nodes; ++k) smax = sycl::max(smax, node_at(W.leaf_off, sh, k).s);
    const auto blk = [&](int o, int s) { return mat(Z.p + o + static_cast<std::ptrdiff_t>(o) * ld, s, s, ld); };
    const auto rho_of = [&](const DcNode& nd) { return W.es[nd.o + nd.m - 1]; };
    const auto node_of = [&](int g) { return node_at(W.leaf_off, sh, W.leaf_of[g] >> sh); };

    // The poles and the rank-one vector z = [last row of Q1, sign(rho) first row of Q2] / sqrt(2).
    for_each_owned(ex, n, [&](int g) {
        const DcNode nd = node_of(g);
        const Real sign = rho_of(nd) >= Real(0) ? Real(1) : Real(-1);
        W.d_a[g] = W.ds[g];
        W.z_a[g] = g - nd.o < nd.m ? Z(nd.o + nd.m - 1, g) / std::sqrt(Real(2)) : sign * Z(nd.o + nd.m, g) / std::sqrt(Real(2));
    });
    sync(ex, Mem::Global);
    // Each merge's poles ascending (the halves need not be sorted).
    for_each_owned(ex, n, [&](int g) {
        const DcNode nd = node_of(g);
        const int i = g - nd.o, r = nd.o + sort_rank(W.d_a + nd.o, nd.s, i);
        W.d_b[r] = W.d_a[g];
        W.z_b[r] = W.z_a[g];
        W.map_b[r] = i;
    });
    sync(ex, Mem::Global);

    for (int k = 0; k < nodes; ++k) {
        const DcNode nd = node_at(W.leaf_off, sh, k);
        const int o = nd.o, s = nd.s;
        const Real rho = rho_of(nd);
        std::int32_t* const kept = W.kept + k;
        laed2(ex, std::int64_t(s), vec(W.d_b + o, s), vec(W.z_b + o, s), blk(o, s), vec(W.absx + o, s), vec(W.d_b + o, s), [&]() { return rho; },
              vec(W.keep + o, s), [&]() { return W.keep + o; }, vec(W.perm + o, s), vec(W.map_b + o, s), W.plocal + o, W.scan_inc + o,
              [&]() { return W.scan_inc + o; }, W.scan_exc + o, [&]() { return W.scan_exc + o; }, [&](std::int32_t c) { kept[0] = c; });
        sync(ex, Mem::Global);
    }

    // Kept poles first: merge k's secular problem is d_a(o..o + dd), z_a(o..o + dd). A kept column
    // is zero outside Q1's rows (kind 0) or Q2's (2) unless laed2 rotated it with the other half's
    // (1): a rotated partner is a deflated pole just before it, with weight 0.
    std::int32_t *const kind = W.scan_inc, *const pos = W.scan_exc, *const n1 = W.rank, *const n12 = W.plocal;
    for_each_owned(ex, n, [&](int g) {
        const DcNode nd = node_of(g);
        const int src = nd.o + W.perm[g];
        const bool q1 = W.map_b[src] < nd.m;
        int kd = q1 ? 0 : 2;
        for (int j = src - 1; j >= nd.o && !W.keep[j]; --j)
            if (W.z_b[j] == Real(0) && (W.map_b[j] < nd.m) != q1) kd = 1;
        kind[g] = kd;
        W.d_a[g] = W.d_b[src];
        W.z_a[g] = W.z_b[src];
        W.map_a[g] = W.map_b[src];
    });
    sync(ex, Mem::Global);
    // The gemm's column order: by kind, so merge k's Q1 rows meet kept columns [0, n12) and its Q2
    // rows [n1, dd).
    for_each_owned(ex, n, [&](int g) {
        const int k = W.leaf_of[g] >> sh, o = node_at(W.leaf_off, sh, k).o, c = g - o, dd = W.kept[k];
        int p = c;
        if (c < dd) {
            p = 0;
            for (int j = 0; j < dd; ++j) p += kind[o + j] < kind[g] || (kind[o + j] == kind[g] && j < c);
        }
        pos[g] = p;
    });
    for_each_owned(ex, nodes, [&](int k) {
        const int o = node_at(W.leaf_off, sh, k).o;
        int a = 0, b = 0;
        for (int j = 0; j < W.kept[k]; ++j) a += kind[o + j] == 0, b += kind[o + j] <= 1;
        n1[k] = a, n12[k] = b;
    });
    sync(ex, Mem::Global);

    // xLAED3 over the level: the roots, the Löwner rescale, the vectors (laed3.hh's steps, one
    // root per item), each phase flat over every merge's indices with one barrier after it.
    int bad = 0;
    const auto secular = [&](auto&& body) {
        int cum = 0;
        for (int k = 0; k < nodes; ++k) {
            const int dd = W.kept[k];
            if (dd > 0) body(node_at(W.leaf_off, sh, k), dd, first_root(ex.lid(), cum));
            cum += dd;
        }
    };
    // Root j lives in d_b(o + j) = origin, z_b(o + j) = tau.
    const auto shifted = [](Real di, Real origin, Real tau) {
        const Real q = (di - origin) - tau;
        return q == Real(0) ? std::numeric_limits<Real>::epsilon() * (sycl::fabs(di) + Real(1)) : q;
    };
    secular([&](const DcNode& nd, int dd, int first) {
        const auto dv = vec(W.d_a + nd.o, dd);
        const auto zv = vec(W.z_a + nd.o, dd);
        const Real abs_2rho = sycl::fabs(Real(2) * rho_of(nd));
        for (int j = first; j < dd; j += wg_size) {
            const SecularRoot<Real> root = j == dd - 1 ? solve_last<Real>(Thread{}, dv, zv, dd, abs_2rho, max_iter)
                                                       : solve_inner<Real>(Thread{}, dv, zv, dd, j, abs_2rho, max_iter);
            W.lam[nd.o + j] = root.origin + root.tau;
            W.d_b[nd.o + j] = root.origin;
            W.z_b[nd.o + j] = root.tau;
            bad += root.converged ? 0 : 1;
        }
    });
    sync(ex, Mem::Global);
    secular([&](const DcNode& nd, int dd, int first) {
        const Real *const d = W.d_a + nd.o, *const origin = W.d_b + nd.o, *const tau = W.z_b + nd.o;
        for (int i = first; i < dd; i += wg_size) {
            const Real di = d[i];
            const auto prod = prod_scaled(Thread{}, dd, [&](int j) {
                const Real q = shifted(di, origin[j], tau[j]);
                return j == i ? q : q / (di - d[j]);
            });
            Real& z = W.z_a[nd.o + i];
            z = (z >= Real(0) ? Real(1) : Real(-1)) * sqrt_scaled(prod);
        }
    });
    sync(ex, Mem::Global);
    // Q' is stored transposed, one item per row: a sub-group's writes are contiguous.
    secular([&](const DcNode& nd, int dd, int first) {
        for (int j = first; j < dd; j += wg_size) {
            const Real origin = W.d_b[nd.o + j], tau = W.z_b[nd.o + j];
            const auto q = mat(W.qp + nd.o + static_cast<std::ptrdiff_t>(nd.o) * n, dd, dd, n).row(j);
            for (int i = 0; i < dd; ++i) q(pos[nd.o + i]) = W.z_a[nd.o + i] / shifted(W.d_a[nd.o + i], origin, tau);
            const Real nrm = nrm2<alg::Blue>(Thread{}, q);
            for (int i = 0; i < dd; ++i) q(i) /= nrm;
        }
    });
    sync(ex, Mem::Global);

    // Back-transform: Z(:, c) = Q[:, map_a(c)] for the deflated c >= dd, Q[:, map_a(0..dd)] Q'
    // for the rest, a gemm per half's rows, then every column to its eigenvalue's rank. t walks (row i, column g) pairs.
    const auto pair = [&](int t, auto&& f) {
        const int g = t / smax, i = t % smax, k = W.leaf_of[g] >> sh;
        const DcNode nd = node_at(W.leaf_off, sh, k);
        if (i < nd.s) f(nd, i, g - nd.o, W.kept[k]);
    };
    const auto tmp_at = [&](const DcNode& nd, int i, int c) -> Real& { return W.tmp[nd.o + i + static_cast<std::ptrdiff_t>(nd.o + c) * n]; };
    for_each_owned(ex, n * smax, [&](int t) {
        pair(t, [&](const DcNode& nd, int i, int c, int dd) {
            const int kd = c < dd ? kind[nd.o + c] : 1;
            if (kd == 1 || (kd == 0) == (i < nd.m)) tmp_at(nd, i, pos[nd.o + c]) = blk(nd.o, nd.s)(i, W.map_a[nd.o + c]);
        });
    });
    for_each_owned(ex, n, [&](int g) {
        const int k = W.leaf_of[g] >> sh;
        W.d_b[g] = g - node_at(W.leaf_off, sh, k).o < W.kept[k] ? W.lam[g] : W.d_a[g];
    });
    sync(ex, Mem::Global);
    for (int k = 0; k < nodes; ++k) {
        const DcNode nd = node_at(W.leaf_off, sh, k);
        const int dd = W.kept[k], o = nd.o, s = nd.s;
        if (dd == 0) continue;
        const std::ptrdiff_t oo = o + static_cast<std::ptrdiff_t>(o) * n;
        for (const bool q2 : {false, true}) {
            const int r0 = q2 ? nd.m : 0, rows = q2 ? s - nd.m : nd.m, k0 = q2 ? n1[k] : 0, kk = q2 ? dd - k0 : n12[k];
            const std::ptrdiff_t ko = oo + static_cast<std::ptrdiff_t>(k0) * n;
            gemm<Transpose::NoTrans, Transpose::Trans, gemm_cfg<Real>>(ex, One{}, l3::Global<Real>{W.tmp + ko + r0, n, rows, kk}, l3::Global<Real>{W.qp + ko, n, dd, kk},
                                                                       Zero{}, l3::Global<Real>{Z.p + o + r0 + static_cast<std::ptrdiff_t>(o) * ld, ld, rows, dd}, W.smem);
            sync(ex, Mem::Global);  // the next gemm restages the same local memory
        }
    }
    for_each_owned(ex, n * smax, [&](int t) {
        pair(t, [&](const DcNode& nd, int i, int c, int dd) {
            if (c >= dd) blk(nd.o, nd.s)(i, c) = tmp_at(nd, i, c);
        });
    });
    if (!sorted) {
        for_each_owned(ex, n, [&](int g) { W.ds[g] = W.d_b[g]; });
        sync(ex, Mem::Global);
        return bad;
    }
    for_each_owned(ex, n, [&](int g) {
        const DcNode nd = node_of(g);
        const int r = sort_rank(W.d_b + nd.o, nd.s, g - nd.o);
        W.rank[g] = r;
        W.ds[nd.o + r] = W.d_b[g];
    });
    sync(ex, Mem::Global);
    for_each_owned(ex, n * smax, [&](int t) { pair(t, [&](const DcNode& nd, int i, int c, int) { tmp_at(nd, i, W.rank[nd.o + c]) = blk(nd.o, nd.s)(i, c); }); });
    sync(ex, Mem::Global);
    for_each_owned(ex, n * smax, [&](int t) { pair(t, [&](const DcNode& nd, int i, int c, int) { blk(nd.o, nd.s)(i, c) = tmp_at(nd, i, c); }); });
    sync(ex, Mem::Global);
    return bad;
}

// The op on Z (n x n, column-major, ld), xLAED0's order: scale (d, e) by a power of two to unit
// max-norm (exact; LAPACK's xSTEDC scales too), tear at every leaf boundary, solve the leaves with
// steqr<Cta<32>> (Q in local memory), merge level by level, sort a lone leaf, unscale. Without
// Sorted the pairs leave in no order.
template <bool Sorted = true, class Ex, class D, class E, class W, class Real>
BATCHLAS_DEVICE_HELPER int dc_run(const Ex& ex, const D& d, const E& e, const W& w, const l3::Global<Real>& Z, const Ptrs<Real>& Wp,
                               std::int32_t max_iter) {
    const int n = d.size(), levels = dc_levels(n), leaves = 1 << levels;
    // max |d|, |e| on the magnitude bits: a subnormal entry counts where the arithmetic flushes it.
    using U = detail::fp_bits_t<Real>;
    U amax = 0;
    for_each_owned(ex, n, [&](int i) {
        amax = sycl::max(amax, abs_bits(Real(d(i))));
        if (i + 1 < n) amax = sycl::max(amax, abs_bits(Real(e(i))));
    });
    amax = allreduce(ex, amax, sycl::maximum<U>());
    const bool finite = amax != U(0) && amax < abs_bits(std::numeric_limits<Real>::infinity());
    const int ex2 = finite ? static_cast<int>(sycl::ilogb(sycl::bit_cast<Real>(amax))) : 0;
    // Scaling back into the subnormal range makes new ties, which a later sort would order by column.
    const bool sort = Sorted || ex2 < std::numeric_limits<Real>::min_exponent / 2;
    // ldexp on each entry, not a product with 2^-ex2: that factor overflows for a subnormal amax.
    // On the bits: Metal's fp32 ldexp flushes a subnormal entry to zero.
    const auto scaled = [&](Real x) { return ldexp_bits(x, -ex2); };

    // The leaf table: leaf j's offset by halving from the root (left floor(s / 2)).
    for_each_owned(ex, leaves + 1, [&](int j) {
        int o = 0, s = n;
        for (int b = levels - 1; b >= 0; --b) {
            const int left = s / 2;
            if ((j >> b) & 1) o += left, s -= left;
            else s = left;
        }
        if (j == leaves) o = n;
        Wp.leaf_off[j] = o;
        if (j < leaves)
            for (int i = o; i < o + s; ++i) Wp.leaf_of[i] = j;
    });
    for (int c = 0; c < n; ++c) for_each_owned(ex, n, [&](int i) { Z(i, c) = i == c ? Real(1) : Real(0); });
    sync(ex, Mem::Global);
    // Scaled, and torn at the leaf boundaries: rho = e at the tear, d -= |rho| on both sides.
    for_each_owned(ex, n, [&](int i) {
        const int j = Wp.leaf_of[i];
        Real di = scaled(Real(d(i)));
        if (i > 0 && i == Wp.leaf_off[j]) di -= sycl::fabs(scaled(Real(e(i - 1))));
        if (i + 1 < n && i + 1 == Wp.leaf_off[j + 1]) di -= sycl::fabs(scaled(Real(e(i))));
        Wp.ds[i] = di;
        if (i + 1 < n) Wp.es[i] = scaled(Real(e(i)));
    });
    sync(ex, Mem::Global);

    // The leaves, leaf_slots sub-groups at a time, each in its own slice of the local staging.
    int bad = amax >= abs_bits(std::numeric_limits<Real>::infinity()) ? 1 : 0;  // inf or NaN in (d, e)
    const auto sg = ex.it.get_sub_group();
    const int sg_id = static_cast<int>(sg.get_group_linear_id());
    if (sg_id < leaf_slots<Real>) {
        const auto part = make_partition<leaf_max, false>(sg);
        const Workspace slot{Wp.smem.local + std::size_t(sg_id) * leaf_elems * sizeof(Real), nullptr};
        for (int j = sg_id; j < leaves; j += leaf_slots<Real>) {
            const int o = Wp.leaf_off[j], s = Wp.leaf_off[j + 1] - o;
            const int f = steqr<JobType::EigenVectors, tier::Cta<leaf_max>>(part, vec(Wp.ds + o, s), vec(Wp.es + o, sycl::max(s - 1, 0)),
                                                                           mat(Z.p + o + static_cast<std::ptrdiff_t>(o) * Z.ld, s, s, Z.ld), slot);
            bad += part.leader() ? f : 0;
        }
    }
    sync(ex, Mem::Global);

    for (int l = levels - 1; l >= 0; --l) bad += merge_level(ex, n, levels, l, Z, Wp, max_iter, sort && l == 0);

    if (sort && levels == 0) {  // one leaf: steqr leaves it unsorted
        for_each_owned(ex, n, [&](int i) { Wp.rank[i] = sort_rank(Wp.ds, n, i); });
        sync(ex, Mem::Global);
        for_each_owned(ex, n * n, [&](int t) { Wp.tmp[t % n + static_cast<std::ptrdiff_t>(Wp.rank[t / n]) * n] = Z(t % n, t / n); });
        for_each_owned(ex, n, [&](int i) { Wp.d_b[Wp.rank[i]] = Wp.ds[i]; });
        sync(ex, Mem::Global);
        for_each_owned(ex, n * n, [&](int t) { Z(t % n, t / n) = Wp.tmp[t]; });
        for_each_owned(ex, n, [&](int i) { Wp.ds[i] = Wp.d_b[i]; });
        sync(ex, Mem::Global);
    }
    for_each_owned(ex, n, [&](int i) { w(i) = ldexp_bits(Wp.ds[i], ex2); });
    return allreduce(ex, bad, sycl::maximum<int>()) > 0 ? 1 : 0;
}

template <class Ex, class D, class Real> constexpr void assert_types() {
    static_assert(std::is_floating_point_v<Real>, "stedc: a real T");
    static_assert(std::is_same_v<elem_t<D>, Real>, "stedc: params of the matrix's real type");
    static_assert(is_work_group_v<Ex> && Ex::size == wg_size && Ex::sg_size == sg_size, "stedc: executor WorkGroup<256, 32>");
}

}  // namespace detail

namespace routine {
/// @brief The routine tag of `stedc` (xSTEDC) for `with_tier`, `launch` and `buffer_size`.
/// @tparam J  `JobType::EigenVectors` (Z is an argument) or `JobType::NoEigenVectors` (Z lives
///            in the workspace)
/// @ingroup api_device_lapack_eig
template <JobType J> struct stedc {
    /// The name `with_tier` puts in its error message.
    static constexpr const char* name = "stedc";
};
}  // namespace routine

/// @brief The tiers `with_tier` tries for `stedc`: `tier::Blocked<1>` only.
/// @ingroup api_device_lapack_eig
template <JobType J, class Real> struct tiers<routine::stedc<J>, Real> {
    using type = tier::list<tier::Blocked<1>>;
};
/// @brief The one tier of `stedc`, `tier::Blocked<1>`: real data, any n >= 1, one matrix per
/// `WorkGroup<256, 32>` (`wg_size` 256, the gemm's item count; `sg_size` 32, one leaf per
/// sub-group), global and local workspace.
///
/// The merges never hold the matrix in local memory, so one tier serves every n.
/// @ingroup api_device_lapack_eig
template <JobType J, class Real> struct tier_info<routine::stedc<J>, tier::Blocked<1>, Real> {
    static_assert(std::is_floating_point_v<Real>, "stedc: a real T");
    static constexpr int wg_size = detail::wg_size, sg_size = detail::sg_size;
    using executor = WorkGroup<wg_size, sg_size>;
    static constexpr int per_group = 1;
    static constexpr bool admits(int n) { return n >= 1; }
    static constexpr WorkspaceSize buffer_size(int n) { return detail::dc_layout<Real>(n, J == JobType::NoEigenVectors).size; }
};

/// @brief xSTEDC with eigenvectors on one real symmetric tridiagonal (d, e) inside a kernel: the
/// eigenvalues in w, ascending, and Z(:, j) the unit eigenvector of w(j).
///
/// n = `d.size()`. COLLECTIVE over `ex`, a `WorkGroup<256, 32>` launched at sub-group size 32
/// (`BATCHLAS_REQD_SG_SIZE(L::sg_size)`). d and e must be visible to every item on entry and are
/// not written; w and Z are visible on return. n <= 0 returns 0 at once.
/// @tparam J     `JobType::EigenVectors` (the overload without Z takes `NoEigenVectors`)
/// @tparam Tier  `tier::Blocked<1>`
/// @param[in]  ex    the work-group executor
/// @param[in]  d     n reals, the diagonal
/// @param[in]  e     n - 1 reals, the off-diagonal
/// @param[out] w     n reals, the eigenvalues ascending
/// @param[out] z     n x n or larger (its leading n x n block), the eigenvectors
/// @param      ws    this matrix's slices of `buffer_size<routine::stedc<J>, Tier, T>(n)`
/// @param[in]  opts  the secular iteration cap
/// @retval 0  success
/// @retval 1  a secular root ran out of `opts.max_sec_iter`, a leaf did not converge (xSTEDC's info),
///            or d or e holds a NaN or an infinity
/// @return    The value is uniform over the executor.
/// @ingroup api_device_lapack_eig
template <JobType J, class Tier, class Ex, class D, class E, class W, class Z, class Real>
BATCHLAS_DEVICE_HELPER int stedc(const Ex& ex, const D& d, const E& e, const W& w, const Z& z, const Workspace& ws,
                              const StedcOptions<Real>& opts) {
    static_assert(J == JobType::EigenVectors, "stedc: J = NoEigenVectors takes no Z (its Z lives in the workspace)");
    static_assert(std::is_same_v<resolve_tier_t<routine::stedc<J>, Real, Tier>, tier::Blocked<1>>, "stedc: tier::Blocked<1>");
    detail::assert_types<Ex, D, Real>();
    const int n = d.size();
    if (n <= 0) return 0;
    const auto g = l3::global_of(z);
    const auto L = detail::dc_layout<Real>(n, false);
    return detail::dc_run(ex, d, e, w, l3::Global<Real>{g.p, g.ld, n, n}, detail::ptrs(ws, L), opts.max_sec_iter);
}

/// @brief xSTEDC without eigenvectors on one real symmetric tridiagonal (d, e) inside a kernel:
/// the eigenvalues in w, ascending.
///
/// The merges still form the vectors, in the workspace, so the workspace is larger than with
/// `JobType::EigenVectors`. Otherwise as the overload with Z.
/// @tparam J     `JobType::NoEigenVectors`
/// @tparam Tier  `tier::Blocked<1>`
/// @param[in]  ex    the work-group executor
/// @param[in]  d     n reals, the diagonal
/// @param[in]  e     n - 1 reals, the off-diagonal
/// @param[out] w     n reals, the eigenvalues ascending
/// @param      ws    this matrix's slices of `buffer_size<routine::stedc<J>, Tier, T>(n)`
/// @param[in]  opts  the secular iteration cap
/// @retval 0  success
/// @retval 1  a secular root ran out of `opts.max_sec_iter`, or a leaf did not converge
/// @return    The value is uniform over the executor.
/// @ingroup api_device_lapack_eig
template <JobType J, class Tier, class Ex, class D, class E, class W, class Real>
BATCHLAS_DEVICE_HELPER int stedc(const Ex& ex, const D& d, const E& e, const W& w, const Workspace& ws, const StedcOptions<Real>& opts) {
    static_assert(J == JobType::NoEigenVectors, "stedc: J = EigenVectors takes Z");
    static_assert(std::is_same_v<resolve_tier_t<routine::stedc<J>, Real, Tier>, tier::Blocked<1>>, "stedc: tier::Blocked<1>");
    detail::assert_types<Ex, D, Real>();
    const int n = d.size();
    if (n <= 0) return 0;
    const auto L = detail::dc_layout<Real>(n, true);
    return detail::dc_run(ex, d, e, w, l3::Global<Real>{carve_global(ws, L.z), n, n, n}, detail::ptrs(ws, L), opts.max_sec_iter);
}

}  // namespace batchlas::device
