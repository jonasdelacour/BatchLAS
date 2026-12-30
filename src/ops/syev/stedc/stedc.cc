// SPDX-License-Identifier: MIT
#include <batchlas/blas/matrix.hh>
#include <batchlas/blas/functions.hh>
#include <batchlas/blas/extensions.hh>
#include <src/util/batch_mask.hh>
#include <batchlas/util/mempool.hh>
#include <batchlas/util/sycl-local-accessor-helpers.hh>
#include <batchlas/util/group-collectives.hh>
#include <src/sort.hh>
#include <src/sycl/local_mem.hh>
#include <batchlas/backend_config.h>
#include <batchlas/tuning_params.hh>
#include <src/math-helpers.hh>
#include <src/util/template-instantiations.hh>
#include <src/ops/syev/steqr/steqr_internal.hh>
#include <src/ops/syev/stedc/stedc_merge_kernels.hh>
#include <src/ops/syev/stedc/stedc_levels_plan.hh>
#include <src/kernels/common/info_span.hh>
#include <src/ops/syev/stedc/stedc_internal.hh>
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstdlib>

namespace batchlas {

namespace {

// `is_gpu`, not `B != Backend::NETLIB`: the CPU device takes the Baseline merge whatever the
// backend (the GPU tuning tables do not describe it).
template <Backend B, typename Real>
inline StedcParams<Real> resolve_stedc_tuning(int64_t n, StedcParams<Real> params, bool is_gpu) {
    const int32_t nn = static_cast<int32_t>(n);

    if (is_gpu) {
        if (params.recursion_threshold <= 0) {
            params.recursion_threshold = tuning::stedc_recursion_threshold_for_n(nn);
        }
        if (params.merge_variant == StedcMergeVariant::Auto) {
            params.merge_variant = static_cast<StedcMergeVariant>(tuning::stedc_merge_variant_for_n(nn));
        }
        if (params.secular_threads_per_root <= 0) {
            params.secular_threads_per_root = tuning::stedc_threads_per_root_for_n(nn);
        }
        if (params.secular_cta_wg_size_multiplier <= 0) {
            params.secular_cta_wg_size_multiplier = tuning::stedc_wg_multiplier_for_n(nn);
        }
    } else {
        params.merge_variant = StedcMergeVariant::Baseline;
        // The tuned leaf, not the clamp's 1 below (n - 1 merges of 1 x 1 leaves).
        if (params.recursion_threshold <= 0) params.recursion_threshold = tuning::stedc_recursion_threshold_for_n(nn);
    }

    const int64_t safe_n = std::max<int64_t>(1, n);
    params.recursion_threshold = std::max<int64_t>(1, std::min<int64_t>(params.recursion_threshold, safe_n));

    return params;
}

}  // namespace

// SYCL kernel class tags for profiling and naming (templated to avoid ODR violations)
template <Backend B, typename Real> class StedcModifyDiagonal;
template <Backend B, typename Real> class StedcComputeV;
template <Backend B, typename Real> class StedcDeflation;

// Smallest subproblem size at which the deflation-aware back-transform is used.
// Learning the batch-wide non-deflated width needs a host sync, which stalls the
// enqueue pipeline; below this size the saved GEMM flops do not pay for it.
// evidence: docs/perf/stedc.md#stedc-the-deflation-gemm-threshold
inline constexpr int64_t stedc_deflation_gemm_min_n = 512;

// Only take the narrow path when deflation actually removed enough columns to
// be worth the extra narrow copy. If nothing much deflated, fall through to the
// original full-width GEMM.
inline constexpr double stedc_deflation_gemm_max_kept_fraction = 0.75;
template <Backend B, typename Real> class StedcSecularSolve;
template <Backend B, typename Real> class StedcRescaleV;
template <Backend B, typename Real> class StedcMatrixUpdate;
template <Backend B, typename Real> class StedcAssignEigenvalues;

// Kernel tags for the level-synchronous ("flattened") driver.
template <Backend B, typename Real> class StedcLevelPad;
template <Backend B, typename Real> class StedcLevelBlockDiag;
template <Backend B, typename Real> class StedcLevelSplit;
template <Backend B, typename Real> class StedcLevelRho;
template <Backend B, typename Real> class StedcLevelZeroOffdiag;
template <Backend B, typename Real> class StedcLevelUnpad;
// Folds the per-leaf convergence status down onto the caller's per-item span.
template <Backend B, typename Real> class StedcLevelLeafStatus;

// One divide-and-conquer merge over a *super-batch* of P size-uniform sub-problems of size s
// whose halves are solved (recursive driver: P = batch_size; level-synchronous: nodes * batch).
//   eigenvalues  s x P, in/out: children's eigenvalues in, merged ones out
//   eigvects     s x s x P, in/out: diag(Q_left, Q_right) in, merged eigenvectors out
//   Qprime, temp_Q   s x s x P scratch; rho  P signed tears; m  size of the left half
// evidence: docs/perf/stedc.md#stedc-the-level-synchronous-driver
// Select the even- or odd-indexed half of a batched view. Both halves stay
// affine (stride doubles), so a level can write straight into its parent's two
// diagonal sub-blocks with strided-batched GEMMs.
// Siblings 2q and 2q+1 are one batch item, so both halves take the parent level's mask.
template <typename Real>
inline MatrixView<Real, MatrixFormat::Dense> stedc_batch_parity(const MatrixView<Real, MatrixFormat::Dense>& m,
                                                                int parity,
                                                                Span<const std::uint8_t> half_mask) {
    return MatrixView<Real, MatrixFormat::Dense>(m.data_ptr() + parity * m.stride(),
                                                 m.rows(), m.cols(), m.ld(),
                                                 m.stride() * 2, m.batch_size() / 2).with_batch_mask(half_mask);
}

// Attaches the call's mask to a view rebuilt from raw memory (the drop hazard); unmasked: unchanged.
template <typename View>
inline View stedc_masked(const View& v, Span<const std::uint8_t> mask) {
    return mask.empty() || v.batch_size() == 0 ? v : v.with_batch_mask(mask);
}

template <Backend B, typename Real>
void stedc_merge_step(Queue& ctx,
                      const VectorView<Real>& eigenvalues,
                      const MatrixView<Real, MatrixFormat::Dense>& eigvects,
                      const MatrixView<Real, MatrixFormat::Dense>& Qprime,
                      const MatrixView<Real, MatrixFormat::Dense>& temp_Q,
                      const Span<Real>& rho,
                      const Span<std::byte>& ws,
                      int64_t m,
                      const StedcParams<Real>& effective_params,
                      // Per-item status or nullptr. `info_nodes_per_item`: merge nodes per
                      // item in this launch (1 recursive, 2^l level-synchronous).
                      int32_t* info,
                      int64_t info_nodes_per_item,
                      const MatrixView<Real, MatrixFormat::Dense>& out_even = MatrixView<Real, MatrixFormat::Dense>(),
                      const MatrixView<Real, MatrixFormat::Dense>& out_odd = MatrixView<Real, MatrixFormat::Dense>()) {
    // When a split destination is supplied, node p's merged block is written to
    // out_{p&1} at batch index p/2 instead of back into `eigvects`.
    const bool split_output = out_even.data_ptr() != nullptr;
    const int64_t n = eigenvalues.size();
    const auto batch_size = eigenvalues.batch_size();
    // The node mask (the call's, or the level's expanded one), carried by every view below.
    const Span<const std::uint8_t> mask = eigenvalues.batch_mask();
    const auto Qp = stedc_masked(Qprime, mask);
    const auto tQ = stedc_masked(temp_Q, mask);

    auto E1 = eigvects(Slice{0, m}, Slice(0, m));
    auto E2 = eigvects(Slice{m, SliceEnd()}, Slice(m, SliceEnd()));

    auto pool = BumpAllocator(ws);
    auto permutation = stedc_masked(VectorView<int32_t>(pool.allocate<int32_t>(ctx, n * batch_size), n, batch_size), mask);
    // Persistent mapping from logical (current) column order -> physical column in `eigvects`.
    // We avoid physically permuting the eigenvector matrix until right before GEMM / function exit.
    auto perm_map = stedc_masked(VectorView<int32_t>(pool.allocate<int32_t>(ctx, n * batch_size), n, batch_size), mask);
    auto v = stedc_masked(VectorView<Real>(pool.allocate<Real>(ctx, n * batch_size), n, batch_size), mask);

    ctx->submit([&](sycl::handler& h) {
        auto E1view = E1.kernel_view();
        auto E2view = E2.kernel_view();
        batchlas::impl::parallel_for<StedcComputeV<B, Real>>(h, sycl::nd_range<1>(batch_size*128, 128), [=](sycl::nd_item<1> item) {
            auto bid = item.get_group_linear_id();
            if (!v.active(bid)) return;  // I1, no barrier
            const device::RtGroup<> ex{item};
            const Real v_sign2 = (rho[bid] >= Real(0)) ? Real(1) : Real(-1);
            const auto z = device::vec(v.batch_item(bid));
            device::detail::laed2_merge_vector(ex, z, m, device::mat(E1view.batch_item(bid)).row(m - 1), device::mat(E2view.batch_item(bid)).row(0), v_sign2);
        });
    });
    // (void) on an Event: deliberate. This Queue is in-order, so the next submission
    // is already ordered after this one and the Event carries nothing the caller needs.
    (void)argsort(ctx, eigenvalues, perm_map, SortOrder::Ascending, true);
    (void)permute(ctx, eigenvalues, perm_map);
    (void)permute(ctx, v, perm_map);

    auto keep_indices = stedc_masked(VectorView<int32_t>(pool.allocate<int32_t>(ctx, n * batch_size), n, batch_size), mask);
    auto n_reduced = pool.allocate<int32_t>(ctx, batch_size);
    // Deflation scheme
    ctx->submit([&](sycl::handler& h) {
        auto Q = eigvects.kernel_view();
        auto perm_local = sycl::local_accessor<int32_t, 1>(sycl::range<1>(batchlas::impl::local_extent(n)), h);
        auto scan_mem_include = sycl::local_accessor<int32_t, 1>(sycl::range<1>(batchlas::impl::local_extent(n)), h);
        auto scan_mem_exclude = sycl::local_accessor<int32_t, 1>(sycl::range<1>(batchlas::impl::local_extent(n)), h);
        auto norm_mem = sycl::local_accessor<Real, 1>(sycl::range<1>(batchlas::impl::local_extent(n)), h);
        batchlas::impl::parallel_for<StedcDeflation<B, Real>>(h, sycl::nd_range<1>(batch_size*128, 128), [=](sycl::nd_item<1> item) {
        auto bid = item.get_group_linear_id();
        const device::RtGroup<> ex{item};
        // I1, before any barrier. n_reduced = 0 is neutral: later kernels stop at it, dd_max ignores it.
        if (!v.active(bid)) {
            if (ex.leader()) n_reduced[bid] = 0;
            return;
        }
        const int nn = static_cast<int>(n);
        const auto d = device::vec(eigenvalues.batch_item(bid));
        const auto z = device::vec(v.batch_item(bid));
        const auto Qb = device::mat(Q.data() + static_cast<int64_t>(bid) * Q.stride(), nn, nn, Q.ld());
        const auto absx = device::vec<device::Mem::Local>(util::get_raw_ptr(norm_mem), nn);
        device::laed2(  // the batched views' own element expressions
            ex, n, d, z, Qb, absx, [&](auto j) { return eigenvalues(j, bid); }, [&]() { return rho[bid]; },
            [&](auto k) -> int32_t& { return keep_indices(k, bid); }, [&]() { return keep_indices.batch_item(bid).data_ptr(); },
            [&](auto k) -> int32_t& { return permutation(k, bid); }, [&](auto k) { return perm_map(k, bid); }, perm_local,
            scan_mem_include, [&]() { return util::get_raw_ptr(scan_mem_include); }, scan_mem_exclude,
            [&]() { return util::get_raw_ptr(scan_mem_exclude); }, [&](int32_t reduced) { n_reduced[bid] = reduced; });

        });
    });

    // Apply deflation permutation to contiguous vectors.
    (void)permute(ctx, eigenvalues, permutation);
    (void)permute(ctx, v, permutation);

    // Update the logical->physical column map instead of physically permuting the eigenvector matrix.
    // This composes the current column map with the deflation permutation.
    (void)permute(ctx, perm_map, permutation);

    auto temp_lambdas = stedc_masked(VectorView<Real>(pool.allocate<Real>(ctx, n * batch_size), n, batch_size), mask);
    (void)Qp.fill_identity(ctx);
    if (effective_params.merge_variant == StedcMergeVariant::Fused
            || effective_params.merge_variant == StedcMergeVariant::FusedCta) {
        // Fused merge paths: single-kernel implementations selected by merge_variant.
        stedc_merge_dispatch<B, Real>(ctx, eigenvalues, v, rho, n_reduced, Qprime, temp_lambdas, effective_params, info, info_nodes_per_item);
    } else {
        // Baseline ROCm path: 3 separate kernels
        //
        // Locals so the kernel's `[=]` copies a pointer and a scalar; nullptr makes
        // info_report a no-op.
        int32_t* const info_dev = info;
        const int64_t nodes_per_item = info_nodes_per_item;
        const int32_t max_iter = static_cast<int32_t>(effective_params.max_sec_iter);
        ctx->submit([&](sycl::handler& h) {
            auto Qview = Qprime.kernel_view();
            batchlas::impl::parallel_for<StedcSecularSolve<B, Real>>(h, sycl::nd_range<1>(batch_size*128, 128), [=](sycl::nd_item<1> item) {
                auto bid = item.get_group_linear_id();
                const device::RtGroup<> ex{item};
                const int32_t n = n_reduced[bid];
                const auto poles = device::vec(eigenvalues.batch_item(bid)).head(n);
                const auto zb = device::vec(v.batch_item(bid)).head(n);
                const auto Qn = device::mat(Qview.batch_item(bid));
                const Real abs_2rho = sycl::fabs(Real(2) * rho[bid]);
                // One root per item (laed4 on Thread, Q(:, k) its scratch, then the denominators);
                // info_report is an atomic fetch_max over the items reporting one batch item.
                device::for_each_owned(ex, n, [&](int k) {
                    Real origin, tau;
                    const int info = device::laed4(device::Thread{}, poles, zb, n, k, abs_2rho, origin, tau, max_iter, Qn.col(k).head(n));
                    temp_lambdas(k, bid) = origin + tau;
                    if (info != 0) {
                        detail::info_report(info_dev, detail::info_item(static_cast<int64_t>(bid), nodes_per_item), 1);
                    }
                    device::detail::denominators(device::Thread{}, Qn.col(k).head(n), poles, origin, tau);
                });
            });
        });

        // Rescale v (secular vector) to avoid bad numerics when an eigenvalue
        // is too close to a pole. This mirrors ROCm's stedc_mergeValues_Rescale_kernel
        // but uses SYCL group collectives for the product reduction.
        ctx->submit([&](sycl::handler& h) {
            auto Qview = Qprime.kernel_view();
            batchlas::impl::parallel_for<StedcRescaleV<B, Real>>(h,
                sycl::nd_range<1>(batch_size * 128, 128),
                [=](sycl::nd_item<1> item) {
                    auto bid = item.get_group_linear_id();
                    const device::RtGroup<> ex{item};
                    auto Qbid = Qview.batch_item(bid);
                    auto dd = n_reduced[bid];

                    // Löwner-rescale z_tilde via the ~dd-term ratio product, in native Real
                    // (double accumulation is unnecessary with the absolute tolerance).
                    // evidence: docs/perf/stedc.md#stedc-the-absolute-deflation-tolerance
                    for (int eid = 0; eid < dd; ++eid) {
                        const Real Di = eigenvalues(eid, bid);
                        Real partial = Real(1);
                        device::for_each_owned(ex, dd, [&](int j) {
                            const Real q_elem = Qbid(eid, j);
                            Real ratio;
                            if (j == eid) {
                                ratio = q_elem;
                            } else {
                                const Real denom = Di - eigenvalues(j, bid);
                                ratio = q_elem / denom;
                            }
                            partial *= ratio;
                        });
                        const Real valf = device::allreduce(ex, partial, sycl::multiplies<Real>());
                        if (ex.leader()) {
                            Real mag  = std::sqrt(std::fabs(valf));
                            Real sign = v(eid, bid) >= Real(0) ? Real(1) : Real(-1);
                            v(eid, bid) = sign * mag;
                        }
                    }
                });
        });

        ctx->submit([&](sycl::handler& h) {
            auto Qview = Qprime.kernel_view();
            batchlas::impl::parallel_for<StedcMatrixUpdate<B, Real>>(h,
                sycl::nd_range<1>(batch_size * 128, 128),
                [=](sycl::nd_item<1> item) {
                    auto bid  = item.get_group_linear_id();
                    const device::RtGroup<> ex{item};

                    const int dd = n_reduced[bid];
                    const auto Q = device::mat(Qview.batch_item(bid)).sub(0, 0, dd, dd);
                    const auto z = device::vec(v.batch_item(bid));
                    for (int eig = 0; eig < dd; ++eig) {
                        const auto q = Q.col(eig);
                        device::map(ex, q, [](Real zi, Real den) { return zi / den; }, z, q);
                        const Real nrm = device::nrm2<device::alg::Blue>(ex, q);
                        device::map(ex, q, [=](Real qi) { return qi / nrm; }, q);
                    }
                });
        });
    }

    ctx->submit([&](sycl::handler& h) {
        batchlas::impl::parallel_for<StedcAssignEigenvalues<B, Real>>(h, sycl::nd_range<1>(batch_size*32, 32), [=](sycl::nd_item<1> item) {
        auto bid = item.get_group_linear_id();
        const device::RtGroup<> ex{item};
        const int dd = n_reduced[bid];
        device::copy(ex, device::vec(temp_lambdas.batch_item(bid)).head(dd), device::vec(eigenvalues.batch_item(bid)).head(dd));
        });
    });

    (void)argsort(ctx, eigenvalues, permutation, SortOrder::Ascending, true);
    (void)permute(ctx, eigenvalues, permutation);

    // Deflation-aware back-transform. Qprime is M = [W | I], and
    //     eigvects = A * M[:, perm] = (A * M)[:, perm],   A * M = [A*W | A(:, dd:)],
    // so only the first dd columns need a GEMM. One batch-wide dd_max keeps a single
    // uniform vendor call and stays exact (columns dd..dd_max-1 of M are identity).
    // Reading dd_max costs a host sync, hence the size threshold.
    // evidence: docs/perf/stedc.md#stedc-deflation-aware-back-transform-gemm
    if (split_output) {
        // The deflation-narrow variant below needs a host sync and an in-place
        // fold-back, neither of which fits a split destination. The saving it
        // buys is small next to not having to materialise the block-diagonal
        // input in the first place, which is what splitting achieves.
        (void)permuted_copy(ctx, Qp, tQ, permutation);
        (void)permuted_copy(ctx, eigvects, Qp, perm_map);
        const Span<const std::uint8_t> half_mask = out_even.batch_mask();
        for (int parity = 0; parity < 2; ++parity) {
            (void)gemm<B>(ctx, stedc_batch_parity(Qp, parity, half_mask), stedc_batch_parity(tQ, parity, half_mask),
                    parity == 0 ? out_even : out_odd,
                    Real(1.0), Real(0.0), Transpose::NoTrans, Transpose::NoTrans);
        }
        return;
    }

    int64_t dd_max = n;
    if (n >= stedc_deflation_gemm_min_n) {
        ctx.wait();
        std::vector<int32_t> host_reduced(static_cast<size_t>(batch_size));
        ctx->memcpy(host_reduced.data(), n_reduced.data(), sizeof(int32_t) * host_reduced.size()).wait();
        const int32_t observed =
            host_reduced.empty() ? 0 : *std::max_element(host_reduced.begin(), host_reduced.end());
        dd_max = std::clamp<int64_t>(observed, 1, n);
    }

    if (dd_max <= static_cast<int64_t>(stedc_deflation_gemm_max_kept_fraction * static_cast<double>(n))) {
        // A -> temp_Q. eigvects is free afterwards and is reused as the narrow
        // GEMM output, so this needs no extra workspace.
        (void)permuted_copy(ctx, eigvects, tQ, perm_map);
        auto product_head = eigvects(Slice{}, Slice{0, static_cast<int>(dd_max)});
        (void)gemm<B>(ctx,
                tQ,
                Qp(Slice{}, Slice{0, static_cast<int>(dd_max)}),
                product_head,
                GemmOptions<Real>{});
        // Fold the multiplied head back over A so temp_Q holds the whole
        // product A*M; its tail columns are already correct.
        (void)MatrixView<Real, MatrixFormat::Dense>::copy(ctx, tQ(Slice{}, Slice{0, static_cast<int>(dd_max)}), product_head);
        (void)permuted_copy(ctx, tQ, eigvects, permutation);
    } else {
        // Avoid full-matrix copy + permute by using out-of-place permuted_copy in scratch buffers.
        (void)permuted_copy(ctx, Qp, tQ, permutation);
        (void)permuted_copy(ctx, eigvects, Qp, perm_map);
        (void)gemm<B>(ctx, Qp, tQ, eigvects, GemmOptions<Real>{});
    }
}

// Scratch bytes `stedc_merge_step` sub-allocates for a size-`s` merge over `P`
// sub-problems (everything except the two s x s scratch matrices, which the
// caller owns).
template <typename Real>
size_t stedc_merge_step_workspace(Queue& ctx, size_t s, size_t P) {
    return BumpAllocator::allocation_size<int32_t>(ctx, s * P)   // permutation
         + BumpAllocator::allocation_size<int32_t>(ctx, s * P)   // perm_map
         + BumpAllocator::allocation_size<Real>(ctx, s * P)         // v
         + BumpAllocator::allocation_size<int32_t>(ctx, s * P)   // keep_indices
         + BumpAllocator::allocation_size<int32_t>(ctx, P)       // n_reduced
         + BumpAllocator::allocation_size<Real>(ctx, s * P);        // temp_lambdas
}

template <Backend B, typename Real>
Event stedc_impl(Queue& ctx, const VectorView<Real>& d, const VectorView<Real>& e, const VectorView<Real>& eigenvalues, const Span<std::byte>& ws,
            JobType jobz, StedcParams<Real> params, const MatrixView<Real, MatrixFormat::Dense>& eigvects, const MatrixView<Real, MatrixFormat::Dense>& temp_Q,
            Span<int32_t> info) {
    auto n = d.size();
    auto batch_size = d.batch_size();
    auto effective_params = resolve_stedc_tuning<B, Real>(n, params, ctx.device().type == DeviceType::GPU);

    // Ensure leaf subproblems return sorted eigenvalues so higher levels can safely
    // rely on the "children sorted" invariant.
    auto steqr_params = effective_params.leaf_steqr_params;
    steqr_params.sort = true;
    steqr_params.sort_order = SortOrder::Ascending;
    if (n <= effective_params.recursion_threshold) {
        // steqr_dispatch, not steqr: this leaf must RAISE the caller's `info`, not clear
        // it; the two half-solves below accumulate through info_report's fetch_max.
        // `jobz` is EigenVectors here: stedc_dispatch turns NoEigenVectors into a
        // vector solve into its own Z, as the merges consume these leaf eigenvectors.
        return steqr_dispatch<B, Real>(ctx, d, e, eigenvalues, ws, jobz, steqr_params, eigvects, info);
    }

    // Split the matrix into two halves
    int64_t m = n / 2;

    // When uneven the first half has size m x m and the second (m+1) x (m+1)
    auto d1 = d(Slice(0, m));
    auto e1 = e(Slice(0, m - 1));
    auto d2 = d(Slice(m, SliceEnd()));
    auto e2 = e(Slice(m, SliceEnd()));
    auto E1 = eigvects(Slice{0, m}, Slice(0, m));
    auto E2 = eigvects(Slice{m, SliceEnd()}, Slice(m, SliceEnd()));
    auto Q1 = temp_Q(Slice{0, m}, Slice(0, m));
    auto Q2 = temp_Q(Slice{m, SliceEnd()}, Slice(m, SliceEnd()));
    auto lambda1 = eigenvalues(Slice(0, m));
    auto lambda2 = eigenvalues(Slice(m, SliceEnd()));

    auto pool = BumpAllocator(ws);
    auto rho = pool.allocate<Real>(ctx, batch_size);

    ctx->parallel_for<StedcModifyDiagonal<B, Real>>(sycl::range(batch_size), [=](sycl::id<1> idx) {
        // Modify the two diagonal entries adjacent to the split
        auto ix = idx[0];
        if (!d1.active(ix)) return;  // I3: d is the caller's, and edited in place
        rho[ix] = e(m - 1, ix);
        d1(m - 1, ix) -= std::abs(rho[ix]);
        d2(0, ix) -= std::abs(rho[ix]);
    });

    // Scope this section: after the child recursions return, their workspace memory can be reused
    {
        auto pool = BumpAllocator(ws.subspan(BumpAllocator::allocation_size<Real>(ctx, batch_size)));
        auto ws1 = pool.allocate<std::byte>(ctx, stedc_internal_workspace_size<B,
                                            Real>(ctx, m, batch_size, jobz, params));
        auto ws2 = pool.allocate<std::byte>(ctx, stedc_internal_workspace_size<B, Real>(ctx, n - m, batch_size, jobz, params));
        // Both halves are the SAME batch items, so both accumulate into the same
        // `info` slots; info_report's fetch_max is what makes that an OR.
        (void)stedc_impl<B, Real>(ctx, d1, e1, lambda1, ws1, jobz, params, E1, Q1, info);
        (void)stedc_impl<B, Real>(ctx, d2, e2, lambda2, ws2, jobz, params, E2, Q2, info);
    }

    // Once the children are done their workspace can be reused for the merge.
    auto merge_ws = pool.allocate<std::byte>(ctx, stedc_merge_step_workspace<Real>(ctx, n, batch_size));
    MatrixView<Real> Qprime = MatrixView<Real>(pool.allocate<Real>(ctx, n * n * batch_size).data(), n, n, n, n * n,
                                               batch_size);
    // One merge node per batch item on this driver, hence a divisor of 1.
    stedc_merge_step<B, Real>(ctx, eigenvalues, eigvects, Qprime, temp_Q, rho, merge_ws, m, effective_params,
                              detail::info_ptr(info, batch_size), 1);
    return ctx.get_event();
}

// ---------------------------------------------------------------------------
// Level-synchronous ("flattened") divide and conquer: all nodes of a level are
// merged by one launch over nodes * batch_size work-groups (O(L) launches, not
// O(2^L)). Every level must be size-uniform, so the problem is padded from n to
// N = leaf * 2^L with a diagonal tail above the input's Gershgorin bound: padded
// eigenvalues sort last and the answer is the leading n x n block.
// The plan lives in stedc_levels_plan.hh so tests can assert on it without a device.
// evidence: docs/perf/stedc.md#stedc-the-level-synchronous-driver
// ---------------------------------------------------------------------------

// Bytes of the expanded masks of levels 1..L; level l (2^l * bs sub-problems, node p of item
// p >> l) starts at (2^l - 2) * bs. Level 0 is the call's own mask.
inline size_t stedc_level_mask_count(int32_t L, size_t batch_size) {
    return L > 0 ? ((size_t(2) << L) - 2) * batch_size : 0;
}

template <Backend B, typename Real> class StedcLevelMask;

// Total scratch the flattened driver needs, given a plan. `own_top` tells it
// whether it has to allocate the top-level N x N eigenvector buffer itself
// (true when the problem is padded, or the caller's matrix is not densely
// packed) or can write straight into the caller's matrix.
template <Backend B, typename Real>
size_t stedc_levels_workspace(Queue& ctx, const StedcLevelPlan& plan, size_t batch_size,
                              JobType jobz, const StedcParams<Real>& params, bool own_top) {
    const size_t N = static_cast<size_t>(plan.padded_n);
    const int32_t L = plan.levels;
    const size_t leaves = size_t(1) << L;

    size_t bytes = 0;
    bytes += BumpAllocator::allocation_size<Real>(ctx, N * batch_size);   // padded diagonal
    bytes += BumpAllocator::allocation_size<Real>(ctx, N * batch_size);   // padded off-diagonal
    bytes += BumpAllocator::allocation_size<Real>(ctx, N * batch_size);   // eigenvalues
    bytes += BumpAllocator::allocation_size<Real>(ctx, (leaves - 1) * batch_size); // rho per level

    if (own_top) {
        bytes += BumpAllocator::allocation_size<Real>(ctx, N * N * batch_size);
    }
    if (L > 0) {
        // Odd levels ping-pong through their own buffer; level 1 is the largest.
        bytes += BumpAllocator::allocation_size<Real>(ctx, N * (N / 2) * batch_size);
        // Two s x s x P scratch matrices, largest at the root.
        bytes += 2 * BumpAllocator::allocation_size<Real>(ctx, N * N * batch_size);
    }

    size_t merge_bytes = 0;
    for (int32_t l = 0; l < L; ++l) {
        const size_t s = N >> l;
        const size_t P = (size_t(1) << l) * batch_size;
        merge_bytes = std::max(merge_bytes, stedc_merge_step_workspace<Real>(ctx, s, P));
    }
    bytes += merge_bytes;

    // Leaf STEQR over every leaf of every batch item at once.
    const size_t leaf = static_cast<size_t>(plan.leaf);
    const size_t leaf_batch = leaves * batch_size;
    auto d_leaf = VectorView<Real>(nullptr, static_cast<int>(leaf), static_cast<int>(leaf_batch), 1, static_cast<int>(leaf));
    auto e_leaf = VectorView<Real>(nullptr, static_cast<int>(std::max<size_t>(leaf, 2) - 1), static_cast<int>(leaf_batch), 1, static_cast<int>(leaf));
    auto w_leaf = VectorView<Real>(nullptr, static_cast<int>(leaf), static_cast<int>(leaf_batch), 1, static_cast<int>(leaf));
    auto leaf_params = params.leaf_steqr_params;
    leaf_params.sort = true;
    leaf_params.sort_order = SortOrder::Ascending;
    // The merges consume the leaves' eigenvectors whatever the caller asked
    // for, so the leaf solve always computes them.
    (void)jobz;
    // Per-leaf status array (indexed by leaf, not by item). UNCONDITIONAL, like potrf's:
    // a workspace sized without `info` must not be too small for a call made with it.
    bytes += BumpAllocator::allocation_size<int32_t>(ctx, leaf_batch);
    // The expanded masks of levels 1..L, also UNCONDITIONAL: the size never follows the mask.
    bytes += BumpAllocator::allocation_size<std::uint8_t>(ctx, stedc_level_mask_count(L, batch_size));
    bytes += BumpAllocator::allocation_size<std::byte>(
        ctx, steqr_buffer_size<Real>(ctx, d_leaf, e_leaf, w_leaf, JobType::EigenVectors, leaf_params));

    return bytes;
}

// True when `eigvects` is a densely packed n x n x batch block the root level can be
// solved in place in. Deeper levels never use it: their packed arrays straddle items.
template <typename Real>
inline bool stedc_top_matrix_is_packed(const MatrixView<Real, MatrixFormat::Dense>& eigvects, int64_t n) {
    return eigvects.ld() == static_cast<int>(n)
        && eigvects.stride() == static_cast<int>(n * n)
        && eigvects.rows() == static_cast<int>(n)
        && eigvects.cols() == static_cast<int>(n);
}

template <Backend B, typename Real>
Event stedc_levels_impl(Queue& ctx, const VectorView<Real>& d, const VectorView<Real>& e,
                        const VectorView<Real>& eigenvalues, const Span<std::byte>& ws,
                        JobType jobz, StedcParams<Real> params,
                        const MatrixView<Real, MatrixFormat::Dense>& eigvects,
                        const StedcLevelPlan& plan,
                        Span<int32_t> info) {
    const int64_t n = d.size();
    const int64_t bs = d.batch_size();
    const int64_t N = plan.padded_n;
    const int32_t L = plan.levels;
    const int64_t leaf = plan.leaf;
    const bool own_top = (N != n) || !stedc_top_matrix_is_packed<Real>(eigvects, n);

    auto pool = BumpAllocator(ws);
    auto dp = pool.allocate<Real>(ctx, N * bs);
    auto ep = pool.allocate<Real>(ctx, N * bs);
    auto wl = pool.allocate<Real>(ctx, N * bs);
    auto rho_all = pool.allocate<Real>(ctx, ((size_t(1) << L) - 1) * bs);

    Span<Real> top_buf = own_top ? pool.allocate<Real>(ctx, static_cast<size_t>(N) * N * bs)
                              : Span<Real>(eigvects.data_ptr(), static_cast<size_t>(N) * N * bs);
    Span<Real> odd_buf, qprime_buf, tempq_buf;
    if (L > 0) {
        odd_buf = pool.allocate<Real>(ctx, static_cast<size_t>(N) * (N / 2) * bs);
        qprime_buf = pool.allocate<Real>(ctx, static_cast<size_t>(N) * N * bs);
        tempq_buf = pool.allocate<Real>(ctx, static_cast<size_t>(N) * N * bs);
    }
    // Even levels >= 2 (<= N*N*bs/4) live in Qprime's upper half; a level-l merge uses its first
    // N*N*bs/2^l. In the caller's matrix their blocks straddle items (an inactive item's output).
    const auto level_data = [&](int32_t level) -> Real* {
        if (level == 0) return top_buf.data();
        if (level & 1) return odd_buf.data();
        return qprime_buf.data() + static_cast<size_t>(N) * N * bs / 2;
    };

    size_t merge_bytes = 0;
    for (int32_t l = 0; l < L; ++l) {
        merge_bytes = std::max(merge_bytes,
                               stedc_merge_step_workspace<Real>(ctx, N >> l, (size_t(1) << l) * bs));
    }
    auto merge_ws = pool.allocate<std::byte>(ctx, merge_bytes);
    // Drawn unconditionally so the workspace size does not depend on whether the
    // caller asked for status; see stedc_levels_workspace.
    auto leaf_status = pool.allocate<int32_t>(ctx, static_cast<size_t>(size_t(1) << L) * static_cast<size_t>(bs));
    auto level_masks = pool.allocate<std::uint8_t>(ctx, stedc_level_mask_count(L, static_cast<size_t>(bs)));
    // The call's mask (d, e, w and eigvects carry it, see stedc_dispatch), expanded per level.
    const Span<const std::uint8_t> mask = d.batch_mask();
    const auto level_mask = [&](int32_t level) -> Span<const std::uint8_t> {
        if (mask.empty() || level == 0) return mask;
        const size_t k = size_t(1) << level;
        return Span<const std::uint8_t>(level_masks.data() + (k - 2) * static_cast<size_t>(bs), k * static_cast<size_t>(bs));
    };
    if (!mask.empty() && L > 0) {
        const std::uint8_t* src = mask.data();
        std::uint8_t* dst = level_masks.data();
        ctx->parallel_for<StedcLevelMask<B, Real>>(sycl::range<1>(level_masks.size()), [=](sycl::id<1> idx) {
            const int64_t g = static_cast<int64_t>(idx[0]);
            int32_t l = 1;
            while (g >= ((int64_t(2) << l) - 2) * bs) ++l;  // level l spans [(2^l-2)bs, (2^(l+1)-2)bs)
            const int64_t p = g - ((int64_t(1) << l) - 2) * bs;
            dst[g] = src[p >> l];
        });
    }

    Real* dp_ptr = dp.data();
    Real* ep_ptr = ep.data();
    Real* w_ptr = wl.data();

    // 1. Copy the tridiagonal into the padded, level-friendly layout. When the
    //    problem needs padding, the tail diagonal is placed above the
    //    Gershgorin bound so those eigenvalues sort past every real one.
    const bool needs_pad = (N > n);
    ctx->submit([&](sycl::handler& h) {
        auto scratch = sycl::local_accessor<Real, 1>(sycl::range<1>(batchlas::impl::local_extent(needs_pad ? n : 1)), h);
        batchlas::impl::parallel_for<StedcLevelPad<B, Real>>(h, sycl::nd_range<1>(bs * 128, 128), [=](sycl::nd_item<1> item) {
            const int bid = item.get_group_linear_id();
            if (!d.active(bid)) return;  // I1, before the barrier
            const int tid = item.get_local_linear_id();
            const int bdim = item.get_local_range(0);
            auto cta = item.get_group();
            const int64_t base = static_cast<int64_t>(bid) * N;

            for (int64_t i = tid; i < n; i += bdim) {
                dp_ptr[base + i] = d(i, bid);
            }
            for (int64_t i = tid; i < N; i += bdim) {
                ep_ptr[base + i] = (i < n - 1) ? e(i, bid) : Real(0);
            }
            if (needs_pad) {
                for (int64_t i = tid; i < n; i += bdim) {
                    const Real lo = (i > 0) ? std::abs(e(i - 1, bid)) : Real(0);
                    const Real hi = (i < n - 1) ? std::abs(e(i, bid)) : Real(0);
                    scratch[i] = std::abs(d(i, bid)) + lo + hi;
                }
                sycl::group_barrier(cta);
                const Real gersh = batchlas::portable::joint_reduce(cta,
                                                   util::get_raw_ptr(scratch),
                                                   util::get_raw_ptr(scratch) + n,
                                                   sycl::maximum<Real>());
                const Real big = Real(2) * gersh + Real(1);
                for (int64_t i = n + tid; i < N; i += bdim) {
                    dp_ptr[base + i] = big + static_cast<Real>(i - n);
                }
            }
        });
    });

    if (L > 0) {
        // 2. Apply every level's rank-1 diagonal correction in one pass. Each
        //    interior index is a split boundary for at most one level, and the
        //    corrections are plain subtractions, so they compose in any order.
        ctx->parallel_for<StedcLevelSplit<B, Real>>(sycl::range<1>(N * bs), [=](sycl::id<1> idx) {
            const int64_t g = idx[0];
            if (!d.active(g / N)) return;  // I3
            const int64_t i = g % N;
            const int64_t base = g - i;
            Real sub = Real(0);
            for (int32_t l = 0; l < L; ++l) {
                const int64_t s = N >> l;
                const int64_t half = s >> 1;
                if (((i + 1) % s) == half) sub += std::abs(ep_ptr[base + i]);
                if ((i % s) == half) sub += std::abs(ep_ptr[base + i - 1]);
            }
            dp_ptr[g] -= sub;
        });

        // 3. Gather each level's rank-1 coefficients into one contiguous array;
        //    level l occupies [(2^l - 1) * bs, (2^(l+1) - 1) * bs).
        Real* rho_ptr = rho_all.data();
        const int64_t rho_total = ((int64_t(1) << L) - 1) * bs;
        ctx->parallel_for<StedcLevelRho<B, Real>>(sycl::range<1>(rho_total), [=](sycl::id<1> idx) {
            const int64_t g = idx[0];
            int32_t l = 0;
            int64_t start = 0;
            while (l < L) {
                const int64_t count = (int64_t(1) << l) * bs;
                if (g < start + count) break;
                start += count;
                ++l;
            }
            const int64_t k = int64_t(1) << l;
            const int64_t p = g - start;   // super-batch index = b * k + node
            const int64_t b = p / k;
            const int64_t node = p % k;
            const int64_t s = N >> l;
            rho_ptr[g] = ep_ptr[b * N + node * s + (s >> 1) - 1];
        });
    }

    // Each merge writes directly into its parent's two diagonal sub-blocks; only the
    // off-diagonal zero blocks are materialised here (deflation's Givens rotations
    // mix columns across the split, so they must be zero, not stale).
    // evidence: docs/perf/stedc.md#stedc-the-level-synchronous-driver
    const auto zero_offdiagonal = [&](int32_t level) {
        const int64_t s = N >> level;
        const int64_t half = s >> 1;
        const int64_t P = (int64_t(1) << level) * bs;
        auto Z = stedc_masked(MatrixView<Real>(level_data(level), s, s, s, s * s, P), level_mask(level));
        ctx->submit([&](sycl::handler& h) {
            auto Zv = Z.kernel_view();
            batchlas::impl::parallel_for<StedcLevelZeroOffdiag<B, Real>>(h, sycl::range<1>(half * half * 2 * P), [=](sycl::id<1> idx) {
                const int64_t g = idx[0];
                const int64_t p = g / (half * half * 2);
                if (!Zv.active(p)) return;  // I3
                const int64_t r = g - p * half * half * 2;
                const int64_t corner = r / (half * half);   // 0: upper-right, 1: lower-left
                const int64_t e = r - corner * half * half;
                const int64_t col = e / half;
                const int64_t row = e - col * half;
                Zv(row + (corner == 0 ? 0 : half), col + (corner == 0 ? half : 0), p) = Real(0);
            });
        });
    };

    // Assemble one level's blocks from the packed child array below it.
    const auto gather_blockdiag = [&](int32_t level, int64_t child_n) {
        const int64_t s = N >> level;
        const int64_t half = s >> 1;
        const int64_t P = (int64_t(1) << level) * bs;
        auto Zp = stedc_masked(MatrixView<Real>(level_data(level), s, s, s, s * s, P), level_mask(level));
        auto Zc = MatrixView<Real>(level_data(level + 1), child_n, child_n, child_n, child_n * child_n, 2 * P);
        ctx->submit([&](sycl::handler& h) {
            auto parent = Zp.kernel_view();
            auto child = Zc.kernel_view();
            batchlas::impl::parallel_for<StedcLevelBlockDiag<B, Real>>(h, sycl::range<1>(s * s * P),
                                                                       [=](sycl::id<1> idx) {
                const int64_t g = idx[0];
                const int64_t p = g / (s * s);
                if (!parent.active(p)) return;  // I3
                const int64_t r = g - p * s * s;
                const int64_t col = r / s;
                const int64_t row = r - col * s;
                Real val = Real(0);
                if (row < half) {
                    if (col < half) val = child(row, col, 2 * p);
                } else if (col >= half) {
                    val = child(row - half, col - half, 2 * p + 1);
                }
                parent(row, col, p) = val;
            });
        });
    };

    // 4. Solve every leaf of every batch item in a single STEQR call, then copy the
    //    leaves into the deepest merge level (in place is slower: leaf ld doubles).
    //    evidence: docs/perf/stedc.md#stedc-the-level-synchronous-driver
    {
        const int64_t P = (int64_t(1) << (L - 1)) * bs;
        const int64_t leaf_batch = 2 * P;
        auto leaf_params = params.leaf_steqr_params;
        leaf_params.sort = true;
        leaf_params.sort_order = SortOrder::Ascending;
        const auto leaf_mask = level_mask(L);
        auto d_leaf = stedc_masked(VectorView<Real>(dp_ptr, leaf, leaf_batch, 1, leaf), leaf_mask);
        auto e_leaf = stedc_masked(VectorView<Real>(ep_ptr, std::max<int64_t>(leaf, 2) - 1, leaf_batch, 1, leaf), leaf_mask);
        auto w_leaf = stedc_masked(VectorView<Real>(w_ptr, leaf, leaf_batch, 1, leaf), leaf_mask);
        auto z_leaf = stedc_masked(MatrixView<Real>(level_data(L), leaf, leaf, leaf, leaf * leaf, leaf_batch),
                                   leaf_mask);
        auto leaf_ws = pool.remaining();
        // Always compute leaf eigenvectors: the merges consume them even when
        // the caller only wants eigenvalues.
        //
        // THE LEAF AXIS IS NOT THE BATCH AXIS. This call solves 2^L * bs problems, so
        // the caller's `info` (length bs) would alias and over-run. It gets its own
        // per-leaf array, folded afterwards: leaf j belongs to item j / 2^L (node p's
        // children are 2p and 2p+1). steqr_dispatch, because steqr would clear the span.
        const bool want_leaf_status = (detail::info_ptr(info, bs) != nullptr);
        Span<int32_t> leaf_info;
        if (want_leaf_status) {
            leaf_info = Span<int32_t>(leaf_status.data(), static_cast<size_t>(leaf_batch));
            ctx->memset(leaf_info.data(), 0, sizeof(int32_t) * static_cast<size_t>(leaf_batch));
        }
        (void)steqr_dispatch<B, Real>(ctx, d_leaf, e_leaf, w_leaf, leaf_ws, JobType::EigenVectors, leaf_params, z_leaf, leaf_info);
        if (want_leaf_status) {
            int32_t* const out = detail::info_ptr(info, bs);
            const int32_t* const leaves_in = leaf_info.data();
            const int64_t leaves_per_item = leaf_batch / bs;
            const std::uint8_t* const leaf_on = batchlas::detail::mask_ptr(leaf_mask);
            (void)ctx->parallel_for<StedcLevelLeafStatus<B, Real>>(
                sycl::range<1>(static_cast<size_t>(leaf_batch)), [=](sycl::id<1> idx) {
                    const int64_t j = static_cast<int64_t>(idx[0]);
                    if (leaf_on && !leaf_on[j]) return;  // I3
                    detail::info_report(out, detail::info_item(j, leaves_per_item), leaves_in[j]);
                });
        }
        gather_blockdiag(L - 1, leaf);
    }

    // 5. Merge one whole level at a time, root-ward.
    for (int32_t l = L - 1; l >= 0; --l) {
        const int64_t s = N >> l;
        const int64_t half = s >> 1;
        const int64_t k = int64_t(1) << l;
        const int64_t P = k * bs;

        auto Zp = stedc_masked(MatrixView<Real>(level_data(l), s, s, s, s * s, P), level_mask(l));
        auto lambda = stedc_masked(VectorView<Real>(w_ptr, s, P, 1, s), level_mask(l));
        auto rho_level = Span<Real>(rho_all.data() + (k - 1) * bs, P);
        auto Qprime = MatrixView<Real>(qprime_buf.data(), s, s, s, s * s, P);
        auto temp_Q = MatrixView<Real>(tempq_buf.data(), s, s, s, s * s, P);
        const auto level_params = resolve_stedc_tuning<B, Real>(s, params, ctx.device().type == DeviceType::GPU);

        // At level l one launch merges k = 2^l sibling nodes per batch item, so the
        // kernel's node index is divided by k before it indexes `info`.
        int32_t* const info_out = detail::info_ptr(info, bs);
        if (l == 0) {
            stedc_merge_step<B, Real>(ctx, lambda, Zp, Qprime, temp_Q, rho_level, merge_ws, half, level_params,
                                      info_out, k);
        } else {
            // Hand the result straight to the parent's diagonal sub-blocks.
            const int64_t sp = s * 2;   // parent node size
            zero_offdiagonal(l - 1);
            Real* pbase = level_data(l - 1);
            auto out_even = stedc_masked(MatrixView<Real>(pbase, s, s, sp, sp * sp, P / 2), level_mask(l - 1));
            auto out_odd = stedc_masked(MatrixView<Real>(pbase + s * (sp + 1), s, s, sp, sp * sp, P / 2), level_mask(l - 1));
            stedc_merge_step<B, Real>(ctx, lambda, Zp, Qprime, temp_Q, rho_level, merge_ws, half, level_params,
                                      info_out, k,
                                      out_even, out_odd);
        }
    }

    // 6. Hand back the leading n eigenvalues (and, when we solved a padded or
    //    non-packed problem, the leading n x n eigenvector block).
    ctx->parallel_for<StedcLevelUnpad<B, Real>>(sycl::range<1>(n * bs), [=](sycl::id<1> idx) {
        const int64_t g = idx[0];
        const int64_t b = g / n;
        if (!eigenvalues.active(b)) return;  // I3
        const int64_t i = g - b * n;
        eigenvalues(i, b) = w_ptr[b * N + i];
    });
    if (own_top && eigvects.data_ptr() != nullptr) {
        auto top = MatrixView<Real>(top_buf.data(), N, N, N, N * N, bs);
        (void)MatrixView<Real, MatrixFormat::Dense>::copy(ctx, eigvects, top(Slice{0, n}, Slice{0, n}));
    }
    return ctx.get_event();
}

template <Backend B, typename Real>
Event stedc(Queue& ctx, const VectorView<Real>& d, const VectorView<Real>& e, const VectorView<Real>& eigenvalues, const Span<std::byte>& ws,
            JobType jobz, StedcParams<Real> params, const MatrixView<Real, MatrixFormat::Dense>& eigvects,
            Span<int32_t> info) {
    const auto mask = batchlas::detail::call_mask("stedc", d, e, eigenvalues, eigvects);
    if (d.size() != e.size() + 1) {
        throw batchlas::invalid_argument("The size of e must be one less than the size of d.");
    }
    if (d.size() != eigenvalues.size()) {
        throw batchlas::invalid_argument("The size of eigenvalues must match the size of d.");
    }
    if (d.batch_size() != e.batch_size() || d.batch_size() != eigenvalues.batch_size()) {
        throw batchlas::invalid_argument("The batch sizes of d, e, and eigenvalues must match.");
    }
    if (jobz == JobType::EigenVectors) {
        if (eigvects.rows() != d.size() || eigvects.cols() != d.size() || eigvects.batch_size() != d.batch_size()) {
            throw batchlas::invalid_argument("The dimensions of eigvects must match the size of d and its batch size.");
        }
    }

    // The single clear for the whole call, here and nowhere below: every driver,
    // leaf and merge under this point only ever RAISES a status, which is what lets
    // the recursive driver's two half-solves and the level driver's L merges all
    // write the same slots. See src/kernels/common/info_span.hh.
    detail::info_clear(ctx, info, d.batch_size(), mask);
    return stedc_dispatch<B, Real>(ctx, d, e, eigenvalues, ws, jobz, params, eigvects, info);
}

// Everything after the clear; see stedc_internal.hh for who calls this directly.
template <Backend B, typename Real>
Event stedc_dispatch(Queue& ctx, const VectorView<Real>& d_in, const VectorView<Real>& e_in, const VectorView<Real>& eigenvalues_in, const Span<std::byte>& ws,
            JobType jobz, StedcParams<Real> params, const MatrixView<Real, MatrixFormat::Dense>& eigvects_in,
            Span<int32_t> info) {
    // Every operand takes the call's mask, so each driver below reads it off any view.
    const auto mask = batchlas::detail::call_mask("stedc", d_in, e_in, eigenvalues_in, eigvects_in);
    const auto d = stedc_masked(d_in, mask);
    const auto e = stedc_masked(e_in, mask);
    const auto eigenvalues = stedc_masked(eigenvalues_in, mask);
    const auto eigvects = stedc_masked(eigvects_in, mask);
    // A host with netlib solves by implicit QL (steqr_legacy). A vendor-free host
    // (BATCHLAS_HAS_HOST_NATIVE) runs the divide and conquer below, its merge gemms native too:
    // steqr_legacy stores (n - 1) x max_sweeps rotations per possible sub-problem, 37 GB for
    // n = 300, batch 1024 double, where the merges need O(n^2 batch).
    // evidence: docs/design/vendor-independence.md#the-host-native-gate
    if constexpr (B == Backend::NETLIB && !BATCHLAS_HAS_HOST_NATIVE) {
        auto steqr_params = params.leaf_steqr_params;
        steqr_params.sort = true;
        steqr_params.sort_order = SortOrder::Ascending;
        steqr_params.back_transform = false;
        return steqr_legacy<B, Real>(ctx, d, e, eigenvalues, ws, jobz, steqr_params, eigvects, info);
    }
    const auto n = d.size();
    // Values only: every merge builds its secular vector from the children's eigenvectors, which a
    // NoEigenVectors leaf never writes, and the caller's eigvects may be empty. Solve with vectors
    // into a workspace Z instead; the caller's matrix is never touched.
    // evidence: docs/perf/stedc.md#stedc-eigenvalues-only-still-builds-eigenvectors
    if (jobz == JobType::NoEigenVectors && n > 0) {
        const size_t z_count = static_cast<size_t>(n) * n * d.batch_size();
        auto pool = BumpAllocator(ws);
        const auto z = stedc_masked(
            MatrixView<Real>(pool.allocate<Real>(ctx, z_count).data(), n, n, n, n * n, d.batch_size()), mask);
        return stedc_dispatch<B, Real>(ctx, d, e, eigenvalues,
                                       ws.subspan(BumpAllocator::allocation_size<Real>(ctx, z_count)),
                                       JobType::EigenVectors, params, z, info);
    }

    const auto effective_params = resolve_stedc_tuning<B, Real>(n, params, ctx.device().type == DeviceType::GPU);
    if (params.algorithm != StedcAlgorithm::Recursive) {
        const auto plan = plan_stedc_levels(n, effective_params.recursion_threshold);
        // A padded problem always needs its own top-level buffer, which the
        // workspace was sized for. An unpadded one only avoids that buffer when
        // the caller's matrix is densely packed, so a non-packed view (which the
        // workspace was *not* sized for) falls back to the recursive driver.
        if (plan.levels > 0 && (plan.padded_n != n || stedc_top_matrix_is_packed<Real>(eigvects, n))) {
            return stedc_levels_impl<B, Real>(ctx, d, e, eigenvalues, ws, jobz, params, eigvects, plan, info);
        }
    }

    // Clean the output matrix before we begin.
    (void)eigvects.fill_zeros(ctx);
    auto pool = BumpAllocator(ws);
    auto alloc_size = BumpAllocator::allocation_size<Real>(ctx, n * n * d.batch_size());
    auto temp_Q = stedc_masked(MatrixView<Real>(pool.allocate<Real>(ctx, n * n * d.batch_size()).data(), n, n, n, n * n, d.batch_size()), mask);
    return stedc_impl<B, Real>(ctx, d, e, eigenvalues, ws.subspan(alloc_size), jobz, params, eigvects, temp_Q, info);

}

template <Backend B, typename Real>
size_t stedc_buffer_size(Queue& ctx, size_t n, size_t batch_size, JobType jobz, StedcParams<Real> params) {
    if (n <= 0 || batch_size <= 0) {
        return 0;
    }

    if constexpr (B == Backend::NETLIB && !BATCHLAS_HAS_HOST_NATIVE) {  // as stedc_dispatch
        auto evals = VectorView<Real>(nullptr, n, batch_size, 1, 0);
        auto diag = VectorView<Real>(nullptr, n, batch_size, 1, 0);
        auto offdiag = VectorView<Real>(nullptr, n - 1, batch_size, 1, 0);
        auto steqr_params = params.leaf_steqr_params;
        steqr_params.sort = true;
        steqr_params.sort_order = SortOrder::Ascending;
        steqr_params.back_transform = false;
        return steqr_legacy_buffer_size<Real>(ctx, diag, offdiag, evals, jobz, steqr_params);
    }
    if (jobz == JobType::NoEigenVectors) {
        // stedc_dispatch's workspace Z, then the vector solve it runs.
        return BumpAllocator::allocation_size<Real>(ctx, n * n * batch_size)
               + stedc_buffer_size<B, Real>(ctx, n, batch_size, JobType::EigenVectors, params);
    }

    const size_t recursive_bytes =
        stedc_internal_workspace_size<B, Real>(ctx, n, batch_size, jobz, params)
        + BumpAllocator::allocation_size<Real>(ctx, n * n * batch_size);

    if (params.algorithm == StedcAlgorithm::Recursive) {
        return recursive_bytes;
    }

    const auto effective_params = resolve_stedc_tuning<B, Real>(static_cast<int64_t>(n), params,
                                                                ctx.device().type == DeviceType::GPU);
    const auto plan = plan_stedc_levels(static_cast<int64_t>(n), effective_params.recursion_threshold);
    if (plan.levels == 0) {
        return recursive_bytes;
    }
    // A padded problem needs its own N x N top-level buffer; an unpadded one
    // writes straight into the caller's matrix. `stedc` keeps that decision in
    // sync -- it sends a non-packed unpadded case down the recursive path,
    // whose size is covered by the max below.
    const bool own_top = (plan.padded_n != static_cast<int64_t>(n));
    const size_t level_bytes = stedc_levels_workspace<B, Real>(ctx, plan, batch_size, jobz, params, own_top);
    return std::max(level_bytes, recursive_bytes);
}

template <Backend B, typename Real>
size_t stedc_internal_workspace_size(Queue& ctx, size_t n, size_t batch_size, JobType jobz, StedcParams<Real> params) {
    if (n <= 0 || batch_size <= 0) {
        return 0;
    }

    params = resolve_stedc_tuning<B, Real>(static_cast<int64_t>(n), params,
                                           ctx.device().type == DeviceType::GPU);

    const auto add_int32 = [&](size_t count) {
        return BumpAllocator::allocation_size<int32_t>(ctx, count);
    };
    const auto add_t = [&](size_t count) {
        return BumpAllocator::allocation_size<Real>(ctx, count);
    };

    if (n <= static_cast<size_t>(params.recursion_threshold)) {
        auto d_leaf = VectorView<Real>(nullptr, static_cast<int64_t>(n), batch_size, 1, 0);
        auto e_leaf = VectorView<Real>(nullptr, static_cast<int64_t>(n - 1), batch_size, 1, 0);
        auto eigenvalues_leaf = VectorView<Real>(nullptr, static_cast<int64_t>(n), batch_size, 1, 0);
        return steqr_buffer_size<Real>(ctx, d_leaf, e_leaf, eigenvalues_leaf, jobz, params.leaf_steqr_params);
    }

    const size_t m = n / 2;
    const size_t child_bytes = add_t(batch_size)
                             + stedc_internal_workspace_size<B, Real>(ctx, m, batch_size, jobz, params)
                             + stedc_internal_workspace_size<B, Real>(ctx, n - m, batch_size, jobz, params);

    const size_t merge_bytes = add_t(batch_size)
                             + stedc_merge_step_workspace<Real>(ctx, n, batch_size)
                             + add_t(n * n * batch_size);

    return std::max(child_bytes, merge_bytes);
}

#define STEDC_INSTANTIATE(back, fp) \
template Event stedc_dispatch<back, BATCHLAS_UNPAREN fp>(Queue& ctx, const VectorView<BATCHLAS_UNPAREN fp>& d, const VectorView<BATCHLAS_UNPAREN fp>& e, const VectorView<BATCHLAS_UNPAREN fp>& eigenvalues, const Span<std::byte>& ws, JobType jobz, StedcParams<BATCHLAS_UNPAREN fp> params, const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>& eigvects, Span<int32_t> info); \
template Event stedc<back, BATCHLAS_UNPAREN fp>(Queue& ctx, const VectorView<BATCHLAS_UNPAREN fp>& d, const VectorView<BATCHLAS_UNPAREN fp>& e, const VectorView<BATCHLAS_UNPAREN fp>& eigenvalues, const Span<std::byte>& ws, JobType jobz, StedcParams<BATCHLAS_UNPAREN fp> params, const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>& eigvects, Span<int32_t> info); \
template size_t stedc_buffer_size<back, BATCHLAS_UNPAREN fp>(Queue& ctx, size_t n, size_t batch_size, JobType jobz, StedcParams<BATCHLAS_UNPAREN fp> params);

BATCHLAS_INSTANTIATE_REAL_ALL_BACKENDS(STEDC_INSTANTIATE)

#undef STEDC_INSTANTIATE

}  // namespace batchlas
