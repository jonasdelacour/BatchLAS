// SPDX-License-Identifier: MIT
#include <batchlas/device.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/blas/functions.hh>
#include <batchlas/blas/extensions.hh>
#include <batchlas/blas/extra.hh>
#include <batchlas/util/kernel-heuristics.hh>
#include <batchlas/util/mempool.hh>
#include <batchlas/device/lapack/gesvdj.hh>
#include <batchlas/device/sg_partition.hh>
#include <src/ops/gesvd/gesvd_native.hh>
#include <batchlas/device/detail/sg_partition/sg_partition.hh>
#include <batchlas/backend_config.h>
#include <src/math-helpers.hh>
#include <src/queue.hh>
#include <src/util/template-instantiations.hh>
#include <src/kernels/common/info_span.hh>
#include <batchlas/device/detail/kernel_attrs.hh>
#include <batchlas/device/launch.hh>
#include <src/sycl/local_mem.hh>
#include <src/util/batch_mask.hh>
#include <algorithm>
#include <complex>
#include <limits>
#include <numeric>
#include <type_traits>

namespace batchlas {

// Kernel name tag: outside the anonymous namespace so it does not depend on
// internal-linkage entities.
template <typename Scalar, size_t P, size_t C, bool ComputeV>
class GesvdjCTAKernel;

// The launch of device::detail::gesvdj_run (the algorithm, shared with device::gesvd's Cta tiers):
// one SgpPartition<P> owns one problem; A and (optionally) V stay in local memory, one launch.

namespace {

template <typename Scalar, size_t P, size_t C, bool ComputeV>
inline void gesvdj_cta_impl(Queue& ctx,
                            const MatrixView<Scalar, MatrixFormat::Dense>& a_in,
                            typename base_type<Scalar>::type* s_ptr,
                            const MatrixView<Scalar, MatrixFormat::Dense>& u_in,
                            const MatrixView<Scalar, MatrixFormat::Dense>& vh_in,
                            bool want_left,
                            bool transposed,
                            int32_t rows,     // R = max(m,n), rows of the solved matrix
                            int32_t cols,     // C = min(m,n), cols of the solved matrix
                            int32_t left_cols,// columns of the left factor to emit: R (All) or C (Thin)
                            GesvdjParams<Scalar> params,
                            int32_t* info,
                            const std::uint8_t* mask) {
    using Real = typename base_type<Scalar>::type;

    const auto batch_size = a_in.batch_size();

    ctx->submit([&](sycl::handler& cgh) {
        auto A_view = a_in.kernel_view();
        auto U_view = u_in.kernel_view();
        auto Vh_view = vh_in.kernel_view();

        const auto dev = ctx->get_device();
        const int32_t sg_size = 32;

        // P = partition width (lanes), C = tile capacity; C > P: each lane owns C / P rows.
        // LD = C + 1 is odd, so the V^H writeback is free of bank conflicts.
        constexpr int32_t LD = static_cast<int32_t>(C) + 1;
        constexpr size_t kTileElems = static_cast<size_t>(LD) * C;
        constexpr size_t kRotSlots = C / 2;
        constexpr size_t kPairSlots = (C - 1) * kRotSlots;
        constexpr bool kNeedPhase = detail::is_complex<Scalar>::value;

        // Clamp probs_per_wg DIRECTLY, not a multiplier: a clamp in problems
        // under-counts it by 32/P, a launch failure with two tiles.
        // evidence: docs/design/gesvd.md#gesvdj_cta-local-memory-budget-formula
        const int32_t probs_per_warp = sg_size / static_cast<int32_t>(P);
        constexpr size_t kPairTabBytes = kPairSlots * sizeof(int16_t);
        const size_t bytes_per_prob =
            (1 + (ComputeV ? 1 : 0)) * kTileElems * sizeof(Scalar)
            + C * sizeof(Real)
            + 2 * kRotSlots * sizeof(Real)
            + (kNeedPhase ? kRotSlots * sizeof(Scalar) : 0)
            + C * sizeof(int16_t);

        const size_t local_mem_bytes = impl::local_mem_bytes(dev);
        const size_t avail = (local_mem_bytes > kPairTabBytes) ? (local_mem_bytes - kPairTabBytes) : 1;
        const int32_t max_probs = std::max<int32_t>(
            int32_t(1), static_cast<int32_t>(avail / std::max<size_t>(size_t(1), bytes_per_prob)));

        int32_t pw = std::min<int32_t>(
            probs_per_warp * std::max<int32_t>(int32_t(1), static_cast<int32_t>(params.cta_wg_size_multiplier)),
            max_probs);
        pw = std::max<int32_t>(1, (pw / probs_per_warp) * probs_per_warp);

        const int32_t max_wg_size = static_cast<int32_t>(dev.get_info<sycl::info::device::max_work_group_size>());
        while (pw > probs_per_warp && pw * static_cast<int32_t>(P) > max_wg_size) {
            pw -= probs_per_warp;
        }

        const int32_t probs_per_wg = pw;
        const int32_t wg_size = pw * static_cast<int32_t>(P);
        if (static_cast<size_t>(pw) * bytes_per_prob + kPairTabBytes > local_mem_bytes) {
            throw batchlas::unsupported("gesvdj_cta: one work-group needs " +
                                        std::to_string(static_cast<size_t>(pw) * bytes_per_prob + kPairTabBytes) +
                                        " B of local memory; the device launches " + std::to_string(local_mem_bytes));
        }
        const int32_t nb = static_cast<int32_t>(batch_size);
        const int32_t num_wg = (nb + probs_per_wg - 1) / probs_per_wg;
        const int32_t global_size = num_wg * wg_size;
        const int32_t wg_sz = wg_size;

        // Conditionally unused accessors are sized 1, never 0, base forced to 0.
        auto A_local = sycl::local_accessor<Scalar, 1>(
            sycl::range<1>(static_cast<size_t>(probs_per_wg) * kTileElems), cgh);
        auto V_local = sycl::local_accessor<Scalar, 1>(
            sycl::range<1>(ComputeV ? static_cast<size_t>(probs_per_wg) * kTileElems : 1), cgh);
        auto Nrm_local = sycl::local_accessor<Real, 1>(
            sycl::range<1>(static_cast<size_t>(probs_per_wg) * C), cgh);
        auto Rcs_local = sycl::local_accessor<sycl::vec<Real, 2>, 1>(
            sycl::range<1>(static_cast<size_t>(probs_per_wg) * kRotSlots), cgh);
        auto Rd_local = sycl::local_accessor<Scalar, 1>(
            sycl::range<1>(kNeedPhase ? static_cast<size_t>(probs_per_wg) * kRotSlots : 1), cgh);
        auto Inv_local = sycl::local_accessor<int16_t, 1>(
            sycl::range<1>(static_cast<size_t>(probs_per_wg) * C), cgh);
        auto Pair_local = sycl::local_accessor<int16_t, 1>(sycl::range<1>(kPairSlots), cgh);

        const int32_t RR = rows;
        const int32_t CC = cols;
        // Left-factor columns emitted (RR All, CC Thin); kernel-uniform, so no
        // reduction or barrier depends on it.
        const int32_t LC = left_cols;
        const bool want_left_f = want_left;
        const bool transposed_f = transposed;
        const int32_t max_sweeps = std::max<int32_t>(int32_t(1), static_cast<int32_t>(params.max_sweeps));
        const Real tol_mult = params.tol_multiplier;
        const Real zero_mult = params.zero_sigma_multiplier;

        Real* S = s_ptr;
        int32_t* SW = (params.sweep_counts.size() >= static_cast<size_t>(batch_size))
                          ? params.sweep_counts.data()
                          : nullptr;
        // nullptr when status was not requested, making info_store a no-op.
        int32_t* const info_dev = info;

        // reqd_sub_group_size(32) is load-bearing: the 5- and (4+1)-step
        // butterflies, probs_per_warp and part_id are silently wrong otherwise.
        // BATCHLAS_DEVICE_BODY: direct view/lambda calls would leave the body outlined (SemaSYCL).
        batchlas::impl::parallel_for<GesvdjCTAKernel<Scalar, P, C, ComputeV>>(cgh,
            sycl::nd_range<1>(global_size, wg_size),
            [=](sycl::nd_item<1> it) BATCHLAS_DEVICE_BODY BATCHLAS_REQD_SG_SIZE(32) {
                constexpr int kP = static_cast<int>(P);
                constexpr int kC = static_cast<int>(C);
                const auto wg = it.get_group();
                const int32_t wg_id = static_cast<int32_t>(wg.get_group_linear_id());
                const int32_t local_id = static_cast<int32_t>(it.get_local_linear_id());

                device::detail::gesvdj_pairs_run<kC>(device::vec(Pair_local, static_cast<int>(kPairSlots)), CC, local_id, wg_sz);
                sycl::group_barrier(wg);

                const auto sg = it.get_sub_group();
                const device::SgpPartition<kP> ex{sg};
                const int32_t sg_id = static_cast<int32_t>(sg.get_group_linear_id());
                const int32_t parts_per_sg = static_cast<int32_t>(ex.part.get_group_linear_range());
                const int32_t part_id = sg_id * parts_per_sg + static_cast<int32_t>(ex.part.get_group_linear_id());

                const device::MatrixSlot ms = device::matrix_slot(wg_id, probs_per_wg, part_id, nb);
                const int32_t prob_id = ms.b;
                // NO EARLY RETURN (I2): partitions share a sub-group's barriers, so a dead
                // partition (a batch tail or an inactive item) solves a zero tile and stores nothing.
                const bool live = ms.live && (mask == nullptr || mask[prob_id] != 0);
                const int32_t pid = live ? prob_id : 0;

                using Tile = device::Mat<Scalar, device::Ext<kC>, device::Ext<kC>, device::Ext<LD>, device::Mem::Local, device::Cyclic,
                                     sycl::local_accessor<Scalar, 1>>;
                const int32_t tile_off = part_id * static_cast<int32_t>(kTileElems);
                const Tile A{A_local, {}, {}, {}, tile_off};
                // Without V, V_local is never named, so the kernel does not capture it (an extra
                // local accessor argument moves the shared-memory layout).
                std::conditional_t<ComputeV, Tile, device::None> V{};
                if constexpr (ComputeV) V = Tile{V_local, {}, {}, {}, tile_off};
                const auto nrm = device::vec(Nrm_local, kC, part_id * kC);
                const auto inv = device::vec(Inv_local, kC, part_id * kC);
                constexpr int kRot = static_cast<int>(kRotSlots);
                // Real Scalar never names Rd_local either.
                std::conditional_t<kNeedPhase, decltype(device::vec(Rd_local, 0)), device::None> phases{};
                if constexpr (kNeedPhase) phases = device::vec(Rd_local, kRot, part_id * kRot);

                const bool leader = live && ex.lid() == 0;
                device::detail::gesvdj_run<Scalar, kC, ComputeV>(
                    ex, A, V, nrm, inv, device::vec(Rcs_local, kRot, part_id * kRot), phases,
                    device::vec(Pair_local, static_cast<int>(kPairSlots)), A_view.batch_item(pid),
                    device::vec(S + static_cast<int64_t>(pid) * CC, CC), U_view.batch_item(pid), Vh_view.batch_item(pid), RR, CC, LC,
                    want_left_f, ComputeV, transposed_f, live, max_sweeps, tol_mult, zero_mult,
                    [&](int32_t sweeps, bool converged) BATCHLAS_DEVICE_BODY {
                        if (leader && SW != nullptr) SW[prob_id] = sweeps;
                        // A STORE, not a raise: this kernel is the item's single writer.
                        if (leader) detail::info_store(info_dev, prob_id, converged ? 0 : 1);
                    });
            });
    });
}

// Largest max(m, n) this kernel accepts on ctx's device: the device's local memory budget
// sets it, and it is job-dependent (values-only drops the V tile). gesvd_native.hh holds the
// formula so gesvd's can_run states the same ceiling.
// evidence: docs/design/gesvd.md#gesvdj_cta-local-memory-budget-formula
template <typename Scalar>
int32_t gesvdj_cta_max_dim(Queue& ctx, bool want_vectors) {
    const std::size_t budget = resident::device_slm_budget(impl::local_mem_bytes(ctx->get_device()));
    return static_cast<int32_t>(ops::gesvd::gesvd_jacobi_max_dim<Scalar>(want_vectors, budget));
}

inline bool want_vectors_for_cap(SvdVectors jobu, SvdVectors jobvh) {
    return jobu != SvdVectors::None || jobvh != SvdVectors::None;
}

template <typename Scalar>
void validate_gesvdj_dims(const MatrixView<Scalar, MatrixFormat::Dense>& a,
                          Span<typename base_type<Scalar>::type> singular_values,
                          const MatrixView<Scalar, MatrixFormat::Dense>& u,
                          const MatrixView<Scalar, MatrixFormat::Dense>& vh,
                          SvdVectors jobu,
                          SvdVectors jobvh,
                          const char* where) {
    if (a.batch_size() < 1 || a.rows() < 1 || a.cols() < 1) {
        throw batchlas::invalid_argument(std::string(where) + ": invalid matrix dimensions or batch size");
    }
    const int64_t m = a.rows();
    const int64_t n = a.cols();
    const int64_t k = std::min(m, n);
    const int64_t batch = a.batch_size();
    if (singular_values.size() < static_cast<std::size_t>(k) * static_cast<std::size_t>(batch)) {
        throw batchlas::invalid_argument(std::string(where) + ": singular_values span too small");
    }
    // Guard on `!= None`, not `== All`, or Thin skips validation.
    jobu = canonical_jobu(jobu, m, k);
    jobvh = canonical_jobvh(jobvh, n, k);
    if (jobu != SvdVectors::None) {
        const int64_t want_cols = svd_u_cols(jobu, m, k);
        if (u.rows() != m || u.cols() != want_cols || u.batch_size() != batch) {
            throw batchlas::invalid_argument(std::string(where) + ": U must be (" +
                                        std::to_string(m) + " x " + std::to_string(want_cols) +
                                        ") with matching batch size");
        }
    }
    if (jobvh != SvdVectors::None) {
        const int64_t want_rows = svd_vh_rows(jobvh, n, k);
        if (vh.rows() != want_rows || vh.cols() != n || vh.batch_size() != batch) {
            throw batchlas::invalid_argument(std::string(where) + ": Vh must be (" +
                                        std::to_string(want_rows) + " x " + std::to_string(n) +
                                        ") with matching batch size");
        }
    }
}

}  // namespace

template <Backend B, typename Scalar>
Event gesvdj_cta(Queue& ctx,
                 const MatrixView<Scalar, MatrixFormat::Dense>& a_in,
                 Span<typename base_type<Scalar>::type> singular_values,
                 const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                 const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                 SvdVectors jobu,
                 SvdVectors jobvh,
                 const Span<std::byte>& ws,
                 GesvdjParams<Scalar> params,
                 Span<int32_t> info) {
    // The packed kernel folds the mask into `live` (I2): an inactive item's outputs are untouched.
    const std::uint8_t* const mask =
        ::batchlas::detail::mask_ptr(::batchlas::detail::call_mask("gesvdj_cta", a_in, u_out, vh_out));
    (void)ws;

    validate_gesvdj_dims(a_in, singular_values, u_out, vh_out, jobu, jobvh, "gesvdj_cta");

    const int32_t m = static_cast<int32_t>(a_in.rows());
    const int32_t n = static_cast<int32_t>(a_in.cols());
    {
        const int64_t k = std::min<int64_t>(m, n);
        jobu = canonical_jobu(jobu, m, k);
        jobvh = canonical_jobvh(jobvh, n, k);
    }
    if (std::max(m, n) > gesvdj_cta_max_dim<Scalar>(ctx, want_vectors_for_cap(jobu, jobvh))) {
        throw batchlas::invalid_argument(
            "gesvdj_cta: max(m, n) exceeds the supported cap for this scalar type "
            "(see gesvdj_cta_max_dim)");
    }

    // This TU builds without CPU targets, and the OpenCL CPU offers sub-group size 32.
    if (ctx.device().type != DeviceType::GPU || !ctx.device().supports_sub_group_size(32)) {
        throw batchlas::unsupported("gesvdj_cta: needs a GPU with subgroup size 32 (the CTA kernels have no CPU image).");
    }

    const bool transposed = (m < n);
    const int32_t RR = transposed ? n : m;
    const int32_t CC = transposed ? m : n;

    const bool want_u = (jobu != SvdVectors::None);
    const bool want_vh = (jobvh != SvdVectors::None);
    // The R-sized factor lands in U when m >= n and in Vh when m < n, because
    // A^H = U' S V'^H gives A = V' S U'^H.
    const bool want_left = transposed ? want_vh : want_u;
    const bool want_right = transposed ? want_u : want_vh;

    // Left-factor columns to emit: the solve yields CC for free, the rest come
    // from in-kernel completion. Only the left factor can be thin.
    const SvdVectors job_left = transposed ? jobvh : jobu;
    const int32_t left_cols = (job_left == SvdVectors::All) ? RR : CC;

    auto* s_ptr = singular_values.data();

    // No clear: the kernel STORES every item's status (caller USM, no workspace).
    int32_t* info_ptr = detail::info_ptr(info, a_in.batch_size());

    // (P, C): P lanes per partition, C the tile capacity.
    auto launch = [&](auto P_tag, auto C_tag) {
        constexpr size_t Pv = decltype(P_tag)::value;
        constexpr size_t Cv = decltype(C_tag)::value;
        if (want_right) {
            gesvdj_cta_impl<Scalar, Pv, Cv, true>(ctx, a_in, s_ptr, u_out, vh_out, want_left, transposed, RR, CC, left_cols, params, info_ptr, mask);
        } else {
            gesvdj_cta_impl<Scalar, Pv, Cv, false>(ctx, a_in, s_ptr, u_out, vh_out, want_left, transposed, RR, CC, left_cols, params, info_ptr, mask);
        }
    };

    constexpr auto k4 = std::integral_constant<size_t, 4>{};
    constexpr auto k8 = std::integral_constant<size_t, 8>{};
    constexpr auto k16 = std::integral_constant<size_t, 16>{};
    constexpr auto k32 = std::integral_constant<size_t, 32>{};
    constexpr auto k64 = std::integral_constant<size_t, 64>{};

    // P caps at 32 (sub-group width); above that C grows, kRPL = C/P rows/lane.
    const int32_t md = std::max(m, n);
    if (md <= 4) {
        launch(k4, k4);
    } else if (md <= 8) {
        launch(k8, k8);
    } else if (md <= 16) {
        launch(k16, k16);
    } else if (md <= 32) {
        launch(k32, k32);
    } else {
        launch(k32, k64);
    }

    return ctx.get_event();
}

template <Backend B, typename Scalar>
size_t gesvdj_cta_buffer_size(Queue& ctx,
                              const MatrixView<Scalar, MatrixFormat::Dense>& a,
                              Span<typename base_type<Scalar>::type> singular_values,
                              const MatrixView<Scalar, MatrixFormat::Dense>& u_out,
                              const MatrixView<Scalar, MatrixFormat::Dense>& vh_out,
                              SvdVectors jobu,
                              SvdVectors jobvh,
                              GesvdjParams<Scalar> params) {
    (void)params;
    validate_gesvdj_dims(a, singular_values, u_out, vh_out, jobu, jobvh, "gesvdj_cta_buffer_size");
    if (std::max(a.rows(), a.cols()) > gesvdj_cta_max_dim<Scalar>(ctx, want_vectors_for_cap(jobu, jobvh))) {
        throw batchlas::invalid_argument(
            "gesvdj_cta_buffer_size: max(m, n) exceeds the supported cap for this scalar type");
    }
    // Everything is LDS-resident for the lifetime of the kernel.
    return 0;
}

#define GESVDJ_CTA_INSTANTIATE(back, fp) \
    template Event gesvdj_cta<back, BATCHLAS_UNPAREN fp>( \
        Queue&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        Span<typename base_type<BATCHLAS_UNPAREN fp>::type>, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        SvdVectors, SvdVectors, \
        const Span<std::byte>&, \
        GesvdjParams<BATCHLAS_UNPAREN fp>, \
        Span<int32_t>); \
    template size_t gesvdj_cta_buffer_size<back, BATCHLAS_UNPAREN fp>( \
        Queue&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        Span<typename base_type<BATCHLAS_UNPAREN fp>::type>, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        SvdVectors, SvdVectors, \
        GesvdjParams<BATCHLAS_UNPAREN fp>);

    BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(GESVDJ_CTA_INSTANTIATE)

#undef GESVDJ_CTA_INSTANTIATE

}  // namespace batchlas
