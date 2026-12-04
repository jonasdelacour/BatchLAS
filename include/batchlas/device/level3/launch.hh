// SPDX-License-Identifier: MIT
#pragma once
/** @file
 * @brief l3::launch: the kernel launch of the in-group level 3 for one configuration, with
 * device::launch's members, the default configuration, and the host admission check.
 * @ingroup api_device_blas3
 *
 * `l3::launch<Cfg, SG>` gives the launch of one matrix per work-group of `Cfg::threads` items:
 * the executor, nd_range, matrix slot and workspace, and the in-group operations with `Cfg`
 * supplied. `l3::cfg::Default<T>` is the configuration the library's own Blocked tiers use.
 * `l3::can_launch` and `l3::require_launch` check a device as with_tier does for a tier.
 */

#include <cstddef>
#include <string>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <batchlas/blas/enums.hh>
#include <batchlas/device/arith.hh>
#include <batchlas/device/core.hh>
#include <batchlas/device/exec.hh>
#include <batchlas/device/launch.hh>
#include <batchlas/device/level3/cfg.hh>
#include <batchlas/device/level3/group.hh>
#include <batchlas/device/tier.hh>
#include <batchlas/device/workspace.hh>
#include <batchlas/error.hh>

namespace batchlas::device::l3 {

namespace cfg {
/// @brief The default in-group level 3 configuration for element type `Scalar`:
/// `RegTiled<Scalar, 32, 32, 8, 2, 2>`, 256 items and one local stage.
///
/// The configuration every Blocked tier of the library runs its level 3 on (potrf, getrf,
/// gebrd, sytrf, sytrd, sygst, and larfb's default for the QR routines), for all four scalar
/// types. It is the host register route's 32x32x8 row, so a float `gemm` with it gives the
/// host's bits. Its stage is 552 elements: 2,208 bytes for float, 8,832 for complex<double>.
/// It is an alias: `launch<Default<T>>` and `launch<RegTiled<T, 32, 32, 8, 2, 2>>` are one type.
/// @ingroup api_device_blas3
/// @tparam Scalar the element type.
template <class Scalar> using Default = RegTiled<Scalar, 32, 32, 8, 2, 2>;
}  // namespace cfg
}  // namespace batchlas::device::l3

namespace batchlas::device::detail {
// The local buffer local_workspace allocates for a stage: whole 16-byte slabs, at least one.
template <class Cfg> constexpr std::size_t l3_slm_alloc_bytes() {
    const std::size_t slabs = (l3::smem_bytes<Cfg>() + 15) / 16;
    return 16 * (slabs > 0 ? slabs : 1);
}

template <class Cfg, int SG> std::string l3_launch_refusal(const DeviceLimits& lim, const char* name) {
    constexpr std::size_t wg = static_cast<std::size_t>(Cfg::threads);
    const std::string w(name);
    if (std::is_same_v<real_t<typename Cfg::value_type>, double> && !lim.fp64)
        return w + ": a double configuration needs fp64, which the device lacks";
    if (wg > lim.max_work_group_size)
        return w + ": the configuration's work-group of " + std::to_string(wg) + " items exceeds the device's maximum of " +
               std::to_string(lim.max_work_group_size);
    bool sg_ok = false;
    for (std::size_t s : lim.sub_group_sizes) sg_ok = sg_ok || s == static_cast<std::size_t>(SG);
    if (!sg_ok) return w + ": the device does not offer sub-group size " + std::to_string(SG);
    if (l3_slm_alloc_bytes<Cfg>() > lim.local_mem_for(wg))
        return w + ": the local stage of " + std::to_string(l3_slm_alloc_bytes<Cfg>()) + " bytes exceeds the " +
               std::to_string(lim.local_mem_for(wg)) + " bytes a work-group of " + std::to_string(wg) + " items may use";
    return {};
}
}  // namespace batchlas::device::detail

namespace batchlas::device::l3 {

/// @brief Host: whether a device runs configuration `Cfg` at sub-group size `SG`.
/// @ingroup api_device_blas3
///
/// The with_tier checks: fp64 when `Cfg`'s real type is double, `Cfg::threads` within the maximum
/// work-group size, `SG` among the device's sub-group sizes, and the 16-byte slabs of the stage
/// (`l3::smem_bytes<Cfg>()` rounded up) within `lim.local_mem_for(Cfg::threads)`, the local memory
/// less the per-item launch scratch.
/// @tparam Cfg an `l3::cfg` configuration
/// @tparam SG the sub-group size the kernel is launched with (default 32)
/// @param lim the device limits, `DeviceLimits::of(d)` or filled by hand
/// @return true when the launch fits
template <class Cfg, int SG = 32> bool can_launch(const DeviceLimits& lim) { return device::detail::l3_launch_refusal<Cfg, SG>(lim, "").empty(); }
/// @brief Host: can_launch on the limits of device d.
/// @ingroup api_device_blas3
/// @tparam Cfg an `l3::cfg` configuration
/// @tparam SG the sub-group size (default 32)
/// @param d the device
/// @return true when the launch fits
template <class Cfg, int SG = 32> bool can_launch(const sycl::device& d) { return can_launch<Cfg, SG>(DeviceLimits::of(d)); }
/// @brief Host: throws unless the device runs configuration `Cfg` at sub-group size `SG` (can_launch).
/// @ingroup api_device_blas3
/// @tparam Cfg an `l3::cfg` configuration
/// @tparam SG the sub-group size (default 32)
/// @param lim the device limits
/// @param name the name the message opens with (default `"l3::launch"`)
/// @throws batchlas::unsupported `"<name>: ..."` naming the first check that fails: fp64, the
///         work-group size, the sub-group size or the local stage, with the numbers compared
template <class Cfg, int SG = 32> void require_launch(const DeviceLimits& lim, const char* name = "l3::launch") {
    const std::string why = device::detail::l3_launch_refusal<Cfg, SG>(lim, name);
    if (!why.empty()) throw batchlas::unsupported(why);
}
/// @brief Host: require_launch on the limits of device d.
/// @ingroup api_device_blas3
/// @tparam Cfg an `l3::cfg` configuration
/// @tparam SG the sub-group size (default 32)
/// @param d the device
/// @param name the name the message opens with (default `"l3::launch"`)
/// @throws batchlas::unsupported as require_launch(const DeviceLimits&, const char*)
template <class Cfg, int SG = 32> void require_launch(const sycl::device& d, const char* name = "l3::launch") {
    require_launch<Cfg, SG>(DeviceLimits::of(d), name);
}

/// @brief The in-group level 3 as a kernel launch: one matrix per work-group of `Cfg::threads`
/// items, with device::launch's members and the operations with `Cfg` supplied.
/// @ingroup api_device_blas3
///
/// Host: `nd_range(batch)` shapes the launch and `local_workspace(h)` allocates the stage.
/// Kernel: `exec(it)`, `slot(it, batch)` and `workspace(it, slm)` give the item its executor,
/// matrix and workspace, and `gemm<TA, TB>(ex, ...)`, `trsm<SD, UL, TR, DG>(ex, ...)`, ... call
/// the free operation of the same name with this `Cfg`. Every member compiles to the hand-written
/// frame: the same nd_range, the same local pointer, the same call.
/// @tparam Cfg an `l3::cfg` configuration, e.g. `l3::cfg::Default<T>`
/// @tparam SG the sub-group size the kernel is launched with (default 32); it divides `Cfg::threads`
template <class Cfg, int SG = 32> struct launch {
    static_assert(Config<Cfg>, "l3::launch: Cfg is an l3::cfg preset (l3::cfg::Default<T> or l3::cfg::RegTiled<...>)");
    using cfg_type = Cfg;  ///< The configuration.
    using value_type = typename Cfg::value_type;  ///< The element type.
    using scalar_type = value_type;  ///< The element type, under device::launch's name.
    using executor = WorkGroup<Cfg::threads, SG>;  ///< The executor of one matrix: the whole work-group.
    static constexpr int wg_size = Cfg::threads;  ///< Work-items per work-group.
    static constexpr int sg_size = SG;  ///< The sub-group size the kernel must run at.
    static constexpr int per_group = 1;  ///< Matrices per work-group.
    static constexpr int team_items = wg_size;  ///< The work-items of one executor.

    /// @brief One matrix's workspace: the stage, `l3::smem_bytes<Cfg>()` local bytes, no global.
    /// @tparam E ignored extent types, so generic code may pass a routine's extents
    /// @return `WorkspaceSize{l3::smem_bytes<Cfg>(), 0}`
    template <class... E> static constexpr WorkspaceSize buffer_size(E...) { return {smem_bytes<Cfg>(), 0}; }

    /// @brief Host: the kernel's nd-range, batch work-groups of wg_size items (none for batch <= 0).
    /// @param batch the number of matrices
    /// @return the 1-D nd_range
    static sycl::nd_range<1> nd_range(int batch) {
        const std::size_t groups = batch > 0 ? static_cast<std::size_t>(batch) : 0;
        return {sycl::range<1>(groups * wg_size), sycl::range<1>(wg_size)};
    }
    /// @brief Host: the work-group's local buffer holding the stage (device::local_workspace).
    /// @param h the command group handler
    /// @return the local accessor to capture in the kernel
    static LocalWorkspace local_workspace(sycl::handler& h) { return ::batchlas::device::local_workspace<launch>(h, buffer_size()); }

    /// @brief This item's executor.
    /// @param it the kernel's nd_item
    /// @return `executor{it}`
    static BATCHLAS_DEVICE_INLINE executor exec(const sycl::nd_item<1>& it) { return executor{it}; }
    /// @brief This item's executor within its work-group: always 0.
    /// @return 0
    static BATCHLAS_DEVICE_INLINE int team(const sycl::nd_item<1>&) { return 0; }
    /// @brief The matrix this item's work-group owns.
    /// @param it the kernel's nd_item
    /// @param batch the number of matrices
    /// @return `MatrixSlot{b, b < batch}`, b the work-group's linear id; live on every work-group of nd_range(batch)
    static BATCHLAS_DEVICE_INLINE MatrixSlot slot(const sycl::nd_item<1>& it, int batch) {
        return matrix_slot(static_cast<int>(it.get_group_linear_id()), per_group, 0, batch);
    }
    /// @brief This item's workspace: the stage at the start of the local buffer, no global part.
    /// @param slm the work-group's local buffer, from local_workspace
    /// @return `Workspace{local, nullptr}`
    static BATCHLAS_DEVICE_INLINE Workspace workspace(const sycl::nd_item<1>&, const LocalWorkspace& slm) {
        auto* const base = reinterpret_cast<std::byte*>(slm.template get_multi_ptr<sycl::access::decorated::no>().get());
        return {sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(base), nullptr};
    }
    /// @brief device::launch's form: the stage, and matrix b's slice of a global buffer.
    /// @param it the kernel's nd_item
    /// @param slm the work-group's local buffer
    /// @param gws a global buffer of batch * `sz.global_bytes` bytes, or nullptr
    /// @param sz the workspace of one matrix (buffer_size)
    /// @return the Workspace of this item's matrix
    static BATCHLAS_DEVICE_INLINE Workspace workspace(const sycl::nd_item<1>& it, const LocalWorkspace& slm, std::byte* gws,
                                                      const WorkspaceSize& sz) {
        return {workspace(it, slm).local, global_slice(gws, sz, static_cast<int>(it.get_group_linear_id()))};
    }

    /// @brief `device::gemm<TA, TB, Cfg>(ex, alpha, A, B, beta, C, ws)`.
    template <Transpose TA, Transpose TB, class MA, class MB, class MC, class AS, class BS>
    static BATCHLAS_DEVICE_INLINE void gemm(const executor& ex, AS alpha, const MA& A, const MB& B, BS beta, const MC& C, const Workspace& ws) {
        ::batchlas::device::gemm<TA, TB, Cfg>(ex, alpha, A, B, beta, C, ws);
    }
    /// @brief `device::symm<SD, UL, Cfg>(ex, alpha, A, B, beta, C, ws)`.
    template <Side SD, Uplo UL, class MA, class MB, class MC, class AS, class BS>
    static BATCHLAS_DEVICE_INLINE void symm(const executor& ex, AS alpha, const MA& A, const MB& B, BS beta, const MC& C, const Workspace& ws) {
        ::batchlas::device::symm<SD, UL, Cfg>(ex, alpha, A, B, beta, C, ws);
    }
    /// @brief `device::hemm<SD, UL, Cfg>(ex, alpha, A, B, beta, C, ws)`.
    template <Side SD, Uplo UL, class MA, class MB, class MC, class AS, class BS>
    static BATCHLAS_DEVICE_INLINE void hemm(const executor& ex, AS alpha, const MA& A, const MB& B, BS beta, const MC& C, const Workspace& ws) {
        ::batchlas::device::hemm<SD, UL, Cfg>(ex, alpha, A, B, beta, C, ws);
    }
    /// @brief `device::syrk<UL, TR, Cfg>(ex, alpha, A, beta, C, ws)`.
    template <Uplo UL, Transpose TR, class MA, class MC, class AS, class BS>
    static BATCHLAS_DEVICE_INLINE void syrk(const executor& ex, AS alpha, const MA& A, BS beta, const MC& C, const Workspace& ws) {
        ::batchlas::device::syrk<UL, TR, Cfg>(ex, alpha, A, beta, C, ws);
    }
    /// @brief `device::herk<UL, TR, Cfg>(ex, alpha, A, beta, C, ws)`.
    template <Uplo UL, Transpose TR, class MA, class MC, class AS, class BS>
    static BATCHLAS_DEVICE_INLINE void herk(const executor& ex, AS alpha, const MA& A, BS beta, const MC& C, const Workspace& ws) {
        ::batchlas::device::herk<UL, TR, Cfg>(ex, alpha, A, beta, C, ws);
    }
    /// @brief `device::syr2k<UL, TR, Cfg>(ex, alpha, A, B, beta, C, ws)`.
    template <Uplo UL, Transpose TR, class MA, class MB, class MC, class AS, class BS>
    static BATCHLAS_DEVICE_INLINE void syr2k(const executor& ex, AS alpha, const MA& A, const MB& B, BS beta, const MC& C, const Workspace& ws) {
        ::batchlas::device::syr2k<UL, TR, Cfg>(ex, alpha, A, B, beta, C, ws);
    }
    /// @brief `device::her2k<UL, TR, Cfg>(ex, alpha, A, B, beta, C, ws)`.
    template <Uplo UL, Transpose TR, class MA, class MB, class MC, class AS, class BS>
    static BATCHLAS_DEVICE_INLINE void her2k(const executor& ex, AS alpha, const MA& A, const MB& B, BS beta, const MC& C, const Workspace& ws) {
        ::batchlas::device::her2k<UL, TR, Cfg>(ex, alpha, A, B, beta, C, ws);
    }
    /// @brief `device::trmm_out<SD, UL, TR, DG, Cfg>(ex, alpha, A, B, C, ws)`.
    template <Side SD, Uplo UL, Transpose TR, Diag DG, class MA, class MB, class MC, class AS>
    static BATCHLAS_DEVICE_INLINE void trmm_out(const executor& ex, AS alpha, const MA& A, const MB& B, const MC& C, const Workspace& ws) {
        ::batchlas::device::trmm_out<SD, UL, TR, DG, Cfg>(ex, alpha, A, B, C, ws);
    }
    /// @brief `device::trsm<SD, UL, TR, DG, Cfg, NB>(ex, alpha, A, B, ws)`.
    template <Side SD, Uplo UL, Transpose TR, Diag DG, int NB = 32, class MA, class MB, class AS>
    static BATCHLAS_DEVICE_INLINE void trsm(const executor& ex, AS alpha, const MA& A, const MB& B, const Workspace& ws) {
        ::batchlas::device::trsm<SD, UL, TR, DG, Cfg, NB>(ex, alpha, A, B, ws);
    }

    /// @brief Host: can_launch<Cfg, SG>(lim).
    /// @param lim the device limits
    /// @return true when the launch fits
    static bool can_launch(const DeviceLimits& lim) { return l3::can_launch<Cfg, SG>(lim); }
    /// @brief Host: can_launch<Cfg, SG>(d).
    /// @param d the device
    /// @return true when the launch fits
    static bool can_launch(const sycl::device& d) { return l3::can_launch<Cfg, SG>(d); }
    /// @brief Host: require_launch<Cfg, SG>(lim, name).
    /// @param lim the device limits
    /// @param name the name the message opens with
    /// @throws batchlas::unsupported when the device cannot run the launch
    static void require_launch(const DeviceLimits& lim, const char* name = "l3::launch") { l3::require_launch<Cfg, SG>(lim, name); }
    /// @brief Host: require_launch<Cfg, SG>(d, name).
    /// @param d the device
    /// @param name the name the message opens with
    /// @throws batchlas::unsupported when the device cannot run the launch
    static void require_launch(const sycl::device& d, const char* name = "l3::launch") { l3::require_launch<Cfg, SG>(d, name); }
};

}  // namespace batchlas::device::l3
