// SPDX-License-Identifier: MIT
#pragma once
/** @file
 * @brief Host check that a device runs an in-group level 3 configuration: `l3::can_launch` and
 * `l3::require_launch`.
 * @ingroup api_device_blas3
 *
 * The in-group level 3 has no tier, so with_tier never checks its launch. These make with_tier's
 * checks for one `l3::cfg` configuration launched one matrix per work-group of `Cfg::threads`
 * items at sub-group size `SG`, with the stage allocated as `local_workspace` allocates it.
 */

#include <cstddef>
#include <string>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <batchlas/device/arith.hh>
#include <batchlas/device/level3/cfg.hh>
#include <batchlas/device/tier.hh>
#include <batchlas/error.hh>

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
/// @param name the name the message opens with (default `"level-3 launch"`)
/// @throws batchlas::unsupported `"<name>: ..."` naming the first check that fails: fp64, the
///         work-group size, the sub-group size or the local stage, with the numbers compared
template <class Cfg, int SG = 32> void require_launch(const DeviceLimits& lim, const char* name = "level-3 launch") {
    const std::string why = device::detail::l3_launch_refusal<Cfg, SG>(lim, name);
    if (!why.empty()) throw batchlas::unsupported(why);
}
/// @brief Host: require_launch on the limits of device d.
/// @ingroup api_device_blas3
/// @tparam Cfg an `l3::cfg` configuration
/// @tparam SG the sub-group size (default 32)
/// @param d the device
/// @param name the name the message opens with (default `"level-3 launch"`)
/// @throws batchlas::unsupported as require_launch(const DeviceLimits&, const char*)
template <class Cfg, int SG = 32> void require_launch(const sycl::device& d, const char* name = "level-3 launch") {
    require_launch<Cfg, SG>(DeviceLimits::of(d), name);
}

}  // namespace batchlas::device::l3
