// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @ingroup api_device_sparse
/// @brief frame_probe for the sparse routine tags, so Frame::run and for_each_matrix
/// (`<batchlas/device/frame.hh>`) can call spmm, iluk_factorize and iluk_apply.
///
/// The sparse counterpart of `<batchlas/device/frame_lapack.hh>`: one declaration-only probe per
/// routine_call of `<batchlas/device/sparse_run.hh>`.

#include <batchlas/device/frame.hh>
#include <batchlas/device/sparse_run.hh>

namespace batchlas::device {

template <Transpose TA, Transpose TB> struct frame_probe<routine::spmm<TA, TB>> : frame_probe_base {
    static constexpr char operands[] = "SXMSM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::spmm<TA, TB, Tier>(static_cast<A&&>(a)...));
};
template <> struct frame_probe<routine::iluk_factorize> : frame_probe_base {
    static constexpr char operands[] = "XXXX";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::iluk_factorize<Tier>(static_cast<A&&>(a)...));
};
template <> struct frame_probe<routine::iluk_apply> : frame_probe_base {
    static constexpr char operands[] = "XVV";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::iluk_apply<Tier>(static_cast<A&&>(a)...));
};

}  // namespace batchlas::device
