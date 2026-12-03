// SPDX-License-Identifier: MIT
#pragma once
/// @file
/// @ingroup api_device_launch
/// @brief frame_probe for every LAPACK routine tag, so Frame::run and for_each_matrix
/// (`<batchlas/device/frame.hh>`) can call the LAPACK routines.
///
/// One probe per routine_call of `<batchlas/device/lapack_run.hh>`: the same function with the
/// same template arguments, declared with a trailing `decltype` return and never defined, so it
/// only answers which trailing arguments (ws, options, live) a call takes. syev names its options
/// type, which the routine deduces; getrs and gesv may be sized at n alone (their tier_info
/// documents that nrhs does not enter the workspace). tests/device_easy_frame_tests.cc checks that every routine_call
/// has a probe here and that each probe picks the call form of the routine's signature.

#include <batchlas/device/frame.hh>
#include <batchlas/device/lapack.hh>

namespace batchlas::device {

// ---- no modes: name<Tier> ----------------------------------------------------------------------
template <> struct frame_probe<routine::bdsdc> : frame_probe_base {
    static constexpr char operands[] = "VVVMM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::bdsdc<Tier>(static_cast<A&&>(a)...));
};
template <> struct frame_probe<routine::bdsqr> : frame_probe_base {
    static constexpr char operands[] = "VVVMM|VVV";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::bdsqr<Tier>(static_cast<A&&>(a)...));
};
template <> struct frame_probe<routine::gebrd> : frame_probe_base {
    static constexpr char operands[] = "XMVVVV|MVVVV";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::gebrd<Tier>(static_cast<A&&>(a)...));
};
template <> struct frame_probe<routine::geqrf> : frame_probe_base {
    static constexpr char operands[] = "MV";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::geqrf<Tier>(static_cast<A&&>(a)...));
};
template <> struct frame_probe<routine::gesv> : frame_probe_base {
    static constexpr char operands[] = "MVM";
    static constexpr int sizing_extents = 1;  // gesv.hh: buffer_size(n) and (n, nrhs) are the same
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::gesv<Tier>(static_cast<A&&>(a)...));
};
template <> struct frame_probe<routine::getrf> : frame_probe_base {
    static constexpr char operands[] = "MV";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::getrf<Tier>(static_cast<A&&>(a)...));
};
template <> struct frame_probe<routine::getri> : frame_probe_base {
    static constexpr char operands[] = "MVM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::getri<Tier>(static_cast<A&&>(a)...));
};
template <> struct frame_probe<routine::inv> : frame_probe_base {
    static constexpr char operands[] = "MM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::inv<Tier>(static_cast<A&&>(a)...));
};
template <> struct frame_probe<routine::orgqr> : frame_probe_base {
    static constexpr char operands[] = "MV";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::orgqr<Tier>(static_cast<A&&>(a)...));
};
template <> struct frame_probe<routine::stebz> : frame_probe_base {
    static constexpr char operands[] = "VVVS";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::stebz<Tier>(static_cast<A&&>(a)...));
};
template <> struct frame_probe<routine::stein> : frame_probe_base {
    static constexpr char operands[] = "VVVSM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::stein<Tier>(static_cast<A&&>(a)...));
};

// ---- Uplo: name<UL, Tier> ----------------------------------------------------------------------
template <Uplo UL> struct frame_probe<routine::potrf<UL>> : frame_probe_base {
    static constexpr char operands[] = "M";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::potrf<UL, Tier>(static_cast<A&&>(a)...));
};
template <Uplo UL> struct frame_probe<routine::potrs<UL>> : frame_probe_base {
    static constexpr char operands[] = "MM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::potrs<UL, Tier>(static_cast<A&&>(a)...));
};
template <Uplo UL> struct frame_probe<routine::posv<UL>> : frame_probe_base {
    static constexpr char operands[] = "MM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::posv<UL, Tier>(static_cast<A&&>(a)...));
};
template <Uplo UL> struct frame_probe<routine::potri<UL>> : frame_probe_base {
    static constexpr char operands[] = "M";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::potri<UL, Tier>(static_cast<A&&>(a)...));
};
template <Uplo UL> struct frame_probe<routine::lauum<UL>> : frame_probe_base {
    static constexpr char operands[] = "M";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::lauum<UL, Tier>(static_cast<A&&>(a)...));
};
template <Uplo UL> struct frame_probe<routine::sytrf<UL>> : frame_probe_base {
    static constexpr char operands[] = "MV";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::sytrf<UL, Tier>(static_cast<A&&>(a)...));
};
template <Uplo UL> struct frame_probe<routine::sytrs<UL>> : frame_probe_base {
    static constexpr char operands[] = "MVM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::sytrs<UL, Tier>(static_cast<A&&>(a)...));
};
template <Uplo UL> struct frame_probe<routine::sysv<UL>> : frame_probe_base {
    static constexpr char operands[] = "MVM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::sysv<UL, Tier>(static_cast<A&&>(a)...));
};
template <Uplo UL> struct frame_probe<routine::sytrd<UL>> : frame_probe_base {
    static constexpr char operands[] = "MVVV";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::sytrd<UL, Tier>(static_cast<A&&>(a)...));
};
template <Uplo UL, int KDMax> struct frame_probe<routine::sy2sb<UL, KDMax>> : frame_probe_base {
    static constexpr char operands[] = "MMVS";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::sy2sb<UL, Tier>(static_cast<A&&>(a)...));
};
template <Uplo UL, int KDMax> struct frame_probe<routine::sb2st<UL, KDMax>> : frame_probe_base {
    static constexpr char operands[] = "MVVVS";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::sb2st<UL, Tier>(static_cast<A&&>(a)...));
};

// ---- other modes, in the function's order ------------------------------------------------------
template <Uplo UL, Diag DG> struct frame_probe<routine::trtri<UL, DG>> : frame_probe_base {
    static constexpr char operands[] = "M";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::trtri<UL, DG, Tier>(static_cast<A&&>(a)...));
};
template <Transpose TR> struct frame_probe<routine::getrs<TR>> : frame_probe_base {
    static constexpr char operands[] = "MVM";
    static constexpr int sizing_extents = 1;  // getrs.hh: buffer_size(n) and (n, nrhs) are the same
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::getrs<TR, Tier>(static_cast<A&&>(a)...));
};
template <Side SD, Transpose TR> struct frame_probe<routine::ormqr<SD, TR>> : frame_probe_base {
    static constexpr char operands[] = "MVM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::ormqr<SD, TR, Tier>(static_cast<A&&>(a)...));
};
template <Vect VT, Side SD, Transpose TR> struct frame_probe<routine::ormbr<VT, SD, TR>> : frame_probe_base {
    static constexpr char operands[] = "MVM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::ormbr<VT, SD, TR, Tier>(static_cast<A&&>(a)...));
};
template <Itype IT, Uplo UL> struct frame_probe<routine::sygst<IT, UL>> : frame_probe_base {
    static constexpr char operands[] = "MM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::sygst<IT, UL, Tier>(static_cast<A&&>(a)...));
};
template <JobType J, Uplo UL> struct frame_probe<routine::syev<J, UL>> : frame_probe_base {
    static constexpr char operands[] = "MV";
    template <class T> using options = SyevOptions<real_t<T>>;  // syev deduces it, so default_options cannot stand in
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::syev<J, UL, Tier>(static_cast<A&&>(a)...));
};
template <JobType J> struct frame_probe<routine::stedc<J>> : frame_probe_base {
    static constexpr char operands[] = "VVVM|VVV";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::stedc<J, Tier>(static_cast<A&&>(a)...));
};
template <JobType J> struct frame_probe<routine::steqr<J>> : frame_probe_base {
    static constexpr char operands[] = "VVM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::steqr<J, Tier>(static_cast<A&&>(a)...));
};
template <SvdVectors JU, SvdVectors JVT> struct frame_probe<routine::gesvd<JU, JVT>> : frame_probe_base {
    static constexpr char operands[] = "MVMM";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::gesvd<JU, JVT, Tier>(static_cast<A&&>(a)...));
};

// ---- the tier not right after the modes ---------------------------------------------------------
template <Transpose TR, class Cfg, OrthoAlgorithm Alg> struct frame_probe<routine::ortho<TR, Cfg, Alg>> : frame_probe_base {
    static constexpr char operands[] = "M";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::ortho<TR, Tier, Cfg, Alg>(static_cast<A&&>(a)...));
};
template <class Cfg> struct frame_probe<routine::ritz_values<Cfg>> : frame_probe_base {
    static constexpr char operands[] = "MMV";
    template <class Tier, class... A> static auto call(A&&... a) -> decltype(device::ritz_values<Tier, Cfg>(static_cast<A&&>(a)...));
};

}  // namespace batchlas::device
