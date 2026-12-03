// SPDX-License-Identifier: MIT
#pragma once
/** @file
 * @brief The launch frame in a few calls: a kernel's per-matrix context built in one call, routine
 * calls that supply the workspace and the dead-slot flag, an owned global workspace, several
 * routines in one kernel, and for_each_matrix, the whole frame as one host call.
 * @ingroup api_device_launch
 *
 *     using T = float;
 *     device::for_each_matrix<device::routine::potrf<Uplo::Lower>, T>(q, batch, n, [=](const auto& k) {
 *         k.store_info(info, k.run(device::mat(a + k.b * stride, n, n, ld)));
 *     });
 *
 * The pieces, for a kernel written by hand: `frame<Launch>(it, batch, slm, gws, sz)` gives this
 * item's Frame (`k.ex`, `k.b`, `k.live`, `k.ws`); `k.run(operands...)` calls the routine with
 * `ex` in front and `ws` (with default options where the routine takes them before `live`) and
 * `live` behind, as its signature asks; `k.store_info(out, info)` stores from the leader of a live
 * slot. GlobalWorkspace owns the batch's global workspace, launch_set launches several routines on
 * one tier, and max_size (workspace.hh) merges their sizes. Everything in a kernel is inline and
 * compile-time: the frame is the hand-written frame's own values.
 *
 * k.run decides at compile time which of these the routine takes, the first that compiles:
 * `(ex, ops..., ws, live)`, `(ex, ops..., ws, default options, live)`, `(ex, ops..., ws)`; with
 * `device::options(o)` last, `(ex, ops..., ws, o, live)` then `(ex, ops..., ws, o)`. It asks
 * frame_probe<Routine>, a declaration-only copy of the routine's routine_call with a trailing
 * `decltype` return, and then calls through routine_call. `<batchlas/device/frame_lapack.hh>` and
 * `<batchlas/device/frame_sparse.hh>` hold the probes; this header includes no routine.
 */

#include <cstddef>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include <batchlas/device/arith.hh>
#include <batchlas/device/core.hh>
#include <batchlas/device/detail/kernel_attrs.hh>
#include <batchlas/device/launch.hh>
#include <batchlas/device/tier.hh>
#include <batchlas/device/workspace.hh>
#include <batchlas/error.hh>

namespace batchlas::device {

/// @brief Host: owns one batch's global workspace in device USM, `sz.global_bytes * batch` bytes.
/// @ingroup api_device_launch
///
/// `get()` is the pointer a kernel captures (nullptr when the routine needs no global workspace);
/// the destructor frees it, so free it only after the kernels that use it have finished. Not
/// copyable, movable (a moved-from owner holds nothing).
class GlobalWorkspace {
public:
    /// @brief Owns nothing; `get()` is nullptr.
    GlobalWorkspace() = default;
    /// @brief Allocates `sz.global_bytes * batch` bytes on q's device, or nothing when that is 0.
    /// @param q the queue whose device and context hold the buffer
    /// @param sz the workspace of one matrix (`Launch::buffer_size(...)`)
    /// @param batch the number of matrices
    /// @throws batchlas::invalid_argument for a negative batch
    /// @throws batchlas::device_error when the allocation fails
    GlobalWorkspace(const sycl::queue& q, const WorkspaceSize& sz, int batch) {
        if (batch < 0) throw batchlas::invalid_argument("global_workspace: batch " + std::to_string(batch) + " is negative");
        bytes_ = sz.global_bytes * static_cast<std::size_t>(batch);
        if (bytes_ == 0) return;
        p_ = sycl::malloc_device<std::byte>(bytes_, q);
        if (!p_) throw batchlas::device_error("global_workspace: sycl::malloc_device of " + std::to_string(bytes_) + " bytes failed");
        ctx_.emplace(q.get_context());
    }
    GlobalWorkspace(const GlobalWorkspace&) = delete;
    GlobalWorkspace& operator=(const GlobalWorkspace&) = delete;
    /// @brief Takes o's buffer; o then holds nothing.
    /// @param o the owner to move from
    GlobalWorkspace(GlobalWorkspace&& o) noexcept
        : p_(std::exchange(o.p_, nullptr)), bytes_(std::exchange(o.bytes_, 0)), ctx_(std::move(o.ctx_)) {
        o.ctx_.reset();
    }
    /// @brief Frees this buffer, then takes o's; o then holds nothing.
    /// @param o the owner to move from
    /// @return this owner
    GlobalWorkspace& operator=(GlobalWorkspace&& o) noexcept {
        if (this != &o) {
            release();
            p_ = std::exchange(o.p_, nullptr);
            bytes_ = std::exchange(o.bytes_, 0);
            ctx_ = std::move(o.ctx_);
            o.ctx_.reset();
        }
        return *this;
    }
    /// @brief Frees the buffer.
    ~GlobalWorkspace() { release(); }
    /// @brief The buffer a kernel captures: launch::workspace's `gws`.
    /// @return the device pointer, or nullptr when no global workspace is needed
    std::byte* get() const noexcept { return p_; }
    /// @brief The buffer's size.
    /// @return its size in bytes, `sz.global_bytes * batch`
    std::size_t bytes() const noexcept { return bytes_; }

private:
    void release() noexcept {
        if (p_) sycl::free(p_, *ctx_);
        p_ = nullptr;
        bytes_ = 0;
    }
    std::byte* p_ = nullptr;
    std::size_t bytes_ = 0;
    std::optional<sycl::context> ctx_;
};

/// @brief A routine's options passed through Frame::run: `k.run(A, W, device::options(o))`.
/// @ingroup api_device_launch
/// @tparam O the options type, e.g. SyevOptions<R>
template <class O> struct options_arg {
    O value;  ///< The options.
};
/// @brief Marks o as the options of a Frame::run call, which places it after the workspace (C8).
/// @ingroup api_device_launch
///
/// For the routines whose options follow the workspace (syev, steqr, stedc, stebz, stein, bdsqr,
/// bdsdc). A routine that takes its options before the workspace (iluk_factorize) takes them as
/// an ordinary operand.
/// @tparam O the options type
/// @param o the options
/// @return the marked options
template <class O> BATCHLAS_DEVICE_INLINE constexpr options_arg<O> options(const O& o) { return {o}; }

/// @brief A routine tag and the extents its workspace is sized at: for_each_matrix and
/// launch_set::buffer_size take one per routine.
/// @ingroup api_device_launch
/// @tparam Routine a routine tag from device::routine
/// @tparam E the extent types, as the routine's tier_info::buffer_size takes them
template <class Routine, class... E> struct sized_routine {
    using routine = Routine;  ///< The routine tag.
    std::tuple<E...> extents;  ///< The extents (n, or m and n, or n and nrhs, ...).
};
/// @brief Names a routine and the extents its workspace is sized at:
/// `sized<routine::sytrs<Uplo::Lower>>(n, nrhs)`.
/// @ingroup api_device_launch
/// @tparam Routine a routine tag from device::routine
/// @tparam E the extent types
/// @param extents the extents, as `launch<Routine, Tier, T>::buffer_size` takes them
/// @return the routine with its extents
template <class Routine, class... E> constexpr sized_routine<Routine, E...> sized(E... extents) { return {{extents...}}; }

namespace detail {
// Stands for "the routine's default options" in the slot between ws and live; it converts only to
// a class type other than Workspace, so it cannot take the place of an operand of fixed type.
struct default_options {
    template <class O>
        requires(std::is_class_v<O> && !std::is_same_v<O, Workspace>)
    constexpr operator O() const {
        return O{};
    }
};
}  // namespace detail

/// @brief The call signatures of a routine tag, as Frame::run asks them: one specialization per
/// tag, beside the tag's routine_call, in `<batchlas/device/frame_lapack.hh>` and
/// `<batchlas/device/frame_sparse.hh>`.
/// @ingroup api_device_launch
///
/// A specialization derives from frame_probe_base and declares, never defines,
/// `template <class Tier, class... A> static auto call(A&&...) -> decltype(device::name<modes..., Tier>(a...))`:
/// routine_call's forwarding with a return type that fails to substitute instead of failing to
/// compile, so Frame::run can ask which trailing arguments the routine takes. A routine whose
/// options type is deduced from its operands (`const SyevOptions<Re>&`) names it as
/// `template <class T> using options`. The primary template has `known = false`, and Frame::run
/// refuses such a tag at compile time.
/// @tparam Routine a routine tag from device::routine
template <class Routine> struct frame_probe {
    static constexpr bool known = false;  ///< False: no probe is declared for Routine.
    /// @brief Unused: Frame::run refuses the tag before it asks for options.
    /// @tparam T the scalar type
    template <class T> using options = detail::default_options;
};
/// @brief The base of every frame_probe specialization.
/// @ingroup api_device_launch
struct frame_probe_base {
    static constexpr bool known = true;  ///< True: the tag has a probe.
    /// @brief The options passed between ws and live when the call names none.
    /// @tparam T the scalar type
    template <class T> using options = detail::default_options;
};

namespace detail {
template <class... R> struct routine_list {};
template <class F, class... R> struct first_of {
    using type = F;
};
template <class X> inline constexpr bool is_options_arg_v = false;
template <class O> inline constexpr bool is_options_arg_v<options_arg<O>> = true;
template <class X> inline constexpr bool is_sized_v = false;
template <class R, class... E> inline constexpr bool is_sized_v<sized_routine<R, E...>> = true;
template <class X>
concept RoutineTag = std::is_empty_v<X> && requires { X::name; };
template <class... A> inline constexpr bool first_is_tag = false;
template <class F, class... A> inline constexpr bool first_is_tag<F, A...> = RoutineTag<std::remove_cvref_t<F>>;
template <class... A> inline constexpr bool last_is_options = false;
template <class F, class... A>
inline constexpr bool last_is_options<F, A...> = is_options_arg_v<std::remove_cvref_t<std::tuple_element_t<sizeof...(A), std::tuple<F, A...>>>>;
template <class Tier> constexpr int tier_bound() {
    if constexpr (tier::is_blocked_v<Tier>) return Tier::nb;
    else return Tier::n_max;
}

template <class R, class T> using options_for = typename frame_probe<R>::template options<T>;

// The probes ask frame_probe, never routine_call: routine_call's decltype(auto) return makes a
// failed probe a hard error. The call that follows goes through routine_call.
template <class R, class Tier, class... A>
concept Probes = requires(A&&... a) { frame_probe<R>::template call<Tier>(static_cast<A&&>(a)...); };
template <class R, class Tier, class Ex, class... A>
concept CallsWsLive = Probes<R, Tier, const Ex&, A..., const Workspace&, bool>;
template <class R, class Tier, class Ex, class O, class... A>
concept CallsWsOptsLive = Probes<R, Tier, const Ex&, A..., const Workspace&, O, bool>;
template <class R, class Tier, class Ex, class... A>
concept CallsWs = Probes<R, Tier, const Ex&, A..., const Workspace&>;
template <class R, class Tier, class Ex, class O, class... A>
concept CallsWsGivenOptsLive = Probes<R, Tier, const Ex&, A..., const Workspace&, const O&, bool>;
template <class R, class Tier, class Ex, class O, class... A>
concept CallsWsGivenOpts = Probes<R, Tier, const Ex&, A..., const Workspace&, const O&>;
template <class...> inline constexpr bool no_call = false;

// The form frame_call picks: 1 (ws, live), 2 (ws, options, live), 3 (ws), 0 none; the probe test
// checks it per routine tag against the routines' signatures.
template <class R, class Tier, class T, class Ex, class... A> constexpr int frame_form() {
    if constexpr (CallsWsLive<R, Tier, Ex, A...>) return 1;
    else if constexpr (CallsWsOptsLive<R, Tier, Ex, options_for<R, T>, A...>) return 2;
    else if constexpr (CallsWs<R, Tier, Ex, A...>) return 3;
    else return 0;
}
// With options o given: 1 (ws, o, live), 3 (ws, o), 0 none.
template <class R, class Tier, class Ex, class O, class... A> constexpr int frame_form_given() {
    if constexpr (CallsWsGivenOptsLive<R, Tier, Ex, O, A...>) return 1;
    else if constexpr (CallsWsGivenOpts<R, Tier, Ex, O, A...>) return 3;
    else return 0;
}

// Packed: the tier has dead slots, so a call that cannot pass live is refused, never made.
template <class R, class Tier, class T, bool Packed, class Ex, class... A>
BATCHLAS_DEVICE_INLINE decltype(auto) frame_call(const Ex& ex, const Workspace& ws, bool live, A&&... a) {
    using C = routine_call<R>;
    using O = options_for<R, T>;
    constexpr int form = frame_form<R, Tier, T, Ex, A...>();
    if constexpr (form == 1) return C::template run<Tier>(ex, static_cast<A&&>(a)..., ws, live);
    else if constexpr (form == 2) return C::template run<Tier>(ex, static_cast<A&&>(a)..., ws, O{}, live);
    else if constexpr (form == 3) {
        static_assert(!Packed, "Frame::run: on this packed tier (per_group > 1) the call must pass live, and no call with live matches; "
                               "if the routine takes options before live, pass them: k.run(..., device::options(o))");
        return C::template run<Tier>(ex, static_cast<A&&>(a)..., ws);
    } else
        static_assert(no_call<R, A...>, "Frame::run: no call of this routine takes these operands followed by the workspace (and live); "
                                        "pass every operand the routine takes before ws, in its order (C3), and options as device::options(o)");
}
template <class R, class Tier, bool Packed, class Ex, class O, class... A>
BATCHLAS_DEVICE_INLINE decltype(auto) frame_call_opts(const Ex& ex, const Workspace& ws, bool live, const O& o, A&&... a) {
    using C = routine_call<R>;
    constexpr int form = frame_form_given<R, Tier, Ex, O, A...>();
    if constexpr (form == 1) return C::template run<Tier>(ex, static_cast<A&&>(a)..., ws, o, live);
    else if constexpr (form == 3) {
        static_assert(!Packed, "Frame::run: on this packed tier (per_group > 1) the call must pass live, and no call with live matches");
        return C::template run<Tier>(ex, static_cast<A&&>(a)..., ws, o);
    } else
        static_assert(no_call<R, A...>, "Frame::run: no call of this routine takes these operands, the workspace and these options; "
                                        "a routine whose options come before ws takes them as a plain operand");
}
// The last argument is options(o): move it behind ws.
template <class R, class Tier, bool Packed, class Ex, class Tup, std::size_t... I>
BATCHLAS_DEVICE_INLINE decltype(auto) frame_call_split(const Ex& ex, const Workspace& ws, bool live, Tup&& t, std::index_sequence<I...>) {
    return frame_call_opts<R, Tier, Packed>(ex, ws, live, std::get<sizeof...(I)>(t).value, std::get<I>(static_cast<Tup&&>(t))...);
}
template <class R, class Tier, class T, bool Packed, class Ex, class... A>
BATCHLAS_DEVICE_INLINE decltype(auto) frame_dispatch(const Ex& ex, const Workspace& ws, bool live, A&&... a) {
    if constexpr (!frame_probe<R>::known)
        static_assert(no_call<R>, "Frame::run: no frame_probe for this routine tag; include <batchlas/device/frame_lapack.hh> "
                                  "(LAPACK routines) or <batchlas/device/frame_sparse.hh> (sparse routines)");
    else if constexpr (last_is_options<A...>)
        return frame_call_split<R, Tier, Packed>(ex, ws, live, std::forward_as_tuple(static_cast<A&&>(a)...),
                                                 std::make_index_sequence<sizeof...(A) - 1>{});
    else return frame_call<R, Tier, T, Packed>(ex, ws, live, static_cast<A&&>(a)...);
}

template <class Launch> struct routines_of {
    using type = routine_list<typename Launch::routine_type>;
};
template <class X, class List> inline constexpr bool in_list_v = false;
template <class X, class... R> inline constexpr bool in_list_v<X, routine_list<R...>> = (std::is_same_v<X, R> || ...);
template <class List> struct list_size;
template <class... R> struct list_size<routine_list<R...>> {
    static constexpr std::size_t value = sizeof...(R);
};
template <class List> struct list_front;
template <class F, class... R> struct list_front<routine_list<F, R...>> {
    using type = F;
};
}  // namespace detail

/// @brief Several routines launched in ONE kernel on one tier: the shared nd_range, executor,
/// slot and workspace, and each routine's run.
/// @ingroup api_device_launch
///
/// `launch_set<Tier, T, routine::getrf, routine::getrs<Transpose::NoTrans>>` is the launch of a
/// kernel that calls both. Every routine must run on Tier with the same executor, wg_size, sg_size
/// and per_group (a static_assert says which differs); Tier may be a tier::upto, resolved by the
/// first routine. The routines' calls share one workspace of the largest size (max_size), since
/// each carves its slices from offset 0.
/// @tparam Tier a concrete tier, or a tier::upto that the first routine resolves
/// @tparam T the scalar type
/// @tparam Routines the routine tags, at least one, each once
template <class Tier, class T, class... Routines> struct launch_set {
    static_assert(sizeof...(Routines) >= 1, "launch_set: name at least one routine");
    using first_launch = launch<typename detail::first_of<Routines...>::type, Tier, T>;  ///< The first routine's launch.
    using tier_type = typename first_launch::tier_type;  ///< The concrete tier.
    using scalar_type = T;  ///< The scalar type.
    static_assert((HasTier<Routines, tier_type, T> && ...), "launch_set: a routine of the set does not offer this tier for this scalar type");
    /// @brief The launch of routine R on this set's tier.
    /// @tparam R one of the set's routine tags
    template <class R> using launch_of = launch<R, tier_type, T>;
    using executor = typename first_launch::executor;  ///< The executor type every routine runs on.
    static constexpr int wg_size = first_launch::wg_size;  ///< Work-items per work-group.
    static constexpr int sg_size = first_launch::sg_size;  ///< The sub-group size the kernel must run at.
    static constexpr int per_group = first_launch::per_group;  ///< Matrices (executors) per work-group.
    static constexpr int team_items = first_launch::team_items;  ///< The work-items of one executor.
    static_assert((std::is_same_v<typename launch_of<Routines>::executor, executor> && ...),
                  "launch_set: the routines run on different executors on this tier; launch them in separate kernels");
    static_assert(((launch_of<Routines>::wg_size == wg_size) && ...), "launch_set: the routines' work-group sizes differ on this tier");
    static_assert(((launch_of<Routines>::sg_size == sg_size) && ...), "launch_set: the routines' sub-group sizes differ on this tier");
    static_assert(((launch_of<Routines>::per_group == per_group) && ...), "launch_set: the routines' matrices per work-group differ on this tier");
    /// @brief True when R is one of the set's routines.
    /// @tparam R a routine tag
    template <class R> static constexpr bool contains = (std::is_same_v<R, Routines> || ...);
    using routines = detail::routine_list<Routines...>;  ///< The routine tags.

    /// @brief One matrix's workspace when every routine is sized at the same extents: the
    /// max_size of the routines' buffer_size(extents...).
    /// @tparam E the extent types
    /// @param extents the extents every routine's buffer_size takes
    /// @return the WorkspaceSize of one matrix
    template <class... E>
        requires(!(detail::is_sized_v<E> || ...))
    static constexpr WorkspaceSize buffer_size(E... extents) {
        return max_size(launch_of<Routines>::buffer_size(extents...)...);
    }
    /// @brief One matrix's workspace with each routine sized at its own extents:
    /// `buffer_size(sized<routine::sytrf<L>>(n), sized<routine::sytrs<L>>(n, nrhs))`.
    /// @tparam S sized_routine types; together they must name every routine of the set
    /// @param s one sized routine per routine of the set
    /// @return the max_size of the routines' workspaces
    template <class... S>
        requires(sizeof...(S) > 0 && (detail::is_sized_v<S> && ...))
    static constexpr WorkspaceSize buffer_size(const S&... s) {
        static_assert((contains<typename S::routine> && ...), "launch_set::buffer_size: a sized routine is not in the set");
        static_assert(((detail::in_list_v<Routines, detail::routine_list<typename S::routine...>>) && ...),
                      "launch_set::buffer_size: size every routine of the set, or its workspace may overflow");
        return max_size(std::apply([](auto... e) { return launch_of<typename S::routine>::buffer_size(e...); }, s.extents)...);
    }
    /// @brief The kernel's nd-range for batch matrices, as launch::nd_range.
    /// @param batch the number of matrices
    /// @return the 1-D nd_range
    static sycl::nd_range<1> nd_range(int batch) { return first_launch::nd_range(batch); }
    /// @brief Host: the local buffer of one work-group, as launch::local_workspace.
    /// @param h the command group handler
    /// @param sz the workspace of one matrix (buffer_size)
    /// @return the local accessor to capture in the kernel
    static LocalWorkspace local_workspace(sycl::handler& h, const WorkspaceSize& sz) { return first_launch::local_workspace(h, sz); }
    /// @brief This item's executor.
    /// @param it the kernel's nd_item
    /// @return `executor{it}`
    static BATCHLAS_DEVICE_INLINE executor exec(const sycl::nd_item<1>& it) { return first_launch::exec(it); }
    /// @brief This item's executor within its work-group.
    /// @param it the kernel's nd_item
    /// @return the team index, 0 to per_group - 1
    static BATCHLAS_DEVICE_INLINE int team(const sycl::nd_item<1>& it) { return first_launch::team(it); }
    /// @brief The matrix this item's executor owns.
    /// @param it the kernel's nd_item
    /// @param batch the number of matrices
    /// @return the MatrixSlot
    static BATCHLAS_DEVICE_INLINE MatrixSlot slot(const sycl::nd_item<1>& it, int batch) { return first_launch::slot(it, batch); }
    /// @brief This item's matrix's workspace slices, as launch::workspace.
    /// @param it the kernel's nd_item
    /// @param slm the work-group's local buffer
    /// @param gws the global buffer of batch * `sz.global_bytes` bytes, or nullptr
    /// @param sz the workspace of one matrix (buffer_size)
    /// @return the Workspace of this item's matrix
    static BATCHLAS_DEVICE_INLINE Workspace workspace(const sycl::nd_item<1>& it, const LocalWorkspace& slm, std::byte* gws,
                                                      const WorkspaceSize& sz) {
        return first_launch::workspace(it, slm, gws, sz);
    }
    /// @brief Calls routine R in this tier: `Set::run(routine::getrf{}, ex, A, P, ws, live)` is
    /// `launch_of<routine::getrf>::run(ex, A, P, ws, live)`.
    /// @tparam R one of the set's routine tags
    /// @tparam A the argument types
    /// @param args the routine's runtime arguments, from the executor on (C3)
    /// @return what the routine returns
    template <class R, class... A>
        requires contains<R>
    static BATCHLAS_DEVICE_INLINE decltype(auto) run(R, A&&... args) {
        return routine_call<R>::template run<tier_type>(static_cast<A&&>(args)...);
    }
};

/// @cond
namespace detail {
template <class Tier, class T, class... R> struct routines_of<launch_set<Tier, T, R...>> {
    using type = routine_list<R...>;
};
}  // namespace detail
/// @endcond

/// @brief One work-item's view of its matrix in a launch: the executor, matrix index, dead-slot
/// flag and workspace, and the routine call that supplies them.
/// @ingroup api_device_launch
///
/// A plain aggregate of the values the hand-written frame holds (`it`, `ex`, `s.b`, `s.live`,
/// `ws`); frame() builds it. run calls the launch's routine (or, for a launch_set, the routine
/// named by a leading tag) with `ex` in front and `ws`, default options and `live` behind, as the
/// routine's signature takes them; store_info is the guarded info store.
/// @tparam Launch a launch or launch_set type
template <class Launch> struct Frame {
    using launch_type = Launch;  ///< The launch type.
    using executor = typename Launch::executor;  ///< The executor type.
    using tier_type = typename Launch::tier_type;  ///< The concrete tier.
    using scalar_type = typename Launch::scalar_type;  ///< The scalar type.
    static constexpr bool packed = Launch::per_group > 1;  ///< True when the tier has dead slots.
    sycl::nd_item<1> it;  ///< The kernel's nd_item.
    executor ex;  ///< This item's executor.
    int b;  ///< The matrix index; past the batch on a dead slot.
    bool live;  ///< False on a dead slot: every routine is still called, with live = false.
    Workspace ws;  ///< This matrix's workspace slices.

    /// @brief Calls a routine of the launch on this matrix.
    ///
    /// `k.run(A, P)` is `run<Tier>(ex, A, P, ws, live)`, `(ex, A, P, ws, default options, live)`
    /// or `(ex, A, P, ws)`, whichever the routine takes, chosen at compile time. A trailing
    /// `device::options(o)` passes o after ws. For a launch_set, name the routine first:
    /// `k.run(routine::getrf{}, A, P)`.
    /// @tparam A the argument types
    /// @param a the operands (C3: matrices, vectors, free sizes) without ex, ws and live
    /// @return what the routine returns: its `info`
    template <class... A> BATCHLAS_DEVICE_INLINE decltype(auto) run(A&&... a) const {
        using List = typename detail::routines_of<Launch>::type;
        static_assert(sizeof...(A) > 0, "Frame::run: pass the routine's operands: k.run(A), k.run(A, P), ...");
        if constexpr (detail::first_is_tag<A...>) return run_tagged(static_cast<A&&>(a)...);
        else {
            static_assert(detail::list_size<List>::value == 1,
                          "Frame::run: this frame launches several routines; name the one to call: k.run(routine::getrf{}, A, P)");
            return detail::frame_dispatch<typename detail::list_front<List>::type, tier_type, scalar_type, packed>(ex, ws, live,
                                                                                                                static_cast<A&&>(a)...);
        }
    }
    /// @brief Stores info for this matrix, from the executor's leader and only on a live slot:
    /// `if (live && ex.leader()) out[b] = info`.
    /// @tparam Out a pointer or anything indexable by the matrix index
    /// @tparam V the value type
    /// @param out the batch's info array
    /// @param info the value to store, uniform over the executor
    template <class Out, class V> BATCHLAS_DEVICE_INLINE void store_info(const Out& out, const V& info) const {
        if (live && ex.leader()) out[b] = info;
    }
    /// @brief The slot as launch::slot gives it.
    /// @return `{b, live}`
    BATCHLAS_DEVICE_INLINE MatrixSlot slot() const { return {b, live}; }

private:
    template <class R, class... A> BATCHLAS_DEVICE_INLINE decltype(auto) run_tagged(R, A&&... a) const {
        if constexpr (!detail::in_list_v<R, typename detail::routines_of<Launch>::type>)
            static_assert(detail::no_call<R>, "Frame::run: this routine is not one of the frame's launch");
        else {
            static_assert(sizeof...(A) > 0, "Frame::run: pass the routine's operands after its tag: k.run(routine::getrf{}, A, P)");
            return detail::frame_dispatch<R, tier_type, scalar_type, packed>(ex, ws, live, static_cast<A&&>(a)...);
        }
    }
};

/// @brief This work-item's Frame in a kernel of Launch: executor, slot and workspace in one call.
/// @ingroup api_device_launch
///
/// `const auto k = frame<Launch>(it, batch, slm, gws, sz);` replaces `Launch::exec(it)`,
/// `Launch::slot(it, batch)` and `Launch::workspace(it, slm, gws, sz)`.
/// @tparam Launch a launch or launch_set type
/// @param it the kernel's nd_item
/// @param batch the number of matrices
/// @param slm the work-group's local buffer (Launch::local_workspace)
/// @param gws the global buffer of batch * `sz.global_bytes` bytes (GlobalWorkspace::get), or nullptr
/// @param sz the workspace of one matrix (Launch::buffer_size)
/// @return the Frame of this item's matrix
template <class Launch>
BATCHLAS_DEVICE_INLINE Frame<Launch> frame(const sycl::nd_item<1>& it, int batch, const LocalWorkspace& slm, std::byte* gws, const WorkspaceSize& sz) {
    const MatrixSlot s = Launch::slot(it, batch);
    return {it, Launch::exec(it), s.b, s.live, Launch::workspace(it, slm, gws, sz)};
}

/// @brief What for_each_matrix launched: the tier it chose and its geometry.
/// @ingroup api_device_launch
struct TierRun {
    const char* kind = "";  ///< "Reg", "Cta" or "Blocked".
    int bound = 0;  ///< The tier's N: n_max of Reg and Cta, nb of Blocked.
    int wg_size = 0;  ///< Work-items per work-group.
    int sg_size = 0;  ///< The sub-group size.
    int per_group = 0;  ///< Matrices per work-group.
    WorkspaceSize workspace;  ///< One matrix's workspace.
};

namespace detail {
template <class Body, class Fr> BATCHLAS_DEVICE_INLINE void invoke_body(const Body& body, const Fr& k) {
#if defined(__clang__) && __clang_major__ >= 18
    // A call-site always_inline: the body is inlined into the kernel whatever the SYCL front end
    // takes as the kernel body (docs/guide/device-api.md#device-guide-macros).
    [[clang::always_inline]] body(k);
#else
    body(k);
#endif
}

template <class Set, class Body> void launch_frames(sycl::queue& q, int batch, const WorkspaceSize& sz, const Body& body) {
    const GlobalWorkspace owner(q, sz, batch);
    std::byte* const gws = owner.get();
    q.submit([&](sycl::handler& h) {
         const LocalWorkspace slm = Set::local_workspace(h, sz);
         h.parallel_for(Set::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(Set::sg_size) {
             const Frame<Set> k = device::frame<Set>(it, batch, slm, gws, sz);
             detail::invoke_body(body, k);
         });
     }).wait_and_throw();
}

template <class Tier, class T, class... R> constexpr bool set_compiles() {
    if constexpr (!(HasTier<R, Tier, T> && ...)) return false;
    else {
        using E = typename launch<typename first_of<R...>::type, Tier, T>::executor;
        using L = launch<typename first_of<R...>::type, Tier, T>;
        return ((std::is_same_v<typename launch<R, Tier, T>::executor, E> && launch<R, Tier, T>::wg_size == L::wg_size &&
                 launch<R, Tier, T>::sg_size == L::sg_size && launch<R, Tier, T>::per_group == L::per_group) &&
                ...);
    }
}

template <class T, class Tier, class Body, class... S>
bool try_tier(sycl::queue& q, const DeviceLimits& lim, int batch, int n, const Body& body, TierRun& out, const S&... s) {
    if constexpr (!set_compiles<Tier, T, typename S::routine...>()) return false;
    else {
        using Set = launch_set<Tier, T, typename S::routine...>;
        if (!(tier_fits<typename S::routine, Tier, T>(lim, n) && ...)) return false;
        const WorkspaceSize sz = Set::buffer_size(s...);
        if (sz.local_bytes * static_cast<std::size_t>(Set::per_group) > lim.local_mem_for(Set::wg_size)) return false;
        static_assert(std::is_invocable_v<const Body&, const Frame<Set>&>,
                      "for_each_matrix: the body must take the frame by const reference: [=](const auto& k) { ... }");
        launch_frames<Set>(q, batch, sz, body);
        using Tr = typename Set::tier_type;
        out = {tier::is_reg_v<Tr> ? "Reg" : tier::is_cta_v<Tr> ? "Cta" : "Blocked", tier_bound<Tr>(), Set::wg_size, Set::sg_size, Set::per_group, sz};
        return true;
    }
}

template <class T, class Body, class... Tiers, class... S>
TierRun for_each_in(sycl::queue& q, int batch, int n, const Body& body, tier::list<Tiers...>, const S&... s) {
    static_assert((set_compiles<Tiers, T, typename S::routine...>() || ...),
                  "for_each_matrix: no tier of the list runs every routine on one executor; launch them in separate kernels");
    if (batch < 0) throw batchlas::invalid_argument("for_each_matrix: batch " + std::to_string(batch) + " is negative");
    const DeviceLimits lim = DeviceLimits::of(q.get_device());
    TierRun out;
    bool done = false;
    ((done = done || try_tier<T, Tiers>(q, lim, batch, n, body, out, s...)), ...);
    using R0 = typename first_of<typename S::routine...>::type;
    if (!done) throw batchlas::invalid_argument(std::string(R0::name) + ": no device tier admits n=" + std::to_string(n));
    return out;
}
}  // namespace detail

/// @brief Host: runs body once per work-item of a kernel that applies one routine to each matrix
/// of the batch, on the first tier that admits n, and returns when the kernel has finished.
/// @ingroup api_device_launch
///
/// The whole launch frame: with_tier's choice of tier (the first of List that admits n on q's
/// device; each tier is its own kernel), the workspace sized at `buffer_size(n)` and owned for the
/// launch, and the kernel, whose every work-item calls `body(k)` with its Frame k, dead slots
/// included. The body captures by value and calls only `k.run(...)`, `k.store_info(...)` and
/// device code: `[=](const auto& k) { k.store_info(info, k.run(A(k.b))); }`. Errors the kernel
/// raises are rethrown here (wait_and_throw).
/// @tparam Routine a routine tag from device::routine
/// @tparam T the scalar type
/// @tparam List the tiers to try, in order (default: the routine's tiers_t)
/// @tparam Body a callable taking `const Frame<launch_set<Tier, T, Routine>>&`
/// @param q the queue to run on
/// @param batch the number of matrices
/// @param n the order the tier must admit, and the extent the workspace is sized at
/// @param body the per-item kernel body
/// @return the tier that ran
/// @throws batchlas::invalid_argument `"<name>: no device tier admits n=<n>"` when no tier does
/// @throws batchlas::device_error when the global workspace cannot be allocated
template <class Routine, class T, class List = tiers_t<Routine, T>, class Body>
    requires detail::RoutineTag<Routine>
TierRun for_each_matrix(sycl::queue& q, int batch, int n, const Body& body) {
    return detail::for_each_in<T>(q, batch, n, body, List{}, sized<Routine>(n));
}
/// @brief Host: for_each_matrix with one or more routines in one kernel, each sized at its own
/// extents: `for_each_matrix<T>(q, batch, n, sized<routine::sytrf<L>>(n),
/// sized<routine::sytrs<L>>(n, nrhs), body)`.
/// @ingroup api_device_launch
///
/// The tier is the first of List (default: the first routine's tiers_t) that every routine offers
/// on one executor and geometry, that admits n for each, and whose combined workspace fits. In the
/// body, name the routine: `k.run(routine::sytrf<L>{}, A, P)`.
/// @tparam T the scalar type
/// @tparam List the tiers to try, in order, or void for the first routine's tiers_t
/// @tparam A the sized routines, then the body
/// @param q the queue to run on
/// @param batch the number of matrices
/// @param n the order the tier must admit
/// @param args `sized<Routine>(extents...)` per routine, then the body
/// @return the tier that ran
/// @throws batchlas::invalid_argument `"<name>: no device tier admits n=<n>"` (the first routine's
///         name) when no tier does
/// @throws batchlas::device_error when the global workspace cannot be allocated
template <class T, class List = void, class... A>
    requires(sizeof...(A) >= 2)
TierRun for_each_matrix(sycl::queue& q, int batch, int n, const A&... args) {
    const auto all = std::forward_as_tuple(args...);
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        const auto& body = std::get<sizeof...(I)>(all);
        static_assert((detail::is_sized_v<std::remove_cvref_t<std::tuple_element_t<I, std::tuple<A...>>>> && ...),
                      "for_each_matrix: pass sized<Routine>(extents...) for each routine, then the body");
        using R0 = typename std::remove_cvref_t<std::tuple_element_t<0, std::tuple<A...>>>::routine;
        using L = std::conditional_t<std::is_void_v<List>, tiers_t<R0, T>, List>;
        return detail::for_each_in<T>(q, batch, n, body, L{}, std::get<I>(all)...);
    }(std::make_index_sequence<sizeof...(A) - 1>{});
}

}  // namespace batchlas::device
