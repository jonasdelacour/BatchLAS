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
 *         k.store_info(info, k.run(a[k.b]));  // [=], never [&]: the body is copied to the device
 *     });
 *     device::for_each_matrix<T>(q, batch, n, device::sized<device::routine::geqrf>(m, n), body);
 *
 * The pieces, for a kernel written by hand: `frame<Launch>(it, batch, slm, gws, sz)` gives this
 * item's Frame (`k.ex`, `k.b`, `k.live`, `k.ws`); `k.run(operands...)` calls the routine with
 * `ex` in front and `ws` (with default options where the routine takes them before `live`) and
 * `live` behind, as its signature asks; `k.store_info(out, info)` stores from the leader of a live
 * slot. GlobalWorkspace owns the batch's global workspace and can be reused across launches,
 * launch_set launches several routines on one tier, and max_size (workspace.hh) merges their
 * sizes. Everything in a kernel is inline and compile-time: the frame is the hand-written frame's
 * own values.
 *
 * Sizing: `sized<Routine>(extents...)` takes every extent the routine's `buffer_size` takes
 * (`sized<geqrf>(m, n)`, `sized<sytrs<UL>>(n, nrhs)`); fewer or more is a compile error, so the
 * workspace cannot be sized for a smaller problem by accident. The short form
 * `for_each_matrix<Routine, T>(q, batch, n, body)` compiles only for routines sized by n alone.
 *
 * k.run decides at compile time which of these the routine takes, the first that compiles:
 * `(ex, ops..., ws, live)`, `(ex, ops..., ws, default options, live)`, `(ex, ops..., ws)`; with
 * `device::options(o)` last, `(ex, ops..., ws, o, live)` then `(ex, ops..., ws, o)`. It asks
 * frame_probe<Routine>, a declaration-only copy of the routine's routine_call with a trailing
 * `decltype` return, and then calls through routine_call. `<batchlas/device/frame_lapack.hh>` and
 * `<batchlas/device/frame_sparse.hh>` hold the probes; this header includes no routine.
 */

#include <algorithm>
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
#include <batchlas/device/diagnose.hh>
#include <batchlas/device/launch.hh>
#include <batchlas/device/tier.hh>
#include <batchlas/device/workspace.hh>
#include <batchlas/error.hh>

namespace batchlas::device {

/// @brief The workspace that serves every one of several calls made in sequence on one matrix:
/// the member-wise maximum of their sizes (host and device).
/// @ingroup api_device_launch
///
/// Each routine carves its slices from offset 0 of the matrix's workspace, so routines called one
/// after another share one workspace of `max_size(sizes...)`:
/// `max_size(Sytrf::buffer_size(n), Sytrs::buffer_size(n, nrhs))`.
/// @tparam S WorkspaceSize, once per further size
/// @param first a call's workspace
/// @param rest the other calls' workspaces
/// @return the largest local_bytes, global_bytes and align of all of them
template <class... S>
    requires(std::is_same_v<S, WorkspaceSize> && ...)
constexpr WorkspaceSize max_size(const WorkspaceSize& first, const S&... rest) {
    WorkspaceSize m = first;
    ((m = {rest.local_bytes > m.local_bytes ? rest.local_bytes : m.local_bytes,
           rest.global_bytes > m.global_bytes ? rest.global_bytes : m.global_bytes, rest.align > m.align ? rest.align : m.align}),
     ...);
    return m;
}

/// @brief Host: owns a batch's global workspace in device USM, at least `sz.global_bytes * batch`
/// bytes, and can be reused across launches.
/// @ingroup api_device_launch
///
/// `get()` is the pointer a kernel captures (nullptr while nothing is needed). reserve grows the
/// buffer on demand and never shrinks it, so one owner serves launches of different sizes. The
/// owner tracks the last launch recorded on it (for_each_matrix records its own; a hand-written
/// `q.submit` calls `depend(h)` and `record(e)`): the next launch depends on it, and reserve and
/// the destructor wait for it before freeing. Not copyable, movable (a moved-from owner holds
/// nothing).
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
    GlobalWorkspace(const sycl::queue& q, const WorkspaceSize& sz, int batch) { reserve(q, sz, batch); }
    GlobalWorkspace(const GlobalWorkspace&) = delete;
    GlobalWorkspace& operator=(const GlobalWorkspace&) = delete;
    /// @brief Takes o's buffer and last launch; o then holds nothing.
    /// @param o the owner to move from
    GlobalWorkspace(GlobalWorkspace&& o) noexcept
        : p_(std::exchange(o.p_, nullptr)), bytes_(std::exchange(o.bytes_, 0)), ctx_(std::move(o.ctx_)), last_(std::move(o.last_)) {
        o.ctx_.reset();
        o.last_.reset();
    }
    /// @brief Frees this buffer (after its last launch), then takes o's; o then holds nothing.
    /// @param o the owner to move from
    /// @return this owner
    GlobalWorkspace& operator=(GlobalWorkspace&& o) noexcept {
        if (this != &o) {
            release();
            p_ = std::exchange(o.p_, nullptr);
            bytes_ = std::exchange(o.bytes_, 0);
            ctx_ = std::move(o.ctx_);
            last_ = std::move(o.last_);
            o.ctx_.reset();
            o.last_.reset();
        }
        return *this;
    }
    /// @brief Waits for the last recorded launch, then frees the buffer.
    ~GlobalWorkspace() { release(); }
    /// @brief Makes the buffer hold at least `sz.global_bytes * batch` bytes on q's context:
    /// nothing when it already does, else waits for the last launch, frees and allocates.
    /// @param q the queue whose device and context hold the buffer
    /// @param sz the workspace of one matrix
    /// @param batch the number of matrices
    /// @throws batchlas::invalid_argument for a negative batch
    /// @throws batchlas::device_error when the allocation fails
    void reserve(const sycl::queue& q, const WorkspaceSize& sz, int batch) {
        if (batch < 0) throw batchlas::invalid_argument("global_workspace: batch " + std::to_string(batch) + " is negative");
        const std::size_t need = sz.global_bytes * static_cast<std::size_t>(batch);
        if (need == 0 || (need <= bytes_ && ctx_ && *ctx_ == q.get_context())) return;
        release();
        p_ = sycl::malloc_device<std::byte>(need, q);
        if (!p_) throw batchlas::device_error("global_workspace: sycl::malloc_device of " + std::to_string(need) + " bytes failed");
        bytes_ = need;
        ctx_.emplace(q.get_context());
    }
    /// @brief In a command group: makes it run after the last recorded launch.
    /// @param h the command group handler
    void depend(sycl::handler& h) const {
        if (last_) h.depends_on(*last_);
    }
    /// @brief Records e as the last launch that uses the buffer.
    /// @param e the launch's event
    void record(const sycl::event& e) { last_ = e; }
    /// @brief Waits for the last recorded launch.
    void wait() const {
        if (!last_) return;
        sycl::event e = *last_;  // sycl::event::wait is not const in every implementation
        e.wait();
    }
    /// @brief The buffer a kernel captures: launch::workspace's `gws`.
    /// @return the device pointer, or nullptr when no global workspace is held
    std::byte* get() const noexcept { return p_; }
    /// @brief The buffer's size.
    /// @return its size in bytes, at least the last reserve's `sz.global_bytes * batch`
    std::size_t bytes() const noexcept { return bytes_; }

private:
    void release() noexcept {
        try {
            wait();
        } catch (...) {  // a failed launch is the queue's to report; the buffer is freed regardless
        }
        last_.reset();
        if (p_) sycl::free(p_, *ctx_);
        p_ = nullptr;
        bytes_ = 0;
    }
    std::byte* p_ = nullptr;
    std::size_t bytes_ = 0;
    std::optional<sycl::context> ctx_;
    std::optional<sycl::event> last_;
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
/// @brief Names a routine and every extent its workspace is sized at:
/// `sized<routine::sytrs<Uplo::Lower>>(n, nrhs)`, `sized<routine::geqrf>(m, n)`.
/// @ingroup api_device_launch
///
/// Pass the full list the routine's `buffer_size` takes on its widest tier; a shorter list (which
/// a default argument such as sytrs' `nrhs = 1` would accept) or a longer one is a compile error
/// naming the routine and the counts. getrs and gesv may take n alone: their nrhs does not enter
/// the workspace (frame_probe's `sizing_extents`). A tier whose buffer_size takes fewer extents
/// is sized at the leading ones.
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
/// `template <class T> using options`; one whose trailing extents are documented not to enter its
/// workspace (getrs, gesv) declares `static constexpr int sizing_extents`, the count sized<> may
/// stop at. The primary template has `known = false`, and Frame::run refuses such a tag.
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
// Failed static_asserts print these with their arguments: the routine tag, the operand count and
// the operand types the call received.
template <class R, int Operands, class... A> struct operands_match_a_call : std::false_type {};
template <class R, bool Packed, int Operands, class... A> struct operands_match_a_live_call : std::bool_constant<!Packed> {};

// Operand shapes, checked before the routine is instantiated (its templates are unconstrained, so
// a misplaced operand would otherwise fail deep inside it): M matrix, V vector, S anything else.
// frame_probe<R>::operands lists the routine's, X for any, '|' between overloads.
template <char... C> struct shapes {};
template <class X> constexpr char shape_of() {
    using U = std::remove_cvref_t<X>;
    if constexpr (requires(const U& m) { m.rows(); m.cols(); m(0, 0); }) return 'M';
    else if constexpr (requires(const U& v) { v.size(); v(0); }) return 'V';
    else return 'S';
}
template <class R, class... A> constexpr bool operands_fit() {
    if constexpr (!requires { frame_probe<R>::operands; }) return true;
    else {
        constexpr char got[] = {shape_of<A>()..., '\0'};
        for (const char* p = frame_probe<R>::operands;; ++p) {
            std::size_t i = 0;
            bool ok = true;
            for (; *p && *p != '|'; ++p, ++i) ok = ok && i < sizeof...(A) && (*p == 'X' || *p == got[i]);
            if (ok && i == sizeof...(A)) return true;
            if (!*p) return false;
        }
    }
}
template <class R, std::size_t... I> auto expected_shapes(std::index_sequence<I...>) -> shapes<frame_probe<R>::operands[I]...>;
template <class R> auto expected_shapes_of() {
    if constexpr (requires { frame_probe<R>::operands; })
        return decltype(expected_shapes<R>(std::make_index_sequence<sizeof(frame_probe<R>::operands) - 1>{})){};
    else return shapes<>{};
}
template <class R, class Takes, class Passed, class... A> struct operands_have_the_routines_shapes : std::false_type {};
template <class R, class... A> constexpr bool check_shapes() {
    static_assert(operands_have_the_routines_shapes<R, decltype(expected_shapes_of<R>()), shapes<shape_of<A>()...>, A...>::value,
                  "Frame::run: operands missing or out of order? operands_have_the_routines_shapes<Routine, shapes it takes, shapes "
                  "passed, operand types...> (M matrix, V vector, S scalar or int, X any, '|' between overloads): pass the "
                  "routine's operands before ws, in its order (C3), and options as device::options(o)");
    return false;
}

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
    if constexpr (!operands_fit<R, A...>()) return int(check_shapes<R, A...>());  // the static_assert, and no call
    else if constexpr (form == 1) return C::template run<Tier>(ex, static_cast<A&&>(a)..., ws, live);
    else if constexpr (form == 2) return C::template run<Tier>(ex, static_cast<A&&>(a)..., ws, O{}, live);
    else if constexpr (form == 3) {
        static_assert(operands_match_a_live_call<R, Packed, sizeof...(A), A...>::value,
                      "Frame::run: operands missing or out of order? On this packed tier (per_group > 1) the call must pass live, and "
                      "no call with live takes these operands; pass the routine's operands before ws in its order (C3), and "
                      "options that precede live as device::options(o)");
        return C::template run<Tier>(ex, static_cast<A&&>(a)..., ws);
    } else {
        static_assert(operands_match_a_call<R, sizeof...(A), A...>::value,
                      "Frame::run: operands missing or out of order? No call of this routine takes these operands followed by "
                      "the workspace (and live); pass every operand the routine takes before ws, in its order (C3), and options "
                      "as device::options(o)");
        return 0;
    }
}
template <class R, class Tier, bool Packed, class Ex, class O, class... A>
BATCHLAS_DEVICE_INLINE decltype(auto) frame_call_opts(const Ex& ex, const Workspace& ws, bool live, const O& o, A&&... a) {
    using C = routine_call<R>;
    constexpr int form = frame_form_given<R, Tier, Ex, O, A...>();
    if constexpr (!operands_fit<R, A...>()) return int(check_shapes<R, A...>());
    else if constexpr (form == 1) return C::template run<Tier>(ex, static_cast<A&&>(a)..., ws, o, live);
    else if constexpr (form == 3) {
        static_assert(operands_match_a_live_call<R, Packed, sizeof...(A), A..., options_arg<O>>::value,
                      "Frame::run: operands missing or out of order? On this packed tier (per_group > 1) the call must pass live, and "
                      "no call with these options and live takes these operands");
        return C::template run<Tier>(ex, static_cast<A&&>(a)..., ws, o);
    } else {
        static_assert(operands_match_a_call<R, sizeof...(A), A..., options_arg<O>>::value,
                      "Frame::run: operands missing or out of order, or options this routine does not take? No call takes these "
                      "operands, the workspace and these options; a routine whose options come before ws takes them as a plain operand");
        return 0;
    }
}
// The last argument is options(o): move it behind ws. The operands before it are collected one at
// a time in Done (no std::tuple, whose functions are not always_inline), so the call inlines in
// the same order as a hand-written one.
template <class R, class Tier, bool Packed, class Ex, class... Done> struct frame_call_split {
    template <class F, class... Rest>
    static BATCHLAS_DEVICE_INLINE decltype(auto) run(const Ex& ex, const Workspace& ws, bool live, Done&&... done, F&& f, Rest&&... rest) {
        if constexpr (sizeof...(Rest) == 0) return frame_call_opts<R, Tier, Packed>(ex, ws, live, f.value, static_cast<Done&&>(done)...);
        else
            return frame_call_split<R, Tier, Packed, Ex, Done..., F>::run(ex, ws, live, static_cast<Done&&>(done)..., static_cast<F&&>(f),
                                                                           static_cast<Rest&&>(rest)...);
    }
};
template <class R, class Tier, class T, bool Packed, class Ex, class... A>
BATCHLAS_DEVICE_INLINE decltype(auto) frame_dispatch(const Ex& ex, const Workspace& ws, bool live, A&&... a) {
    if constexpr (!frame_probe<R>::known) {
        static_assert(no_call<R>, "Frame::run: no frame_probe for this routine tag; include <batchlas/device/frame_lapack.hh> "
                                  "(LAPACK routines) or <batchlas/device/frame_sparse.hh> (sparse routines)");
        return 0;
    } else if constexpr (last_is_options<A...>)
        return frame_call_split<R, Tier, Packed, Ex>::run(ex, ws, live, static_cast<A&&>(a)...);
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

// ---- extents: how many ints a tier's buffer_size takes, and the routine's full list ------------
template <class I, class Seq> struct sizes_with_seq : std::false_type {};
template <class I, std::size_t... J>
    requires requires { I::buffer_size(((void)J, 0)...); }
struct sizes_with_seq<I, std::index_sequence<J...>> : std::true_type {};
template <class I, int K> inline constexpr bool sizes_with_v = sizes_with_seq<I, std::make_index_sequence<K>>::value;
inline constexpr int any_extents = 1 << 20;  // a buffer_size taking any number of extents
template <class I> constexpr int tier_extents() {
    if constexpr (sizes_with_v<I, 7>) return any_extents;
    else return sizes_with_v<I, 4> ? 4 : sizes_with_v<I, 3> ? 3 : sizes_with_v<I, 2> ? 2 : sizes_with_v<I, 1> ? 1 : 0;
}
template <class R, class T, class Fallback> auto routine_tiers() {
    if constexpr (requires { typename tiers_t<R, T>; }) return tiers_t<R, T>{};
    else return Fallback{};
}
template <class R, class T, class... Tr> constexpr int most_extents(tier::list<Tr...>) {
    int most = -1;
    ((most = tier_extents<tier_info<R, typename launch<R, Tr, T>::tier_type, T>>() == any_extents
                 ? most
                 : std::max(most, tier_extents<tier_info<R, typename launch<R, Tr, T>::tier_type, T>>())),
     ...);
    return most < 0 ? any_extents : most;
}
// The most extents R's buffer_size takes on any of its tiers (tiers_t, else Fallback), and the
// fewest sized<> may pass: the same, or frame_probe's sizing_extents.
template <class R, class T, class Fallback> constexpr int extents_most() { return most_extents<R, T>(decltype(routine_tiers<R, T, Fallback>()){}); }
template <class R, class T, class Fallback> constexpr int extents_fewest() {
    if constexpr (requires { frame_probe<R>::sizing_extents; }) return frame_probe<R>::sizing_extents;
    else return extents_most<R, T, Fallback>() == any_extents ? 0 : extents_most<R, T, Fallback>();
}
template <class R, int Given, int Fewest, int Most> struct sized_with_every_extent : std::bool_constant<Given >= Fewest && Given <= Most> {};
template <class R, class T, class Fallback, int Given> constexpr bool check_extents() {
    static_assert(sized_with_every_extent<R, Given, extents_fewest<R, T, Fallback>(), extents_most<R, T, Fallback>()>::value,
                  "sized<Routine>(extents...): pass every extent the routine's buffer_size takes, no fewer and no more "
                  "(sized_with_every_extent<Routine, given, fewest, most>): sized<geqrf>(m, n), sized<sytrs<UL>>(n, nrhs), "
                  "sized<gesvd<JU, JVT>>(m, n)");
    return true;
}
// One routine's workspace on Tier from the full extent list: a tier whose buffer_size takes
// fewer extents is sized at the leading ones.
template <class R, class Tier, class T, class... E> constexpr WorkspaceSize size_on(const std::tuple<E...>& e) {
    using I = tier_info<R, Tier, T>;
    constexpr int k = tier_extents<I>();
    constexpr std::size_t use = (k == any_extents || k >= static_cast<int>(sizeof...(E))) ? sizeof...(E) : static_cast<std::size_t>(k);
    return [&]<std::size_t... J>(std::index_sequence<J...>) { return I::buffer_size(std::get<J>(e)...); }(std::make_index_sequence<use>{});
}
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
    ///
    /// Each routine must take exactly this extent list (as sized<> checks it); routines sized at
    /// different extents take buffer_size(sized<R>(...)...).
    /// @tparam E the extent types
    /// @param extents the extents every routine's buffer_size takes
    /// @return the WorkspaceSize of one matrix
    template <class... E>
        requires(!(detail::is_sized_v<E> || ...))
    static constexpr WorkspaceSize buffer_size(E... extents) {
        static_assert((detail::check_extents<Routines, T, tier::list<tier_type>, static_cast<int>(sizeof...(E))>() && ...));
        return max_size(detail::size_on<Routines, tier_type, T>(std::tuple<E...>(extents...))...);
    }
    /// @brief One matrix's workspace with each routine sized at its own extents:
    /// `buffer_size(sized<routine::sytrf<L>>(n), sized<routine::sytrs<L>>(n, nrhs))`.
    /// @tparam S sized_routine types; together they must name every routine of the set
    /// @param s one sized routine per routine of the set, each with its full extent list
    /// @return the max_size of the routines' workspaces
    template <class... S>
        requires(sizeof...(S) > 0 && (detail::is_sized_v<S> && ...))
    static constexpr WorkspaceSize buffer_size(const S&... s) {
        static_assert((contains<typename S::routine> && ...), "launch_set::buffer_size: a sized routine is not in the set");
        static_assert(((detail::in_list_v<Routines, detail::routine_list<typename S::routine...>>) && ...),
                      "launch_set::buffer_size: size every routine of the set, or its workspace may overflow");
        static_assert(
            (detail::check_extents<typename S::routine, T, tier::list<tier_type>, static_cast<int>(std::tuple_size_v<decltype(s.extents)>)>() &&
             ...));
        return max_size(detail::size_on<typename S::routine, tier_type, T>(s.extents)...);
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
///
/// Dead slots: on a packed tier (`packed`, per_group > 1) the last work-group's surplus executors
/// have `live == false` and `b` past the batch. Every item calls every routine, so never branch on
/// `k.live` or on a per-matrix value around `k.run` on a packed tier (the executor's work-group
/// barriers would deadlock); write per-matrix results only through `k.store_info` or under
/// `if (k.live)`. A routine without live compiles only on unpacked tiers, where a branch on its
/// result is uniform over the work-group.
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
    /// `k.run(routine::getrf{}, A, P)`. Call it on every item, dead slots included.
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
            return dispatch<typename detail::list_front<List>::type>(static_cast<A&&>(a)...);
        }
    }
    /// @brief Stores info for this matrix, from the executor's leader and only on a live slot:
    /// `if (live && ex.leader()) out[b] = info`.
    /// @tparam Out a pointer or anything indexable by the matrix index
    /// @tparam V the value type
    /// @param out the batch's info array
    /// @param info the value to store, uniform over the executor
    template <class Out, class V> BATCHLAS_DEVICE_INLINE void store_info(const Out& out, const V& info) const {
        if constexpr (!requires { out[b] = info; })
            static_assert(detail::no_call<Out>, "Frame::store_info: out[k.b] = info must compile: pass the int* (UsmBatchVec<int>::data()), "
                                                "not a BatchVec view, whose [b] is a vector");
        else if (live && ex.leader()) out[b] = info;
    }
    /// @brief The slot as launch::slot gives it.
    /// @return `{b, live}`
    BATCHLAS_DEVICE_INLINE MatrixSlot slot() const { return {b, live}; }

private:
    template <class R, class... A> BATCHLAS_DEVICE_INLINE decltype(auto) run_tagged(R, A&&... a) const {
        if constexpr (!detail::in_list_v<R, typename detail::routines_of<Launch>::type>) {
            static_assert(detail::no_call<R>, "Frame::run: this routine is not one of the frame's launch");
            return 0;
        } else {
            static_assert(sizeof...(A) > 0, "Frame::run: pass the routine's operands after its tag: k.run(routine::getrf{}, A, P)");
            return dispatch<R>(static_cast<A&&>(a)...);
        }
    }
    // The routine gets copies of ex and ws: one that takes them by reference and is not inlined
    // then holds these, not the frame, so the frame stays out of memory and b and live stay in
    // registers, as in the hand-written frame (the copies are empty or a few pointers).
    template <class R, class... A> BATCHLAS_DEVICE_INLINE decltype(auto) dispatch(A&&... a) const {
        const executor e = ex;
        const Workspace w = ws;
        return detail::frame_dispatch<R, tier_type, scalar_type, packed>(e, w, live, static_cast<A&&>(a)...);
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

/// @brief What for_each_matrix launched: the tier it chose, its geometry and the launch's event.
/// @ingroup api_device_launch
struct TierRun {
    const char* tier = "";  ///< tier_name of the tier, e.g. "Reg<8>", "Blocked<32>".
    const char* kind = "";  ///< tier_kind of the tier: "Reg", "Cta" or "Blocked".
    int bound = 0;  ///< The tier's N: n_max of Reg and Cta, nb of Blocked.
    int wg_size = 0;  ///< Work-items per work-group.
    int sg_size = 0;  ///< The sub-group size.
    int per_group = 0;  ///< Matrices per work-group.
    WorkspaceSize workspace;  ///< One matrix's workspace.
    mutable sycl::event event;  ///< The kernel's event: complete on return unless a GlobalWorkspace was passed (mutable: wait is not const everywhere).
};

namespace detail {
template <class Tier> constexpr int tier_bound() {
    if constexpr (tier::is_blocked_v<Tier>) return Tier::nb;
    else return Tier::n_max;
}
template <class Set, class Body>
sycl::event launch_frames(sycl::queue& q, GlobalWorkspace& owner, int batch, const WorkspaceSize& sz, const Body& body) {
    owner.reserve(q, sz, batch);
    std::byte* const gws = owner.get();
    const sycl::event e = q.submit([&](sycl::handler& h) {
        owner.depend(h);
        const LocalWorkspace slm = Set::local_workspace(h, sz);
        // The kernel lambda is always_inline and calls the body under a call-site always_inline:
        // both are inlined into the entry whichever one the SYCL front end takes as the kernel
        // body (docs/guide/device-api.md#device-guide-macros), with clang < 18 too.
        h.parallel_for(Set::nd_range(batch), [=](sycl::nd_item<1> it) BATCHLAS_DEVICE_BODY BATCHLAS_REQD_SG_SIZE(Set::sg_size) {
            const Frame<Set> k = device::frame<Set>(it, batch, slm, gws, sz);
#if defined(__clang__) && __clang_major__ >= 18
            [[clang::always_inline]] body(k);
#else
            body(k);
#endif
        });
    });
    owner.record(e);
    return e;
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
// with_tier's admission without its buffer_size(n) filter: for_each_matrix checks the local
// memory of the real extents instead.
template <class R, class Tier, class T> bool tier_admits(const DeviceLimits& lim, int n) {
    using I = tier_info<R, Tier, T>;
    if (!bound_admits<Tier>(n) || !I::admits(n)) return false;
    if (std::is_same_v<real_t<T>, double> && !lim.fp64) return false;
    if (static_cast<std::size_t>(I::wg_size) > lim.max_work_group_size) return false;
    for (std::size_t s : lim.sub_group_sizes)
        if (s == static_cast<std::size_t>(I::sg_size)) return true;
    return false;
}

template <class T, class Tier, class Body, class... S>
bool try_tier(sycl::queue& q, GlobalWorkspace& owner, const DeviceLimits& lim, int batch, int n, const Body& body, TierRun& out, const S&... s) {
    if constexpr (!set_compiles<Tier, T, typename S::routine...>()) return false;
    else {
        using Set = launch_set<Tier, T, typename S::routine...>;
        using Tr = typename Set::tier_type;
        if (!(tier_admits<typename S::routine, Tr, T>(lim, n) && ...)) return false;
        const WorkspaceSize sz = Set::buffer_size(s...);
        if (sz.local_bytes * static_cast<std::size_t>(Set::per_group) > lim.local_mem_for(Set::wg_size)) return false;
        if constexpr (!std::is_invocable_v<const Body&, const Frame<Set>&>) {
            static_assert(std::is_invocable_v<const Body&, const Frame<Set>&>,
                          "for_each_matrix: the body must be callable as body(k) on a const body with a const Frame k: "
                          "[=](const auto& k) { ... }, not mutable");
            return false;
        } else {
            const sycl::event e = launch_frames<Set>(q, owner, batch, sz, body);
            out = {tier_name<Tr>(), tier_kind<Tr>(), tier_bound<Tr>(), Set::wg_size, Set::sg_size, Set::per_group, sz, e};
            return true;
        }
    }
}

// The tiers of List that every routine lists in its tiers_t, in List's order.
template <class... L> struct tier_concat {
    using type = tier::list<>;
};
template <class... A> struct tier_concat<tier::list<A...>> {
    using type = tier::list<A...>;
};
template <class... A, class... B, class... L> struct tier_concat<tier::list<A...>, tier::list<B...>, L...> {
    using type = typename tier_concat<tier::list<A..., B...>, L...>::type;
};
template <class Tier, class List> inline constexpr bool tier_in_v = false;
template <class Tier, class... Ts> inline constexpr bool tier_in_v<Tier, tier::list<Ts...>> = (std::is_same_v<Tier, Ts> || ...);
template <class T, class Tier, class All, class... R>
inline constexpr bool listed_by_all_v = (tier_in_v<Tier, decltype(routine_tiers<R, T, All>())> && ...);
template <class T, class List, class... R> struct common_tiers;
template <class T, class... Ts, class... R> struct common_tiers<T, tier::list<Ts...>, R...> {
    using all = tier::list<Ts...>;
    using type = typename tier_concat<std::conditional_t<listed_by_all_v<T, Ts, all, R...>, tier::list<Ts>, tier::list<>>...>::type;
};
template <class List> inline constexpr bool tiers_empty_v = true;
template <class F, class... Ts> inline constexpr bool tiers_empty_v<tier::list<F, Ts...>> = false;
template <class T, class List, class... R> struct multi_tiers {
    using base = std::conditional_t<std::is_void_v<List>, tiers_t<typename first_of<R...>::type, T>, List>;
    using type = typename common_tiers<T, base, R...>::type;
    // With no List, each routine's own order of the common tiers must agree, or the choice would
    // depend on the order the routines are passed in.
    static constexpr bool one_order = !std::is_void_v<List> || (std::is_same_v<typename common_tiers<T, decltype(routine_tiers<R, T, base>()), R...>::type, type> && ...);
};

template <class T, class Body, class... Tiers, class... S>
TierRun for_each_in(sycl::queue& q, GlobalWorkspace& owner, int batch, int n, const Body& body, tier::list<Tiers...>, const S&... s) {
    static_assert(sycl::is_device_copyable_v<Body>,
                  "for_each_matrix: capture by value [=]: views and pointers, not owners or containers (the body is copied to the device)");
    static_assert((check_extents<typename S::routine, T, tier::list<Tiers...>, static_cast<int>(std::tuple_size_v<decltype(s.extents)>)>() && ...));
    static_assert((set_compiles<Tiers, T, typename S::routine...>() || ...),
                  "for_each_matrix: no tier that every routine lists runs them all on one executor and geometry; launch them in separate kernels");
    if (batch < 0) throw batchlas::invalid_argument("for_each_matrix: batch " + std::to_string(batch) + " is negative");
    const DeviceLimits lim = DeviceLimits::of(q.get_device());
    TierRun out;
    bool done = false;
    ((done = done || try_tier<T, Tiers>(q, owner, lim, batch, n, body, out, s...)), ...);
    if (!done) {
        std::string names;
        ((names += (names.empty() ? "" : "+") + std::string(S::routine::name)), ...);
        const std::string hint = "; device::explain_tier<Routine, T>(device, n) lists each tier's reason";
        if (std::is_same_v<real_t<T>, double> && !lim.fp64)
            throw batchlas::unsupported(names + ": a double or complex<double> scalar needs fp64, which the device lacks" + hint);
        throw batchlas::invalid_argument(names + ": no device tier admits n=" + std::to_string(n) + " on this device" + hint);
    }
    return out;
}

template <class T, class List, class Body, class... S>
TierRun for_each_sized(sycl::queue& q, GlobalWorkspace& owner, int batch, int n, const Body& body, const S&... s) {
    using M = multi_tiers<T, List, typename S::routine...>;
    static_assert(!tiers_empty_v<typename M::type>,
                  "for_each_matrix: these routines list no tier in common (each routine's tiers_t, filtered by the List given); "
                  "launch them in separate kernels");
    static_assert(M::one_order, "for_each_matrix: the routines list their common tiers in different orders; pass the order to try: "
                                "for_each_matrix<T, tier::list<...>>(...)");
    if constexpr (tiers_empty_v<typename M::type> || !M::one_order) return TierRun{};  // the static_assert above reports it
    else return for_each_in<T>(q, owner, batch, n, body, typename M::type{}, s...);
}

template <class T, class List, class... A, std::size_t... I>
TierRun for_each_split(sycl::queue& q, GlobalWorkspace& owner, int batch, int n, const std::tuple<const A&...>& all, std::index_sequence<I...>) {
    using Last = std::remove_cvref_t<std::tuple_element_t<sizeof...(I), std::tuple<A...>>>;
    constexpr bool all_sized = (is_sized_v<std::remove_cvref_t<std::tuple_element_t<I, std::tuple<A...>>>> && ...);
    static_assert(!is_sized_v<Last>, "for_each_matrix: the body is missing: pass sized<Routine>(extents...) for each routine, then "
                                     "[=](const auto& k) { ... }");
    static_assert(is_sized_v<Last> || all_sized, "for_each_matrix: pass sized<Routine>(extents...) for each routine, then the body");
    if constexpr (is_sized_v<Last> || !all_sized) return TierRun{};  // reported above
    else return for_each_sized<T, List>(q, owner, batch, n, std::get<sizeof...(I)>(all), std::get<I>(all)...);
}

template <class R, class T, class List> constexpr bool sized_by_n_alone() {
    static_assert(sized_with_every_extent<R, 1, extents_fewest<R, T, List>(), any_extents>::value,
                  "for_each_matrix<Routine, T>(q, batch, n, body) sizes the workspace at n alone, and this routine's buffer_size "
                  "takes more extents: use for_each_matrix<T>(q, batch, n, sized<Routine>(extents...), body)");
    return true;
}
}  // namespace detail

/// @brief Host: runs body once per work-item of a kernel that applies one routine to each matrix
/// of the batch, on the first tier that admits n, and returns when the kernel has finished.
/// @ingroup api_device_launch
///
/// The whole launch frame: with_tier's choice of tier (the first of List that admits n on q's
/// device; each tier is its own kernel), the workspace sized at `buffer_size(n)` and owned for the
/// launch, and the kernel, whose every work-item calls `body(k)` with its Frame k, dead slots
/// included. Only for routines whose buffer_size takes n alone; any other is a compile error that
/// points to the sized<> form. Errors the kernel raises are rethrown here (wait_and_throw).
///
/// The body: `[=](const auto& k) { k.store_info(info, k.run(a[k.b])); }`. Capture by value [=],
/// never [&] (a reference to a host local is not valid on the device; a [&] body is not detected
/// at compile time): views and pointers, not owners or containers (a static_assert refuses a body
/// that is not device-copyable). Dead slots: every item calls every routine; never branch on
/// `k.live` or on a per-matrix value around `k.run` on a packed tier, and write per-matrix results
/// only through `k.store_info` or under `if (k.live)` (Frame). DPC++/CUDA passes any captured
/// aggregate (the body, a batch view) as one by-value parameter, so a kernel's SASS can differ by a
/// few instructions from one capturing scalars (potrf Reg<8>: +3); the guide's cost section has the cases.
/// @tparam Routine a routine tag from device::routine
/// @tparam T the scalar type
/// @tparam List the tiers to try, in order (default: the routine's tiers_t)
/// @tparam Body a callable taking `const Frame<launch_set<Tier, T, Routine>>&`
/// @param q the queue to run on
/// @param batch the number of matrices
/// @param n the order the tier must admit, and the extent the workspace is sized at
/// @param body the per-item kernel body
/// @return the tier that ran
/// @throws batchlas::invalid_argument `"<name>: no device tier admits n=<n> ..."` when no tier does
/// @throws batchlas::unsupported when T needs fp64 and the device lacks it
/// @throws batchlas::device_error when the global workspace cannot be allocated
template <class Routine, class T, class List = tiers_t<Routine, T>, class Body>
    requires detail::RoutineTag<Routine>
TierRun for_each_matrix(sycl::queue& q, int batch, int n, const Body& body) {
    static_assert(detail::sized_by_n_alone<Routine, T, List>());
    GlobalWorkspace owner;
    TierRun r = detail::for_each_in<T>(q, owner, batch, n, body, List{}, sized<Routine>(n));
    r.event.wait_and_throw();
    return r;
}
/// @brief Host: for_each_matrix with a caller-owned GlobalWorkspace, which it grows on demand
/// and reuses; returns without waiting.
/// @ingroup api_device_launch
///
/// The launch depends on the workspace's last recorded launch and is recorded on it, so reuse is
/// safe on any queue. Lifetime: keep the operands alive until `TierRun::event` completes (the
/// workspace's destructor and reserve wait for it); kernel errors reach the queue's async handler
/// or `event.wait_and_throw()`.
/// @tparam Routine a routine tag from device::routine
/// @tparam T the scalar type
/// @tparam List the tiers to try, in order (default: the routine's tiers_t)
/// @tparam Body a callable taking `const Frame<launch_set<Tier, T, Routine>>&`
/// @param q the queue to run on
/// @param ws the global workspace to grow and reuse
/// @param batch the number of matrices
/// @param n the order the tier must admit, and the extent the workspace is sized at
/// @param body the per-item kernel body, [=] as for the blocking form
/// @return the tier that ran, with the kernel's event
/// @throws batchlas::invalid_argument when no tier admits n
/// @throws batchlas::unsupported when T needs fp64 and the device lacks it
/// @throws batchlas::device_error when the global workspace cannot be allocated
template <class Routine, class T, class List = tiers_t<Routine, T>, class Body>
    requires detail::RoutineTag<Routine>
TierRun for_each_matrix(sycl::queue& q, GlobalWorkspace& ws, int batch, int n, const Body& body) {
    static_assert(detail::sized_by_n_alone<Routine, T, List>());
    return detail::for_each_in<T>(q, ws, batch, n, body, List{}, sized<Routine>(n));
}
/// @brief Host: for_each_matrix with one or more routines in one kernel, each sized at its own
/// full extent list: `for_each_matrix<T>(q, batch, n, sized<routine::sytrf<L>>(n),
/// sized<routine::sytrs<L>>(n, nrhs), body)`.
/// @ingroup api_device_launch
///
/// The tiers tried are those that every routine lists in its tiers_t, in the order they all list
/// them (List, when given, is filtered the same way and sets the order); the first that runs every
/// routine on one executor and geometry, admits n for each and fits the combined workspace runs.
/// The result does not depend on the order of the sized<> arguments. In the body, name the
/// routine: `k.run(routine::sytrf<L>{}, A, P)`. The body is [=] as for the single-routine form,
/// and the same dead-slot rules hold.
/// @tparam T the scalar type
/// @tparam List the tiers to try, in order, or void for the tiers every routine lists
/// @tparam A the sized routines, then the body
/// @param q the queue to run on
/// @param batch the number of matrices
/// @param n the order the tier must admit
/// @param args `sized<Routine>(extents...)` per routine, then the body
/// @return the tier that ran
/// @throws batchlas::invalid_argument `"<names>: no device tier admits n=<n> ..."` (every routine
///         named) when no tier does
/// @throws batchlas::unsupported when T needs fp64 and the device lacks it
/// @throws batchlas::device_error when the global workspace cannot be allocated
template <class T, class List = void, class... A>
    requires(sizeof...(A) >= 2)
TierRun for_each_matrix(sycl::queue& q, int batch, int n, const A&... args) {
    GlobalWorkspace owner;
    TierRun r = detail::for_each_split<T, List>(q, owner, batch, n, std::forward_as_tuple(args...), std::make_index_sequence<sizeof...(A) - 1>{});
    r.event.wait_and_throw();
    return r;
}
/// @brief Host: the sized<> form of for_each_matrix with a caller-owned GlobalWorkspace, grown on
/// demand and reused; returns without waiting (lifetime as in the single-routine overload).
/// @ingroup api_device_launch
/// @tparam T the scalar type
/// @tparam List the tiers to try, in order, or void for the tiers every routine lists
/// @tparam A the sized routines, then the body
/// @param q the queue to run on
/// @param ws the global workspace to grow and reuse
/// @param batch the number of matrices
/// @param n the order the tier must admit
/// @param args `sized<Routine>(extents...)` per routine, then the body
/// @return the tier that ran, with the kernel's event
/// @throws batchlas::invalid_argument when no tier admits n
/// @throws batchlas::unsupported when T needs fp64 and the device lacks it
/// @throws batchlas::device_error when the global workspace cannot be allocated
template <class T, class List = void, class... A>
    requires(sizeof...(A) >= 2)
TierRun for_each_matrix(sycl::queue& q, GlobalWorkspace& ws, int batch, int n, const A&... args) {
    return detail::for_each_split<T, List>(q, ws, batch, n, std::forward_as_tuple(args...), std::make_index_sequence<sizeof...(A) - 1>{});
}

}  // namespace batchlas::device
