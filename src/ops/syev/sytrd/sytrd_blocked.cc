// SPDX-License-Identifier: MIT
#include <batchlas/device.hh>
#include <batchlas/device/lapack/sytrd.hh>
#include <batchlas/util/group-collectives.hh>
#include <src/select/vendor.hh>
#include <batchlas/blas/extensions.hh>
#include <src/util/batch_mask.hh>
#include <batchlas/blas/functions.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/mempool.hh>
#include <batchlas/util/sycl-local-accessor-helpers.hh>

#include <batchlas/backend_config.h>
#include <batchlas/tuning_params.hh>

#include <src/ops/her2k/route.hh>
#include <src/math-helpers.hh>
#include <src/queue.hh>
#include <src/util/template-instantiations.hh>

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <stdexcept>
#include <type_traits>
#include <batchlas/util/env.hh>
#include <batchlas/settings.hh>

namespace batchlas {

namespace {

enum class SytrdTrailingUpdateMode {
    Gemm,
    Rank2k,
    Default,
};

// Override for the trailing update; unset means the per-backend default below.
// "syr2k" and "her2k" both select Rank2k mode. Anything unrecognised silently
// means Default, so a typo'd pin is a default-against-default A/B.
inline SytrdTrailingUpdateMode sytrd_trailing_update_mode() {
    const char* v = batchlas::settings().selection.sytrd_trailing_update.get();
    if (!v) return SytrdTrailingUpdateMode::Default;

    const std::string s(v);
    if (s == "syr2k" || s == "SYR2K" || s == "her2k" || s == "HER2K" ||
        s == "rank2k" || s == "RANK2K") {
        return SytrdTrailingUpdateMode::Rank2k;
    }
    if (s == "gemm" || s == "GEMM") {
        return SytrdTrailingUpdateMode::Gemm;
    }
    return SytrdTrailingUpdateMode::Default;
}

// ---------------------------------------------------------------------------
// Kernel name tags (the "Legacy" suffix is kept: renaming a kernel changes its SASS pairing).
// ---------------------------------------------------------------------------
template <typename Scalar> class UpdateVWLowerSmallKernelLegacy;
template <typename Scalar> class SytrdLowerLocalSmallKernelLegacy;
template <typename Scalar> class RestoreTridiagKernel;

// ---------------------------------------------------------------------------
// update_vw_lower_small — legacy (manual rank-2 update)
// ---------------------------------------------------------------------------
template <typename Scalar>
Event update_vw_lower_small_legacy(Queue& q,
                                   const MatrixView<Scalar, MatrixFormat::Dense>& v2,
                                   const MatrixView<Scalar, MatrixFormat::Dense>& w2,
                                   const MatrixView<Scalar, MatrixFormat::Dense>& a22,
                                   const std::uint8_t* mask) {
    const int n2 = a22.rows();
    const int ib = v2.cols();
    const int lda = a22.ld();
    const int ldv = v2.ld();
    const int ldw = w2.ld();
    const int stride_a = a22.stride();
    const int stride_v = v2.stride();
    const int stride_w = w2.stride();
    Scalar* a_ptr = a22.data_ptr();
    const Scalar* v_ptr = v2.data_ptr();
    const Scalar* w_ptr = w2.data_ptr();
    const int batch = a22.batch_size();

    (void)q->submit([&](sycl::handler& h) {
        batchlas::impl::parallel_for<UpdateVWLowerSmallKernelLegacy<Scalar>>(h,
            sycl::range<2>(static_cast<size_t>(batch), static_cast<size_t>(n2) * static_cast<size_t>(n2)),
            [=](sycl::id<2> idx) {
                const int b = static_cast<int>(idx[0]);
                const int lin = static_cast<int>(idx[1]);
                const int r = lin % n2;
                const int c = lin / n2;
                if (r < c || (mask != nullptr && mask[b] == 0)) return;  // I3

                Scalar* A = a_ptr + b * stride_a;
                const Scalar* V = v_ptr + b * stride_v;
                const Scalar* W = w_ptr + b * stride_w;

                Scalar acc = Scalar(0);
                for (int k = 0; k < ib; ++k) {
                    const Scalar vrk = V[r + k * ldv];
                    const Scalar vck = V[c + k * ldv];
                    const Scalar wrk = W[r + k * ldw];
                    const Scalar wck = W[c + k * ldw];
                    acc += vrk * batchlas::device::conj(wck) + wrk * batchlas::device::conj(vck);
                }

                A[r + c * lda] -= acc;

                if constexpr (detail::is_complex<Scalar>::value) {
                    if (r == c) {
                        const Scalar x = A[r + c * lda];
                        A[r + c * lda] = Scalar(x.real(), typename Scalar::value_type(0));
                    }
                }
            });
    });

    return q.get_event();
}

// ---------------------------------------------------------------------------
// sytrd_lower_local_small — legacy (manual SYTD2-style kernel)
// ---------------------------------------------------------------------------
template <typename Scalar>
Event sytrd_lower_local_small_legacy(Queue& q,
                                     const MatrixView<Scalar, MatrixFormat::Dense>& a,
                                     const VectorView<Scalar>& e,
                                     const VectorView<Scalar>& tau,
                                     int n,
                                     const std::uint8_t* mask) {
    constexpr int WG = 64;
    const int lda = a.ld();
    const int stride_a = a.stride();
    Scalar* a_ptr = a.data_ptr();
    Scalar* e_ptr = e.data_ptr();
    Scalar* tau_ptr = tau.data_ptr();
    const int stride_e = e.stride(), inc_e = e.inc();
    const int stride_tau = tau.stride(), inc_tau = tau.inc();
    const int batch = a.batch_size();

    (void)q->submit([&](sycl::handler& h) {
        auto A_local = sycl::local_accessor<Scalar, 1>(sycl::range<1>(static_cast<size_t>(n) * static_cast<size_t>(n)),
                                                       h);
        auto W_local = sycl::local_accessor<Scalar, 1>(sycl::range<1>(static_cast<size_t>(n)), h);

        batchlas::impl::parallel_for<SytrdLowerLocalSmallKernelLegacy<Scalar>>(h,
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(batch) * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) {
                const int b = static_cast<int>(it.get_group_linear_id());
                if (b >= batch || (mask != nullptr && mask[b] == 0)) return;  // I1: before the first barrier

                const int lane = static_cast<int>(it.get_local_linear_id());
                const sycl::group<1> g = it.get_group();
                const batchlas::device::WorkGroup<WG> ex{it};

                Scalar* A = a_ptr + b * stride_a;
                Scalar* Eb = e_ptr + b * stride_e;
                Scalar* Taub = tau_ptr + b * stride_tau;

                const int ld_loc = n;
                auto Al = [&](int r, int c) BATCHLAS_DEVICE_BODY -> Scalar& { return A_local[r + c * ld_loc]; };

                if (lane < n) {
                    for (int c = 0; c < n; ++c) {
                        Al(lane, c) = A[lane + c * lda];
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                for (int k = 0; k < n - 1; ++k) {
                    using Real = typename base_type<Scalar>::type;

                    const int alpha_row = k + 1;
                    const int x0 = k + 2;

                    // ||x|| with each part scaled by 2^-e, e the exponent of max |x| (larfg_lanes'
                    // scaling): unscaled, entries near 2^-76 square to 0 and form no reflector. A
                    // power of two scales exactly: without under- or overflow the bits are the
                    // unscaled sum's.
                    const bool x_lane = lane >= x0 && lane < n;
                    Real mag = Real(0);
                    if (x_lane) {
                        const Scalar xk = Al(lane, k);
                        if constexpr (detail::is_complex<Scalar>::value) mag = sycl::fmax(sycl::fabs(xk.real()), sycl::fabs(xk.imag()));
                        else mag = sycl::fabs(xk);
                    }
                    const Real xmax = ex.group_reduce(mag, sycl::maximum<Real>());
                    using L = std::numeric_limits<Real>;
                    const int xexp = (xmax > Real(0) && sycl::isfinite(xmax)) ? sycl::clamp(static_cast<int>(sycl::ilogb(xmax)), L::min_exponent + 5, L::max_exponent - 8) : 0;
                    const Real xsc = sycl::ldexp(Real(1), -xexp);
                    Real sumsq = Real(0);
                    if (x_lane) {
                        sumsq = detail::abs2_if_complex(Scalar(Al(lane, k) * xsc));
                    }
                    sumsq = ex.group_reduce(sumsq);

                    Scalar alpha = Scalar(0);
                    if (lane == alpha_row) {
                        alpha = Al(alpha_row, k);
                    }
                    alpha = batchlas::portable::group_broadcast(g, alpha, sycl::id<1>(alpha_row));

                    Scalar tau_k = Scalar(0);
                    Scalar beta = alpha;
                    Scalar scale = Scalar(0);

                    if (lane == alpha_row) {
                        const Real xnorm = sycl::sqrt(sumsq) * sycl::ldexp(Real(1), xexp);
                        if constexpr (detail::is_complex<Scalar>::value) {
                            if (xnorm == Real(0) && alpha.imag() == Real(0)) {
                                tau_k = Scalar(0);
                                beta = alpha;
                                scale = Scalar(0);
                            } else {
                                const Real alpha_abs = sycl::hypot(alpha.real(), alpha.imag());
                                const Real beta_abs = sycl::hypot(alpha_abs, xnorm);
                                const Scalar alpha_sign = (alpha_abs == Real(0)) ? Scalar(1) : (alpha / alpha_abs);
                                beta = -alpha_sign * Scalar(beta_abs);
                                tau_k = (beta - alpha) / beta;
                                scale = Scalar(1) / (alpha - beta);
                            }
                        } else {
                            if (xnorm == Real(0)) {
                                tau_k = Scalar(0);
                                beta = alpha;
                                scale = Scalar(0);
                            } else {
                                beta = -detail::sign_nonzero(alpha) * Scalar(sycl::hypot(static_cast<Real>(alpha),
                                                                                         xnorm));
                                tau_k = (beta - alpha) / beta;
                                scale = Scalar(1) / (alpha - beta);
                            }
                        }

                        Eb[k * inc_e] = beta;
                        Taub[k * inc_tau] = tau_k;
                        Al(alpha_row, k) = Scalar(1);
                    }

                    tau_k = batchlas::portable::group_broadcast(g, tau_k, sycl::id<1>(alpha_row));
                    scale = batchlas::portable::group_broadcast(g, scale, sycl::id<1>(alpha_row));

                    if (tau_k != Scalar(0)) {
                        if (lane >= x0 && lane < n) {
                            Al(lane, k) *= scale;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (lane < n) {
                        Scalar w = Scalar(0);
                        if (lane >= alpha_row) {
                            for (int c = alpha_row; c < n; ++c) {
                                const Scalar vc = (c == alpha_row) ? Scalar(1) : Al(c, k);
                                w += Al(lane, c) * vc;
                            }
                            w *= tau_k;
                        }
                        W_local[lane] = w;
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    Scalar dot_partial = Scalar(0);
                    if (lane >= alpha_row && lane < n) {
                        const Scalar vr = (lane == alpha_row) ? Scalar(1) : Al(lane, k);
                        dot_partial = batchlas::device::conj(vr) * W_local[lane];
                    }
                    const Scalar dot = ex.group_reduce(dot_partial);

                    const Scalar alpha2 = Scalar(-0.5) * tau_k * dot;
                    if (lane >= alpha_row && lane < n) {
                        const Scalar vr = (lane == alpha_row) ? Scalar(1) : Al(lane, k);
                        W_local[lane] += alpha2 * vr;
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    if (lane >= alpha_row && lane < n) {
                        const Scalar vr = (lane == alpha_row) ? Scalar(1) : Al(lane, k);
                        const Scalar wr = W_local[lane];
                        for (int c = alpha_row; c <= lane; ++c) {
                            const Scalar vc = (c == alpha_row) ? Scalar(1) : Al(c, k);
                            const Scalar wc = W_local[c];
                            Scalar a_rc = Al(lane, c);
                            a_rc -= vr * batchlas::device::conj(wc) + wr * batchlas::device::conj(vc);
                            Al(lane, c) = a_rc;
                            if (lane != c) {
                                Al(c, lane) = batchlas::device::conj(a_rc);
                            } else if constexpr (detail::is_complex<Scalar>::value) {
                                Al(lane, c) = Scalar(a_rc.real(), typename Scalar::value_type(0));
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

                if (lane < n) {
                    for (int c = 0; c < n; ++c) {
                        A[lane + c * lda] = Al(lane, c);
                    }
                }
            });
    });

    return q.get_event();
}

// The whole reduction in one launch, each matrix in local memory (device::sytrd's own small-n path).
// evidence: docs/perf/syev.md#syev-resident-reduction
template <typename Scalar>
bool sytrd_resident_fits(const Queue& q, int n) {
    const std::size_t bytes = device::detail::sytrd_resident_slots(n) * sizeof(Scalar);
    return q.device().type == DeviceType::GPU && q.device().supports_sub_group_size(32) &&
           q.device().get_property(DeviceProperty::MAX_WORK_GROUP_SIZE) >= 256 &&
           bytes <= std::min(device::detail::kSytrdResidentBytes, batchlas::device::local_mem_bytes(q->get_device(), 256));
}
template <typename Scalar> class SytrdResidentKernel;
template <typename Scalar>
Event sytrd_resident(Queue& q, const MatrixView<Scalar, MatrixFormat::Dense>& a, const VectorView<Scalar>& d, const VectorView<Scalar>& e,
                     const VectorView<Scalar>& tau, const std::uint8_t* mask) {
    const int n = a.rows(), batch = a.batch_size(), ld = a.ld();
    const std::ptrdiff_t stride = a.stride();
    Scalar* const ap = a.data_ptr();
    (void)q->submit([&](sycl::handler& h) {
        sycl::local_accessor<Scalar, 1> tile(sycl::range<1>(device::detail::sytrd_resident_slots(n)), h);
        batchlas::impl::parallel_for<SytrdResidentKernel<Scalar>>(
            h, sycl::nd_range<1>(static_cast<std::size_t>(batch) * 256, 256), [=](sycl::nd_item<1> it) BATCHLAS_REQD_SG_SIZE(32) {
                const int b = static_cast<int>(it.get_group_linear_id());
                if (mask != nullptr && mask[b] == 0) return;  // I1: before the first barrier
                device::detail::sytrd_resident_run(device::WorkGroup<256>{it}, device::l3::Global<Scalar>{ap + b * stride, ld, n, n},
                                                   device::item(d, b), device::item(e, b), device::item(tau, b),
                                                   tile.template get_multi_ptr<sycl::access::decorated::yes>().get());
            });
    });
    return q.get_event();
}

// ---------------------------------------------------------------------------
// restore_tridiag_lower
// ---------------------------------------------------------------------------
template <typename Scalar>
Event restore_tridiag_lower(Queue& q,
                            const MatrixView<Scalar, MatrixFormat::Dense>& a,
                            const VectorView<Scalar>& d,
                            const VectorView<Scalar>& e,
                            int n,
                            const std::uint8_t* mask) {
    const int lda = a.ld();
    const int stride_a = a.stride();
    Scalar* a_ptr = a.data_ptr();
    Scalar* d_ptr = d.data_ptr();
    Scalar* e_ptr = e.data_ptr();
    const int stride_d = d.stride(), inc_d = d.inc();
    const int stride_e = e.stride(), inc_e = e.inc();
    const int batch = a.batch_size();

    (void)q->submit([&](sycl::handler& h) {
        batchlas::impl::parallel_for<RestoreTridiagKernel<Scalar>>(h,
            sycl::range<2>(static_cast<size_t>(batch), static_cast<size_t>(n)),
            [=](sycl::id<2> idx) {
                const int b = static_cast<int>(idx[0]);
                const int i = static_cast<int>(idx[1]);
                if (mask != nullptr && mask[b] == 0) return;  // I3
                Scalar* A  = a_ptr + b * stride_a;
                Scalar* Db = d_ptr + b * stride_d;
                Scalar* Eb = e_ptr + b * stride_e;

                if (i < n) {
                    Db[i * inc_d] = A[i + i * lda];
                }
                if (i < n - 1) {
                    const Scalar ei = Eb[i * inc_e];
                    A[(i + 1) + i * lda] = ei;
                    A[i + (i + 1) * lda] = batchlas::device::conj(ei);
                }
            });
    });

    return q.get_event();
}

template <typename Scalar>
inline void validate_sytrd_dims(const MatrixView<Scalar, MatrixFormat::Dense>& a,
                               const VectorView<Scalar>& d,
                               const VectorView<Scalar>& e,
                               const VectorView<Scalar>& tau) {
    if (a.rows() != a.cols()) {
        throw batchlas::invalid_argument("sytrd_blocked: A must be square");
    }
    const int n = a.rows();
    if (d.size() != n || e.size() != std::max(0, n - 1) || tau.size() != std::max(0, n - 1)) {
        throw batchlas::invalid_argument("sytrd_blocked: invalid d/e/tau sizes");
    }
    if (a.batch_size() != d.batch_size() || a.batch_size() != e.batch_size() || a.batch_size() != tau.batch_size()) {
        throw batchlas::invalid_argument("sytrd_blocked: batch size mismatch");
    }
    if (a.batch_size() < 1) {
        throw batchlas::invalid_argument("sytrd_blocked: invalid batch size");
    }
}

}  // namespace

inline int resolved_nb_sytrd(int32_t block_size, int compiled_nb) {
    if (compiled_nb > 0) {
        return compiled_nb;
    }
    return std::max<int>(1, block_size);
}

// Single description of sytrd_blocked's workspace; see workspace_bytes() in
// util/mempool.hh.
template <typename Scalar>
MatrixView<Scalar, MatrixFormat::Dense> sytrd_blocked_layout(Queue& ctx,
                                                             BumpAllocator& pool,
                                                             int n,
                                                             int nb,
                                                             int batch) {
    auto Wbuf = pool.allocate<Scalar>(ctx,
                                      static_cast<size_t>(n) * static_cast<size_t>(nb) * static_cast<size_t>(batch));
    return MatrixView<Scalar, MatrixFormat::Dense>(Wbuf.data(), n, nb, n, n * nb, batch);
}

template <Backend B, typename Scalar, int NB>
size_t sytrd_blocked_buffer_size_impl(Queue& ctx,
                                      const MatrixView<Scalar, MatrixFormat::Dense>& a,
                                      const VectorView<Scalar>& d,
                                      const VectorView<Scalar>& e,
                                      const VectorView<Scalar>& tau,
                                      Uplo uplo,
                                      int32_t block_size) {
    (void)uplo;
    (void)d;
    (void)e;
    (void)tau;

    const int n = a.rows();
    const int batch = a.batch_size();
    const int nb = resolved_nb_sytrd(block_size, NB);

    return workspace_bytes([&](BumpAllocator& pool) {
        return sytrd_blocked_layout<Scalar>(ctx, pool, n, nb, batch);
    });
}

template <Backend B, typename Scalar, int NB>
Event sytrd_blocked_impl(Queue& ctx,
                         const MatrixView<Scalar, MatrixFormat::Dense>& a_in,
                         const VectorView<Scalar>& d_out,
                         const VectorView<Scalar>& e_out,
                         const VectorView<Scalar>& tau_out,
                         Uplo uplo,
                         const Span<std::byte>& ws,
                         int32_t block_size,
                         Span<const std::uint8_t> mask) {
    const int n = a_in.rows();
    const int batch = a_in.batch_size();
    const int nb = resolved_nb_sytrd(block_size, NB);
    const std::uint8_t* mask_p = batchlas::detail::mask_ptr(mask);
    const MatrixView<Scalar, MatrixFormat::Dense> A = a_in.with_batch_mask(mask);
    const VectorView<Scalar> D = d_out.with_batch_mask(mask);
    const VectorView<Scalar> E = e_out.with_batch_mask(mask);
    const VectorView<Scalar> TAU = tau_out.with_batch_mask(mask);

    if (uplo != Uplo::Lower) {
        throw batchlas::unsupported("sytrd_blocked: only Uplo::Lower is implemented");
    }

    // GPU only: sytrd_cta has a CPU image only in a vendor-free build, and there its 32-wide tier
    // returns NaN on the OpenCL CPU (syev n = 32); the CPU offers sub-group size 32 (steqr.cc alike).
    if (n <= 32) {
        if (ctx.device().type == DeviceType::GPU && ctx.device().supports_sub_group_size(32)) {
            return sytrd_cta<B, Scalar>(ctx, A, D, E, TAU, uplo, Span<std::byte>(), /*cta_wg_size_multiplier=*/1);
        }
    }

    const std::optional<bool> local_small = batchlas::settings().selection.sytrd_force_local_small;
    // It updates both triangles: twice the arithmetic of the blocked path, which loses once a batch of
    // fp64 items is bound by arithmetic (measured on a 1:64 GPU only).
    const bool resident_default = sizeof(typename base_type<Scalar>::type) < 8 || batch <= 128;
    if (local_small.value_or(resident_default) && sytrd_resident_fits<Scalar>(ctx, n)) {
        BATCHLAS_KERNEL_TRACE_SCOPE("sytrd_blocked.resident");
        return sytrd_resident<Scalar>(ctx, A, D, E, TAU, mask_p);
    }

    if (n <= 64) {
        const bool force_local = local_small.value_or(false);
        const bool debug_small = batchlas::settings().diagnostics.debug_sytrd_small;

        const size_t local_mem_bytes = ctx.device().get_property(DeviceProperty::LOCAL_MEM_SIZE);
        const size_t max_wg_size = ctx.device().get_property(DeviceProperty::MAX_WORK_GROUP_SIZE);

        constexpr size_t WG = 64;
        const size_t elems = static_cast<size_t>(n) * static_cast<size_t>(n) + static_cast<size_t>(n);
        const size_t bytes_needed = elems * sizeof(Scalar);

        const bool props_ok = (max_wg_size >= WG && (local_mem_bytes == 0 || local_mem_bytes >= bytes_needed));
        if (debug_small) {
            static std::atomic<bool> printed{false};
            if (!printed.exchange(true)) {
                std::cerr << "[sytrd_blocked] n=" << n << " batch=" << batch << " nb=" << nb
                          << " max_wg_size=" << max_wg_size << " local_mem_bytes=" << local_mem_bytes
                          << " bytes_needed=" << bytes_needed << " props_ok=" << (props_ok ? 1 : 0)
                          << " force_local=" << (force_local ? 1 : 0) << "\n";
            }
        }

        // Not on a vendor-free host either (native_backend): the legacy kernel reads A's upper
        // triangle, which syev's Lower calls never wrote (poison there: values off by 9e4).
        constexpr bool allow_local_small = !select::native_backend<B>;
        const bool auto_local = allow_local_small && std::is_same_v<Scalar, float>;
        if ((auto_local && props_ok) || (allow_local_small && force_local && props_ok)) {
            {
                BATCHLAS_KERNEL_TRACE_SCOPE("sytrd_blocked.local_small");
                (void)sytrd_lower_local_small_legacy<Scalar>(ctx, A, E, TAU, n, mask_p);
            }
            {
                BATCHLAS_KERNEL_TRACE_SCOPE("sytrd_blocked.restore_tridiag");
                (void)restore_tridiag_lower<Scalar>(ctx, A, D, E, n, mask_p);
            }
            return ctx.get_event();
        }
    }

    BumpAllocator pool(ws);
    const MatrixView<Scalar, MatrixFormat::Dense> Wmat = sytrd_blocked_layout<Scalar>(ctx, pool, n, nb, batch).with_batch_mask(mask);

    const int k = n - 1;
    // TRI-STATE: forced on, forced off, and "let the tuned default decide" differ, so
    // the field is std::optional<bool>; a plain bool would collapse the third state.
    // A value neither truthy nor falsy (a typo) is nullopt.
    const auto& fuse_env = batchlas::settings().selection.sytrd_fuse_panel_update;
    const bool fuse_override_on  = fuse_env.has_value() && *fuse_env;
    const bool fuse_override_off = fuse_env.has_value() && !*fuse_env;
    const bool fuse_default = select::native_gpu_backend<B> && (n == 256);
    const bool enable_fused_panel_update = fuse_override_on || (!fuse_override_off && fuse_default);
    // A22 -= V W^H + W V^H as one triangle-only syr2k (float) or her2k (complex<float>),
    // instead of two full n2 x n2 GEMMs. Only where a batched kernel exists: every other
    // type falls to a per-item host loop that measured 7.8x slower than the GEMM pair
    // (double). complex<double> is deliberately left out: unmeasured, half the fit
    // headroom. Asked as a library question, not `B == Backend::CUDA`, so a vendor-free
    // build (same backend, tile TU absent) gets the right answer.
    // evidence: docs/perf/sytrd.md#sytrd-the-rank-2k-trailing-update-in-the-blocked-reduction
    // evidence: docs/perf/syev.md#syev-her2k-trailing-update-for-complex-float-wp3
    constexpr bool rank2k_trailing_update_supported =
        select::level3_tile_substitution_enabled<B, Scalar> &&
        (std::is_same_v<Scalar, float> || std::is_same_v<Scalar, std::complex<float>>);
    const bool use_rank2k_trailing_update =
        rank2k_trailing_update_supported &&
        (sytrd_trailing_update_mode() != SytrdTrailingUpdateMode::Gemm);
    const int32_t latrd_wg_hint = tuning::latrd_lower_panel_wg_hint();

    for (int j0 = 0; j0 < k; j0 += nb) {
        const int ib = std::min(nb, k - j0);

        const int j2 = j0 + ib;
        const int n2 = n - j2;
        const bool fuse_this_panel = enable_fused_panel_update && n2 > 0 && n2 <= 128;

        {
            BATCHLAS_KERNEL_TRACE_SCOPE(fuse_this_panel ? "sytrd_blocked.panel_fused"
                                                        : "sytrd_blocked.panel_only");
            auto A_panel  = A({j0, SliceEnd()}, {j0, SliceEnd()});
            auto E_panel  = E(Slice(j0, j0 + ib));
            auto TAU_panel = TAU(Slice(j0, j0 + ib));
            auto W_panel  = Wmat({j0, SliceEnd()}, {0, ib});
            (void)latrd_lower_panel<B, Scalar>(ctx,
                                               A_panel, E_panel, TAU_panel, W_panel,
                                               latrd_wg_hint, fuse_this_panel);
        }

        if (n2 > 0 && !fuse_this_panel) {
            auto A22 = A({j2, SliceEnd()}, {j2, SliceEnd()});
            auto V2  = A({j2, SliceEnd()}, {j0, j0 + ib});
            auto W2  = Wmat({j2, SliceEnd()}, {0, ib});

            if (n2 <= 128) {
                BATCHLAS_KERNEL_TRACE_SCOPE("sytrd_blocked.update_vw_small");
                (void)update_vw_lower_small_legacy<Scalar>(ctx, V2, W2, A22, mask_p);
            } else {
                bool rank2k_issued = false;
                if constexpr (rank2k_trailing_update_supported) {
                    if (use_rank2k_trailing_update) {
                        if constexpr (detail::is_complex<Scalar>::value) {
                            // her2k's per-item vendor loop inverts the win. Ask her2k's
                            // own selection and keep the GEMM pair when it picks that loop.
                            // Per panel, not hoisted: n2 shrinks every iteration.
                            // evidence: docs/perf/sytrd.md#sytrd-her2k-scratch-fit-headroom
                            if (ops::her2k::picks_batched_route<B, Scalar>(ctx, V2, W2, A22, Transpose::NoTrans)) {
                                BATCHLAS_KERNEL_TRACE_SCOPE("sytrd_blocked.update_vw_her2k");
                                // (void) on an Event: deliberate. This Queue is in-order, so the next submission
                                // is already ordered after this one and the Event carries nothing the caller needs.
                                (void)her2k<B>(ctx, V2, W2, A22,
                                         {.alpha = Scalar(-1), .beta = float_t<Scalar>(1)});
                                rank2k_issued = true;
                            }
                        } else {
                            BATCHLAS_KERNEL_TRACE_SCOPE("sytrd_blocked.update_vw_syr2k");
                            (void)syr2k<B>(ctx, V2, W2, A22, {.alpha = Scalar(-1), .beta = Scalar(1)});
                            rank2k_issued = true;
                        }
                        // No symmetrize: no reader touches A's upper triangle (audited:
                        // every latrd variant splits the matvec at c == r and the fused
                        // update skips r < c; restore_tridiag_lower reads the diagonal).
                        // her2k also zeroes imag(diag), so cfloat drifts in the last bits
                        // against the GEMM pair: expect drift, not bitwise equality.
                        // evidence: docs/perf/sytrd.md#sytrd-no-symmetrize-after-the-rank-2k-update
                    }
                }
                if (!rank2k_issued) {
                    {
                        BATCHLAS_KERNEL_TRACE_SCOPE("sytrd_blocked.update_vw_gemm_vw");
                        (void)gemm<B>(ctx,
                                V2,
                                W2,
                                A22,
                                {.alpha = Scalar(-1), .beta = Scalar(1), .transB = Transpose::ConjTrans});
                    }
                    {
                        BATCHLAS_KERNEL_TRACE_SCOPE("sytrd_blocked.update_vw_gemm_wv");
                        (void)gemm<B>(ctx,
                                W2,
                                V2,
                                A22,
                                {.alpha = Scalar(-1), .beta = Scalar(1), .transB = Transpose::ConjTrans});
                    }
                }
            }
        }
    }

    {
        BATCHLAS_KERNEL_TRACE_SCOPE("sytrd_blocked.restore_tridiag");
        (void)restore_tridiag_lower<Scalar>(ctx, A, D, E, n, mask_p);
    }

    return ctx.get_event();
}

template <Backend B, typename Scalar>
size_t sytrd_blocked_buffer_size(Queue& ctx,
                                 const MatrixView<Scalar, MatrixFormat::Dense>& a,
                                 const VectorView<Scalar>& d,
                                 const VectorView<Scalar>& e,
                                 const VectorView<Scalar>& tau,
                                 Uplo uplo,
                                 int32_t block_size) {
    validate_sytrd_dims(a, d, e, tau);

    if (block_size == 0) block_size = tuning::SYTRD_BLOCK_SIZE_MEDIUM;  // the header default
    const int nb = std::max<int>(1, block_size);
    switch (nb) {
        case 8:
            return sytrd_blocked_buffer_size_impl<B, Scalar, 8>(ctx, a, d, e, tau, uplo, block_size);
        case 16:
            return sytrd_blocked_buffer_size_impl<B, Scalar, 16>(ctx, a, d, e, tau, uplo, block_size);
        case 32:
            return sytrd_blocked_buffer_size_impl<B, Scalar, 32>(ctx, a, d, e, tau, uplo, block_size);
        case 64:
            return sytrd_blocked_buffer_size_impl<B, Scalar, 64>(ctx, a, d, e, tau, uplo, block_size);
        default:
            return sytrd_blocked_buffer_size_impl<B, Scalar, -1>(ctx, a, d, e, tau, uplo, block_size);
    }
}

template <Backend B, typename Scalar>
Event sytrd_blocked(Queue& ctx,
                    const MatrixView<Scalar, MatrixFormat::Dense>& a_in,
                    const VectorView<Scalar>& d_out,
                    const VectorView<Scalar>& e_out,
                    const VectorView<Scalar>& tau_out,
                    Uplo uplo,
                    const Span<std::byte>& ws,
                    int32_t block_size) {
    const Span<const std::uint8_t> mask = batchlas::detail::call_mask("sytrd_blocked", a_in, d_out, e_out, tau_out);
    validate_sytrd_dims(a_in, d_out, e_out, tau_out);

    if (!ctx.in_order()) {
        throw batchlas::invalid_argument("sytrd_blocked: requires an in-order Queue");
    }

    if (block_size == 0) block_size = tuning::SYTRD_BLOCK_SIZE_MEDIUM;  // the header default
    const int nb = std::max<int>(1, block_size);
    switch (nb) {
        case 8:
            return sytrd_blocked_impl<B, Scalar, 8>(ctx, a_in, d_out, e_out, tau_out, uplo, ws, block_size, mask);
        case 16:
            return sytrd_blocked_impl<B, Scalar, 16>(ctx, a_in, d_out, e_out, tau_out, uplo, ws, block_size, mask);
        case 32:
            return sytrd_blocked_impl<B, Scalar, 32>(ctx, a_in, d_out, e_out, tau_out, uplo, ws, block_size, mask);
        case 64:
            return sytrd_blocked_impl<B, Scalar, 64>(ctx, a_in, d_out, e_out, tau_out, uplo, ws, block_size, mask);
        default:
            return sytrd_blocked_impl<B, Scalar, -1>(ctx, a_in, d_out, e_out, tau_out, uplo, ws, block_size, mask);
    }
}

#define SYTRD_BLOCKED_INSTANTIATE(back, fp) \
    template Event sytrd_blocked<back, BATCHLAS_UNPAREN fp>( \
        Queue&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        const VectorView<BATCHLAS_UNPAREN fp>&, \
        const VectorView<BATCHLAS_UNPAREN fp>&, \
        const VectorView<BATCHLAS_UNPAREN fp>&, \
        Uplo, \
        const Span<std::byte>&, \
        int32_t); \
    template size_t sytrd_blocked_buffer_size<back, BATCHLAS_UNPAREN fp>( \
        Queue&, \
        const MatrixView<BATCHLAS_UNPAREN fp, MatrixFormat::Dense>&, \
        const VectorView<BATCHLAS_UNPAREN fp>&, \
        const VectorView<BATCHLAS_UNPAREN fp>&, \
        const VectorView<BATCHLAS_UNPAREN fp>&, \
        Uplo, \
        int32_t);

BATCHLAS_INSTANTIATE_SCALAR_ALL_BACKENDS(SYTRD_BLOCKED_INSTANTIATE)

#undef SYTRD_BLOCKED_INSTANTIATE

}  // namespace batchlas
