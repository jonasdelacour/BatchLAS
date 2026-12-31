// SPDX-License-Identifier: MIT
#include <python/batchlas/bindings/init.hh>
#include <python/batchlas/bindings/support.hh>

namespace batchlas::python {

namespace {

// Per-item status, sized only when requested: an empty span is the C++ layer's
// "not requested" and leaves the call bit-identical.
UnifiedVector<int32_t> requested_info(bool return_info, int batch_size) {
    UnifiedVector<int32_t> info;
    if (return_info) info.resize(static_cast<std::size_t>(batch_size));
    return info;
}

// `info` goes LAST, after every other output, as in _gesvd and _syev.
py::object with_info(py::object result, const UnifiedVector<int32_t>& info, int batch_size, bool return_info) {
    if (!return_info) return result;
    py::list parts;
    if (py::isinstance<py::tuple>(result)) {
        for (py::handle part : result) parts.append(part);
    } else {
        parts.append(result);
    }
    parts.append(info_to_python(info, batch_size));
    return py::tuple(parts);
}

UnifiedVector<int64_t> pivots_from_numpy(const py::array_t<int64_t, py::array::forcecast>& pivots_array,
                                         int pivots_per_batch, int batch_size) {
    const py::buffer_info info = pivots_array.request();
    if ((info.ndim == 1 && batch_size != 1) ||
        (info.ndim == 1 && static_cast<int>(info.shape[0]) != pivots_per_batch) ||
        (info.ndim == 2 && (static_cast<int>(info.shape[0]) != batch_size ||
                            static_cast<int>(info.shape[1]) != pivots_per_batch)) ||
        (info.ndim != 1 && info.ndim != 2)) {
        throw py::value_error("pivots shape does not match LU factors");
    }

    UnifiedVector<int64_t> pivots(static_cast<std::size_t>(pivots_per_batch * batch_size), int64_t(0));
    auto write = [&](std::size_t index, int64_t value) {
        // The solve swaps rows by these, so one out of range writes outside the matrix.
        if (value < 1 || value > pivots_per_batch) {
            throw py::value_error("pivots must be 1-based row indices between 1 and " +
                                  std::to_string(pivots_per_batch) + ", got " + std::to_string(value));
        }
        pivots[index] = value;
    };
    if (info.ndim == 1) {
        auto view = pivots_array.unchecked<1>();
        for (int index = 0; index < pivots_per_batch; ++index) {
            write(static_cast<std::size_t>(index), view(index));
        }
    } else {
        auto view = pivots_array.unchecked<2>();
        for (int batch = 0; batch < batch_size; ++batch) {
            for (int index = 0; index < pivots_per_batch; ++index) {
                write(static_cast<std::size_t>(batch * pivots_per_batch + index), view(batch, index));
            }
        }
    }
    return pivots;
}

template <typename Scalar>
void check_tau(const DenseMatrixT<Scalar>& qr, const Vector<Scalar>& tau) {
    if (tau.size() != std::min(qr.rows(), qr.cols()) || tau.batch_size() != qr.batch_size()) {
        throw py::value_error("tau shape does not match QR factors");
    }
}

template <typename Scalar>
py::object dense_potrf_impl(const DenseMatrix& a_wrapper,
                            Uplo uplo,
                            Backend backend,
                            const std::optional<std::string>& device_name,
                            bool return_info) {
    DenseMatrixT<Scalar> out = clone_matrix(std::get<DenseMatrixT<Scalar>>(a_wrapper.storage));
    const int batch_size = out.batch_size();
    UnifiedVector<int32_t> info = requested_info(return_info, batch_size);
    Queue& queue = acquire_queue(device_name, backend);
    const WaitOnUnwind guard(queue);
    batchlas::potrf(queue, out.view(), PotrfOptions{.uplo = uplo, .info = info.to_span()});
    queue.wait();
    return with_info(py::cast(wrap_dense(std::move(out))), info, batch_size, return_info);
}

template <typename Scalar>
py::object dense_gesv_impl(const DenseMatrix& a_wrapper,
                           const DenseMatrix& b_wrapper,
                           bool return_factors,
                           Backend backend,
                           const std::optional<std::string>& device_name,
                           bool return_info) {
    ensure_same_dtype(a_wrapper, b_wrapper, "matrix dtypes must match");
    DenseMatrixT<Scalar> lu = clone_matrix(std::get<DenseMatrixT<Scalar>>(a_wrapper.storage));
    DenseMatrixT<Scalar> x = clone_matrix(std::get<DenseMatrixT<Scalar>>(b_wrapper.storage));
    const int batch_size = lu.batch_size();
    const int pivots_per_batch = lu.rows();
    UnifiedVector<int64_t> pivots(static_cast<std::size_t>(pivots_per_batch * batch_size));
    UnifiedVector<int32_t> info = requested_info(return_info, batch_size);
    Queue& queue = acquire_queue(device_name, backend);
    run_backend_with_workspace<Scalar>(
        queue,
        [&](auto backend_tag) {
            constexpr Backend B = decltype(backend_tag)::value;
            return batchlas::gesv_buffer_size<B, Scalar>(queue, lu.view(), x.view());
        },
        [&](auto backend_tag, Span<std::byte> workspace) {
            constexpr Backend B = decltype(backend_tag)::value;
            batchlas::gesv<B, Scalar>(queue, lu.view(), x.view(), pivots.to_span(), workspace, info.to_span());
        });
    queue.wait();
    py::object result = return_factors
        ? py::object(py::make_tuple(wrap_dense(std::move(x)), wrap_dense(std::move(lu)),
                                    pivots_to_numpy(pivots, pivots_per_batch,
                                                    batch_size)))
        : py::cast(wrap_dense(std::move(x)));
    return with_info(std::move(result), info, batch_size, return_info);
}

template <typename Scalar>
py::object dense_posv_impl(const DenseMatrix& a_wrapper,
                           const DenseMatrix& b_wrapper,
                           Uplo uplo,
                           bool return_factors,
                           Backend backend,
                           const std::optional<std::string>& device_name,
                           bool return_info) {
    ensure_same_dtype(a_wrapper, b_wrapper, "matrix dtypes must match");
    DenseMatrixT<Scalar> factor = clone_matrix(std::get<DenseMatrixT<Scalar>>(a_wrapper.storage));
    DenseMatrixT<Scalar> x = clone_matrix(std::get<DenseMatrixT<Scalar>>(b_wrapper.storage));
    const int batch_size = factor.batch_size();
    UnifiedVector<int32_t> info = requested_info(return_info, batch_size);
    Queue& queue = acquire_queue(device_name, backend);
    run_backend_with_workspace<Scalar>(
        queue,
        [&](auto backend_tag) {
            constexpr Backend B = decltype(backend_tag)::value;
            return batchlas::posv_buffer_size<B, Scalar>(queue, factor.view(), x.view(), uplo);
        },
        [&](auto backend_tag, Span<std::byte> workspace) {
            constexpr Backend B = decltype(backend_tag)::value;
            batchlas::posv<B, Scalar>(queue, factor.view(), x.view(), uplo, workspace, info.to_span());
        });
    queue.wait();
    py::object result = return_factors
        ? py::object(py::make_tuple(wrap_dense(std::move(x)), wrap_dense(std::move(factor))))
        : py::cast(wrap_dense(std::move(x)));
    return with_info(std::move(result), info, batch_size, return_info);
}

template <typename Scalar>
py::tuple dense_getrf_impl(const DenseMatrix& a_wrapper,
                           Backend backend,
                           const std::optional<std::string>& device_name) {
    DenseMatrixT<Scalar> out = clone_matrix(std::get<DenseMatrixT<Scalar>>(a_wrapper.storage));
    const int pivots_per_batch = out.rows();
    UnifiedVector<int64_t> pivots(static_cast<std::size_t>(pivots_per_batch * out.batch_size()));
    Queue& queue = acquire_queue(device_name, backend);
    const WaitOnUnwind guard(queue);
    batchlas::getrf(queue, out.view(), pivots.to_span());
    queue.wait();
    py::array_t<int64_t> pivots_out =
        pivots_to_numpy(pivots, pivots_per_batch, out.batch_size());
    return py::make_tuple(wrap_dense(std::move(out)), std::move(pivots_out));
}

template <typename Scalar>
DenseMatrix dense_getrs_impl(const DenseMatrix& lu_wrapper,
                             const DenseMatrix& b_wrapper,
                             const py::array_t<int64_t, py::array::forcecast>& pivots_array,
                             Transpose trans_a,
                             Backend backend,
                             const std::optional<std::string>& device_name) {
    ensure_same_dtype(lu_wrapper, b_wrapper, "matrix dtypes must match");
    const auto& lu = std::get<DenseMatrixT<Scalar>>(lu_wrapper.storage);
    DenseMatrixT<Scalar> out = clone_matrix(std::get<DenseMatrixT<Scalar>>(b_wrapper.storage));
    const int batch_size = lu.batch_size();
    const int pivots_per_batch = lu.rows();
    Queue& queue = acquire_queue(device_name, backend);
    UnifiedVector<int64_t> pivots =
        pivots_from_numpy(pivots_array, pivots_per_batch, batch_size);
    const WaitOnUnwind guard(queue);
    batchlas::getrs(queue, lu.view(), out.view(), pivots.to_span(), {.trans = trans_a});
    queue.wait();
    return wrap_dense(std::move(out));
}

template <typename Scalar>
py::object dense_getri_impl(const DenseMatrix& lu_wrapper,
                            const py::array_t<int64_t, py::array::forcecast>& pivots_array,
                            Backend backend,
                            const std::optional<std::string>& device_name,
                            bool return_info) {
    const auto& lu = std::get<DenseMatrixT<Scalar>>(lu_wrapper.storage);
    DenseMatrixT<Scalar> out(lu.rows(), lu.cols(), lu.batch_size());
    const int pivots_per_batch = lu.rows();
    const int batch_size = lu.batch_size();
    UnifiedVector<int32_t> info = requested_info(return_info, batch_size);
    Queue& queue = acquire_queue(device_name, backend);
    UnifiedVector<int64_t> pivots =
        pivots_from_numpy(pivots_array, pivots_per_batch, batch_size);
    const WaitOnUnwind guard(queue);
    batchlas::getri(queue, lu.view(), out.view(), pivots.to_span(), info.to_span());
    queue.wait();
    return with_info(py::cast(wrap_dense(std::move(out))), info, batch_size, return_info);
}

template <typename Scalar>
py::tuple dense_geqrf_impl(const DenseMatrix& a_wrapper,
                           Backend backend,
                           const std::optional<std::string>& device_name) {
    DenseMatrixT<Scalar> out = clone_matrix(std::get<DenseMatrixT<Scalar>>(a_wrapper.storage));
    Vector<Scalar> tau(std::min(out.rows(), out.cols()), out.batch_size());
    Queue& queue = acquire_queue(device_name, backend);
    const WaitOnUnwind guard(queue);
    batchlas::geqrf(queue, out.view(), tau.data());
    queue.wait();
    return py::make_tuple(wrap_dense(std::move(out)), wrap_vector(std::move(tau)));
}

template <typename Scalar>
DenseMatrix dense_orgqr_impl(const DenseMatrix& qr_wrapper,
                             const DenseVector& tau_wrapper,
                             Backend backend,
                             const std::optional<std::string>& device_name) {
    ensure_same_dtype(qr_wrapper, tau_wrapper, "QR factors and tau dtypes must match");
    DenseMatrixT<Scalar> out = clone_matrix(std::get<DenseMatrixT<Scalar>>(qr_wrapper.storage));
    const auto& tau = std::get<Vector<Scalar>>(tau_wrapper.storage);
    Queue& queue = acquire_queue(device_name, backend);
    check_tau(out, tau);
    const WaitOnUnwind guard(queue);
    batchlas::orgqr(queue, out.view(), tau.data());
    queue.wait();
    return wrap_dense(std::move(out));
}

template <typename Scalar>
DenseMatrix dense_ormqr_impl(const DenseMatrix& qr_wrapper,
                             const DenseMatrix& c_wrapper,
                             const DenseVector& tau_wrapper,
                             Side side,
                             Transpose trans,
                             Backend backend,
                             const std::optional<std::string>& device_name) {
    ensure_same_dtype(qr_wrapper, c_wrapper, "QR factors and C dtypes must match");
    ensure_same_dtype(qr_wrapper, tau_wrapper, "QR factors and tau dtypes must match");
    const auto& qr = std::get<DenseMatrixT<Scalar>>(qr_wrapper.storage);
    DenseMatrixT<Scalar> out = clone_matrix(std::get<DenseMatrixT<Scalar>>(c_wrapper.storage));
    const auto& tau = std::get<Vector<Scalar>>(tau_wrapper.storage);
    Queue& queue = acquire_queue(device_name, backend);
    check_tau(qr, tau);
    const WaitOnUnwind guard(queue);
    batchlas::ormqr(queue, qr.view(), out.view(), tau.data(), {.side = side, .trans = trans});
    queue.wait();
    return wrap_dense(std::move(out));
}

template <typename Scalar>
py::object dense_gesvd_impl(const DenseMatrix& a_wrapper,
                            SvdVectors job,
                            Backend backend,
                            const std::optional<std::string>& device_name,
                            bool blocked,
                            std::optional<Uplo> hermitian_uplo,
                            bool return_info = false) {
    DenseMatrixT<Scalar> out = clone_matrix(std::get<DenseMatrixT<Scalar>>(a_wrapper.storage));
    const bool compute_vectors = job != SvdVectors::None;
    const int m = out.rows();
    const int n = out.cols();
    const int k = std::min(m, n);
    Vector<typename base_type<Scalar>::type> singular_values(k, out.batch_size());
    // Per-item convergence status, left EMPTY unless asked for: an empty span is
    // how the C++ layer spells "not requested", it costs no workspace, and it
    // leaves the answer bit-for-bit unchanged. The batch-wide throw this
    // replaces took the converged items' answers down with the one that failed.
    UnifiedVector<int32_t> info;
    if (return_info) info.resize(static_cast<std::size_t>(out.batch_size()));
    DenseMatrixT<Scalar> u = compute_vectors ? DenseMatrixT<Scalar>(m, static_cast<int>(svd_u_cols(job, m, k)),
                                                                    out.batch_size())
                                        : DenseMatrixT<Scalar>(1, 1, out.batch_size());
    DenseMatrixT<Scalar> vh = compute_vectors ? DenseMatrixT<Scalar>(static_cast<int>(svd_vh_rows(job, n, k)), n, out.batch_size())
                                         : DenseMatrixT<Scalar>(1, 1, out.batch_size());
    Queue& queue = acquire_queue(device_name, backend);
    run_backend_with_workspace<Scalar>(
        queue,
        [&](auto backend_tag) {
            constexpr Backend B = decltype(backend_tag)::value;
            if (blocked) {
                return hermitian_uplo.has_value()
                    ? batchlas::gesvd_blocked_buffer_size<B, Scalar>(queue,
                                                                     out.view(),
                                                                     singular_values.data(),
                                                                     u.view(),
                                                                     vh.view(),
                                                                     job,
                                                                     job,
                                                                     *hermitian_uplo)
                    : batchlas::gesvd_blocked_buffer_size<B, Scalar>(queue,
                                                                     out.view(),
                                                                     singular_values.data(),
                                                                     u.view(),
                                                                     vh.view(),
                                                                     job,
                                                                     job);
            }
            return hermitian_uplo.has_value()
                ? batchlas::gesvd_buffer_size<B, Scalar>(queue,
                                                         out.view(),
                                                         singular_values.data(),
                                                         u.view(),
                                                         vh.view(),
                                                         job,
                                                         job,
                                                         *hermitian_uplo)
                : batchlas::gesvd_buffer_size<B, Scalar>(queue,
                                                         out.view(),
                                                         singular_values.data(),
                                                         u.view(),
                                                         vh.view(),
                                                         job,
                                                         job);
        },
        [&](auto backend_tag, Span<std::byte> workspace) {
            constexpr Backend B = decltype(backend_tag)::value;
            if (blocked) {
                if (hermitian_uplo.has_value()) {
                    batchlas::gesvd_blocked<B, Scalar>(queue,
                                                       out.view(),
                                                       singular_values.data(),
                                                       u.view(),
                                                       vh.view(),
                                                       job,
                                                       job,
                                                       *hermitian_uplo,
                                                       workspace,
                                                       info.to_span());
                } else {
                    batchlas::gesvd_blocked<B, Scalar>(queue,
                                                       out.view(),
                                                       singular_values.data(),
                                                       u.view(),
                                                       vh.view(),
                                                       job,
                                                       job,
                                                       workspace,
                                                       info.to_span());
                }
            } else {
                if (hermitian_uplo.has_value()) {
                    batchlas::gesvd<B, Scalar>(queue,
                                               out.view(),
                                               singular_values.data(),
                                               u.view(),
                                               vh.view(),
                                               job,
                                               job,
                                               *hermitian_uplo,
                                               workspace,
                                               info.to_span());
                } else {
                    batchlas::gesvd<B, Scalar>(queue,
                                               out.view(),
                                               singular_values.data(),
                                               u.view(),
                                               vh.view(),
                                               job,
                                               job,
                                               workspace,
                                               info.to_span());
                }
            }
        });
    queue.wait();

    // `info` goes LAST so no existing return shape moves: a caller that does not
    // ask for it sees exactly the `s` or `(u, s, vh)` it saw before.
    const py::object info_object = info_to_python(info, out.batch_size());
    if (!compute_vectors && !return_info) {
        return dense_vector_to_python(wrap_vector(std::move(singular_values)));
    }
    if (!compute_vectors) {
        return py::make_tuple(dense_vector_to_python(wrap_vector(std::move(singular_values))),
                              info_object);
    }
    if (return_info) {
        return py::make_tuple(wrap_dense(std::move(u)),
                              wrap_vector(std::move(singular_values)),
                              wrap_dense(std::move(vh)),
                              info_object);
    }
    return py::make_tuple(wrap_dense(std::move(u)),
                          wrap_vector(std::move(singular_values)),
                          wrap_dense(std::move(vh)));
}

template <typename Scalar>
py::tuple dense_gebrd_impl(const DenseMatrix& a_wrapper,
                           Backend backend,
                           const std::optional<std::string>& device_name) {
    DenseMatrixT<Scalar> out = clone_matrix(std::get<DenseMatrixT<Scalar>>(a_wrapper.storage));
    // LAPACK ?gebrd sizes: the kernel writes k = min(m, n) entries of tauq and taup per item; an
    // n - 1 buffer let item b's last scalar land in item b+1's first (and past the end for the last).
    const int k = std::min(out.rows(), out.cols());
    Vector<typename base_type<Scalar>::type> d(k, out.batch_size());
    Vector<typename base_type<Scalar>::type> e(std::max(0, k - 1), out.batch_size());
    Vector<Scalar> tauq(k, out.batch_size());
    Vector<Scalar> taup(k, out.batch_size());
    Queue& queue = acquire_queue(device_name, backend);
    visit_backend<Scalar>(queue, [&](auto backend_tag) {
        constexpr Backend B = decltype(backend_tag)::value;
        batchlas::gebrd_unblocked<B, Scalar>(queue, out.view(), VectorView<typename base_type<Scalar>::type>(d),
                                             VectorView<typename base_type<Scalar>::type>(e), VectorView<Scalar>(tauq),
                                             VectorView<Scalar>(taup));
    });
    queue.wait();
    return py::make_tuple(wrap_dense(std::move(out)),
                          wrap_vector(std::move(d)),
                          wrap_vector(std::move(e)),
                          wrap_vector(std::move(tauq)),
                          wrap_vector(std::move(taup)));
}

// CTA and blocked GEBRD share gebrd_unblocked's (A, d, e, tauq, taup) contract.
template <typename Scalar>
py::tuple dense_gebrd_variant_impl(const DenseMatrix& a_wrapper,
                                   bool blocked,
                                   int32_t block_size,
                                   std::size_t cta_wg_size_multiplier,
                                   Backend backend,
                                   const std::optional<std::string>& device_name) {
    DenseMatrixT<Scalar> out = clone_matrix(std::get<DenseMatrixT<Scalar>>(a_wrapper.storage));
    if (out.rows() != out.cols()) {
        throw py::value_error("gebrd requires square matrices");
    }
    const int n = out.rows();
    Vector<typename base_type<Scalar>::type> d(n, out.batch_size());
    Vector<typename base_type<Scalar>::type> e(std::max(0, n - 1), out.batch_size());
    // The CTA and blocked kernels expect one reflector scalar per column,
    // unlike the unblocked path which stops at n - 1.
    Vector<Scalar> tauq(n, out.batch_size());
    Vector<Scalar> taup(n, out.batch_size());
    Queue& queue = acquire_queue(device_name, backend);
    if (blocked) {
        run_backend_with_workspace<Scalar>(
            queue,
            [&](auto backend_tag) {
                constexpr Backend B = decltype(backend_tag)::value;
                return batchlas::gebrd_blocked_buffer_size<B, Scalar>(queue, out.view(), d, e, tauq, taup, block_size);
            },
            [&](auto backend_tag, Span<std::byte> workspace) {
                constexpr Backend B = decltype(backend_tag)::value;
                batchlas::gebrd_blocked<B, Scalar>(queue, out.view(), d, e, tauq, taup, workspace, block_size);
            });
    } else {
        visit_backend<Scalar>(queue, [&](auto backend_tag) {
            constexpr Backend B = decltype(backend_tag)::value;
            batchlas::gebrd_cta<B, Scalar>(queue, out.view(), d, e, tauq, taup, cta_wg_size_multiplier);
        });
    }
    queue.wait();
    return py::make_tuple(wrap_dense(std::move(out)),
                          wrap_vector(std::move(d)),
                          wrap_vector(std::move(e)),
                          wrap_vector(std::move(tauq)),
                          wrap_vector(std::move(taup)));
}

template <typename Scalar>
py::object dense_gesvd_cta_impl(const DenseMatrix& a_wrapper,
                                SvdVectors job,
                                Backend backend,
                                const std::optional<std::string>& device_name,
                                std::optional<Uplo> hermitian_uplo) {
    DenseMatrixT<Scalar> out = clone_matrix(std::get<DenseMatrixT<Scalar>>(a_wrapper.storage));
    if (out.rows() != out.cols()) {
        throw py::value_error("gesvd_cta requires square matrices");
    }
    // Square input: a Thin factor is the full one, so Thin and All share shapes.
    const bool compute_vectors = job != SvdVectors::None;
    const int n = out.rows();
    Vector<typename base_type<Scalar>::type> singular_values(n, out.batch_size());
    DenseMatrixT<Scalar> u = compute_vectors ? DenseMatrixT<Scalar>(n, n, out.batch_size())
                                        : DenseMatrixT<Scalar>(1, 1, out.batch_size());
    DenseMatrixT<Scalar> vh = compute_vectors ? DenseMatrixT<Scalar>(n, n, out.batch_size())
                                         : DenseMatrixT<Scalar>(1, 1, out.batch_size());
    Queue& queue = acquire_queue(device_name, backend);
    run_backend_with_workspace<Scalar>(
        queue,
        [&](auto backend_tag) {
            constexpr Backend B = decltype(backend_tag)::value;
            return hermitian_uplo.has_value()
                ? batchlas::gesvd_cta_buffer_size<B, Scalar>(queue, out.view(), singular_values.data(), u.view(),
                                                             vh.view(), job, job, *hermitian_uplo)
                : batchlas::gesvd_cta_buffer_size<B, Scalar>(queue, out.view(), singular_values.data(), u.view(),
                                                             vh.view(), job, job);
        },
        [&](auto backend_tag, Span<std::byte> workspace) {
            constexpr Backend B = decltype(backend_tag)::value;
            if (hermitian_uplo.has_value()) {
                batchlas::gesvd_cta<B, Scalar>(queue, out.view(), singular_values.data(), u.view(), vh.view(), job, job,
                                               *hermitian_uplo, workspace);
            } else {
                batchlas::gesvd_cta<B, Scalar>(queue, out.view(), singular_values.data(), u.view(), vh.view(), job, job,
                                               workspace);
            }
        });
    queue.wait();
    if (!compute_vectors) {
        return dense_vector_to_python(wrap_vector(std::move(singular_values)));
    }
    return py::make_tuple(wrap_dense(std::move(u)),
                          wrap_vector(std::move(singular_values)),
                          wrap_dense(std::move(vh)));
}

template <typename Real>
DenseVector dense_bdsqr_impl(const DenseVector& d_wrapper,
                             const DenseVector& e_wrapper,
                             bool sort_desc,
                             Backend backend,
                             const std::optional<std::string>& device_name) {
    ensure_same_dtype(d_wrapper, e_wrapper, "d and e dtypes must match");
    const auto& d = std::get<Vector<Real>>(d_wrapper.storage);
    const auto& e = std::get<Vector<Real>>(e_wrapper.storage);
    Vector<Real> singular_values(d.size(), d.batch_size());
    Queue& queue = acquire_queue(device_name, backend);
    const std::size_t workspace_size =
        batchlas::bdsqr_buffer_size(queue, VectorView<Real>(d), VectorView<Real>(e), singular_values.data());
    UnifiedVector<std::byte> workspace(workspace_size);
    visit_backend<Real>(queue, [&](auto backend_tag) {
        constexpr Backend B = decltype(backend_tag)::value;
        batchlas::bdsqr<B, Real>(queue, VectorView<Real>(d), VectorView<Real>(e), singular_values.data(),
                                 workspace.to_span(), sort_desc);
    });
    queue.wait();
    return wrap_vector(std::move(singular_values));
}

template <typename Scalar>
DenseMatrix dense_ormbr_impl(const DenseMatrix& a_wrapper,
                             const DenseVector& tau_wrapper,
                             const DenseMatrix& c_wrapper,
                             char vect,
                             Side side,
                             Transpose trans,
                             int32_t block_size,
                             Backend backend,
                             const std::optional<std::string>& device_name) {
    ensure_same_dtype(a_wrapper, tau_wrapper, "A and tau dtypes must match");
    ensure_same_dtype(a_wrapper, c_wrapper, "A and C dtypes must match");
    const auto& a = std::get<DenseMatrixT<Scalar>>(a_wrapper.storage);
    const auto& tau = std::get<Vector<Scalar>>(tau_wrapper.storage);
    DenseMatrixT<Scalar> out = clone_matrix(std::get<DenseMatrixT<Scalar>>(c_wrapper.storage));
    Queue& queue = acquire_queue(device_name, backend);
    run_backend_with_workspace<Scalar>(
        queue,
        [&](auto backend_tag) {
            constexpr Backend B = decltype(backend_tag)::value;
            return batchlas::ormbr_buffer_size<B, Scalar>(queue, a.view(), VectorView<Scalar>(tau), out.view(), vect,
                                                          side, trans, block_size);
        },
        [&](auto backend_tag, Span<std::byte> workspace) {
            constexpr Backend B = decltype(backend_tag)::value;
            batchlas::ormbr<B, Scalar>(queue, a.view(), VectorView<Scalar>(tau), out.view(), vect, side, trans,
                                       workspace, block_size);
        });
    queue.wait();
    return wrap_dense(std::move(out));
}

}  // namespace

void init_factorization_ops(py::module_& module) {
    module.def("_potrf", [](const DenseMatrix& a,
                             const std::string& uplo_name,
                             const std::string& backend_name,
                             const py::object& device_name_obj,
                             bool return_info) {
        const Uplo uplo = parse_uplo(uplo_name);
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(a, [&](auto tag, const auto&) -> py::object {
            using scalar_type = typename decltype(tag)::type;
            return dense_potrf_impl<scalar_type>(a, uplo, backend, device_name, return_info);
        });
    });

    module.def("_gesv", [](const DenseMatrix& a,
                            const DenseMatrix& b,
                            bool return_factors,
                            const std::string& backend_name,
                            const py::object& device_name_obj,
                            bool return_info) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(a, [&](auto tag, const auto&) -> py::object {
            using scalar_type = typename decltype(tag)::type;
            return dense_gesv_impl<scalar_type>(a, b, return_factors, backend, device_name, return_info);
        });
    });

    module.def("_posv", [](const DenseMatrix& a,
                            const DenseMatrix& b,
                            const std::string& uplo_name,
                            bool return_factors,
                            const std::string& backend_name,
                            const py::object& device_name_obj,
                            bool return_info) {
        const Uplo uplo = parse_uplo(uplo_name);
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(a, [&](auto tag, const auto&) -> py::object {
            using scalar_type = typename decltype(tag)::type;
            return dense_posv_impl<scalar_type>(a, b, uplo, return_factors, backend, device_name, return_info);
        });
    });

    module.def("_getrf", [](const DenseMatrix& a,
                             const std::string& backend_name,
                             const py::object& device_name_obj) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(a, [&](auto tag, const auto&) {
            using scalar_type = typename decltype(tag)::type;
            return dense_getrf_impl<scalar_type>(a, backend, device_name);
        });
    });

    module.def("_getrs", [](const DenseMatrix& lu,
                             const DenseMatrix& b,
                             const py::array_t<int64_t, py::array::forcecast>& pivots,
                             const std::string& trans_a_name,
                             const std::string& backend_name,
                             const py::object& device_name_obj) {
        const Transpose trans_a = parse_transpose(trans_a_name);
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(lu, [&](auto tag, const auto&) {
            using scalar_type = typename decltype(tag)::type;
            return dense_getrs_impl<scalar_type>(lu, b, pivots, trans_a, backend, device_name);
        });
    });

    module.def("_getri", [](const DenseMatrix& lu,
                             const py::array_t<int64_t, py::array::forcecast>& pivots,
                             const std::string& backend_name,
                             const py::object& device_name_obj,
                             bool return_info) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(lu, [&](auto tag, const auto&) -> py::object {
            using scalar_type = typename decltype(tag)::type;
            return dense_getri_impl<scalar_type>(lu, pivots, backend, device_name, return_info);
        });
    });

    module.def("_inv", [](const DenseMatrix& a,
                           const std::string& backend_name,
                           const py::object& device_name_obj) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(a, [&](auto tag, const auto& typed_a) {
            using scalar_type = typename decltype(tag)::type;
            Queue& queue = acquire_queue(device_name, backend);
            auto out = visit_backend<scalar_type>(queue, [&](auto backend_tag) {
                constexpr Backend B = decltype(backend_tag)::value;
                return batchlas::inv<B, scalar_type>(queue, typed_a.view());
            });
            queue.wait();
            return wrap_dense(std::move(out));
        });
    });

    module.def("_geqrf", [](const DenseMatrix& a,
                             const std::string& backend_name,
                             const py::object& device_name_obj) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(a, [&](auto tag, const auto&) {
            using scalar_type = typename decltype(tag)::type;
            return dense_geqrf_impl<scalar_type>(a, backend, device_name);
        });
    });

    module.def("_orgqr", [](const DenseMatrix& qr,
                             const DenseVector& tau,
                             const std::string& backend_name,
                             const py::object& device_name_obj) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(qr, [&](auto tag, const auto&) {
            using scalar_type = typename decltype(tag)::type;
            return dense_orgqr_impl<scalar_type>(qr, tau, backend, device_name);
        });
    });

    module.def("_ormqr", [](const DenseMatrix& qr,
                             const DenseMatrix& c,
                             const DenseVector& tau,
                             const std::string& side_name,
                             const std::string& trans_name,
                             const std::string& backend_name,
                             const py::object& device_name_obj) {
        const Side side = parse_side(side_name);
        const Transpose trans = parse_transpose(trans_name);
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(qr, [&](auto tag, const auto&) {
            using scalar_type = typename decltype(tag)::type;
            return dense_ormqr_impl<scalar_type>(qr, c, tau, side, trans, backend, device_name);
        });
    });

    module.def("_gesvd", [](const DenseMatrix& a,
                             const std::string& vectors_name,
                             const py::object& uplo_name_obj,
                             const std::string& backend_name,
                             const py::object& device_name_obj,
                             bool return_info) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        const auto uplo_name = optional_string_from_obj(uplo_name_obj);
        const auto hermitian_uplo = uplo_name.has_value()
            ? std::optional<Uplo>(parse_uplo(*uplo_name))
            : std::nullopt;
        return visit_dense(a, [&](auto tag, const auto&) -> py::object {
            using scalar_type = typename decltype(tag)::type;
            return dense_gesvd_impl<scalar_type>(a, parse_svd_vectors(vectors_name), backend, device_name, false,
                                                 hermitian_uplo, return_info);
        });
    });

    module.def("_gesvd_blocked", [](const DenseMatrix& a,
                                     const std::string& vectors_name,
                                     const py::object& uplo_name_obj,
                                     const std::string& backend_name,
                                     const py::object& device_name_obj) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        const auto uplo_name = optional_string_from_obj(uplo_name_obj);
        const auto hermitian_uplo = uplo_name.has_value()
            ? std::optional<Uplo>(parse_uplo(*uplo_name))
            : std::nullopt;
        return visit_dense(a, [&](auto tag, const auto&) -> py::object {
            using scalar_type = typename decltype(tag)::type;
            return dense_gesvd_impl<scalar_type>(a, parse_svd_vectors(vectors_name), backend, device_name, true, hermitian_uplo);
        });
    });

    module.def("_gebrd_unblocked", [](const DenseMatrix& a,
                                       const std::string& backend_name,
                                       const py::object& device_name_obj) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(a, [&](auto tag, const auto&) {
            using scalar_type = typename decltype(tag)::type;
            return dense_gebrd_impl<scalar_type>(a, backend, device_name);
        });
    });

    module.def("_bdsqr", [](const DenseVector& d,
                             const DenseVector& e,
                             bool sort_desc,
                             const std::string& backend_name,
                             const py::object& device_name_obj) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_vector(d, [&](auto tag, const auto&) -> DenseVector {
            using scalar_type = typename decltype(tag)::type;
            if constexpr (!std::is_floating_point_v<scalar_type>) {
                throw_not_implemented("bdsqr only supports float32 and float64");
            } else {
                return dense_bdsqr_impl<scalar_type>(d, e, sort_desc, backend, device_name);
            }
        });
    });

    module.def("_ormbr", [](const DenseMatrix& a,
                             const DenseVector& tau,
                             const DenseMatrix& c,
                             const std::string& vect_name,
                             const std::string& side_name,
                             const std::string& trans_name,
                             int32_t block_size,
                             const std::string& backend_name,
                             const py::object& device_name_obj) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        const Side side = parse_side(side_name);
        const Transpose trans = parse_transpose(trans_name);
        if (vect_name.size() != 1) {
            throw py::value_error("vect must be 'Q' or 'P'");
        }
        const char vect = static_cast<char>(std::toupper(static_cast<unsigned char>(vect_name[0])));
        return visit_dense(a, [&](auto tag, const auto&) {
            using scalar_type = typename decltype(tag)::type;
            return dense_ormbr_impl<scalar_type>(a, tau, c, vect, side, trans, block_size, backend, device_name);
        });
    });

    module.def("_gebrd_cta", [](const DenseMatrix& a,
                                 std::size_t cta_wg_size_multiplier,
                                 const std::string& backend_name,
                                 const py::object& device_name_obj) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(a, [&](auto tag, const auto&) -> py::tuple {
            using scalar_type = typename decltype(tag)::type;
            if constexpr (!std::is_floating_point_v<scalar_type>) {
                not_implemented<py::tuple>("gebrd_cta only supports float32 and float64");
            } else {
                return dense_gebrd_variant_impl<scalar_type>(a, false, 0, cta_wg_size_multiplier, backend,
                                                             device_name);
            }
        });
    });

    module.def("_gebrd_blocked", [](const DenseMatrix& a,
                                     int32_t block_size,
                                     const std::string& backend_name,
                                     const py::object& device_name_obj) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(a, [&](auto tag, const auto&) -> py::tuple {
            using scalar_type = typename decltype(tag)::type;
            if constexpr (!std::is_floating_point_v<scalar_type>) {
                not_implemented<py::tuple>("gebrd_blocked only supports float32 and float64");
            } else {
                return dense_gebrd_variant_impl<scalar_type>(a, true, block_size, 1, backend, device_name);
            }
        });
    });

    module.def("_gesvd_cta", [](const DenseMatrix& a,
                                 const std::string& vectors_name,
                                 const py::object& uplo_name_obj,
                                 const std::string& backend_name,
                                 const py::object& device_name_obj) {
        const Backend backend = parse_backend(backend_name);
        const auto device_name = optional_string_from_obj(device_name_obj);
        const auto uplo_name = optional_string_from_obj(uplo_name_obj);
        const auto hermitian_uplo = uplo_name.has_value()
            ? std::optional<Uplo>(parse_uplo(*uplo_name))
            : std::nullopt;
        return visit_dense(a, [&](auto tag, const auto&) -> py::object {
            using scalar_type = typename decltype(tag)::type;
            return dense_gesvd_cta_impl<scalar_type>(a, parse_svd_vectors(vectors_name), backend, device_name, hermitian_uplo);
        });
    });
}

}  // namespace batchlas::python
