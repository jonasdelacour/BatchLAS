// SPDX-License-Identifier: MIT
#include <batchlas/blas/linalg.hh>

#include <python/batchlas/bindings/gpu_arrays.hh>
#include <python/batchlas/bindings/init.hh>
#include <python/batchlas/bindings/support.hh>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <numeric>

// Bindings for the batchlas::linalg layer: the elementwise operations (top-level
// add/subtract/multiply/divide/axpby/scale) and the value-returning wrappers behind
// the batchlas.linalg submodule (python/batchlas/linalg.py). Every `_linalg_*` call
// runs the linalg:: wrapper itself, waits, and returns arrays (NumPy, or DLPack for a DLPack
// input: gpu_arrays.hh) with the batch leading; linalg.py restores the caller's batch shape. Elementwise ops take no
// backend: they are SYCL kernels, so only the device selects anything.
namespace batchlas::python {

namespace {

std::optional<Uplo> optional_uplo(const py::object& name) {
    const auto value = optional_string_from_obj(name);
    return value ? std::optional<Uplo>(parse_uplo(*value)) : std::nullopt;
}

template <typename Scalar>
MatrixView<Scalar, MatrixFormat::Dense> typed(const DenseMatrix& wrapper) {
    return wrapper.view<Scalar>();
}

template <typename F>
py::object visit_real_only(const DenseMatrix& a, const char* what, F&& fn) {
    return visit_dense(a, [&](auto tag, const auto&) -> py::object {
        using T = typename decltype(tag)::type;
        if constexpr (!RealScalar<T>) {
            return not_implemented<py::object>(what);
        } else {
            return fn(tag);
        }
    });
}

template <typename Scalar, linalg::BinaryOp Op>
DenseMatrix elementwise_impl(const DenseMatrix& a_wrapper,
                             const DenseMatrix& b_wrapper,
                             const std::optional<std::string>& device_name) {
    const auto a = typed<Scalar>(a_wrapper);
    const auto b = typed<Scalar>(b_wrapper);
    DenseMatrixT<Scalar> c(a.rows(), a.cols(), a.batch_size());
    Queue& queue = acquire_queue(device_name, Backend::Auto);
    (void)linalg::elementwise_into<Scalar, Op>(queue, a, b, c.view());
    queue.wait();
    return wrap_dense(std::move(c));
}

template <linalg::BinaryOp Op>
DenseMatrix elementwise_dispatch(const DenseMatrix& a,
                                 const DenseMatrix& b,
                                 const std::optional<std::string>& device_name) {
    ensure_same_dtype(a, b, "matrix dtypes must match");
    return visit_dense(a, [&](auto tag, const auto&) {
        using scalar_type = typename decltype(tag)::type;
        return elementwise_impl<scalar_type, Op>(a, b, device_name);
    });
}

template <typename Scalar>
DenseMatrix axpby_impl(const DenseMatrix& a_wrapper,
                       const DenseMatrix& b_wrapper,
                       const py::object& alpha_object,
                       const py::object& beta_object,
                       const std::optional<std::string>& device_name) {
    const auto a = typed<Scalar>(a_wrapper);
    const auto b = typed<Scalar>(b_wrapper);
    DenseMatrixT<Scalar> c(a.rows(), a.cols(), a.batch_size());
    Queue& queue = acquire_queue(device_name, Backend::Auto);
    (void)linalg::axpby_into<Scalar>(queue, scalar_from_object<Scalar>(alpha_object), a,
                          scalar_from_object<Scalar>(beta_object), b, c.view());
    queue.wait();
    return wrap_dense(std::move(c));
}

// linalg::scale is in place, which cannot reach the caller's NumPy array (it was copied
// on the way in), so this returns alpha * A instead.
template <typename Scalar>
DenseMatrix scale_impl(const DenseMatrix& a_wrapper,
                       const py::object& alpha_object,
                       const std::optional<std::string>& device_name) {
    const auto a = typed<Scalar>(a_wrapper);
    Queue& queue = acquire_queue(device_name, Backend::Auto);
    auto c = linalg::scaled<Scalar>(queue, a, scalar_from_object<Scalar>(alpha_object));
    queue.wait();
    return wrap_dense(std::move(c));
}

// An item that failed (info != 0) holds whatever the solver left behind: partial factors, the input or old
// memory. Give NaN there, so that a caller who doesn't look at `info` still notices. For finished results only.
template <typename Scalar>
constexpr Scalar nan_value = Scalar(std::numeric_limits<typename base_type<Scalar>::type>::quiet_NaN());

template <typename Scalar>
void fill_nan(const MatrixView<Scalar, MatrixFormat::Dense>& item) {
    for (int j = 0; j < item.cols(); ++j) {
        std::fill_n(item.data_ptr() + static_cast<std::size_t>(j) * item.ld(), item.rows(), nan_value<Scalar>);
    }
}

template <typename Scalar>
void nan_item(DenseMatrixT<Scalar>& result, int b, int) {
    if (result.rows() > 0 && result.cols() > 0) fill_nan(result.view().batch_item(b));
}

template <typename Real>
void nan_item(UnifiedVector<Real>& result, int b, int batch) {
    const std::size_t size = result.size() / batch;
    std::fill_n(result.data() + b * size, size, nan_value<Real>);
}

template <typename... R>
void nan_where_failed(const UnifiedVector<int32_t>& info, R&... results) {
    const int batch = static_cast<int>(info.size());
    for (int b = 0; b < batch; ++b) {
        if (info[b] != 0) (nan_item(results, b, batch), ...);
    }
}

template <typename Scalar>
py::object svd_impl(const MatrixView<Scalar, MatrixFormat::Dense>& a,
                    SvdVectors jobu,
                    SvdVectors jobvh,
                    std::optional<Uplo> hermitian_uplo,
                    Queue& queue,
                    const Results& out) {
    using real_type = typename base_type<Scalar>::type;
    const int batch = a.batch_size();
    const int k = std::min(a.rows(), a.cols());
    if (jobu != SvdVectors::None || jobvh != SvdVectors::None) {
        auto r = unlocked([&] {
            auto r = linalg::svd(queue, a,
                                 GesvdOptions{.jobu = jobu, .jobvh = jobvh, .hermitian_uplo = hermitian_uplo});
            queue.wait();
            nan_where_failed(r.info, r.U, r.values, r.Vh);
            return r;
        });
        py::object u = jobu == SvdVectors::None ? py::object(py::none()) : out.matrix(std::move(r.U));
        py::object vh = jobvh == SvdVectors::None ? py::object(py::none()) : out.matrix(std::move(r.Vh));
        return py::make_tuple(u, out.vector(std::move(r.values), k), vh, out.scalars(std::move(r.info)));
    }
    // linalg::svd rejects a values-only call and names gesvd as the spelling for it.
    if (hermitian_uplo && a.rows() != a.cols()) {
        throw py::value_error("svd: hermitian_uplo needs square matrices");
    }
    DenseMatrixT<Scalar> work(a.rows(), a.cols(), batch);
    UnifiedVector<real_type> s(static_cast<std::size_t>(k) * static_cast<std::size_t>(batch));
    UnifiedVector<int32_t> info(static_cast<std::size_t>(batch));
    const MatrixView<Scalar, MatrixFormat::Dense> none;
    unlocked([&] {
        const WaitOnUnwind guard(queue);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(queue, work.view(), a);
        if (hermitian_uplo) {
            (void)work.hermitize(queue, *hermitian_uplo);
            auto lease = queue.workspace(batchlas::gesvd_buffer_size(queue, work.view(), s.to_span(), none, none,
                                                                     jobu, jobvh, *hermitian_uplo));
            (void)batchlas::gesvd(queue, work.view(), s.to_span(), none, none, jobu, jobvh, *hermitian_uplo,
                            lease.span(), info.to_span());
            queue.wait();
        } else {
            auto lease = queue.workspace(
                batchlas::gesvd_buffer_size(queue, work.view(), s.to_span(), none, none, jobu, jobvh));
            (void)batchlas::gesvd(queue, work.view(), s.to_span(), none, none, jobu, jobvh, lease.span(), info.to_span());
            queue.wait();
        }
        (void)linalg::flag_broken(queue, a, info.to_span(), hermitian_uplo);
        queue.wait();
        nan_where_failed(info, s);
    });
    return py::make_tuple(py::none(), out.vector(std::move(s), k), py::none(), out.scalars(std::move(info)));
}

// Solves with triangular `factors`: `solve(x)` overwrites x, a copy of `b`, with the solution. A failed
// factorisation has a zero or a NaN on the diagonal, and its item gets NaN.
template <typename Scalar, typename F>
py::object solve_with(const DenseMatrix& factors, const DenseMatrix& b, Queue& queue, const Results& out, F&& solve) {
    const auto f = typed<Scalar>(factors);
    const int batch = f.batch_size();
    DenseMatrixT<Scalar> diagonal(f.rows(), 1, batch);
    DenseMatrixT<Scalar> x(b.rows(), b.cols(), b.batch_size());
    unlocked([&] {
        const WaitOnUnwind guard(queue);
        (void)MatrixView<Scalar, MatrixFormat::Dense>::copy(queue, x.view(), typed<Scalar>(b));
        (void)solve(x.view());
        if (f.rows() > 0) {
            (void)linalg::copy_strided_into<Scalar>(queue, f.data_ptr(), f.ld() + 1, 1, f.stride(), diagonal.view());
        }
        queue.wait();
        const auto usable = [](const Scalar& d) {
            return d != Scalar(0) && std::isfinite(std::real(d)) && std::isfinite(std::imag(d));
        };
        for (int b = 0; b < batch && f.rows() > 0; ++b) {
            const Scalar* d = diagonal.view().batch_item(b).data_ptr();
            if (!std::all_of(d, d + f.rows(), usable)) nan_item(x, b, batch);
        }
    });
    return out.matrix(std::move(x));
}

// Every binding below: (dtype-dispatched) linalg call on the cached queue, wait, convert.
template <typename F>
py::object with_queue(const DenseMatrix& a, const std::string& backend_name, const py::object& device_obj,
                      F&& fn) {
    Queue& queue = acquire_queue(optional_string_from_obj(device_obj), parse_backend(backend_name));
    const Results out(queue, a);
    const WaitOnUnwind guard(queue);  // the operands' memory is used again by the next call
    return visit_dense(a, [&](auto tag, const auto&) -> py::object { return fn(tag, queue, out); });
}

}  // namespace

void init_linalg_ops(py::module_& module) {
    module.def("_equal_gpus", &equal_gpus);
    // GPU memory that a call on this thread could use, or None off CUDA. `release` first gives back what
    // earlier calls left for the next one.
    module.def("_free_gpu_memory", [](const std::string& backend, const py::object& device,
                                      bool release) -> std::optional<std::size_t> {
        Queue& queue = acquire_queue(optional_string_from_obj(device), parse_backend(backend));
        if (release) (void)queue.trim_workspace();
        const auto free = cuda_free_memory(cuda_context(queue), release);
        return free ? std::optional(*free + queue.workspace_capacity()) : std::nullopt;
    });
    // The caller keeps `maker` alive until it sets None.
    module.def("_make_results_with", [](const py::object& maker) {
        result_maker() = maker.is_none() ? nullptr : maker.ptr();
    });

    const auto bind_elementwise = [&module](const char* name, auto op_tag) {
        constexpr linalg::BinaryOp Op = decltype(op_tag)::value;
        module.def(name, [](const DenseMatrix& a, const DenseMatrix& b,
                            const py::object& device_name_obj) {
            return elementwise_dispatch<Op>(a, b, optional_string_from_obj(device_name_obj));
        });
    };

    bind_elementwise("_elementwise_add",
                     std::integral_constant<linalg::BinaryOp, linalg::BinaryOp::Add>{});
    bind_elementwise("_elementwise_subtract",
                     std::integral_constant<linalg::BinaryOp, linalg::BinaryOp::Subtract>{});
    bind_elementwise("_elementwise_multiply",
                     std::integral_constant<linalg::BinaryOp, linalg::BinaryOp::Multiply>{});
    bind_elementwise("_elementwise_divide",
                     std::integral_constant<linalg::BinaryOp, linalg::BinaryOp::Divide>{});

    module.def("_axpby", [](const DenseMatrix& a, const DenseMatrix& b,
                            const py::object& alpha, const py::object& beta,
                            const py::object& device_name_obj) {
        ensure_same_dtype(a, b, "matrix dtypes must match");
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(a, [&](auto tag, const auto&) {
            using scalar_type = typename decltype(tag)::type;
            return axpby_impl<scalar_type>(a, b, alpha, beta, device_name);
        });
    });

    module.def("_scale", [](const DenseMatrix& a, const py::object& alpha,
                            const py::object& device_name_obj) {
        const auto device_name = optional_string_from_obj(device_name_obj);
        return visit_dense(a, [&](auto tag, const auto&) {
            using scalar_type = typename decltype(tag)::type;
            return scale_impl<scalar_type>(a, alpha, device_name);
        });
    });

    module.def("_linalg_matmul", [](const DenseMatrix& a, const DenseMatrix& b, const py::object& alpha,
                                    const std::string& trans_a, const std::string& trans_b,
                                    const std::string& precision, const std::string& backend,
                                    const py::object& device) {
        ensure_same_dtype(a, b, "matrix dtypes must match");
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            const linalg::MatmulOptions<T> options{.alpha = scalar_from_object<T>(alpha),
                                                   .transA = parse_transpose(trans_a),
                                                   .transB = parse_transpose(trans_b),
                                                   .precision = parse_compute_precision(precision)};
            auto c = unlocked([&] {
                auto c = linalg::matmul(queue, typed<T>(a), typed<T>(b), options);
                queue.wait();
                return c;
            });
            return out.matrix(std::move(c));
        });
    });

    module.def("_linalg_matvec", [](const DenseMatrix& a, const DenseVector& x, const std::string& trans,
                                    const std::string& backend, const py::object& device) {
        ensure_same_dtype(a, x, "matrix and vector dtypes must match");
        const Transpose op = parse_transpose(trans);
        if (a.batch_size() != x.batch_size()) throw py::value_error("matvec: batch sizes of a and x differ");
        if (x.size() != (op == Transpose::NoTrans ? a.cols() : a.rows())) {
            throw py::value_error("matvec: x has the wrong length for op(a)");
        }
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto y = unlocked([&] {
                auto y = linalg::matvec(queue, typed<T>(a), std::get<Vector<T>>(x.storage), op);
                queue.wait();
                return y;
            });
            return out.vector(std::move(y));
        });
    });

    module.def("_linalg_gram", [](const DenseMatrix& a, const std::string& trans, const std::string& backend,
                                  const py::object& device) {
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto c = unlocked([&] {
                auto c = linalg::gram(queue, typed<T>(a), parse_transpose(trans));
                queue.wait();
                return c;
            });
            return out.matrix(std::move(c));
        });
    });

    module.def("_linalg_solve_triangular", [](const DenseMatrix& a, const DenseMatrix& b,
                                              const py::object& alpha, const std::string& side,
                                              const std::string& uplo, const std::string& trans,
                                              const std::string& diag, const std::string& backend,
                                              const py::object& device) {
        ensure_same_dtype(a, b, "matrix dtypes must match");
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            const TrsmOptions<T> options{.alpha = scalar_from_object<T>(alpha),
                                         .side = parse_side(side),
                                         .uplo = parse_uplo(uplo),
                                         .trans = parse_transpose(trans),
                                         .diag = parse_diag(diag)};
            auto x = unlocked([&] {
                auto x = linalg::solve_triangular(queue, typed<T>(a), typed<T>(b), options);
                queue.wait();
                return x;
            });
            return out.matrix(std::move(x));
        });
    });

    module.def("_linalg_cholesky", [](const DenseMatrix& a, const std::string& uplo, const std::string& backend,
                                      const py::object& device) {
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto r = unlocked([&] {
                auto r = linalg::cholesky(queue, typed<T>(a), parse_uplo(uplo));
                queue.wait();
                nan_where_failed(r.info, r.factor);
                return r;
            });
            return py::make_tuple(out.matrix(std::move(r.factor)), out.scalars(std::move(r.info)));
        });
    });

    module.def("_linalg_eigvalsh", [](const DenseMatrix& a, const std::string& uplo, const std::string& backend,
                                      const py::object& device) {
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto w = unlocked([&] { return linalg::eigvalsh(queue, typed<T>(a), parse_uplo(uplo)); });
            return out.vector(std::move(w), a.rows());
        });
    });

    module.def("_linalg_eigvals", [](const DenseMatrix& a, const std::string& backend, const py::object& device) {
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto w = unlocked([&] { return linalg::eigvals(queue, typed<T>(a)); });
            return out.vector(std::move(w), a.rows());
        });
    });

    module.def("_linalg_eigh", [](const DenseMatrix& a, const std::string& uplo, const std::string& backend,
                                  const py::object& device) {
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto r = unlocked([&] {
                auto r = linalg::eigh(queue, typed<T>(a), parse_uplo(uplo));
                queue.wait();
                nan_where_failed(r.info, r.values, r.vectors);
                return r;
            });
            return py::make_tuple(out.vector(std::move(r.values), a.rows()),
                                  out.matrix(std::move(r.vectors)), out.scalars(std::move(r.info)));
        });
    });

    // Returns (values, vectors or None, info or None): eigvalsh reports no status.
    module.def("_linalg_eigh_generalized", [](const DenseMatrix& a, const DenseMatrix& b, bool vectors,
                                              const std::string& uplo, const std::string& backend,
                                              const py::object& device) {
        ensure_same_dtype(a, b, "matrix dtypes must match");
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            const auto av = typed<T>(a);
            const auto bv = typed<T>(b);
            if (!vectors) {
                auto w = unlocked([&] { return linalg::eigvalsh(queue, av, bv, parse_uplo(uplo)); });
                return py::make_tuple(out.vector(std::move(w), a.rows()), py::none(), py::none());
            }
            auto r = unlocked([&] { return linalg::eigh(queue, av, bv, parse_uplo(uplo)); });
            nan_where_failed(r.info, r.values, r.vectors);
            return py::make_tuple(out.vector(std::move(r.values), a.rows()),
                                  out.matrix(std::move(r.vectors)), out.scalars(std::move(r.info)));
        });
    });

    // Returns (values, vectors or None, count, info); `values` has k slots per item and the
    // ones past count[b], which the solver leaves unwritten, are NaN.
    module.def("_linalg_eigh_subset", [](const DenseMatrix& a, const py::dict& subset, bool vectors,
                                         const std::string& backend, const py::object& device) {
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            const auto params = parse_syevx_params<T>(subset);
            auto r = unlocked([&] {
                auto r = vectors ? linalg::eigh(queue, typed<T>(a), params)
                                 : linalg::eigvalsh(queue, typed<T>(a), params);
                queue.wait();
                return r;
            });
            const int batch = a.batch_size();
            const int k = static_cast<int>(r.values.size()) / std::max(batch, 1);
            for (int b = 0; b < batch; ++b) {
                for (int i = r.count[b]; i < k; ++i) {
                    r.values[static_cast<std::size_t>(b) * k + i] = std::numeric_limits<typename base_type<T>::type>::quiet_NaN();
                }
            }
            nan_where_failed(r.info, r.values, r.vectors);
            return py::make_tuple(out.vector(std::move(r.values), k),
                                  vectors ? out.matrix(std::move(r.vectors)) : py::object(py::none()),
                                  out.scalars(std::move(r.count)), out.scalars(std::move(r.info)));
        });
    });

    module.def("_linalg_solve", [](const DenseMatrix& a, const DenseMatrix& b, const std::string& trans,
                                   const std::string& backend, const py::object& device) {
        ensure_same_dtype(a, b, "matrix dtypes must match");
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto r = unlocked([&] {
                return linalg::solve(queue, typed<T>(a), typed<T>(b), parse_transpose(trans));
            });
            nan_where_failed(r.info, r.x);
            return py::make_tuple(out.matrix(std::move(r.x)), out.scalars(std::move(r.info)));
        });
    });

    module.def("_linalg_solve_banded", [](const DenseMatrix& ab, const DenseMatrix& b, int kl, int ku,
                                          const std::string& backend, const py::object& device) {
        ensure_same_dtype(ab, b, "matrix dtypes must match");
        return with_queue(ab, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto r = unlocked([&] {
                auto r = linalg::solve_banded(queue, typed<T>(ab), kl, ku, typed<T>(b));
                nan_where_failed(r.info, r.x);
                return r;
            });
            return py::make_tuple(out.matrix(std::move(r.x)), out.scalars(std::move(r.info)));
        });
    });

    module.def("_linalg_lstsq", [](const DenseMatrix& a, const DenseMatrix& b, const std::string& backend,
                                   const py::object& device) {
        ensure_same_dtype(a, b, "matrix dtypes must match");
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            const int columns = typed<T>(b).cols();
            auto r = unlocked([&] { return linalg::lstsq(queue, typed<T>(a), typed<T>(b)); });
            return py::make_tuple(out.matrix(std::move(r.x)), out.vector(std::move(r.residuals), columns),
                                  out.scalars(std::move(r.info)));
        });
    });

    module.def("_linalg_solve_spd", [](const DenseMatrix& a, const DenseMatrix& b, const std::string& uplo,
                                       const std::string& backend, const py::object& device) {
        ensure_same_dtype(a, b, "matrix dtypes must match");
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto r = unlocked([&] {
                return linalg::solve_spd(queue, typed<T>(a), typed<T>(b), parse_uplo(uplo));
            });
            nan_where_failed(r.info, r.x);
            return py::make_tuple(out.matrix(std::move(r.x)), out.scalars(std::move(r.info)));
        });
    });

    module.def("_linalg_inv", [](const DenseMatrix& a, const std::string& backend, const py::object& device) {
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto r = unlocked([&] { return linalg::inv(queue, typed<T>(a)); });
            nan_where_failed(r.info, r.inverse);
            return py::make_tuple(out.matrix(std::move(r.inverse)), out.scalars(std::move(r.info)));
        });
    });

    module.def("_linalg_matrix_function", [](const DenseMatrix& a, const std::string& function, const std::string& uplo,
                                             const std::string& backend, const py::object& device) {
        const SyfnKind kind = function == "sqrt"       ? SyfnKind::Sqrt
                              : function == "inv_sqrt" ? SyfnKind::InvSqrt
                              : function == "exp"      ? SyfnKind::Exp
                              : function == "inverse"
                                  ? SyfnKind::Inverse
                                  : throw py::value_error("function must be \"sqrt\", \"inv_sqrt\", \"exp\" or \"inverse\"");
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto r = unlocked([&] {
                auto r = linalg::matrix_function(queue, typed<T>(a), {.kind = kind}, parse_uplo(uplo));
                queue.wait();
                // 1 to n counts the eigenvalues outside the domain, and that item still has a defined value.
                for (int b = 0; b < a.batch_size(); ++b) {
                    if (r.info[b] < 0 || r.info[b] > a.rows()) fill_nan(r.value.view().batch_item(b));
                }
                return r;
            });
            return py::make_tuple(out.matrix(std::move(r.value)), out.scalars(std::move(r.info)));
        });
    });

    module.def("_linalg_slogdet", [](const DenseMatrix& a, const std::string& backend, const py::object& device) {
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto r = unlocked([&] { return linalg::slogdet(queue, typed<T>(a)); });
            return py::make_tuple(out.scalars(std::move(r.sign)), out.scalars(std::move(r.logabsdet)));
        });
    });

    module.def("_linalg_qr", [](const DenseMatrix& a, const std::string& backend, const py::object& device) {
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto r = unlocked([&] {
                auto r = linalg::qr(queue, typed<T>(a));
                queue.wait();
                return r;
            });
            return py::make_tuple(out.matrix(std::move(r.q)), out.matrix(std::move(r.r)));
        });
    });

    module.def("_linalg_svd", [](const DenseMatrix& a, const std::string& jobu, const std::string& jobvh,
                                 const py::object& hermitian_uplo, const std::string& backend,
                                 const py::object& device) {
        const auto uplo = optional_uplo(hermitian_uplo);
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            return svd_impl<T>(typed<T>(a), parse_svd_vectors(jobu), parse_svd_vectors(jobvh), uplo, queue, out);
        });
    });

    module.def("_linalg_lu", [](const DenseMatrix& a, const std::string& backend, const py::object& device) {
        return with_queue(a, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto r = unlocked([&] {
                auto r = linalg::lu(queue, typed<T>(a));
                queue.wait();
                // info > 0 is a finished factorization of a singular matrix. Below 0 nothing was computed.
                for (int b = 0; b < a.batch_size(); ++b) {
                    if (r.info[b] >= 0) continue;
                    fill_nan(r.factors.view().batch_item(b));
                    std::iota(r.pivots.data() + b * a.rows(), r.pivots.data() + (b + 1) * a.rows(), std::int64_t{1});
                }
                return r;
            });
            // linalg::lu runs getrf on this queue, so the pivots are in getrf's packing.
            return py::make_tuple(out.matrix(std::move(r.factors)),
                                  out.vector(std::move(r.pivots), a.rows()),
                                  out.scalars(std::move(r.info)));
        });
    });

    module.def("_linalg_lu_solve", [](const DenseMatrix& lu, const py::array_t<int64_t, py::array::forcecast>& pivots,
                                      const DenseMatrix& b, const std::string& trans, const std::string& backend,
                                      const py::object& device) {
        ensure_same_dtype(lu, b, "matrix dtypes must match");
        const Transpose op = parse_transpose(trans);
        return with_queue(lu, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            UnifiedVector<int64_t> rows = pivots_from_numpy(pivots, lu.rows(), lu.batch_size());
            return solve_with<T>(lu, b, queue, out, [&](const auto& x) {
                return batchlas::getrs(queue, typed<T>(lu), x, rows.to_span(), {.trans = op});
            });
        });
    });

    module.def("_linalg_cho_solve", [](const DenseMatrix& factor, const DenseMatrix& b, const std::string& uplo,
                                       const std::string& backend, const py::object& device) {
        ensure_same_dtype(factor, b, "matrix dtypes must match");
        const Uplo triangle = parse_uplo(uplo);
        return with_queue(factor, backend, device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            return solve_with<T>(factor, b, queue, out, [&](const auto& x) {
                return batchlas::potrs(queue, typed<T>(factor), x, PotrsOptions{.uplo = triangle});
            });
        });
    });

    const auto bind_mask = [&module](const char* name, bool upper) {
        module.def(name, [upper](const DenseMatrix& a, std::int64_t k, const py::object& device) {
            return with_queue(a, "auto", device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
                using T = typename decltype(tag)::type;
                auto c = unlocked([&] {
                    auto c = upper ? linalg::triu(queue, typed<T>(a), k)
                                   : linalg::tril(queue, typed<T>(a), k);
                    queue.wait();
                    return c;
                });
                return out.matrix(std::move(c));
            });
        });
    };
    bind_mask("_linalg_triu", true);
    bind_mask("_linalg_tril", false);

    module.def("_linalg_transpose", [](const DenseMatrix& a, const py::object& device) {
        Queue& queue = acquire_queue(optional_string_from_obj(device), Backend::Auto);
        const Results out(queue, a);
        const WaitOnUnwind guard(queue);
        return visit_real_only(a, "linalg.transpose is real-only (nothing conjugates)", [&](auto tag) -> py::object {
            using T = typename decltype(tag)::type;
            auto c = unlocked([&] {
                auto c = linalg::transpose(queue, typed<T>(a));
                queue.wait();
                return c;
            });
            return out.matrix(std::move(c));
        });
    });

    module.def("_linalg_norm", [](const DenseMatrix& a, const std::string& norm_type,
                                  const py::object& hermitian_uplo, const py::object& device) {
        const auto uplo = optional_uplo(hermitian_uplo);
        return with_queue(a, "auto", device, [&](auto tag, Queue& queue, const Results& out) -> py::object {
            using T = typename decltype(tag)::type;
            auto v = unlocked([&] { return linalg::norm(queue, typed<T>(a), parse_norm_type(norm_type), uplo); });
            return out.scalars(std::move(v));
        });
    });

    module.def("_linalg_cond", [](const DenseMatrix& a, const std::string& norm_type,
                                  const py::object& hermitian_uplo, const std::string& backend,
                                  const py::object& device) {
        const auto uplo = optional_uplo(hermitian_uplo);
        Queue& queue = acquire_queue(optional_string_from_obj(device), parse_backend(backend));
        const Results out(queue, a);
        const WaitOnUnwind guard(queue);
        return visit_real_only(a, "linalg.cond is real-only", [&](auto tag) -> py::object {
            using T = typename decltype(tag)::type;
            auto v = unlocked([&] { return linalg::cond(queue, typed<T>(a), parse_norm_type(norm_type), uplo); });
            return out.scalars(std::move(v));
        });
    });
}

}  // namespace batchlas::python
