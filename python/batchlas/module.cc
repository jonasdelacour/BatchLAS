// SPDX-License-Identifier: MIT
#include <python/batchlas/bindings/init.hh>

#include <batchlas/version.hh>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

PYBIND11_MODULE(_batchlas, module) {
    module.doc() = "Hidden pybind11 extension for BatchLAS";
    module.attr("__version__") = BATCHLAS_VERSION_STRING;

    // Loads NumPy's C interface now. pybind11 2.11 does it in the first call, behind a C++ lock, and the import
    // can let another thread run. If that one's first call comes then, it waits for the lock with the GIL held.
    (void)py::array_t<double>(0);

    batchlas::python::init_runtime(module);
    batchlas::python::init_types(module);
    batchlas::python::init_blas_ops(module);
    batchlas::python::init_factorization_ops(module);
    batchlas::python::init_spectral_ops(module);
    batchlas::python::init_misc_ops(module);
    batchlas::python::init_linalg_ops(module);
    batchlas::python::init_gpu_arrays(module);
}
