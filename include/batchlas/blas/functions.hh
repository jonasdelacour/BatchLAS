// SPDX-License-Identifier: MIT
#pragma once

#include <batchlas/util/sycl-device-queue.hh>
#include <batchlas/blas/matrix.hh>
#include <batchlas/util/sycl-span.hh>
#include <batchlas/no_route.hh>  // NoRouteError: what every op throws when this build cannot serve it
#include <complex>

/// @file
/// @brief All positional dense entry points (`blas/functions/*.hh`) plus their option-struct spellings.
/// @ingroup api_reference

#include <batchlas/blas/functions/gemm.hh>
#include <batchlas/blas/functions/gemv.hh>
#include <batchlas/blas/functions/geqrf.hh>
#include <batchlas/blas/functions/getrf.hh>
#include <batchlas/blas/functions/getri.hh>
#include <batchlas/blas/functions/getrs.hh>
#include <batchlas/blas/functions/gesv.hh>
#include <batchlas/blas/functions/gesvd.hh>
#include <batchlas/blas/functions/gbtrf.hh>
#include <batchlas/blas/functions/gtsv.hh>
#include <batchlas/blas/functions/pbtrf.hh>
#include <batchlas/blas/functions/hemm.hh>
#include <batchlas/blas/functions/her2k.hh>
#include <batchlas/blas/functions/herk.hh>
#include <batchlas/blas/functions/orgqr.hh>
#include <batchlas/blas/functions/ormqr.hh>
#include <batchlas/blas/functions/posv.hh>
#include <batchlas/blas/functions/potrf.hh>
#include <batchlas/blas/functions/potri.hh>
#include <batchlas/blas/functions/potrs.hh>
#include <batchlas/blas/functions/pttrf.hh>
#include <batchlas/blas/functions/spmm.hh>
#include <batchlas/blas/functions/symm.hh>
#include <batchlas/blas/functions/syrk.hh>
#include <batchlas/blas/functions/syr2k.hh>
#include <batchlas/blas/functions/iluk.hh>
#include <batchlas/blas/functions/syev.hh>
#include <batchlas/blas/functions/sytrf.hh>
#include <batchlas/blas/functions/sysv.hh>
#include <batchlas/blas/functions/syev_align.hh>
#include <batchlas/blas/functions/syev_warm.hh>
#include <batchlas/blas/functions/syfn.hh>
#include <batchlas/blas/functions/sygst.hh>
#include <batchlas/blas/functions/sygvd.hh>
#include <batchlas/blas/functions/trmm.hh>
#include <batchlas/blas/functions/trsm.hh>

namespace batchlas {

}  // namespace batchlas

// Last: the option overloads name every positional declaration above.
#include <batchlas/blas/options.hh>
